"""Manual-reset 50 Hz navigation environment. Import only after AppLauncher."""

from types import SimpleNamespace

import numpy as np
import torch
from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg
from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh
from pxr import Usd, UsdGeom

from go2w_nav.common.skill_components.unitree_actuators import UnitreeActuatorCfg
from go2w_nav.perception.latency import VisionLatencyQueue, resolve_vision_delay_steps
from go2w_nav.perception.randomization import PointCloudDRSpec
from go2w_nav.perception.sliding_window import SlidingWindowPointCloudGrid
from go2w_nav.planner.config import SUBSTEPS
from go2w_nav.planner.skill_interface.executor import FrozenSkills
from go2w_nav.terrain_free_loco.skills.gait.envs.flat_env_cfg import (
    Go2WActionsCfg,
    Go2WSceneCfg,
)

from .events import navigation_events
from .navigation.curriculum import curriculum
from .navigation.gates import Course
from .observations import observation
from .rewards.contact import base_collision_onset
from .rewards.manager import reward_terms
from .terminations import wheel_center_offsets, wheel_cylinder_centers
from .terrains import SPAWN, terrain_config


class NavigationEnv:
    dt = 0.02

    @staticmethod
    def _env_cfg(config, device):
        config.validate()
        scene = Go2WSceneCfg(num_envs=config.num_envs, env_spacing=2.0)
        scene.height_scanner = None
        if config.single_robot_playback:
            scene.terrain.visual_material.diffuse_color = (0.065, 0.11, 0.16)
        scene.terrain.terrain_type = "generator"
        scene.terrain.terrain_generator = terrain_config(config)
        scene.terrain.max_init_terrain_level = 0
        # Keep all physics samples in one control tick, including transient impacts.
        decimation = 4
        scene.contact_forces.update_period = 0.005
        scene.contact_forces.history_length = decimation
        for motor in scene.robot.actuators.values():
            if not isinstance(motor, UnitreeActuatorCfg) or (motor.min_delay, motor.max_delay) != (1, 4):
                raise ValueError("All motors must use UnitreeActuatorCfg with delays 1..4")
        events = navigation_events()
        cfg = ManagerBasedEnvCfg(
            scene=scene, actions=Go2WActionsCfg(), observations=SimpleNamespace(), events=events, decimation=decimation
        )
        cfg.seed = config.seed + config.rank * 100003
        cfg.sim.dt, cfg.sim.render_interval, cfg.sim.device = 0.005, 4, device
        cfg.sim.physics_material = scene.terrain.physics_material
        cfg.sim.physx.gpu_max_rigid_patch_count = max(10 * 2**15, config.num_envs * 128)
        # Single-GPU 8192 environments exceed the default collision scratch buffer.
        cfg.sim.physx.gpu_collision_stack_size = max(2**26, config.num_envs * 32768)
        return cfg

    def __init__(self, config, device, *, families=None, archive_jump=False):
        cfg = self._env_cfg(config, device)
        self.config = config
        self.mixed = families is not None
        self.family_count = len(families) if self.mixed else 1
        if self.mixed:
            from .terrains import world_config

            cfg.scene.terrain.terrain_generator = world_config(families)
        self.env = ManagerBasedEnv(cfg)
        self.device = self.env.device
        self.robot = self.env.scene["robot"]
        self.contact = self.env.scene["contact_forces"]
        self.terrain = self.env.scene["terrain"]
        n = config.num_envs
        self.ids = torch.arange(n, device=self.device)
        self.level = torch.full_like(self.ids, config.initial_level)
        self.episodes = torch.zeros_like(self.ids)
        self.wins = torch.zeros_like(self.ids)
        self.steps = torch.zeros_like(self.ids)

        self.scan_version = torch.zeros_like(self.ids)
        if self.mixed:
            from .mixed16 import MixedCourse, reward_weights

            self.course = MixedCourse(families, self.ids)
            self.mixed_rewards = reward_weights(families, self.course.family)
        else:
            self.course = Course(config, self.ids)
        self.skills = FrozenSkills(
            self.env,
            config.rolling_hold,
            config.categorical_gait,
            legacy=config.legacy_skill_commands,
            climb_vx_max=config.climb_vx_max,
            archive_jump=archive_jump,
            disable_jump=config.disable_jump,
            disable_climb=config.disable_climb,
            skill_set=config.skill_set,
        )
        self.origin = torch.zeros(n, 3, device=self.device)
        physx_view = getattr(self.robot, "root_physx_view", None)
        if physx_view is not None and hasattr(physx_view, "get_masses"):
            self.mass = physx_view.get_masses().sum(-1).to(self.device) * 9.81
        else:
            self.mass = self.robot.data.default_mass.sum(-1).to(self.device) * 9.81
        self.variant = torch.zeros_like(self.ids)
        self.episode_return = torch.zeros(n, device=self.device)
        dr_spec = PointCloudDRSpec(enabled=bool(config.pointcloud_dr))
        self.vision_delay_steps = resolve_vision_delay_steps(
            dr_spec,
            min_delay_steps=None if config.vision_delay_min_steps < 0 else config.vision_delay_min_steps,
            max_delay_steps=None if config.vision_delay_max_steps < 0 else config.vision_delay_max_steps,
            max_allowed=5,
        )
        self.grid = SlidingWindowPointCloudGrid(n, self.device, dr=dr_spec)
        self.vision_queue = VisionLatencyQueue(
            n,
            self.grid.grid.tensor_shape,
            self.device,
            min_delay_steps=self.vision_delay_steps[0],
            max_delay_steps=self.vision_delay_steps[1],
            track_pose=True,
        )
        self.occ = self.vision_queue.occ
        (self.base_id,), _ = self.contact.find_bodies("base")
        self.base_touching = torch.zeros_like(self.ids, dtype=torch.bool)
        self.leg_body_ids, _ = self.contact.find_bodies([".*_hip", ".*_thigh", ".*_calf"])
        self.leg_touching = torch.zeros(
            (n, len(self.leg_body_ids)), dtype=torch.bool, device=self.device
        )
        self.foot_ids, foot_names = self.contact.find_bodies(".*_foot")
        self.wheel_ids, wheel_names = self.robot.find_bodies(foot_names, preserve_order=True)
        self.wheel_offsets = torch.tensor(
            wheel_center_offsets(wheel_names), device=self.device, dtype=torch.float32
        )
        self.prev_feet = torch.zeros((n, 4, 3), device=self.device)
        self.explore_mask = torch.zeros_like(self.ids, dtype=torch.bool)
        exp_frac = float(getattr(config.course, "explore_fraction", 0.0))
        if config.curriculum and exp_frac > 0.0:
            group_ids = self.course.family if self.mixed else torch.zeros_like(self.ids)
            num_groups = self.family_count
            for g in range(num_groups):
                g_envs = self.ids[group_ids == g]
                if len(g_envs) >= 16:
                    k_exp = max(1, round(len(g_envs) * exp_frac))
                    exp_envs = g_envs[-k_exp:]
                    self.explore_mask[exp_envs] = True
                    self.level[exp_envs] = torch.arange(k_exp, device=self.device) % 6
        prim = self.env.sim.stage.GetPrimAtPath("/World/ground/terrain")
        mesh_prim = next(p for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Mesh))
        mesh = UsdGeom.Mesh(mesh_prim)
        vertices = np.asarray(mesh.GetPointsAttr().Get())
        transform = np.asarray(UsdGeom.Xformable(mesh_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        vertices = (np.c_[vertices, np.ones(len(vertices))] @ transform)[:, :3]
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        self.mesh = convert_to_warp_mesh(vertices, faces, str(self.device))
        self.reset(self.ids)

    def _flush_delayed_scans(self):
        if self.vision_queue.max_delay == 0:
            return
        arrived = self.vision_queue.flush(self.steps)
        if arrived.any():
            self.scan_version[arrived] += 1

    def _scan(self, ids, elapsed=0.1, *, immediate=False):
        if not len(ids):
            return
        if len(ids) > self.config.sensor_batch_size:
            for chunk in ids.split(self.config.sensor_batch_size):
                self._scan(chunk, elapsed, immediate=immediate)
            return
        data = self.robot.data
        full = ids is self.ids
        pos = data.root_pos_w if full else data.root_pos_w[ids]
        quat = data.root_quat_w if full else data.root_quat_w[ids]
        starts, dirs = self.grid.world_rays(pos, quat, None if full else ids)
        dist = raycast_mesh(starts, dirs, self.mesh, max_dist=8.0, return_distance=True)[1]
        occ_new = self.grid.update(
            pos, quat, dist, dt=elapsed, env_ids=None if full else ids, origin_w=starts[:, 0, :], dirs_w=dirs
        )
        published = self.vision_queue.push(ids, occ_new, self.steps, pos_w=pos, quat_w=quat, immediate=immediate)
        if immediate or self.vision_queue.max_delay == 0:
            if full:
                self.scan_version += 1
            else:
                self.scan_version[ids] += 1
        elif published.any():
            self.scan_version[ids[published]] += 1

    def reset(self, ids):
        if not len(ids):
            return
        c = self.config
        variant = torch.randint(c.variants, (len(ids),), device=self.device)
        self.variant[ids] = variant
        self.course.reset(ids, self.level[ids], variant)
        column = variant + self.course.col_offset[ids] if self.mixed else variant
        origin = self.terrain.terrain_origins[self.level[ids], column]
        self.terrain.env_origins[ids] = origin
        self.origin[ids] = origin
        self.origin[ids, 0] -= SPAWN
        self.env._reset_idx(ids)
        state = self.robot.data.default_root_state[ids].clone()
        state[:, :3] += origin
        if self.course.randomized:
            spawn = self.course.spawn[ids]
            state[:, :2] = self.origin[ids, :2] + spawn[:, :2]
            half = spawn[:, 2] * 0.5
        else:
            jitter = torch.rand(len(ids), 3, device=self.device) * 2 - 1
            state[:, :2] += jitter[:, :2] * state.new_tensor([0.1, 0.15])
            half = jitter[:, 2] * 0.05
        state[:, 3:7] = 0
        state[:, 3], state[:, 6] = half.cos(), half.sin()
        self.robot.write_root_pose_to_sim(state[:, :7], env_ids=ids)
        self.robot.write_root_velocity_to_sim(state[:, 7:], env_ids=ids)
        self.steps[ids] = 0
        self.base_touching[ids] = False
        self.leg_touching[ids] = False
        self.episode_return[ids] = 0
        self.skills.reset(ids)
        d = self.robot.data
        self.prev_feet[ids] = (
            wheel_cylinder_centers(
                d.body_pos_w[ids][:, self.wheel_ids],
                d.body_quat_w[ids][:, self.wheel_ids],
                self.wheel_offsets,
            )
            - self.origin[ids, None]
        )
        self.grid.reset(ids)
        self.vision_queue.reset(ids)
        self._scan(ids, elapsed=0.0, immediate=True)

    def observe(self):
        return observation(self)

    @torch.no_grad()
    def step(self, skill, command):
        self.mode_free = self.skills.gait_remaining <= 1e-6
        self.skills.select(skill, command)
        done = torch.zeros_like(self.ids, dtype=torch.bool)
        won = done.clone()
        reward = torch.zeros_like(self.episode_return)
        stats = {}
        causes = {}
        ticks = torch.zeros_like(self.ids)
        stage = self.course.stage.clone()
        level = self.level.clone()
        gait = self.skills.command
        is_gait3 = self.config.skill_set == "gait3"
        if is_gait3:
            mode = torch.where(skill < 3, skill, -1)
        else:
            mode = torch.where(gait[:, 8] == 1, 0, torch.where(gait[:, 5] > gait[:, 7], 1, 2))
        if self.skills.archive_jump:
            jump_complete = done.clone()
            jump_fail = done.clone()
        d = self.robot.data

        def add(name, values):
            value = values.reshape(self.family_count, -1).sum(1) if self.mixed else values.sum()
            stats[name] = stats.get(name, 0) + value

        nonfinite = torch.zeros((), dtype=torch.bool, device=self.device)
        for sub_idx in range(SUBSTEPS):
            alive = ~done
            goal = self.course.goal()
            before = (goal + self.origin - d.root_pos_w)[:, :2].norm(dim=-1)
            action = self.skills.act(check_finite=False)
            nonfinite |= ~action.isfinite().all()
            self.env.step(action)
            self.skills.after_step()
            if self.skills.archive_jump:
                jump_complete |= alive & self.skills.jump_completed
                jump_fail |= alive & self.skills.jump_failed
            ticks += alive.long()
            self.steps += alive.long()
            root = d.root_pos_w - self.origin
            nonfinite |= ~torch.isfinite(root).all()
            feet = (
                wheel_cylinder_centers(
                    d.body_pos_w[:, self.wheel_ids], d.body_quat_w[:, self.wheel_ids], self.wheel_offsets
                )
                - self.origin[:, None]
            )
            contact = self.contact.data
            force = contact.net_forces_w.norm(dim=-1)
            base_collision, self.base_touching = base_collision_onset(
                contact.net_forces_w_history[:, :, self.base_id], self.base_touching
            )
            leg_onset_all, self.leg_touching = base_collision_onset(
                contact.net_forces_w_history[:, :, self.leg_body_ids], self.leg_touching, threshold=5.0
            )
            leg_collision = leg_onset_all.any(dim=-1)
            forces = force[:, self.foot_ids]
            foot_hist_norm = contact.net_forces_w_history[:, :, self.foot_ids] / self.mass[:, None, None, None]
            leg_hist_norm = (
                contact.net_forces_w_history[:, :, self.leg_body_ids].norm(dim=-1) / self.mass[:, None, None]
            )
            # Arrival and progress must use the same goal, even on a gate transition.
            goal_distance = (goal - root)[:, :2].norm(dim=-1)
            gate, win, failed, flags = self.course.advance(
                root,
                feet,
                forces > 1,
                d.projected_gravity_b[:, 2],
                d.root_lin_vel_w[:, 2],
                force[:, self.base_id] / self.mass,
                self.steps,
                alive,
                goal_distance=goal_distance,
                prev_feet=self.prev_feet,
                foot_forces_hist=foot_hist_norm,
                leg_forces_hist=leg_hist_norm,
            )
            self.prev_feet.copy_(feet)
            progress = before - goal_distance
            leg_vel_rel = d.joint_vel[:, self.skills.legs] - d.default_joint_vel[:, self.skills.legs]
            # Penalize positive mechanical work of the 12 leg actuators; wheel hub effort remains in `load`
            # so high-speed flat Rolling is not taxed for wheel spin velocity (v / R).
            leg_power = (d.applied_torque[:, self.skills.legs] * leg_vel_rel).relu().sum(-1) / self.mass
            terms = reward_terms(
                self.mixed_rewards if self.mixed else self.config.reward,
                progress,
                gate,
                win,
                failed,
                d.root_lin_vel_w,
                d.root_ang_vel_b,
                d.applied_torque / d.joint_effort_limits.clamp_min(1.0),
                foot_hist_norm[..., 2].relu(),
                base_collision=base_collision,
                joint_power=leg_power,
                leg_vel=leg_vel_rel,
                leg_collision=leg_collision,
            )
            for key, value in terms.items():
                add("reward_" + key, value * alive)
            reward += sum(terms.values()) * alive
            add("ticks", alive)
            add("gates", gate)
            for key, value in flags.items():
                add(key, value)
                causes[key] = causes.get(key, False) | value
            won |= win
            done |= win | failed
            self._flush_delayed_scans()
        if nonfinite:
            raise FloatingPointError("Invalid simulation state or frozen policy action")
        self.episode_return += reward
        add("episodes", done)
        add("wins", won)
        add("return_sum", self.episode_return * done)
        if self.skills.archive_jump:
            add("jump_failed", jump_fail)
            add("jump_completed", jump_complete)
        if not is_gait3:
            for i, name in enumerate(("rolling", "trot", "bound")):
                add(name + "_selected", (skill == 0) & (mode == i) & self.mode_free)
                add(name + "_ticks", ticks * (skill == 0) * (mode == i))
        if done.any():
            self._scan(self.ids[~done])
            ids = self.ids[done]
            if self.config.curriculum:
                normal_done = done & ~self.explore_mask
                if normal_done.any():
                    n_ids = self.ids[normal_done]
                    self.level[n_ids], self.episodes[n_ids], self.wins[n_ids] = curriculum(
                        self.level[n_ids], self.episodes[n_ids], self.wins[n_ids], won[n_ids], self.config.course
                    )
                explore_done = done & self.explore_mask
                if explore_done.any():
                    e_ids = self.ids[explore_done]
                    self.level[e_ids] = torch.randint(6, (len(e_ids),), device=self.device)
        else:
            self._scan(self.ids)
            ids = None
        result = dict(
            done=done,
            won=won,
            steps=self.steps.clone(),
            returns=self.episode_return.clone(),
            level=level,
            layout=self.variant.clone(),
            stage_before=stage,
            stage=self.course.stage.clone(),
            ticks=ticks,
            **causes,
        )
        if self.skills.archive_jump:
            result.update(jump_landed=jump_complete, jump_failed=jump_fail)
        result["gait_mode"] = mode if is_gait3 else torch.where(skill == 0, mode, -1)
        result["gates_passed"] = result["stage"] + won.long()
        if ids is not None:
            self.reset(ids)
        return reward, result, stats
