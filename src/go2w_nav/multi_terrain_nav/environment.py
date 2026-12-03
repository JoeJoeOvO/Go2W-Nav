"""Manual-reset 50 Hz navigation environment. Import only after AppLauncher."""
import copy
from types import SimpleNamespace
import numpy as np
import torch
from pxr import Usd, UsdGeom
from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg
from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh
from go2w_nav.common.skill_components.envs.base_velocity import LocomotionEventCfg
from go2w_nav.common.skill_components.unitree_actuators import UnitreeActuatorCfg
from go2w_nav.terrain_free_loco.skills.gait.envs.flat_env_cfg import Go2WSceneCfg, Go2WActionsCfg
from .terrains.nine_terrain import nine_terrain_cfg, NINE_FAMILIES
from .pointcloud_occupancy import SlidingWindowPointCloudGrid
from .geometry import yaw_rotate


class NavigationEnv:
    dt = 0.02

    def __init__(self, config, decoder, ae_metadata, device):
        config.validate()
        self.config, self.decoder = config, decoder
        scene = Go2WSceneCfg(num_envs=config.num_envs, env_spacing=2.0)
        scene.height_scanner = None
        scene.terrain.terrain_type = 'generator'
        scene.terrain.terrain_generator = nine_terrain_cfg(seed=config.seed, shuffle=True)
        scene.terrain.max_init_terrain_level = 0
        scene.contact_forces.update_period = 0.02
        for motor in scene.robot.actuators.values():
            if not isinstance(motor, UnitreeActuatorCfg) or (motor.min_delay, motor.max_delay) != (1, 4):
                raise ValueError('All motors must use UnitreeActuatorCfg with delays 1..4')
        events = LocomotionEventCfg()
        events.reset_base = None
        events.base_external_force_torque = None
        cfg = ManagerBasedEnvCfg(scene=scene, actions=Go2WActionsCfg(), observations=SimpleNamespace(), events=events, decimation=4)
        cfg.seed = config.seed + config.rank * 100003
        cfg.sim.dt, cfg.sim.render_interval, cfg.sim.device = 0.005, 4, device
        cfg.sim.physics_material = scene.terrain.physics_material
        cfg.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.env = ManagerBasedEnv(cfg)
        self.device = self.env.device
        self.robot = self.env.scene['robot']
        self.contact = self.env.scene['contact_forces']
        self.terrain = self.env.scene['terrain']
        n = config.num_envs
        self.ids = torch.arange(n, device=self.device)
        self.family = (self.ids + config.env_offset) % 9
        self.level = torch.full_like(self.ids, config.initial_level)
        self.episodes = torch.zeros_like(self.ids)
        self.wins = torch.zeros_like(self.ids)
        self.steps = torch.zeros_like(self.ids)
        self.global_step = 0
        self.hold = torch.zeros_like(self.ids)
        self.scan_version = torch.zeros_like(self.ids)
        self.last_action = torch.zeros(n, 16, device=self.device)
        self.goal = torch.zeros(n, 3, device=self.device)
        self.center = torch.zeros(n, 3, device=self.device)
        self.episode_return = torch.zeros(n, device=self.device)
        self.episode_energy = torch.zeros_like(self.episode_return)
        self.grid = SlidingWindowPointCloudGrid(n, self.device)
        self.occ = torch.zeros(n, 2, 18, 32, 48, dtype=torch.uint8, device=self.device)
        self.interface = self._validate_interface(ae_metadata['config']['action_interface'])
        self.leg_ids = self.env.action_manager.get_term('joint_pos')._joint_ids
        # Matches skill SceneEntityCfg's asset-order joint velocity selection.
        self.velocity_ids, _ = self.robot.find_joints(['.*_hip_.*', '.*_thigh_.*', '.*_calf_.*', '.*_foot_.*'])
        self.base_ids, _ = self.contact.find_bodies('base')
        self.foot_ids, _ = self.contact.find_bodies('.*_foot')
        prim = self.env.sim.stage.GetPrimAtPath('/World/ground/terrain')
        mesh_prim = next(p for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Mesh))
        mesh = UsdGeom.Mesh(mesh_prim)
        vertices = np.asarray(mesh.GetPointsAttr().Get())
        transform = np.asarray(UsdGeom.Xformable(mesh_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        vertices = (np.c_[vertices, np.ones(len(vertices))] @ transform)[:, :3]
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        self.mesh = convert_to_warp_mesh(vertices, faces, str(self.device))
        self.reset(self.ids)

    def _validate_interface(self, expected):
        actual = copy.deepcopy(expected)
        if self.env.action_manager.total_action_dim != 16:
            raise ValueError('AE requires exactly 16 raw actions')
        for row in expected:
            term = self.env.action_manager.get_term(row['name'])
            if list(term._joint_names) != row['joints'] or type(term).__name__ != row['type']:
                raise ValueError(f"AE joint/type mismatch: {row['name']}")
            for attr, key in [('_scale', 'scale'), ('_offset', 'offset')]:
                value = torch.as_tensor(getattr(term, attr), device=self.device)
                target = torch.as_tensor(row[key], device=self.device)
                if not torch.allclose(value, target.expand_as(value), atol=1e-6):
                    raise ValueError(f"AE action {key} mismatch: {row['name']}")
        return actual

    def _surface(self, positions):
        starts = positions.clone()
        starts[..., 2] = 20.0
        dirs = torch.zeros_like(starts)
        dirs[..., 2] = -1.0
        return raycast_mesh(starts, dirs, self.mesh, max_dist=50)[0][..., 2]

    def _sample_goals(self, ids):
        # Far side of the obstacle; for center-spawn rough tiles, positive-X edge.
        offsets = torch.tensor([[0, 0], [.2, 0], [-.2, 0], [0, .2], [0, -.2]], device=self.device)
        remaining = ids
        for _ in range(32):
            if not len(remaining):
                return
            m = len(remaining)
            goal = self.center[remaining].clone()
            random_x = torch.rand(m, device=self.device)
            # Highest stairs have 0.3 m treads: a 0.4 m support patch must be on the outer border.
            goal[:, 0] += torch.where(self.family[remaining] < 2, 7.25 + .25 * random_x, 6.0 + random_x)
            width = torch.where(self.family[remaining] >= 6, .4, 1.)
            goal[:, 1] += (torch.rand(m, device=self.device) * 2 - 1) * width
            patch = goal[:, None, :].expand(-1, 5, -1).clone()
            patch[:, :, :2] += offsets
            height = self._surface(patch)
            good = torch.isfinite(height).all(-1) & ((height.max(-1).values - height.min(-1).values) < .15)
            goal[:, 2] = height[:, 0] + self.robot.data.default_root_state[remaining, 2]
            self.goal[remaining[good]] = goal[good]
            remaining = remaining[~good]
        if len(remaining):
            raise RuntimeError(f'No supported goal region for envs {remaining.tolist()}')

    def _scan(self, ids, elapsed=.1):
        if not len(ids):
            return
        if len(ids) > self.config.sensor_batch_size:
            for chunk in ids.split(self.config.sensor_batch_size):
                self._scan(chunk, elapsed)
            return
        data = self.robot.data
        pos, quat = data.root_pos_w[ids], data.root_quat_w[ids]
        starts, dirs = self.grid.world_rays(pos, quat, ids)
        dist = raycast_mesh(starts, dirs, self.mesh, max_dist=8., return_distance=True)[1]
        self.occ[ids] = self.grid.update(
            pos, quat, dist, dt=elapsed, env_ids=ids, origin_w=starts[:, 0, :], dirs_w=dirs
        )
        self.scan_version[ids] += 1

    def reset(self, ids):
        if not len(ids):
            return
        origins = self.terrain.terrain_origins[self.level[ids], self.family[ids]]
        self.terrain.env_origins[ids] = origins
        self.env._reset_idx(ids)
        state = self.robot.data.default_root_state[ids].clone()
        state[:, :3] += origins
        # Center on rough families; positive-X approach from side on gap/bar/platform.
        self.robot.write_root_pose_to_sim(state[:, :7], env_ids=ids)
        self.robot.write_root_velocity_to_sim(state[:, 7:], env_ids=ids)
        self.center[ids] = origins
        self.center[ids, 0] += (self.family[ids] >= 6).float() * 6.5
        self._sample_goals(ids)
        self.steps[ids] = 0
        self.hold[ids] = 0
        self.last_action[ids] = 0
        self.episode_return[ids] = 0
        self.episode_energy[ids] = 0
        self.grid.reset(ids)
        self._scan(ids, elapsed=0.)

    def observe(self):
        d = self.robot.data
        proprio = torch.cat((d.root_ang_vel_b * .2, d.projected_gravity_b,
            (d.joint_pos - d.default_joint_pos)[:, self.leg_ids],
            (d.joint_vel - d.default_joint_vel)[:, self.velocity_ids] * .05, self.last_action), -1)
        goal = yaw_rotate(self.goal - d.root_pos_w, d.root_quat_w, inverse=True)
        goal = (goal / goal.new_tensor([8., 8., 2.])).clamp(-2., 2.)
        if proprio.shape[-1] != 50:
            raise ValueError(f'Expected 50 proprio dimensions, got {proprio.shape}')
        return {'occ': self.occ, 'proprio': proprio, 'goal': goal}

    @torch.no_grad()
    def step(self, latent):
        cfg = self.config
        old_distance = (self.goal[:, :2] - self.robot.data.root_pos_w[:, :2]).norm(dim=-1)
        action = self.decoder.decode(latent)
        if not torch.isfinite(action).all():
            raise FloatingPointError('Nonfinite decoder action')
        change = ((action - self.last_action) / self.decoder.scale).square().mean(-1)
        self.env.step(action)
        self.last_action.copy_(action)
        self.steps += 1
        self.global_step += 1
        if self.global_step % 5 == 0:
            self._scan(self.ids)
        d = self.robot.data
        distance = (self.goal[:, :2] - d.root_pos_w[:, :2]).norm(dim=-1)
        forces = self.contact.data.net_forces_w.norm(dim=-1)
        grounded = (forces[:, self.foot_ids] > 1.).any(-1)
        stable = (distance < cfg.success_radius) & grounded & (d.projected_gravity_b[:, 2] < -.8)
        stable &= (d.root_pos_w[:, 2] - self.goal[:, 2]).abs() < .3
        self.hold = torch.where(stable, self.hold + 1, 0)
        success = self.hold >= round(cfg.success_hold_seconds / self.dt)
        out_of_bounds = (d.root_pos_w[:, :2] - self.center[:, :2]).abs().amax(-1) > 7.8
        minimum_floor = torch.minimum(self.terrain.env_origins[:, 2], self.goal[:, 2] - .45)
        failure = (d.projected_gravity_b[:, 2] > -.3) | out_of_bounds | (d.root_pos_w[:, 2] < minimum_floor - .6)
        failure |= ~torch.isfinite(d.root_state_w).all(-1)
        success &= ~failure
        terminated = success | failure
        timeout = (self.steps >= round(cfg.episode_seconds / self.dt)) & ~terminated
        done = terminated | timeout
        collision = (forces[:, self.base_ids] > 10.).any(-1).float()
        load = (d.applied_torque / d.joint_effort_limits.clamp_min(1.)).square().mean(-1)
        reward = cfg.progress_weight * (old_distance - distance) + cfg.success_bonus * success - cfg.failure_penalty * failure
        reward -= cfg.time_cost_per_second * self.dt + cfg.smoothness_weight * change
        reward -= self.dt * (cfg.load_weight * load + cfg.collision_weight * collision)
        if not torch.isfinite(reward).all():
            raise FloatingPointError('Nonfinite physics state/reward')
        self.episode_return += reward
        self.episode_energy += (d.applied_torque * d.joint_vel).abs().sum(-1) * self.dt
        episodes = []
        if done.any():
            selected = self.ids[done]
            records = torch.stack((selected.float(), self.family[selected].float(), self.level[selected].float(),
                success[selected].float(), failure[selected].float(), timeout[selected].float(),
                self.episode_return[selected], self.steps[selected].float() * self.dt,
                self.episode_energy[selected], distance[selected]), -1).cpu().tolist()
            for i, family, level, won, failed, timed_out, ret, seconds, energy, dist in records:
                episodes.append(dict(env=int(i), terrain=NINE_FAMILIES[int(family)], level=int(level),
                    success=bool(won), failure=bool(failed), timeout=bool(timed_out),
                    reward=ret, seconds=seconds, energy_j=energy, final_distance=dist))
        # Caller evaluates terminal observation before resetting, including timeout bootstrap.
        return self.observe(), reward, terminated, done, episodes, success

    def finish_episodes(self, done, success):
        if not done.any():
            return
        ids = self.ids[done]
        self.episodes[ids] += 1
        self.wins[ids] += success[ids].long()
        update = ids[self.episodes[ids] >= 8]
        if self.config.curriculum and len(update):
            delta = (self.wins[update] >= 6).long() - (self.wins[update] <= 2).long()
            self.level[update] = (self.level[update] + delta).clamp(0, 5)
        self.episodes[update] = 0
        self.wins[update] = 0
        self.reset(ids)

    def close(self):
        self.env.close()
