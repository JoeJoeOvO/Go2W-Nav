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
from .pointcloud_occupancy import (
    PointCloudDRSpec,
    SlidingWindowPointCloudGrid,
    VisionLatencyQueue,
    resolve_vision_delay_steps,
)
from .course import ObstacleCourse, assign_families
from .geometry import yaw_from_quat, yaw_rotate
from .goals import SurfaceGoalSampler, GOAL_TYPES, navigation_distance
from .regularization import action_differences, motion_costs


class NavigationEnv:
    dt = 0.02

    @staticmethod
    def _env_cfg(config, device):
        config.validate()
        scene = Go2WSceneCfg(num_envs=config.num_envs, env_spacing=2.0)
        scene.height_scanner = None
        scene.terrain.terrain_type = 'generator'
        scene.terrain.terrain_generator = nine_terrain_cfg(seed=config.map_seed, shuffle=True, terrain=config.terrain)
        scene.terrain.max_init_terrain_level = 0
        scene.contact_forces.update_period = 0.005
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
        cfg.sim.physx.gpu_max_rigid_patch_count = max(10 * 2**15, config.num_envs * 128)
        # Single-GPU 8192 environments exceed the default collision scratch buffer.
        cfg.sim.physx.gpu_collision_stack_size = max(2**26, config.num_envs * 32768)
        return cfg

    def __init__(self, config, decoder, ae_metadata, device):
        cfg = self._env_cfg(config, device)
        self.config, self.decoder = config, decoder
        self.env = ManagerBasedEnv(cfg)
        self.device = self.env.device
        self.robot = self.env.scene['robot']
        self.contact = self.env.scene['contact_forces']
        self.terrain = self.env.scene['terrain']
        n = config.num_envs
        self.ids = torch.arange(n, device=self.device)
        self.family = assign_families(self.ids, config)
        self.course = ObstacleCourse(config, self.ids) if config.terrain else None
        self.level = torch.full_like(self.ids, config.initial_level)
        self.episodes = torch.zeros_like(self.ids)
        self.wins = torch.zeros_like(self.ids)
        self.steps = torch.zeros_like(self.ids)
        self.segment_steps = torch.zeros_like(self.ids)
        self.goal_tile = torch.zeros_like(self.ids)
        self.goal_kind = torch.zeros_like(self.ids)
        self.source_tile = torch.zeros_like(self.ids)
        self.goal_support = torch.zeros(n, device=self.device)
        self.goals_completed = torch.zeros_like(self.ids)
        self.global_step = 0
        self.hold = torch.zeros_like(self.ids)
        self.scan_version = torch.zeros_like(self.ids)
        self.last_action = torch.zeros(n, 16, device=self.device)
        self.last_action_delta = torch.zeros_like(self.last_action)
        self.latent_history = torch.zeros(n, 3, decoder.latent_dim, device=self.device)
        self.initial_latent_history = torch.zeros(3, decoder.latent_dim, device=self.device)
        self.goal = torch.zeros(n, 3, device=self.device)
        self.center = torch.zeros(n, 3, device=self.device)
        self.episode_return = torch.zeros(n, device=self.device)
        self.episode_energy = torch.zeros_like(self.episode_return)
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
        )
        self.occ = self.vision_queue.occ
        self.interface = self._validate_interface(ae_metadata['config']['action_interface'])
        self.leg_ids = self.env.action_manager.get_term('joint_pos')._joint_ids
        # Matches skill SceneEntityCfg's asset-order joint velocity selection.
        self.velocity_ids, _ = self.robot.find_joints(['.*_hip_.*', '.*_thigh_.*', '.*_calf_.*', '.*_foot_.*'])
        self.base_ids, _ = self.contact.find_bodies('base')
        self.foot_ids, foot_names = self.contact.find_bodies('.*_foot')
        self.wheel_ids, _ = self.robot.find_bodies(foot_names, preserve_order=True)
        self.hip_ids, _ = self.robot.find_joints('.*_hip_joint')
        self.undesired_ids, _ = self.contact.find_bodies('.*_(hip|thigh|calf)')
        self.reward_terms = {}
        self.motion_metrics = {}
        prim = self.env.sim.stage.GetPrimAtPath('/World/ground/terrain')
        mesh_prim = next(p for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Mesh))
        mesh = UsdGeom.Mesh(mesh_prim)
        vertices = np.asarray(mesh.GetPointsAttr().Get())
        transform = np.asarray(UsdGeom.Xformable(mesh_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        vertices = (np.c_[vertices, np.ones(len(vertices))] @ transform)[:, :3]
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        self.mesh = convert_to_warp_mesh(vertices, faces, str(self.device))
        self.goal_sampler = None
        if self.course:
            self.course.build(self.terrain.terrain_origins, self._surface)
        if config.navigation_version == 2 and self.course is None:
            def cast(starts, directions):
                return raycast_mesh(starts, directions, self.mesh, max_dist=50)[0]
            self.goal_sampler = SurfaceGoalSampler(self.terrain.terrain_origins, cast, config)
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

    def _surface(self, positions, from_above=True):
        starts = positions.clone()
        if from_above:
            starts[..., 2] = 20.0
        dirs = torch.zeros_like(starts)
        dirs[..., 2] = -1.0
        return raycast_mesh(starts, dirs, self.mesh, max_dist=50)[0][..., 2]

    def _sample_goals(self, ids):
        if self.course:
            self.course.new_goal(ids, self.robot.data.root_pos_w[ids],
                                 yaw_from_quat(self.robot.data.root_quat_w[ids]))
            self._course_goals(ids)
            return
        if self.goal_sampler is not None:
            values = self.goal_sampler.sample(self.robot.data.root_pos_w[ids], self.level[ids])
            for field, value in zip(('goal', 'goal_tile', 'goal_kind', 'goal_support', 'source_tile'), values):
                getattr(self, field)[ids] = value
            return
        self._sample_legacy_goals(ids)

    def _course_goals(self, ids):
        self.goal[ids] = self.course.goal[ids]
        self.goal_kind[ids] = self.course.kind[ids]
        self.goal_support[ids] = torch.where(self.goal_kind[ids] == 3, 0., self.goal[ids, 2]-.43)
        self.goal_tile[ids] = self.course.tile[ids]
        self.source_tile[ids] = self.goal_tile[ids]

    def _sample_legacy_goals(self, ids):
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

    def _flush_delayed_scans(self):
        arrived = self.vision_queue.flush(self.steps)
        if arrived.any():
            self.scan_version[arrived] += 1

    def _scan(self, ids, elapsed=.1, *, immediate=False):
        if not len(ids):
            return
        if len(ids) > self.config.sensor_batch_size:
            for chunk in ids.split(self.config.sensor_batch_size):
                self._scan(chunk, elapsed, immediate=immediate)
            return
        data = self.robot.data
        pos, quat = data.root_pos_w[ids], data.root_quat_w[ids]
        starts, dirs = self.grid.world_rays(pos, quat, ids)
        dist = raycast_mesh(starts, dirs, self.mesh, max_dist=8., return_distance=True)[1]
        occ_new = self.grid.update(
            pos, quat, dist, dt=elapsed, env_ids=ids, origin_w=starts[:, 0, :], dirs_w=dirs
        )
        published = self.vision_queue.push(ids, occ_new, self.steps, immediate=immediate)
        if published.any():
            self.scan_version[ids[published]] += 1

    def reset(self, ids):
        if not len(ids):
            return
        if self.course:
            height = self.robot.data.default_root_state[ids, 2]
            origins = self.course.reset(ids, self.level, height)
            origins[:, 2] -= height
            self.center[ids] = self.course.centers[self.course.tile[ids]]
            self._course_goals(ids)
        else:
            origins = self.terrain.terrain_origins[self.level[ids], self.family[ids]]
            self.center[ids] = origins
            self.center[ids, 0] += (self.family[ids] >= 6).float() * 6.5
        self.terrain.env_origins[ids] = origins
        self.env._reset_idx(ids)
        state = self.robot.data.default_root_state[ids].clone()
        state[:, :3] += origins
        if self.course:
            half = self.course.yaw[ids] * .5
            state[:, 3:7] = 0
            state[:, 3] = half.cos()
            state[:, 6] = half.sin()
        self.robot.write_root_pose_to_sim(state[:, :7], env_ids=ids)
        self.robot.write_root_velocity_to_sim(state[:, 7:], env_ids=ids)
        if not self.course:
            self._sample_goals(ids)
        self.steps[ids] = 0
        self.segment_steps[ids] = 0
        self.goals_completed[ids] = 0
        self.hold[ids] = 0
        self.last_action[ids] = 0
        self.last_action_delta[ids] = 0
        self.latent_history[ids] = self.initial_latent_history
        self.episode_return[ids] = 0
        self.episode_energy[ids] = 0
        self.grid.reset(ids)
        self.vision_queue.reset(ids)
        self._scan(ids, elapsed=0., immediate=True)

    def observe(self):
        d = self.robot.data
        proprio = torch.cat((d.root_ang_vel_b * .2, d.projected_gravity_b,
            (d.joint_pos - d.default_joint_pos)[:, self.leg_ids],
            (d.joint_vel - d.default_joint_vel)[:, self.velocity_ids] * .05, self.last_action), -1)
        goal = yaw_rotate(self.goal - d.root_pos_w, d.root_quat_w, inverse=True)
        scale = [16., 16., 4.] if self.config.navigation_version == 2 else [8., 8., 2.]
        goal = (goal / goal.new_tensor(scale)).clamp(-2., 2.)
        if proprio.shape[-1] != 50:
            raise ValueError(f'Expected 50 proprio dimensions, got {proprio.shape}')
        if self.config.conditional_flow:
            proprio = torch.cat((proprio, self.latent_history.flatten(1)), -1)
        return {'occ': self.occ, 'proprio': proprio, 'goal': goal}

    @torch.no_grad()
    def step(self, latent):
        cfg = self.config
        continuous = cfg.navigation_version == 2
        old_distance = (navigation_distance(self.goal, self.robot.data.root_pos_w) if continuous else
                        (self.goal[:, :2] - self.robot.data.root_pos_w[:, :2]).norm(dim=-1))
        action = self.decoder.decode(latent)
        if not torch.isfinite(action).all():
            raise FloatingPointError('Nonfinite decoder action')
        delta, change, second = action_differences(
            action, self.last_action, self.last_action_delta, self.decoder.scale, self.steps)
        self.env.step(action)
        self.last_action.copy_(action)
        self.last_action_delta.copy_(delta)
        if self.config.conditional_flow:
            self.latent_history.copy_(torch.cat((self.latent_history[:, 1:], latent[:, None]), 1))
        self.steps += 1
        self.segment_steps += 1
        self.global_step += 1
        self._flush_delayed_scans()
        if self.global_step % 5 == 0:
            self._scan(self.ids)
        d = self.robot.data
        distance = (self.goal[:, :2] - d.root_pos_w[:, :2]).norm(dim=-1)
        if self.course:
            distance = navigation_distance(self.goal, d.root_pos_w)
        forces = self.contact.data.net_forces_w.norm(dim=-1)
        grounded = (forces[:, self.foot_ids] > 1.).any(-1)
        stable = (distance < cfg.success_radius) & grounded & (d.projected_gravity_b[:, 2] < -.8)
        height_tolerance = cfg.goal_height_tolerance if continuous else .3
        stable &= (d.root_pos_w[:, 2] - self.goal[:, 2]).abs() < height_tolerance
        self.hold = torch.where(stable, self.hold + 1, 0)
        hold_steps = round(cfg.success_hold_seconds / self.dt)
        reached = self.hold >= hold_steps
        fallen = d.projected_gravity_b[:, 2] > -.3
        invalid = ~torch.isfinite(d.root_state_w).all(-1)
        if self.course:
            contacts = forces[:, self.foot_ids] > 1.
            local = d.root_pos_w - self.center
            wheels = d.body_pos_w[:, self.wheel_ids] - self.center[:, None]
            out_of_bounds, pit, qualified = self.course.observe(local, wheels, contacts, self.level)
            physical_failure = fallen | out_of_bounds | pit | invalid
            success = self.course.score(stable, reached, qualified, physical_failure, hold_steps)
            terminated, timeout, penalty = self.course.finish_step(
                distance, success, physical_failure, self.segment_steps, self.steps, self.dt)
            failure = terminated
        else:
            if continuous:
                out_of_bounds = ((d.root_pos_w[:, :2] < self.goal_sampler.bounds_lo) |
                                 (d.root_pos_w[:, :2] > self.goal_sampler.bounds_hi)).any(-1)
                # Estimate the local surface on the current tile for mixed navigation.
                starts = d.root_pos_w.clone()
                directions = torch.zeros_like(starts)
                directions[:, 2] = -1
                floor = raycast_mesh(starts, directions, self.mesh, max_dist=20)[0][:, 2]
                minimum_floor = torch.where(torch.isfinite(floor), floor, torch.full_like(floor, -5.))
                current_tile = self.goal_sampler.locate(d.root_pos_w)
                in_gap_pit = (current_tile % 9 == 6) & (floor < -.5)
                minimum_floor = torch.where(in_gap_pit, torch.zeros_like(floor), minimum_floor)
            else:
                out_of_bounds = (d.root_pos_w[:, :2] - self.center[:, :2]).abs().amax(-1) > 7.8
                minimum_floor = torch.minimum(self.terrain.env_origins[:, 2], self.goal[:, 2] - .45)
            failure = fallen | out_of_bounds | (d.root_pos_w[:, 2] < minimum_floor - .6) | invalid
            success = reached & ~failure
            terminated = failure if continuous else success | failure
            duration = cfg.continuous_episode_seconds if continuous else cfg.episode_seconds
            timeout = (self.steps >= round(duration / self.dt)) & ~terminated
            penalty = cfg.failure_penalty * failure
        done = terminated | timeout
        segment_timeout = timeout
        if continuous and not self.course:
            segment_timeout = (self.segment_steps >= round(cfg.goal_timeout_seconds/self.dt)) & ~success & ~failure
        segment_end = success | segment_timeout | done
        collision = (forces[:, self.base_ids] > 10.).any(-1).float()
        load = (d.applied_torque / d.joint_effort_limits.clamp_min(1.)).square().mean(-1)
        progress_distance = navigation_distance(self.goal, d.root_pos_w) if continuous and not self.course else distance
        reward = cfg.progress_weight * (old_distance - progress_distance) + cfg.success_bonus * success - penalty
        smoothness_cost = cfg.smoothness_weight * change
        second_cost = cfg.second_difference_weight * second
        load_cost = cfg.load_weight * load
        collision_cost = cfg.collision_weight * collision
        reward -= cfg.time_cost_per_second * self.dt + smoothness_cost + second_cost
        reward -= self.dt * (load_cost + collision_cost)
        if continuous:
            costs = motion_costs(d, self.leg_ids, self.hip_ids, forces[:, self.undesired_ids], cfg,
                                 metrics=self.motion_metrics if self.course else None)
            for cost in costs.values():
                reward -= self.dt * cost
            self.reward_terms = {name: (self.dt*cost).mean().detach() for name, cost in costs.items()}
            if self.course:
                self.motion_metrics.update(smoothness=change.mean(), second_difference=second.mean(),
                                           load=load.mean(), collision=collision.mean())
                self.reward_terms.update(smoothness=smoothness_cost.mean(), second_difference=second_cost.mean(),
                                         load=self.dt * load_cost.mean(), collision=self.dt * collision_cost.mean())
        if not torch.isfinite(reward).all():
            raise FloatingPointError('Nonfinite physics state/reward')
        self.episode_return += reward
        self.episode_energy += (d.applied_torque * d.joint_vel).abs().sum(-1) * self.dt
        episodes = []
        if segment_end.any():
            selected = self.ids[segment_end]
            records = torch.stack((selected.float(), self.family[selected].float(), self.level[selected].float(),
                success[selected].float(), failure[selected].float(), ((segment_timeout | timeout) & ~success)[selected].float(),
                self.episode_return[selected], (self.segment_steps[selected] if continuous else self.steps[selected]).float() * self.dt,
                self.episode_energy[selected], distance[selected]), -1).cpu().tolist()
            for i, family, level, won, failed, timed_out, ret, seconds, energy, dist in records:
                episodes.append(dict(env=int(i), terrain=NINE_FAMILIES[int(family)], level=int(level),
                    success=bool(won), failure=bool(failed), timeout=bool(timed_out),
                    reward=ret, seconds=seconds, energy_j=energy, final_distance=dist))
        if self.course:
            if episodes:
                self._course_records(episodes, selected, out_of_bounds, pit, done)
                self.course.record(selected, success)
                self.episodes[selected] += 1
                self.wins[selected] += success[selected].long()
        elif continuous:
            # Capture old target metadata before switching to the next goal.
            for row in episodes:
                i = row['env']; tile = int(self.goal_tile[i])
                row.update(terrain=NINE_FAMILIES[tile % 9], level=tile // 9,
                           record_type='navigation_segment', goal_type=GOAL_TYPES[int(self.goal_kind[i])],
                           cross_terrain=bool(self.source_tile[i] % 9 != self.goal_tile[i] % 9),
                           source_terrain=NINE_FAMILIES[int(self.source_tile[i]) % 9],
                           goal=self.goal[i].tolist(), final_height_error=float((d.root_pos_w[i, 2]-self.goal[i, 2]).abs()),
                           episode_end=bool(done[i]), goals_completed=int(self.goals_completed[i]+success[i]))
            # Only comparable, same-family/current-level goals contribute to the spawn curriculum.
            eligible = segment_end & (self.goal_tile % 9 == self.family) & (self.goal_tile // 9 == self.level)
            self.episodes[eligible] += 1
            self.wins[eligible] += success[eligible].long()
        if continuous:
            self.goals_completed += success.long()
            continuing = self.ids[(success | segment_timeout) & ~done]
            if len(continuing):
                self._sample_goals(continuing)
                self.segment_steps[continuing] = 0
                self.hold[continuing] = 0
                self.episode_return[continuing] = 0
                self.episode_energy[continuing] = 0
        # Goal switches are part of the transition: PPO bootstraps from the NEW goal.
        # Actual episode timeouts still return their terminal observation before reset.
        return self.observe(), reward, terminated, done, episodes, success

    def _course_records(self, episodes, ids, outside, pit, done):
        course, cfg = self.course, self.config
        # Transfer segment metadata in one batch before any new target is sampled.
        fields = dict(attempt=course.attempt, segment=course.segment, course=course.stage,
                      tile=course.tile, kind=course.kind, initial_distance=course.initial_distance,
                      extended=course.extended, reached=course.arrived, entered=course.entered,
                      crossed=course.crossed, episode_end=done, pit=pit, outside=outside,
                      stagnated=course.stagnated, goal_timeout=course.goal_timed_out,
                      best_distance=course.best_distance, idle_steps=course.stagnation_steps,
                      air=course.air_steps, peak_height=course.peak_z, spawn_yaw=course.yaw,
                      segment_yaw=course.segment_yaw)
        values = torch.stack([v[ids].double() for v in fields.values()], dim=1).tolist()
        points = torch.stack([course.start[ids], self.goal[ids],
                              self.robot.data.root_pos_w[ids]], dim=1).tolist()
        for row, values_i, (start, goal, end) in zip(episodes, values, points):
            info = dict(zip(fields, values_i))
            tile = course.tiles[int(info['tile'])]
            slot = tile.slot
            reason = ('target' if row['success'] else 'out_of_bounds' if info['outside']
                      else 'pit' if info['pit'] else 'stagnation' if info['stagnated']
                      else 'goal_timeout' if info['goal_timeout'] and row['failure']
                      else 'fall' if row['failure'] else 'episode_timeout')
            if row['timeout'] and cfg.goal_timeout_penalty is None:
                reason = 'timeout'
            row.update(record_type='course_segment', outcome=reason, episode_end=bool(info['episode_end']),
                       attempt=int(info['attempt']), segment=int(info['segment']), course=int(info['course']),
                       instance=tile.instance, slot=slot, tile_seed=tile.seed,
                       global_env=row['env'] + cfg.env_offset, split=cfg.split, seed=cfg.seed,
                       goal_type=GOAL_TYPES[int(info['kind'])], cross_terrain=False,
                       reached=bool(info['reached']), entered=bool(info['entered']),
                       crossed=bool(info['crossed']), passage=bool(info['crossed'] and row['success']),
                       start=start, goal=goal, final_position=end, spawn_yaw=info['spawn_yaw'],
                       segment_yaw=info['segment_yaw'],
                       initial_distance=info['initial_distance'], distance_extended=bool(info['extended']),
                       best_distance=info['best_distance'], stagnation_seconds=info['idle_steps']*self.dt,
                       airborne_seconds=info['air']*self.dt, peak_height=info['peak_height'])

    def finish_episodes(self, done, success):
        if not done.any():
            return
        ids = self.ids[done]
        if self.config.navigation_version == 1:
            self.episodes[ids] += 1
            self.wins[ids] += success[ids].long()
        update = ids[self.episodes[ids] >= 8]
        if self.config.curriculum and len(update):
            ratio = self.wins[update].float() / self.episodes[update].clamp_min(1)
            delta = (ratio >= .75).long() - (ratio <= .25).long()
            self.level[update] = (self.level[update] + delta).clamp(0, 5)
        self.episodes[update] = 0
        self.wins[update] = 0
        self.reset(ids)

    def close(self):
        self.env.close()
