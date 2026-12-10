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
from .goals import SurfaceGoalSampler, GOAL_TYPES, navigation_distance
from .regularization import motion_costs


class NavigationEnv:
    dt = 0.02

    def __init__(self, config, decoder, ae_metadata, device):
        config.validate()
        self.config, self.decoder = config, decoder
        scene = Go2WSceneCfg(num_envs=config.num_envs, env_spacing=2.0)
        scene.height_scanner = None
        if config.collision_reset:
            scene.lazy_sensor_update = False  # Populate contact history at every 5 ms physics step.
        scene.terrain.terrain_type = 'generator'
        scene.terrain.terrain_generator = nine_terrain_cfg(seed=config.seed, shuffle=True)
        scene.terrain.max_init_terrain_level = 0
        if config.exempt_platform_contacts:
            from .terrains.platform_contacts import PlatformContactTerrainImporter
            from isaaclab.sensors import ContactSensorCfg
            scene.terrain.class_type = PlatformContactTerrainImporter
            names = ['base','Head_upper','Head_lower']+[f'{leg}_{part}' for leg in ('FL','FR','RL','RR') for part in ('hip','thigh','calf')]
            for name in names:
                setattr(scene,'filtered_'+name,ContactSensorCfg(
                    prim_path='{ENV_REGEX_NS}/Robot/'+name,update_period=.005,history_length=4,
                    filter_prim_paths_expr=['/World/ground/platform_contacts/mesh','/World/ground/other_contacts/mesh']))
        scene.contact_forces.update_period = 0.005
        scene.contact_forces.history_length = 4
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
        self.latent_history = torch.zeros(n, 3, decoder.latent_dim, device=self.device)
        self.initial_latent_history = torch.zeros(3, decoder.latent_dim, device=self.device)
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
        self.hip_ids, _ = self.robot.find_joints('.*_hip_joint')
        self.undesired_ids, _ = self.contact.find_bodies('.*_(hip|thigh|calf)')
        self.reward_terms = {}
        prim = self.env.sim.stage.GetPrimAtPath('/World/ground/terrain')
        mesh_prim = next(p for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Mesh))
        mesh = UsdGeom.Mesh(mesh_prim)
        vertices = np.asarray(mesh.GetPointsAttr().Get())
        transform = np.asarray(UsdGeom.Xformable(mesh_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        vertices = (np.c_[vertices, np.ones(len(vertices))] @ transform)[:, :3]
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        self.mesh = convert_to_warp_mesh(vertices, faces, str(self.device))
        self.goal_sampler = None
        self.goal_tasks = None
        self.collision_ids = [i for i, name in enumerate(self.contact.body_names) if not name.endswith('_foot')]
        self.collision_base_mask = torch.tensor([self.contact.body_names[i]=='base' for i in self.collision_ids],device=self.device)
        self.collision_steps = torch.zeros(n,len(self.collision_ids),device=self.device,dtype=torch.long)
        self.filtered_contacts = ([self.env.scene['filtered_'+self.contact.body_names[i]] for i in self.collision_ids]
                                  if config.exempt_platform_contacts else [])
        self.task_complete = torch.zeros(n,device=self.device,dtype=torch.bool)
        if config.collision_reset:
            if not self.collision_ids:
                raise RuntimeError('No non-foot collision bodies found')
            print('COLLISION_RESET_BODIES', [self.contact.body_names[i] for i in self.collision_ids], flush=True)
        if config.navigation_version == 2:
            def cast(starts, directions):
                return raycast_mesh(starts, directions, self.mesh, max_dist=50)[0]
            self.goal_sampler = SurfaceGoalSampler(self.terrain.terrain_origins, cast, config)
        if config.goal_curriculum:
            from .goal_curriculum import GoalCurriculum
            self.goal_tasks = GoalCurriculum(self.goal_sampler, n, config)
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
        if self.goal_sampler is not None:
            values = (self.goal_tasks.sample(self.robot.data.root_pos_w[ids], self.level[ids], ids)
                      if self.goal_tasks is not None else
                      self.goal_sampler.sample(self.robot.data.root_pos_w[ids], self.level[ids]))
            for field, value in zip(('goal', 'goal_tile', 'goal_kind', 'goal_support', 'source_tile'), values):
                getattr(self, field)[ids] = value
            return
        self._sample_legacy_goals(ids)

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
        if self.goal_tasks is not None:
            self.goal_tasks.reset(ids, self.level[ids]*9+self.family[ids])
            # Near-obstacle starts shorten early tasks without changing their meaning.
            side = self.family[ids] >= 6
            stage = self.goal_tasks.stage[ids]
            edge = torch.where(self.family[ids] == 8, 5., 6.)
            approach = state.new_tensor([1.2,2.,3.,4.5,4.5])[stage]
            state[side, 0] = origins[side, 0] + edge[side]-1.5-approach[side]
        self.collision_steps[ids] = 0
        self.task_complete[ids] = False
        self.robot.write_root_pose_to_sim(state[:, :7], env_ids=ids)
        self.robot.write_root_velocity_to_sim(state[:, 7:], env_ids=ids)
        self.center[ids] = origins
        self.center[ids, 0] += (self.family[ids] >= 6).float() * 6.5
        self._sample_goals(ids)
        self.steps[ids] = 0
        self.segment_steps[ids] = 0
        self.goals_completed[ids] = 0
        self.hold[ids] = 0
        self.last_action[ids] = 0
        self.latent_history[ids] = self.initial_latent_history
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
        change = ((action - self.last_action) / self.decoder.scale).square().mean(-1)
        self.env.step(action)
        self.last_action.copy_(action)
        if self.config.conditional_flow:
            self.latent_history.copy_(torch.cat((self.latent_history[:, 1:], latent[:, None]), 1))
        self.steps += 1
        self.segment_steps += 1
        self.global_step += 1
        if self.global_step % 5 == 0:
            self._scan(self.ids)
        d = self.robot.data
        distance = (self.goal[:, :2] - d.root_pos_w[:, :2]).norm(dim=-1)
        forces = self.contact.data.net_forces_w.norm(dim=-1)
        grounded = (forces[:, self.foot_ids] > 1.).any(-1)
        stable = (distance < cfg.success_radius) & grounded & (d.projected_gravity_b[:, 2] < -.8)
        height_tolerance = cfg.goal_height_tolerance if continuous else .3
        stable &= (d.root_pos_w[:, 2] - self.goal[:, 2]).abs() < height_tolerance
        self.hold = torch.where(stable, self.hold + 1, 0)
        success = self.hold >= round(cfg.success_hold_seconds / self.dt)
        out_of_bounds = (d.root_pos_w[:, :2] - self.center[:, :2]).abs().amax(-1) > 7.8
        if continuous:
            out_of_bounds = ((d.root_pos_w[:, :2] < self.goal_sampler.bounds_lo) |
                             (d.root_pos_w[:, :2] > self.goal_sampler.bounds_hi)).any(-1)
        minimum_floor = torch.minimum(self.terrain.env_origins[:, 2], self.goal[:, 2] - .45)
        if continuous:
            # Local terrain surface, never the old spawn/target elevation on another tile.
            starts = d.root_pos_w.clone()
            directions = torch.zeros_like(starts); directions[:, 2] = -1
            floor = raycast_mesh(starts, directions, self.mesh, max_dist=20)[0][:, 2]
            minimum_floor = torch.where(torch.isfinite(floor), floor, torch.full_like(floor, -5.))
            current_tile = self.goal_sampler.locate(d.root_pos_w)
            in_gap_pit = (current_tile % 9 == 6) & (floor < -.5)
            minimum_floor = torch.where(in_gap_pit, torch.zeros_like(floor), minimum_floor)
        tilt_failure = d.projected_gravity_b[:, 2] > -.3
        fall_failure = d.root_pos_w[:, 2] < minimum_floor - .6
        invalid_state = ~torch.isfinite(d.root_state_w).all(-1)
        failure = tilt_failure | out_of_bounds | fall_failure | invalid_state
        boundary_violation = torch.zeros_like(failure)
        collision_failure = torch.zeros_like(failure)
        if self.goal_tasks is not None:
            boundary_violation = self.goal_tasks.violation(d.root_pos_w, self.ids)
            failure |= boundary_violation
        if cfg.collision_reset:
            from .goal_curriculum import task_collision_outcomes
            history = self.contact.data.net_forces_w_history[:,:,self.collision_ids]
            if self.filtered_contacts:
                total=torch.cat([sensor.data.net_forces_w_history for sensor in self.filtered_contacts],dim=2)
                matrix=torch.cat([sensor.data.force_matrix_w_history for sensor in self.filtered_contacts],dim=2)
                if matrix.shape[3]!=2:raise RuntimeError('Expected exactly platform/other contact filters')
                from .goal_curriculum import without_platform_contacts
                history=without_platform_contacts(total,matrix)
                self.platform_contact_peak=float(matrix[:,:,:,0].norm(dim=-1).amax())
                self.filtered_contact_peak=float(history.norm(dim=-1).amax())
            platform = self.goal_tasks.anchor % 9 == 8 if self.goal_tasks is not None else self.family == 8
            collision_failure, self.collision_steps, collision_hard, collision_sustained, collision_peak, collision_body_hit = task_collision_outcomes(
                history,self.collision_steps,self.collision_base_mask,platform,cfg)
            failure |= collision_failure
        success &= ~failure
        terminated = failure.clone() if continuous else success | failure
        duration = cfg.continuous_episode_seconds if continuous else cfg.episode_seconds
        timeout = (self.steps >= round(duration / self.dt)) & ~terminated
        done = terminated | timeout
        segment_timeout = ((self.segment_steps >= round(cfg.goal_timeout_seconds/self.dt)) & ~success & ~failure
                           if continuous else timeout)
        if self.goal_tasks is not None:
            from .goal_curriculum import curriculum_outcomes
            success, terminated, done, timeout, task_complete = curriculum_outcomes(
                success,failure,timeout,segment_timeout,self.goals_completed,self.family,self.goal_tasks.stage)
            self.task_complete.copy_(task_complete)
        segment_end = (success | segment_timeout | done) if continuous else done
        collision = (forces[:, self.base_ids] > 10.).any(-1).float()
        load = (d.applied_torque / d.joint_effort_limits.clamp_min(1.)).square().mean(-1)
        progress_distance = navigation_distance(self.goal, d.root_pos_w) if continuous else distance
        parts = dict(progress=cfg.progress_weight*(old_distance-progress_distance),
                     success=cfg.success_bonus*success, failure=-cfg.failure_penalty*failure,
                     time=torch.full_like(progress_distance,-cfg.time_cost_per_second*self.dt),
                     smoothness=-cfg.smoothness_weight*change, load=-self.dt*cfg.load_weight*load,
                     base_contact=-self.dt*cfg.collision_weight*collision)
        reward = sum(parts.values())
        if continuous:
            costs = motion_costs(d, self.leg_ids, self.hip_ids, forces[:, self.undesired_ids], cfg)
            for cost in costs.values():
                reward -= self.dt * cost
            self.reward_terms = {name: (self.dt*cost).mean().detach() for name, cost in costs.items()}
            parts.update({name:-self.dt*cost for name,cost in costs.items()})
        self.reward_components = {name:value.mean().detach() for name,value in parts.items()}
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
        if continuous:
            # Capture old target metadata before switching to the next goal.
            for row in episodes:
                i = row['env']; tile = int(self.goal_tile[i])
                row.update(terrain=NINE_FAMILIES[tile % 9], level=tile // 9,
                           record_type='navigation_segment', goal_type=GOAL_TYPES[int(self.goal_kind[i])],
                           cross_terrain=bool(self.source_tile[i] % 9 != self.goal_tile[i] % 9),
                           source_terrain=NINE_FAMILIES[int(self.source_tile[i]) % 9],
                           goal=self.goal[i].tolist(), final_height_error=float((d.root_pos_w[i, 2]-self.goal[i, 2]).abs()),
                           episode_end=bool(done[i]), goals_completed=int(self.goals_completed[i]+success[i]))
            for row in episodes:
                i = row['env']
                row['collision_failure'] = bool(collision_failure[i])
                if self.filtered_contacts:
                    row['platform_contact_peak'] = float(matrix[i,:,:,0].norm(dim=-1).amax())
                    row['non_platform_contact_peak'] = float(history[i].norm(dim=-1).amax())
                row['boundary_violation'] = bool(boundary_violation[i])
                row['failure_reasons'] = [name for name,mask in [('collision',collision_failure),
                    ('task_boundary',boundary_violation),('world_boundary',out_of_bounds),
                    ('tilt',tilt_failure),('fall',fall_failure),('invalid_state',invalid_state)] if bool(mask[i])]
                if cfg.collision_reset and collision_failure[i]:
                    row['collision_peak_force'] = float(collision_peak[i])
                    row['collision_hard'] = bool(collision_hard[i])
                    row['collision_sustained'] = bool(collision_sustained[i])
                    row['collision_bodies'] = [self.contact.body_names[j] for k,j in enumerate(self.collision_ids)
                        if bool(collision_body_hit[i,k])]
                    row['collision_rule'] = 'base_contact_gt1N' if cfg.platform_base_contact_only and bool(platform[i]) else 'nonfoot_hard_or_sustained'
                if self.goal_tasks is not None:
                    row['navigation_stage'] = int(self.goal_tasks.stage[i])
                    row['task_phase'] = int(self.goal_tasks.phase[i])
                    row['task_complete'] = bool(task_complete[i])
            self.goals_completed += success.long()
            if self.goal_tasks is not None:
                self.goal_tasks.advance(success)
            # Only comparable, same-family/current-level goals contribute to the spawn curriculum.
            eligible = segment_end & (self.goal_tile % 9 == self.family) & (self.goal_tile // 9 == self.level)
            if self.goal_tasks is not None:
                # Count completed tasks, not easy intermediate subgoals, toward geometry promotion.
                eligible = done
                self.episodes[eligible] += 1
                self.wins[eligible] += task_complete[eligible].long()
            else:
                self.episodes[eligible] += 1
                self.wins[eligible] += success[eligible].long()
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

    def finish_episodes(self, done, success):
        if not done.any():
            return
        ids = self.ids[done]
        previous_stage = self.goal_tasks.stage.clone() if self.goal_tasks is not None else None
        if self.goal_tasks is not None:
            self.goal_tasks.update(ids, self.task_complete[ids], self.config.curriculum)
        if self.config.navigation_version == 1:
            self.episodes[ids] += 1
            self.wins[ids] += success[ids].long()
        update = ids[self.episodes[ids] >= 8]
        if self.config.curriculum and len(update):
            ratio = self.wins[update].float() / self.episodes[update].clamp_min(1)
            delta = (ratio >= .75).long() - (ratio <= .25).long()
            if self.goal_tasks is not None:
                # Do not make geometry and navigation harder on the same reset.
                delta = torch.where((previous_stage[update] != self.goal_tasks.stage[update]) |
                                    (self.goal_tasks.stage[update] == 0), torch.zeros_like(delta), delta)
            self.level[update] = (self.level[update] + delta).clamp(0, 5)
        self.episodes[update] = 0
        self.wins[update] = 0
        self.reset(ids)

    def close(self):
        self.env.close()
