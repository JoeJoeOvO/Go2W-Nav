"""Shared physical environment for continuous Gait -> specialist handoffs.

No reset, action blending, or history reset at takeover. Extra observation groups
preserve the Gait checkpoint's observation order and normalization.
"""
import copy
import torch
from tensordict import TensorDict


def handoff_config(skill, num_envs, device, seed, max_episode_steps=600):
    from .gait_config import gait_collection_config
    gait, _ = gait_collection_config(num_envs, device, seed, max_episode_steps)
    if skill == 'jump':
        from .jump_config import jump_collection_config
        cfg, agent = jump_collection_config(num_envs, device, seed, max_episode_steps)
        from .trajectory_rules import jump_success, no_reference_failure
        cfg.terminations.task_succeeded.func = jump_success
        cfg.terminations.task_failed.func = no_reference_failure
        line = cfg.commands.parkour.front_leg_takeoff_line_x - .6
    elif skill == 'climb':
        from .climb_config import climb_collection_config
        cfg, agent, bounds = climb_collection_config(num_envs, device, seed, max_episode_steps)
        platform = cfg.scene.terrain.terrain_generator.sub_terrains['high_platform']
        line = platform.platform_start_x - platform.spawn_x - .8
    else:
        raise ValueError('Handoff destination must be jump or climb')
    # A single action manager must mean exactly the same thing to both experts.
    if cfg.actions.to_dict() != gait.actions.to_dict():
        raise ValueError('Expert action interfaces differ')
    if cfg.decimation != gait.decimation or cfg.sim.dt != gait.sim.dt:
        raise ValueError('Expert control frequencies differ')
    if cfg.scene.robot.init_state.joint_pos != gait.scene.robot.init_state.joint_pos:
        raise ValueError('Expert default joint offsets differ')
    cfg.commands.gait_velocity = copy.deepcopy(gait.commands.base_velocity)
    cfg.commands.gait_velocity.resampling_time_range = (1e9, 1e9)
    if skill == 'jump':
        cfg.commands.gait_velocity.body_height = (.34, .34)
    for name in ('policy', 'critic'):
        group = copy.deepcopy(getattr(gait.observations, name))
        group.velocity_commands.params['command_name'] = 'gait_velocity'
        group.gait_clock.params['command_name'] = 'gait_velocity'
        setattr(cfg.observations, 'gait_' + name, group)
    return cfg, agent, line


def gait_observations(obs):
    return TensorDict({name: obs['gait_' + name] for name in ('policy', 'critic')}, batch_size=obs.batch_size)


class SkillHandoff:
    def __init__(self, env, skill, line, gait_policy, specialist_policy):
        self.env, self.skill, self.line = env, skill, line
        self.gait_policy, self.specialist_policy = gait_policy, specialist_policy
        self.active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.stage = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.departure_category = torch.zeros_like(self.stage)
        self.departure_command = torch.zeros(env.num_envs, 12, device=env.device)
        self.approach_category = torch.zeros_like(self.stage)
        self._gait_count = 0
        self.exit_line = None
        if skill == 'climb':
            platform = env.unwrapped.cfg.scene.terrain.terrain_generator.sub_terrains['high_platform']
            self.exit_line = platform.platform_start_x-platform.spawn_x+platform.platform_length+.3
            self.foot_ids, _ = env.unwrapped.scene.sensors['contact_forces'].find_bodies('.*_foot')
            env.unwrapped._climb_departure_start = torch.full_like(self.stage, -1)
        if skill == 'jump':
            env.unwrapped._jump_departure_start = torch.full_like(self.stage, -1)
            env.unwrapped._jump_departure_valid = torch.zeros_like(self.active)
        self.reset(torch.arange(env.num_envs, device=env.device))

    def reset(self, ids):
        self.active[ids] = False
        self.stage[ids] = 0
        base = self.env.unwrapped
        if self.skill == 'climb': base._climb_departure_start[ids] = -1
        if self.skill == 'jump':
            base._jump_departure_start[ids] = -1
            base._jump_departure_valid[ids] = False
        term = base.command_manager.get_term('gait_velocity')
        speed = (base.command_manager.get_term('parkour').forward_speed if self.skill == 'jump'
                 else base.command_manager.get_command('base_velocity')[:, 0])
        # Balance attempted approach episodes, including small asynchronous resets.
        category = (torch.arange(len(ids), device=base.device) + self._gait_count) % 3
        self._gait_count += len(ids)
        category = category[torch.randperm(len(ids), device=base.device)]
        # Same forward command as the destination; height fixed within each episode.
        c = torch.zeros(len(ids), 12, device=base.device)
        c[:, 0] = speed[ids]
        c[:, 3].uniform_(*term.cfg.body_height)
        c[:, 4] = 2.5
        presets = c.new_tensor([[0.,0.,0.],[.5,0.,0.],[0.,0.,.5]])
        c[:, 5:8] = presets[category]
        c[:, 8] = torch.where(category == 0, 1., term.cfg.gait_duration)
        c[:, 9] = torch.where(category == 0, 0., .075)
        term.category[ids] = category
        term.set_command(c, ids)
        self.approach_category[ids] = category
        # Independent uniform departure choice: all nine entry/exit pairs possible.
        exit_category = torch.randint(3, (len(ids),), device=base.device)
        exit_c = c.clone()
        exit_c[:, 3].uniform_(*term.cfg.body_height)
        exit_c[:, 5:8] = presets[exit_category]
        exit_c[:, 8] = torch.where(exit_category == 0, 1., term.cfg.gait_duration)
        exit_c[:, 9] = torch.where(exit_category == 0, 0., .075)
        self.departure_category[ids] = exit_category
        self.departure_command[ids] = exit_c

    def act(self, obs):
        base = self.env.unwrapped
        x = (base.scene['robot'].data.root_pos_w - base.scene.env_origins)[:, 0]
        self.stage[(self.stage == 0) & (x >= self.line)] = 1
        if self.exit_line is not None:
            robot = base.scene['robot']
            local = robot.data.root_pos_w-base.scene.env_origins
            contact = base.scene.sensors['contact_forces'].data.net_forces_w[:, self.foot_ids].norm(dim=-1)>1.
            landed = ((local[:,2]<.65) & (robot.data.projected_gravity_b[:,2]<-.94)
                      & (robot.data.root_lin_vel_w[:,2].abs()<.3) & (contact.sum(-1)>=3))
            ids = ((self.stage == 1) & (x >= self.exit_line) & landed).nonzero().flatten()
            if len(ids):
                self.stage[ids] = 2
                base._climb_departure_start[ids] = base.episode_length_buf[ids]
                term = base.command_manager.get_term('gait_velocity')
                term.category[ids] = self.departure_category[ids]
                term.set_command(self.departure_command[ids], ids)
                # Updated command must be visible on the very first departure action.
                obs = self.env.get_observations()
        if self.skill == 'jump':
            t = base.command_manager.get_term('parkour')
            robot = base.scene['robot']
            landed = (t.air_seen & t.touchdown_seen & (robot.data.projected_gravity_b[:,2]<-.94)
                      & (robot.data.root_lin_vel_w[:,2].abs()<.3) & (t.contact_state.sum(-1)>=3))
            ids = ((self.stage == 1) & landed).nonzero().flatten()
            if len(ids):
                self.stage[ids] = 2
                base._jump_departure_start[ids] = base.episode_length_buf[ids]
                height_ok = ((t.flight_peak_height >= (t.target_descriptor[:,0]-.05).clamp_min(.04))
                             & (t.flight_peak_height <= t.target_descriptor[:,0]+.08))
                base._jump_departure_valid[ids] = (height_ok & (t.touchdown_error<=.2))[ids]
                term = base.command_manager.get_term('gait_velocity')
                term.category[ids] = self.departure_category[ids]
                term.set_command(self.departure_command[ids], ids)
                obs = self.env.get_observations()
        self.active[:] = self.stage == 1
        gait = self.gait_policy.act_inference(gait_observations(obs))
        specialist = self.specialist_policy.act_inference(obs)
        return torch.where(self.active[:, None], specialist, gait)
