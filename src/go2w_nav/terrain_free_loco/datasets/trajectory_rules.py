"""Collection-only completion criteria, independent of demonstration targets."""
import torch


def jump_departure_done(env):
    import math
    start = env._jump_departure_start
    return (start >= 0) & ((env.episode_length_buf-start) >= math.ceil(.5/env.step_dt))


def jump_success(env):
    if hasattr(env, '_jump_departure_start'):
        return jump_departure_done(env) & env._jump_departure_valid
    from go2w_nav.terrain_free_loco.skills.jump.mdp.parkour_jump import term_for
    t = term_for(env)
    r = env.scene['robot']
    if not hasattr(env, '_collection_stable'):
        env._collection_stable = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    env._collection_stable[env.episode_length_buf <= 1] = 0
    height_ok = ((t.flight_peak_height >= (t.target_descriptor[:,0]-.05).clamp_min(.04)) &
                 (t.flight_peak_height <= t.target_descriptor[:,0]+.08))
    upright = r.data.projected_gravity_b[:,2] < -0.94
    stable = (t.air_seen & t.touchdown_seen & height_ok & (t.touchdown_error<=.2) & upright &
              (r.data.root_lin_vel_w[:,2].abs()<.3) & (t.contact_state.sum(-1)>=3))
    env._collection_stable = torch.where(stable, env._collection_stable+1, 0)
    return env._collection_stable >= 15  # 0.3s at 50Hz


def no_reference_failure(env):
    if hasattr(env, '_jump_departure_start'):
        return jump_departure_done(env) & ~env._jump_departure_valid
    return torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)


def climb_success(env, platform_front, platform_back, platform_half_width,
                  finish_x, height_range, num_height_levels, stable_seconds=0.3):
    """Finish only after crossing the platform and landing stably beyond it."""
    robot = env.scene['robot']
    if not hasattr(env, '_climb_collection_state'):
        env._climb_collection_state = {
            'on_top': torch.zeros(env.num_envs, device=env.device, dtype=torch.bool),
            'deviated': torch.zeros(env.num_envs, device=env.device, dtype=torch.bool),
            'stable': torch.zeros(env.num_envs, device=env.device, dtype=torch.long),
        }
        sensor = env.scene.sensors['contact_forces']
        env._climb_collection_feet, _ = sensor.find_bodies('.*_foot')
    state = env._climb_collection_state
    reset = env.episode_length_buf <= 1
    for value in state.values():
        value[reset] = 0
    p = robot.data.root_pos_w - env.scene.env_origins
    level = env.scene.terrain.terrain_levels
    height = height_range[0] + level * (height_range[1]-height_range[0]) / (num_height_levels-1)
    over = (p[:, 0] >= platform_front) & (p[:, 0] <= platform_back)
    state['on_top'] |= over & (p[:, 1].abs() < platform_half_width-.1) & (p[:, 2] > height+.18)
    state['deviated'] |= over & (p[:, 1].abs() > platform_half_width)
    if hasattr(env, '_climb_departure_start'):
        # Handoff collection: exactly 0.5 seconds of departure actions; failure
        # terms remain independent and still cause the collector to reject it.
        import math
        start = env._climb_departure_start
        return (start >= 0) & ((env.episode_length_buf-start) >= math.ceil(.5/env.step_dt))
    forces = env.scene.sensors['contact_forces'].data.net_forces_w[:, env._climb_collection_feet]
    contacts = (forces.norm(dim=-1) > 1.).sum(-1)
    stable = (state['on_top'] & ~state['deviated'] & (p[:, 0] >= finish_x)
              & (p[:, 1].abs() < platform_half_width) & (p[:, 2] < .65)
              & (robot.data.projected_gravity_b[:, 2] < -.94)
              & (robot.data.root_lin_vel_w[:, 2].abs() < .3) & (contacts >= 3))
    state['stable'] = torch.where(stable, state['stable']+1, 0)
    import math
    return state['stable'] >= math.ceil(stable_seconds / env.step_dt)
