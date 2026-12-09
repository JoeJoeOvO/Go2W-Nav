"""Collection-only completion criteria, independent of demonstration targets."""
import torch


def jump_success(env):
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
    return torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
