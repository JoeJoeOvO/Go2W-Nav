"""Shared gait collection/preview settings, without changing skill training."""


def gait_collection_config(num_envs, device, seed, max_episode_steps=600):
    from go2w_nav.terrain_free_loco.tasks import configs
    cfg, agent = configs('Go2W-Nav-Gait-v0', play=False)
    cfg.seed = seed
    cfg.sim.device = device
    cfg.scene.num_envs = num_envs
    cfg.episode_length_s = max_episode_steps * cfg.decimation * cfg.sim.dt
    cfg.observations.policy.enable_corruption = False
    cfg.observations.critic.enable_corruption = False
    command = cfg.commands.base_velocity
    command.debug_vis = False
    command.rolling_yaw_rate_limit = 0.5
    command.heading_command = False
    # Half-step tolerance prevents float timer drift from delaying the switch by one step.
    interval = (300 - 0.5) * cfg.decimation * cfg.sim.dt
    command.resampling_time_range = (interval, interval)
    return cfg, agent
