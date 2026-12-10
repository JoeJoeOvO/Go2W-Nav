"""Shared Climb data-collection and preview configuration.

Imported after AppLauncher. Training/ordinary playback configs are untouched.
"""
import copy

from .spatial_selection import climb_window

CLIMB_MARGIN_M = 0.6
CLIMB_START_OFFSET_M = -1.0


def climb_collection_config(num_envs, device, seed, max_episode_steps=600):
    from go2w_nav.terrain_free_loco.tasks import configs

    from go2w_nav.terrain_free_loco.skills.climb.envs.high_platform_env_cfg import (
        GO2W_HIGH_PLATFORM_TERRAIN_CFG,
    )

    cfg, agent = configs('Go2W-Nav-Climb-v0', play=False)
    # Successful-trajectory quotas and spatial windows describe platform tiles only.
    # Keep this collection profile independent of the mixed Rough/platform training terrain.
    cfg.scene.terrain.terrain_generator = copy.deepcopy(GO2W_HIGH_PLATFORM_TERRAIN_CFG)
    cfg.seed = seed
    cfg.sim.device = device
    cfg.scene.num_envs = num_envs
    cfg.episode_length_s = max_episode_steps * cfg.decimation * cfg.sim.dt
    cfg.observations.policy.enable_corruption = False
    cfg.observations.critic.enable_corruption = False
    cfg.scene.terrain.terrain_generator.num_cols = 2
    cfg.scene.terrain.max_init_terrain_level = 35
    # Organize terrain rows by height; runtime terrain curriculum stays disabled.
    cfg.scene.terrain.terrain_generator.curriculum = True
    cfg.curriculum.terrain_levels = None
    # Nominal spawn was 1.5m from the front edge; move back another metre.
    cfg.events.reset_base.params['pose_range'] = {
        'x': (CLIMB_START_OFFSET_M, CLIMB_START_OFFSET_M),
        'y': (0., 0.), 'yaw': (0., 0.)}
    command = cfg.commands.base_velocity
    command.debug_vis = False
    command.resampling_time_range = (100., 100.)
    for ranges in (command.ranges, command.limit_ranges):
        ranges.lin_vel_x = (.5, 1.)
        ranges.lin_vel_y = (0., 0.)
        ranges.heading = (0., 0.)
    platform = cfg.scene.terrain.terrain_generator.sub_terrains['high_platform']
    bounds = climb_window(platform.platform_start_x, platform.platform_length,
                          platform.spawn_x, CLIMB_MARGIN_M)
    from isaaclab.managers import TerminationTermCfg
    from .trajectory_rules import climb_success
    front = platform.platform_start_x - platform.spawn_x
    cfg.terminations.task_succeeded = TerminationTermCfg(func=climb_success, params=dict(
        platform_front=front, platform_back=front+platform.platform_length,
        platform_half_width=platform.platform_width/2, finish_x=bounds[1],
        height_range=platform.platform_height_range, num_height_levels=platform.num_height_levels,
        stable_seconds=.3))
    return cfg, agent, bounds
