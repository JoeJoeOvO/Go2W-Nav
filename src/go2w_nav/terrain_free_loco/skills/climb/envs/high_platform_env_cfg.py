from __future__ import annotations

import copy
import math
import torch
import isaaclab.terrains as terrain_gen
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import wrap_to_pi
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import (
    action_rate_l2,
    joint_torques_l2,
    reset_root_state_uniform,
)
from go2w_nav.common.skill_components.mdp.command.velocity_command import UniformVelocityCommandYawFrame
from go2w_nav.common.skill_components.mdp.command.velocity_command_cfg import UniformVelocityCommandYawFrameCfg
from go2w_nav.terrain_free_loco.skills.climb.envs.rough_env_cfg import (
    GO2W_HIMLOCO_ROUGH_TERRAIN_CFG,
    Go2WRoughCommandsCfg,
    Go2WRoughEnvCfg,
    Go2WRoughRewardsCfg,
    Go2WRoughSceneCfg,
)
from go2w_nav.terrain_free_loco.skills.climb.mdp.rewards import (
    ActionSmoothnessPenalty,
    feet_stumble,
)
from go2w_nav.terrain_free_loco.skills.climb.terrains.high_platform_cfg import (
    MeshHighPlatformSequenceTerrainCfg,
    MeshHighPlatformTerrainCfg,
)

GO2W_HIGH_PLATFORM_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=36,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        "high_platform": MeshHighPlatformTerrainCfg(
            proportion=1.0,
            platform_height_range=(0.1, 0.8),
            num_height_levels=36,
            platform_start_x=2.5,
            platform_length=1.5,
            platform_width=2.0,
            spawn_x=1.0,
            ground_thickness=1.0,
        )
    },
)

# Original Rough weights sum to 1.0; platform weight 1/3 yields exact 75% Rough (30 cols)
# and 25% HighPlatform (10 cols) without altering Rough's relative terrain mix.
GO2W_HIGH_PLATFORM_MIXED_TERRAIN_CFG = copy.deepcopy(GO2W_HIMLOCO_ROUGH_TERRAIN_CFG)
GO2W_HIGH_PLATFORM_MIXED_TERRAIN_CFG.num_rows = 36
GO2W_HIGH_PLATFORM_MIXED_TERRAIN_CFG.num_cols = 40
GO2W_HIGH_PLATFORM_MIXED_TERRAIN_CFG.sub_terrains["high_platform"] = copy.deepcopy(
    GO2W_HIGH_PLATFORM_TERRAIN_CFG.sub_terrains["high_platform"]
)
GO2W_HIGH_PLATFORM_MIXED_TERRAIN_CFG.sub_terrains["high_platform"].proportion = 1.0 / 3.0

GO2W_HIGH_PLATFORM_PLAY_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    seed=42,
    curriculum=False,
    size=(24.0, 8.0),
    border_width=20.0,
    num_rows=1,
    num_cols=1,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 0.0),
    use_cache=False,
    sub_terrains={
        "high_platform_sequence": MeshHighPlatformSequenceTerrainCfg(
            proportion=1.0,
            platform_heights=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8),
            platform_start_x=2.5,
            platform_length=1.5,
            platform_gap=1.5,
            platform_width=2.0,
            spawn_x=1.0,
            ground_thickness=1.0,
        )
    },
)


def high_platform_env_mask(env) -> torch.Tensor:
    """Match Isaac Lab's curriculum column allocation, including its +0.001 boundary offset."""
    terrain = env.scene.terrain
    cfg = terrain.cfg.terrain_generator
    names = list(cfg.sub_terrains)
    if names == ["high_platform"] or names == ["high_platform_sequence"]:
        return torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    if "high_platform" not in cfg.sub_terrains:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    if not cfg.curriculum:
        raise ValueError("Mixed platform commands require curriculum-organized terrain columns")
    weights = [sub.proportion for sub in cfg.sub_terrains.values()]
    index = names.index("high_platform")
    total = sum(weights)
    lower = sum(weights[:index]) / total
    upper = sum(weights[: index + 1]) / total
    fraction = terrain.terrain_types.float() / cfg.num_cols + 0.001
    return (fraction >= lower) & (fraction < upper)


@configclass
class Go2WHighPlatformPlatformCommandsCfg(Go2WRoughCommandsCfg):
    """Positive-x command with a fixed world heading used on platform tiles and deterministic play."""

    base_velocity = UniformVelocityCommandYawFrameCfg(
        asset_name="robot",
        class_type=UniformVelocityCommandYawFrame,
        resampling_time_range=(20.0, 20.0),
        rel_standing_envs=0.0,
        rel_heading_envs=1.0,
        heading_command=True,
        heading_control_stiffness=2.0,
        debug_vis=True,
        ranges=UniformVelocityCommandYawFrameCfg.Ranges(
            lin_vel_x=(0.5, 1.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(-math.pi, math.pi), heading=(0.0, 0.0)
        ),
        limit_ranges=UniformVelocityCommandYawFrameCfg.Ranges(
            lin_vel_x=(0.5, 1.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(-math.pi, math.pi), heading=(0.0, 0.0)
        ),
    )


class HighPlatformMixedVelocityCommand(UniformVelocityCommandYawFrame):
    """Retain full Rough SE(2) command sampling while keeping straight-ahead commands on platform tiles."""

    def __init__(self, cfg, env):
        self.platform_mask = high_platform_env_mask(env)
        self.platform_ids = self.platform_mask.nonzero(as_tuple=False).flatten()
        super().__init__(cfg, env)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        if len(self.platform_ids) == 0:
            return
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        platform_ids = env_ids[self.platform_mask[env_ids]]
        if len(platform_ids) == 0:
            return
        platform = self.cfg.platform_command
        self.vel_command_b[platform_ids, 0] = torch.empty(len(platform_ids), device=self.device).uniform_(
            *platform.ranges.lin_vel_x
        )
        self.vel_command_b[platform_ids, 1:] = 0.0
        self.heading_target[platform_ids] = torch.empty(len(platform_ids), device=self.device).uniform_(
            *platform.ranges.heading
        )
        self.is_heading_env[platform_ids] = True
        self.is_standing_env[platform_ids] = False
        self.time_left[platform_ids] = torch.empty(len(platform_ids), device=self.device).uniform_(
            *platform.resampling_time_range
        )

    def _update_command(self):
        super()._update_command()
        if len(self.platform_ids) == 0:
            return
        platform = self.cfg.platform_command
        error = wrap_to_pi(self.heading_target[self.platform_ids] - self.robot.data.heading_w[self.platform_ids])
        self.vel_command_b[platform_ids := self.platform_ids, 2] = (
            platform.heading_control_stiffness * error
        ).clamp(*platform.ranges.ang_vel_z)


@configclass
class HighPlatformMixedVelocityCommandCfg(UniformVelocityCommandYawFrameCfg):
    class_type: type = HighPlatformMixedVelocityCommand
    platform_command: UniformVelocityCommandYawFrameCfg = Go2WHighPlatformPlatformCommandsCfg().base_velocity


@configclass
class Go2WHighPlatformCommandsCfg(Go2WRoughCommandsCfg):
    """Mixed SE(2) Rough commands (75%) + positive-x HighPlatform commands (25%)."""

    base_velocity = HighPlatformMixedVelocityCommandCfg(
        **{
            name: copy.deepcopy(value)
            for name, value in vars(Go2WRoughCommandsCfg().base_velocity).items()
            if name != "class_type"
        }
    )


def reset_mixed_platform_root(env, env_ids, pose_range, velocity_range, asset_cfg=SceneEntityCfg("robot")):
    """Preserve Rough 360-deg reset randomization while facing +x approach on platform tiles."""
    env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    platform = high_platform_env_mask(env)[env_ids]
    for ids, ranges in (
        (env_ids[~platform], pose_range),
        (env_ids[platform], {**pose_range, "yaw": (0.0, 0.0)}),
    ):
        if len(ids):
            reset_root_state_uniform(env, ids, ranges, velocity_range, asset_cfg)


@configclass
class Go2WHighPlatformSceneCfg(Go2WRoughSceneCfg):
    """Rough-terrain sensors with the 75% Rough / 25% HighPlatform mixed curriculum."""

    def __post_init__(self):
        super().__post_init__()
        self.terrain.terrain_generator = copy.deepcopy(GO2W_HIGH_PLATFORM_MIXED_TERRAIN_CFG)
        self.terrain.max_init_terrain_level = 15


@configclass
class Go2WHighPlatformRewardsCfg(Go2WRoughRewardsCfg):
    """Inherit Rough rewards with 2x torque/action regularization (reg2x) and wheel-stumble penalty."""

    torques = RewTerm(
        func=joint_torques_l2,
        weight=-1.0e-3,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    action_rate = RewTerm(func=action_rate_l2, weight=-0.02)
    action_smoothness = RewTerm(
        func=ActionSmoothnessPenalty,
        weight=-0.004,
        params={"action_term_names": ["joint_pos", "joint_vel"]},
    )
    feet_stumble = RewTerm(
        func=feet_stumble,
        weight=-0.1,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"), "ratio_threshold": 5.0},
    )


@configclass
class Go2WHighPlatformEnvCfg(Go2WRoughEnvCfg):
    """Mixed 75% Rough / 25% 10--80 cm HighPlatform training environment with UnitreeActuator."""

    scene: Go2WHighPlatformSceneCfg = Go2WHighPlatformSceneCfg(num_envs=8192, env_spacing=2.5)
    commands: Go2WHighPlatformCommandsCfg = Go2WHighPlatformCommandsCfg()
    rewards: Go2WHighPlatformRewardsCfg = Go2WHighPlatformRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        # Retain Rough's 20-second episodes and full yaw range on Rough tiles; clamp yaw=0 only on platform tiles.
        self.events.reset_base.func = reset_mixed_platform_root


@configclass
class Go2WHighPlatformPlayEnvCfg(Go2WHighPlatformEnvCfg):
    """Deterministic multi-platform evaluation course."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.terrain.terrain_generator = copy.deepcopy(GO2W_HIGH_PLATFORM_PLAY_TERRAIN_CFG)
        self.scene.terrain.max_init_terrain_level = 0
        self.episode_length_s = 30.0
        self.commands.base_velocity = copy.deepcopy(Go2WHighPlatformPlatformCommandsCfg().base_velocity)
        command_ranges = self.commands.base_velocity.ranges
        command_ranges.lin_vel_x = (1.0, 1.0)
        command_ranges.lin_vel_y = (0.0, 0.0)
        command_ranges.ang_vel_z = (-math.pi, math.pi)
        command_ranges.heading = (0.0, 0.0)
        command_limits = self.commands.base_velocity.limit_ranges
        command_limits.lin_vel_x = (1.0, 1.0)
        command_limits.lin_vel_y = (0.0, 0.0)
        command_limits.ang_vel_z = (-math.pi, math.pi)
        command_limits.heading = (0.0, 0.0)
        self.commands.base_velocity.debug_vis = False
        self.curriculum.terrain_levels = None
        self.events.reset_base.func = reset_root_state_uniform
        self.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        self.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
        self.viewer.eye = (-3.0, 3.5, 2.2)
        self.viewer.lookat = (1.0, 0.0, 0.4)
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"
        self.viewer.env_index = 0
        self.observations.policy.enable_corruption = False
        self.observations.critic.enable_corruption = False
        self.events.physics_material = None
        self.events.add_base_mass = None
        self.events.base_external_force_torque = None
