from __future__ import annotations

import copy
import math
import isaaclab.terrains as terrain_gen
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from go2w_nav.terrain_free_loco.skills.climb.terrains.high_platform_cfg import MeshHighPlatformSequenceTerrainCfg
from go2w_nav.terrain_free_loco.skills.climb.terrains.high_platform_cfg import MeshHighPlatformTerrainCfg
from go2w_nav.terrain_free_loco.skills.climb.envs.rough_env_cfg import Go2WRoughCommandsCfg
from go2w_nav.terrain_free_loco.skills.climb.envs.rough_env_cfg import Go2WRoughEnvCfg
from go2w_nav.terrain_free_loco.skills.climb.envs.rough_env_cfg import Go2WRoughRewardsCfg
from go2w_nav.terrain_free_loco.skills.climb.envs.rough_env_cfg import Go2WRoughSceneCfg
from go2w_nav.common.skill_components.mdp.command.velocity_command_cfg import UniformVelocityCommandYawFrameCfg
from go2w_nav.common.skill_components.mdp.command.velocity_command import UniformVelocityCommandYawFrame
from go2w_nav.terrain_free_loco.skills.climb.mdp.rewards import feet_stumble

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


@configclass
class Go2WHighPlatformSceneCfg(Go2WRoughSceneCfg):
    """Rough-terrain sensors with the dedicated platform curriculum."""

    def __post_init__(self):
        super().__post_init__()
        self.terrain.terrain_generator = copy.deepcopy(GO2W_HIGH_PLATFORM_TERRAIN_CFG)
        self.terrain.max_init_terrain_level = 15


@configclass
class Go2WHighPlatformCommandsCfg(Go2WRoughCommandsCfg):
    """Positive-x command with a fixed world heading."""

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


@configclass
class Go2WHighPlatformRewardsCfg(Go2WRoughRewardsCfg):
    """Inherit the current Rough rewards, adding only the wheel-stumble penalty."""

    feet_stumble = RewTerm(
        func=feet_stumble,
        weight=-0.1,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"), "ratio_threshold": 5.0},
    )


@configclass
class Go2WHighPlatformEnvCfg(Go2WRoughEnvCfg):
    """Training environment for the 10--80 cm platform curriculum."""

    scene: Go2WHighPlatformSceneCfg = Go2WHighPlatformSceneCfg(num_envs=8192, env_spacing=2.5)
    commands: Go2WHighPlatformCommandsCfg = Go2WHighPlatformCommandsCfg()
    rewards: Go2WHighPlatformRewardsCfg = Go2WHighPlatformRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 10.0
        self.events.reset_base.params["pose_range"] = {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (0.0, 0.0)}


@configclass
class Go2WHighPlatformPlayEnvCfg(Go2WHighPlatformEnvCfg):
    """Deterministic six-platform evaluation course."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.terrain.terrain_generator = copy.deepcopy(GO2W_HIGH_PLATFORM_PLAY_TERRAIN_CFG)
        self.scene.terrain.max_init_terrain_level = 0
        self.episode_length_s = 30.0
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
        # Apply fixed contact friction in playback too; do not randomize restitution.
        self.events.physics_material.params["restitution_range"] = (0.0, 0.0)
        self.events.add_base_mass = None
        self.events.randomize_joint_friction = None
        self.events.randomize_actuator_gains = None
        self.events.base_external_force_torque = None
        self.events.align_actuators_delay = None
        for actuator in self.scene.robot.actuators.values():
            actuator.min_delay = 0
            actuator.max_delay = 0
