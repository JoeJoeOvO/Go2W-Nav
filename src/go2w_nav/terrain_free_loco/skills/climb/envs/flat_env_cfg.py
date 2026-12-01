from __future__ import annotations

import math
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from go2w_nav.common.skill_components.robot import GO2W_CFG
from go2w_nav.common.skill_components.robot import GO2W_SDK_JOINT_NAMES
from go2w_nav.terrain_free_loco.skills.climb.envs.base_velocity import LocomotionCommandsCfg
from go2w_nav.terrain_free_loco.skills.climb.envs.base_velocity import LocomotionCurriculumCfg
from go2w_nav.terrain_free_loco.skills.climb.envs.base_velocity import LocomotionEnvCfg
from go2w_nav.terrain_free_loco.skills.climb.envs.base_velocity import LocomotionObservationsCfg
from go2w_nav.terrain_free_loco.skills.climb.envs.base_velocity import LocomotionRewardsCfg
from go2w_nav.terrain_free_loco.skills.climb.envs.base_velocity import LocomotionSceneCfg
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import JointPositionActionCfg
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import JointVelocityActionCfg
from go2w_nav.common.skill_components.mdp.command.velocity_command_cfg import UniformVelocityCommandYawFrameCfg
from go2w_nav.common.skill_components.mdp.command.velocity_command import UniformVelocityCommandYawFrame
from go2w_nav.terrain_free_loco.skills.climb.mdp.rewards import stay_alive_startup
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import is_terminated
from go2w_nav.terrain_free_loco.skills.climb.mdp.rewards import stand_still
from go2w_nav.terrain_free_loco.skills.climb.mdp.rewards import joint_deviation_l1
from go2w_nav.terrain_free_loco.skills.climb.mdp.rewards import penalize_lin_vel_xy
from go2w_nav.terrain_free_loco.skills.climb.mdp.rewards import ActionSmoothnessPenalty
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import undesired_contacts
from go2w_nav.terrain_free_loco.skills.climb.mdp.rewards import no_leg_ground_contact
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import joint_pos_limits
from go2w_nav.common.skill_components.mdp.observations import body_lin_vel_b
from go2w_nav.common.skill_components.mdp.observations import body_contact_force
from go2w_nav.common.skill_components.mdp.observations import wheel_contact_state
from go2w_nav.terrain_free_loco.skills.climb.mdp.curriculums import lin_vel_cmd_curriculum
from go2w_nav.terrain_free_loco.skills.climb.mdp.curriculums import ang_vel_cmd_curriculum


@configclass
class Go2WSceneCfg(LocomotionSceneCfg):
    """Scene configuration for Go2W on flat terrain."""

    robot = GO2W_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    def __post_init__(self):
        self.terrain.terrain_type = "plane"
        self.terrain.terrain_generator = None
        self.robot.joint_sdk_names = GO2W_SDK_JOINT_NAMES


@configclass
class Go2WActionsCfg:
    """Action specifications for Go2W wheel-legged robot."""

    joint_pos = JointPositionActionCfg(
        asset_name="robot", joint_names=[".*_hip_.*", ".*_thigh_.*", ".*_calf_.*"], scale=0.25, use_default_offset=True
    )
    joint_vel = JointVelocityActionCfg(
        asset_name="robot", joint_names=[".*_foot_.*"], scale=10.0, use_default_offset=True
    )


@configclass
class Go2WFlatCommandsCfg(LocomotionCommandsCfg):
    """Flat commands with an easy start and bounded curriculum limits."""

    base_velocity = UniformVelocityCommandYawFrameCfg(
        asset_name="robot",
        class_type=UniformVelocityCommandYawFrame,
        resampling_time_range=(5.0, 10.0),
        rel_standing_envs=0.25,
        rel_heading_envs=0.8,
        heading_command=True,
        heading_control_stiffness=2.0,
        debug_vis=True,
        ranges=UniformVelocityCommandYawFrameCfg.Ranges(
            lin_vel_x=(-0.5, 0.5), lin_vel_y=(-0.2, 0.2), ang_vel_z=(-0.5, 0.5), heading=(-math.pi, math.pi)
        ),
        limit_ranges=UniformVelocityCommandYawFrameCfg.Ranges(
            lin_vel_x=(-2.0, 2.0), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-2.0, 2.0), heading=(-math.pi, math.pi)
        ),
    )


@configclass
class Go2WRewardsCfg(LocomotionRewardsCfg):
    """Reward terms for Go2W wheel-legged robot on flat terrain."""

    stay_alive = RewTerm(func=stay_alive_startup, weight=5.0)
    termination_penalty = RewTerm(func=is_terminated, weight=-200.0)
    stand_still = RewTerm(
        func=stand_still,
        weight=-0.5,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_.*", ".*_thigh_.*", ".*_calf_.*"]),
        },
    )
    hip_default = RewTerm(
        func=joint_deviation_l1, weight=-0.5, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_.*"])}
    )
    thigh_calf_default = RewTerm(
        func=joint_deviation_l1,
        weight=-0.25,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_thigh_.*", ".*_calf_.*"])},
    )
    penalize_lin_vel_xy = RewTerm(func=penalize_lin_vel_xy, weight=-0.05, params={"command_name": "base_velocity"})
    action_smoothness = RewTerm(
        func=ActionSmoothnessPenalty, weight=-0.002, params={"action_term_names": ["joint_pos", "joint_vel"]}
    )
    collision = RewTerm(
        func=undesired_contacts,
        weight=-1.0,
        params={"threshold": 0.1, "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_hip", "base"])},
    )
    thigh_calf_contact = RewTerm(
        func=no_leg_ground_contact,
        weight=-1.0,
        params={"threshold": 1.0, "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_thigh", ".*_calf"])},
    )
    dof_pos_limits = RewTerm(
        func=joint_pos_limits, weight=-1.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_calf_.*"])}
    )


@configclass
class Go2WObservationsCfg(LocomotionObservationsCfg):
    """Observation specifications for Go2W - only leg joints in policy obs."""

    @configclass
    class PolicyCfg(LocomotionObservationsCfg.PolicyCfg):
        """Observations for policy group - only leg joint positions."""

        def __post_init__(self):
            self.joint_pos.params = {
                "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_.*", ".*_thigh_.*", ".*_calf_.*"])
            }
            self.joint_vel.params = {
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=[".*_hip_.*", ".*_thigh_.*", ".*_calf_.*", ".*_foot_.*"]
                )
            }
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(LocomotionObservationsCfg.CriticCfg):
        """Observations for critic group - only leg joint positions."""

        feet_lin_vel = ObsTerm(
            func=body_lin_vel_b, clip=(-100, 100), params={"asset_cfg": SceneEntityCfg("robot", body_names=".*_foot")}
        )
        feet_contact_force = ObsTerm(
            func=body_contact_force,
            scale=0.01,
            clip=(-100, 100),
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
        )
        wheel_contact_state = ObsTerm(
            func=wheel_contact_state,
            clip=(0.0, 1.0),
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"), "force_threshold": 1.0},
        )

        def __post_init__(self):
            self.joint_pos.params = {
                "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_.*", ".*_thigh_.*", ".*_calf_.*"])
            }
            self.joint_vel.params = {
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=[".*_hip_.*", ".*_thigh_.*", ".*_calf_.*", ".*_foot_.*"]
                )
            }
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class Go2WCurriculumCfg(LocomotionCurriculumCfg):
    """Flat terrain and velocity-command curricula for Go2W."""

    lin_vel_cmd = CurrTerm(
        func=lin_vel_cmd_curriculum,
        params={
            "command_name": "base_velocity",
            "reward_term_name": "track_lin_vel_xy",
            "reward_threshold": 0.75,
            "lower_threshold": 0.35,
            "step_size": 0.1,
            "min_lin_vel_x": (-0.5, 0.5),
            "min_lin_vel_y": (-0.2, 0.2),
            "max_lin_vel_x": (-2.0, 2.0),
            "max_lin_vel_y": (-0.5, 0.5),
        },
    )
    ang_vel_cmd = CurrTerm(
        func=ang_vel_cmd_curriculum,
        params={
            "command_name": "base_velocity",
            "reward_term_name": "track_ang_vel_z",
            "reward_threshold": 0.75,
            "lower_threshold": 0.35,
            "step_size": 0.1,
            "min_ang_vel_z": (-0.5, 0.5),
            "max_ang_vel_z": (-2.0, 2.0),
        },
    )

    def __post_init__(self):
        super().__post_init__()
        self.terrain_levels = None


@configclass
class Go2WFlatEnvCfg(LocomotionEnvCfg):
    """Go2W velocity tracking environment on flat terrain."""

    scene: Go2WSceneCfg = Go2WSceneCfg(num_envs=4096, env_spacing=2.5)
    actions: Go2WActionsCfg = Go2WActionsCfg()
    commands: Go2WFlatCommandsCfg = Go2WFlatCommandsCfg()
    observations: Go2WObservationsCfg = Go2WObservationsCfg()
    rewards: Go2WRewardsCfg = Go2WRewardsCfg()
    curriculum: Go2WCurriculumCfg = Go2WCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.sim.physx.gpu_max_rigid_patch_count = 2**19
