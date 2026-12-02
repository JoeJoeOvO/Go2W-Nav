from __future__ import annotations

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from go2w_nav.terrain_free_loco.skills.gait.mdp.command.wtw_pose_command import WTWPoseCommandCfg
from go2w_nav.terrain_free_loco.skills.gait.mdp.wtw_pose_math import pose_tracking_cost
from go2w_nav.terrain_free_loco.skills.gait.envs.gait_env_cfg import Go2WGaitCommandsCfg
from go2w_nav.terrain_free_loco.skills.gait.envs.gait_env_cfg import Go2WGaitEnvCfg
from go2w_nav.terrain_free_loco.skills.gait.envs.gait_env_cfg import Go2WGaitObservationsCfg
from go2w_nav.terrain_free_loco.skills.gait.envs.gait_env_cfg import Go2WGaitRewardsCfg
from go2w_nav.terrain_free_loco.skills.gait.mdp.wtw_rewards import wtw_stand_still


def pose_commands(env, command_name="base_velocity"):
    command = env.command_manager.get_command(command_name)
    scales = command.new_tensor([2, 2, 0.25, 2, 1, 1, 1, 1, 1, 1, 1, 1])
    return command * scales


def commanded_orientation(env, command_name="base_velocity"):
    term = env.command_manager.get_term(command_name)
    return pose_tracking_cost(term.robot.data.projected_gravity_b, term.command[:, 10], term.command[:, 11])


def level_pose_stand_still(env, asset_cfg, command_name="base_velocity"):
    term = env.command_manager.get_term(command_name)
    level = term.command[:, 10:12].abs().amax(-1) < 1e-06
    return wtw_stand_still(env, asset_cfg, command_name) * level


def roll_aligned_hip_deviation(env, asset_cfg, command_name="base_velocity"):
    term = env.command_manager.get_term(command_name)
    robot = env.scene[asset_cfg.name]
    target = term.reward_joint_pos[:, asset_cfg.joint_ids] - term.command[:, 10:11]
    return (robot.data.joint_pos[:, asset_cfg.joint_ids] - target).abs().sum(-1)


@configclass
class Go2WGaitPoseCommandsCfg(Go2WGaitCommandsCfg):
    base_velocity = WTWPoseCommandCfg()


@configclass
class Go2WGaitPoseObservationsCfg(Go2WGaitObservationsCfg):

    @configclass
    class PolicyCfg(Go2WGaitObservationsCfg.PolicyCfg):
        velocity_commands = ObsTerm(func=pose_commands)

    @configclass
    class CriticCfg(Go2WGaitObservationsCfg.CriticCfg):
        velocity_commands = ObsTerm(func=pose_commands)

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class Go2WGaitPoseRewardsCfg(Go2WGaitRewardsCfg):
    orientation = RewTerm(func=commanded_orientation, weight=-5.0)
    stand_still = RewTerm(
        func=level_pose_stand_still,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_.*", ".*_thigh_.*", ".*_calf_.*"])},
    )
    hip_default = RewTerm(
        func=roll_aligned_hip_deviation,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_.*"])},
    )


@configclass
class Go2WGaitPoseEnvCfg(Go2WGaitEnvCfg):
    commands: Go2WGaitPoseCommandsCfg = Go2WGaitPoseCommandsCfg()
    observations: Go2WGaitPoseObservationsCfg = Go2WGaitPoseObservationsCfg()
    rewards: Go2WGaitPoseRewardsCfg = Go2WGaitPoseRewardsCfg()


@configclass
class Go2WGaitPosePlayEnvCfg(Go2WGaitPoseEnvCfg):

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.commands.base_velocity.standing_probability = 0.0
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
