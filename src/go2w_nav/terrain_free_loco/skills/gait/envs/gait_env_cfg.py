from __future__ import annotations

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from go2w_nav.terrain_free_loco.skills.gait.mdp.command.wtw_command_cfg import WTWCommandCfg
from go2w_nav.terrain_free_loco.skills.gait.envs.flat_env_cfg import Go2WFlatEnvCfg
from go2w_nav.terrain_free_loco.skills.gait.envs.flat_env_cfg import Go2WObservationsCfg
from go2w_nav.terrain_free_loco.skills.gait.envs.flat_env_cfg import Go2WRewardsCfg
from go2w_nav.terrain_free_loco.skills.gait.mdp.wtw_rewards import wtw_commands
from go2w_nav.terrain_free_loco.skills.gait.mdp.wtw_rewards import wtw_clocks
from go2w_nav.terrain_free_loco.skills.gait.mdp.wtw_rewards import wtw_stand_still
from go2w_nav.terrain_free_loco.skills.gait.mdp.wtw_rewards import wtw_joint_deviation_l1
from go2w_nav.terrain_free_loco.skills.gait.mdp.wtw_rewards import wtw_height
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import lin_vel_z_l2
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import ang_vel_xy_l2
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import flat_orientation_l2
from go2w_nav.terrain_free_loco.skills.gait.mdp.wtw_rewards import wtw_swing_force
from go2w_nav.terrain_free_loco.skills.gait.mdp.wtw_rewards import wtw_stance_velocity
from go2w_nav.terrain_free_loco.skills.gait.mdp.wtw_rewards import wtw_clearance
from go2w_nav.terrain_free_loco.skills.gait.mdp.wtw_rewards import wtw_raibert
from go2w_nav.terrain_free_loco.skills.gait.mdp.wtw_rewards import wtw_swing_wheel_velocity


@configclass
class Go2WGaitCommandsCfg:
    base_velocity = WTWCommandCfg()


@configclass
class Go2WGaitObservationsCfg(Go2WObservationsCfg):

    @configclass
    class PolicyCfg(Go2WObservationsCfg.PolicyCfg):
        velocity_commands = ObsTerm(func=wtw_commands)
        gait_clock = ObsTerm(func=wtw_clocks)

    @configclass
    class CriticCfg(Go2WObservationsCfg.CriticCfg):
        velocity_commands = ObsTerm(func=wtw_commands)
        gait_clock = ObsTerm(func=wtw_clocks)

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class Go2WGaitRewardsCfg(Go2WRewardsCfg):
    stand_still = RewTerm(
        func=wtw_stand_still,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_.*", ".*_thigh_.*", ".*_calf_.*"])},
    )
    hip_default = RewTerm(
        func=wtw_joint_deviation_l1,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_.*"])},
    )
    thigh_calf_default = None
    penalize_lin_vel_xy = None
    stay_alive = None
    base_height = RewTerm(func=wtw_height, weight=-50.0)
    lin_vel_z = RewTerm(func=lin_vel_z_l2, weight=-0.02)
    ang_vel_xy = RewTerm(func=ang_vel_xy_l2, weight=-0.001)
    orientation = RewTerm(func=flat_orientation_l2, weight=-5.0)
    tracking_contacts_shaped_force = RewTerm(func=wtw_swing_force, weight=-4.0)
    tracking_contacts_shaped_vel = RewTerm(func=wtw_stance_velocity, weight=-4.0)
    feet_clearance_cmd_linear = RewTerm(func=wtw_clearance, weight=-30.0)
    raibert_heuristic = RewTerm(func=wtw_raibert, weight=-10.0)
    swing_wheel_velocity = RewTerm(func=wtw_swing_wheel_velocity, weight=-0.002)


@configclass
class Go2WGaitEnvCfg(Go2WFlatEnvCfg):
    commands: Go2WGaitCommandsCfg = Go2WGaitCommandsCfg()
    observations: Go2WGaitObservationsCfg = Go2WGaitObservationsCfg()
    rewards: Go2WGaitRewardsCfg = Go2WGaitRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 20.0
        self.curriculum.lin_vel_cmd = None
        self.curriculum.ang_vel_cmd = None
