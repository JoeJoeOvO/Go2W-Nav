from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from go2w_nav.terrain_free_loco.skills.jump.mdp.parkour_reference import BANK_PATH
from go2w_nav.common.skill_components.envs.base_velocity import LocomotionEventCfg
from go2w_nav.terrain_free_loco.skills.jump.terrains.parkour_bank import ParkourBankTerrainCfg
from go2w_nav.terrain_free_loco.skills.jump.envs.flat_env_cfg import Go2WFlatEnvCfg
from go2w_nav.terrain_free_loco.skills.jump.envs.flat_env_cfg import Go2WObservationsCfg
from go2w_nav.terrain_free_loco.skills.jump.envs.flat_env_cfg import Go2WRewardsCfg
from go2w_nav.terrain_free_loco.skills.jump.envs.flat_env_cfg import Go2WSceneCfg
from go2w_nav.common.skill_components.envs.base_velocity import LocomotionCommandsCfg
from go2w_nav.terrain_free_loco.skills.jump.envs.jump_env_cfg import Go2WJumpCurriculumCfg
from go2w_nav.terrain_free_loco.skills.jump.envs.jump_env_cfg import Go2WJumpTerminationsCfg
from go2w_nav.terrain_free_loco.skills.jump.mdp.parkour_jump import parkour_reward
from go2w_nav.terrain_free_loco.skills.jump.mdp.parkour_jump import ParkourJumpCommandCfg
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import generated_commands
from go2w_nav.terrain_free_loco.skills.jump.mdp.parkour_jump import parkour_critic_commands
from go2w_nav.terrain_free_loco.skills.jump.mdp.parkour_jump import parkour_phase
from go2w_nav.terrain_free_loco.skills.jump.mdp.parkour_jump import reset_parkour_state
from go2w_nav.terrain_free_loco.skills.jump.mdp.parkour_jump import parkour_failure_cost
from go2w_nav.terrain_free_loco.skills.jump.mdp.jump_rewards import jump_wheel_velocity_l2
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import action_rate_l2
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import joint_pos_limits
from go2w_nav.terrain_free_loco.skills.jump.mdp.parkour_jump import parkour_succeeded
from go2w_nav.terrain_free_loco.skills.jump.mdp.parkour_jump import parkour_deadline_failed
from go2w_nav.terrain_free_loco.skills.jump.mdp.parkour_jump import parkour_failed


def reward(kind, weight):
    return RewTerm(func=parkour_reward, weight=weight, params={"kind": kind})


@configclass
class Go2WParkourSceneCfg(Go2WSceneCfg):

    def __post_init__(self):
        super().__post_init__()
        physics_material = self.terrain.physics_material
        visual_material = self.terrain.visual_material
        self.terrain = ParkourBankTerrainCfg(
            prim_path="/World/ground",
            terrain_type="plane",
            collision_group=-1,
            physics_material=physics_material,
            visual_material=visual_material,
        )
        self.sky_light.spawn = sim_utils.DomeLightCfg(intensity=900.0)


@configclass
class Go2WParkourCommandsCfg(LocomotionCommandsCfg):
    base_velocity = None
    jump_command = None
    parkour = ParkourJumpCommandCfg(
        forward_speed_range=(0.2, 1.5),
        locomotion_slots=3,
        approach_timeout=6.0,
        rolling_exit_duration=2.0,
        landing_command_mode="fixed",
        hide_goal_before_active=True,
        latch_stable_success=True,
        latched_stable_duration=0.25,
        early_rolling_exit_on_stable=True,
        early_rolling_exit_delay_after_landing=0.30,
        speed_endpoint_probability=0.3,
        approach_velocity_std=0.25,
        approach_speed_error_floor=0.5,
        reference_xy_feedback_gain=2.0,
        reference_xy_feedback_limit=0.75,
    )

    def __post_init__(self):
        pass


@configclass
class Go2WParkourObservationsCfg(Go2WObservationsCfg):

    @configclass
    class PolicyCfg(Go2WObservationsCfg.PolicyCfg):
        velocity_commands = ObsTerm(func=generated_commands, params={"command_name": "parkour"})

    @configclass
    class CriticCfg(Go2WObservationsCfg.CriticCfg):
        velocity_commands = ObsTerm(func=parkour_critic_commands)
        jump_phase = ObsTerm(func=parkour_phase, clip=(0.0, 1.0))

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class Go2WParkourEventsCfg(LocomotionEventCfg):
    reset_base = EventTerm(
        func=reset_parkour_state,
        mode="reset",
        params={
            "reset_weights": (5 / 7, 1 / 7, 0.5 / 7, 0.25 / 7, 0.25 / 7),
            "locomotion_slots": 3,
            "ground_reference_pose": False,
        },
    )
    reset_robot_joints = None


@configclass
class Go2WParkourRewardsCfg(Go2WRewardsCfg):
    stay_alive = reward("alive", 5.0)
    task_success_bonus = reward("success", 1500.0)
    termination_penalty = RewTerm(func=parkour_failure_cost, weight=-1500.0)
    track_lin_vel_xy = reward("approach_velocity", 20.0)
    approach_speed_error = reward("approach_speed_error", -10.0)
    track_ang_vel_z = reward("approach_yaw", 1.0)
    base_height = reward("inactive_height", -30.0)
    lin_vel_z = reward("inactive_vz", -1.0)
    hip_default = reward("inactive_hip", -3.0)
    orientation = reward("inactive_orientation", -5.0)
    ang_vel_xy = reward("inactive_angular_velocity", -0.5)
    thigh_calf_default = reward("inactive_default_thigh_calf", -1.0)
    leg_symmetry = reward("inactive_leg_symmetry", -1.0)
    stand_still = None
    penalize_lin_vel_xy = None
    reference_joint_position = reward("joint_position", 80.0)
    reference_joint_velocity = reward("joint_velocity", 20.0)
    reference_base_position = reward("base_position", 20.0)
    reference_base_velocity = reward("base_velocity", 15.0)
    reference_attitude = reward("attitude", -5.0)
    reference_angular_velocity = reward("angular_velocity", -2.0)
    takeoff_upward_velocity = reward("upward_velocity", 100.0)
    reference_height_error = reward("height_error", -200.0)
    ascent_height_tanh = reward("height_tanh", 20.0)
    reference_contacts = reward("contacts", 5.0)
    all_wheels_airborne = reward("airborne", 10.0)
    landing_vertical_velocity = reward("landing_vz", -6.0)
    post_landing_leg_symmetry = reward("post_landing_leg_symmetry", -2.0)
    post_landing_default_pose = reward("post_landing_default_pose", -1.5)
    jump_wheel_velocity = RewTerm(
        func=jump_wheel_velocity_l2,
        weight=-0.002,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=["FR_foot_joint", "FL_foot_joint", "RR_foot_joint", "RL_foot_joint"],
                preserve_order=True,
            ),
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["FR_foot", "FL_foot", "RR_foot", "RL_foot"], preserve_order=True
            ),
            "contact_force_threshold": 1.0,
        },
    )
    action_rate = RewTerm(func=action_rate_l2, weight=-0.05)
    dof_pos_limits = RewTerm(
        func=joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"])},
    )
    approach_joint_position = reward("inactive_default_joint_pos", 10.0)
    landing_lead_error = reward("landing_lead_error", -60.0)
    recovery_position_error = reward("recovery_position_error", -80.0)
    landing_position_error = reward("landing_position_error", -5000.0)


@configclass
class Go2WParkourTerminationsCfg(Go2WJumpTerminationsCfg):
    task_succeeded = DoneTerm(func=parkour_succeeded)
    task_failed = DoneTerm(func=parkour_deadline_failed)
    missed_target_or_pit = DoneTerm(func=parkour_failed)


@configclass
class Go2WParkourFixedTargetTunedEnvCfg(Go2WFlatEnvCfg):
    """Retained single-stage recipe: rolling and seven measured TO jumps.

    Actor commands are [vx_yaw, vy_yaw, yaw_rate, jump, height, target_dx, target_dy].
    Height and landing XY are fixed TO-start-frame descriptors, not live error.
    The critic alone observes remaining displacement and the fixed-time phase.
    Approach/exit speeds vary; the measured TO timing and geometry never warp.
    """

    command_semantics_version: int = 3
    critic_command_semantics_version: int = 2
    training_stage: str = "fixed_target_single_stage_tuned"
    reward_recipe_version: int = 2
    reference_bank_path: str = str(BANK_PATH)
    scene: Go2WParkourSceneCfg = Go2WParkourSceneCfg(num_envs=4096, env_spacing=32.0)
    commands: Go2WParkourCommandsCfg = Go2WParkourCommandsCfg()
    observations: Go2WParkourObservationsCfg = Go2WParkourObservationsCfg()
    events: Go2WParkourEventsCfg = Go2WParkourEventsCfg()
    rewards: Go2WParkourRewardsCfg = Go2WParkourRewardsCfg()
    terminations: Go2WParkourTerminationsCfg = Go2WParkourTerminationsCfg()
    curriculum: Go2WJumpCurriculumCfg = Go2WJumpCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 12.0
        self.scene.terrain.reference_bank_path = self.reference_bank_path
        self.scene.terrain.locomotion_slots = self.commands.parkour.locomotion_slots
        props = self.scene.robot.spawn.articulation_props
        props.enabled_self_collisions = True
        props.solver_position_iteration_count = 8
        props.solver_velocity_iteration_count = 4
