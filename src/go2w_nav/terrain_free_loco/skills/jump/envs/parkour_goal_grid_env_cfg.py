"""Real-ready Goal-Grid Go2W Jump task: SE(2) locomotion, early rolling exit, hardware regularization & DR."""

from __future__ import annotations

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from go2w_nav.common.skill_components.mdp.real_events import (
    apply_external_force_torque_stochastic,
    randomize_joint_armature,
    randomize_joint_default_pos,
    randomize_unitree_effort_limits,
    wheel_resistance_xy,
)
from go2w_nav.terrain_free_loco.skills.jump.envs.parkour_env_cfg import (
    Go2WParkourCommandsCfg,
    Go2WParkourEventsCfg,
    Go2WParkourFixedTargetTunedEnvCfg,
    Go2WParkourRewardsCfg,
    Go2WParkourSceneCfg,
    reward,
)
from go2w_nav.terrain_free_loco.skills.jump.mdp.parkour_reference import GOAL_GRID_BANK_PATH


@configclass
class Go2WParkourGoalGridSceneCfg(Go2WParkourSceneCfg):
    """Square 28 m locomotion arenas paired with goal-grid parkour tiles."""

    def __post_init__(self):
        super().__post_init__()
        self.terrain.locomotion_slots = 3
        self.terrain.locomotion_tile_size = (28.0, 28.0)
        self.terrain.obstacle_repeat = 2


@configclass
class Go2WParkourGoalGridCommandsCfg(Go2WParkourCommandsCfg):
    """Body-frame SE(2) locomotion + hidden-before-active Goal-Grid jump with early stable rolling exit."""

    parkour = Go2WParkourCommandsCfg().parkour.replace(
        body_velocity_mode=True,
        hide_goal_before_active=True,
        landing_command_mode="fixed",
        forward_speed_range=(0.2, 1.5),
        speed_endpoint_probability=0.30,
        locomotion_slots=3,
        locomotion_vx_range=(-1.0, 1.5),
        locomotion_vy_range=(-0.3, 0.3),
        locomotion_wz_range=(-0.6, 0.6),
        locomotion_standing_prob=0.20,
        locomotion_resample_time_range=(2.0, 4.0),
        locomotion_boundary_xy=13.0,
        approach_heading_stiffness=2.0,
        approach_wz_limit=1.0,
        approach_timeout=6.0,
        rolling_exit_duration=2.0,
        rolling_exit_stop_prob=0.35,
        approach_velocity_std=0.25,
        approach_speed_error_floor=0.5,
        reference_xy_feedback_gain=2.0,
        reference_xy_feedback_limit=0.75,
        trigger_speed_tolerance=0.40,
        trigger_height_tolerance=0.08,
        trigger_vz_limit=0.35,
        trigger_y_tolerance=0.20,
        latch_stable_success=True,
        latched_stable_duration=0.25,
        early_rolling_exit_on_stable=True,
        early_rolling_exit_delay_after_landing=0.30,
        phase_in_jump_flag=False,
        phase_horizon_s=1.10,
        imitation_anneal_start_steps=800 * 24,
        imitation_anneal_end_steps=3800 * 24,
        imitation_min_scale=0.35,
        immediate_touchdown_pose_relax=True,
        level_four_wheel_landing=True,
        adaptive_flat_sampling=True,
        adaptive_sampling_mix=0.5,
        adaptive_sampling_ema=0.01,
        adaptive_sampling_floor=0.05,
    )


@configclass
class Go2WParkourGoalGridEventsCfg(Go2WParkourEventsCfg):
    """Standing/heading starts paired with real-robot hardware and disturbance DR."""

    reset_base = EventTerm(
        func=Go2WParkourEventsCfg().reset_base.func,
        mode="reset",
        params={
            "reset_weights": (5 / 7, 1 / 7, 0.5 / 7, 0.25 / 7, 0.25 / 7),
            "locomotion_slots": 3,
            "ground_reference_pose": False,
            "resample_flat_motion": True,
            "locomotion_spawn_at_origin": True,
            "locomotion_yaw_range": (-math.pi, math.pi),
            "approach_yaw_range": (-0.20, 0.20),
        },
    )
    randomize_joint_default_pos = EventTerm(
        func=randomize_joint_default_pos,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"]),
            "pos_distribution_params": (-0.02, 0.02),
            "operation": "add",
        },
    )
    randomize_joint_armature = EventTerm(
        func=randomize_joint_armature,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "armature_distribution_params": (0.7, 1.3),
            "operation": "scale",
        },
    )
    randomize_actuator_effort = EventTerm(
        func=randomize_unitree_effort_limits,
        mode="startup",
        params={"scale_range": (0.85, 1.05)},
    )
    wheel_resistance = EventTerm(
        func=wheel_resistance_xy,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        params={
            "resample_probability": 0.01,
            "linear_res_coef_range": (0.0, 1.5),
            "quadratic_res_coef_range": (0.0, 0.15),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
        },
    )
    push_robot_stochastic = EventTerm(
        func=apply_external_force_torque_stochastic,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "force_range": {"x": (-25.0, 25.0), "y": (-25.0, 25.0), "z": (-15.0, 15.0)},
            "torque_range": {"x": (-3.0, 3.0), "y": (-3.0, 3.0), "z": (-3.0, 3.0)},
            "probability": 0.005,
        },
    )


@configclass
class Go2WParkourGoalGridRewardsCfg(Go2WParkourRewardsCfg):
    """Omnidirectional SE(2) tracking + hardware smoothness, margin, and landing impact regularization."""

    track_lin_vel_xy = reward("approach_velocity", 20.0)
    approach_speed_error = reward("approach_speed_error", -10.0)
    track_ang_vel_z = reward("approach_yaw", 8.0)
    locomotion_ang_vel_error = reward("locomotion_ang_vel_error", -4.0)
    stand_still = reward("locomotion_stand_still", -2.0)
    approach_joint_position = reward("inactive_default_joint_pos", 8.0)
    orientation = reward("inactive_orientation", -2.0)
    ang_vel_xy = reward("inactive_angular_velocity", -0.2)
    thigh_calf_default = reward("inactive_default_thigh_calf", -1.0)
    hip_default = reward("inactive_hip", -3.0)
    leg_symmetry = reward("inactive_leg_symmetry", -1.0)
    inactive_wheel_airborne = reward("inactive_wheel_airborne", -1.5)
    inactive_leg_vel = reward("inactive_leg_vel", -0.05)
    inactive_leg_action_rate = reward("inactive_leg_action_rate", -0.2)

    reference_attitude = reward("attitude", -16.0)
    reference_angular_velocity = reward("angular_velocity", -3.0)
    straight_jump_leg_symmetry = reward("active_straight_leg_symmetry", -1.2)
    active_roll_yaw_rate = reward("active_roll_yaw_rate", -1.5)
    prelanding_level = reward("prelanding_level", -14.0)
    four_wheel_coplanar = reward("four_wheel_coplanar", -180.0)
    four_wheel_touchdown = reward("four_wheel_touchdown", 12.0)
    partial_wheel_contact = reward("partial_wheel_contact", -10.0)

    ballistic_apex = reward("ballistic_apex", 18.0)
    ballistic_landing = reward("ballistic_landing", 28.0)
    foot_hurdle_clearance = reward("foot_hurdle_clearance", -120.0)

    jump_wheel_velocity = None
    phase_wheel_velocity = reward("phase_wheel_velocity", -0.003)
    wheel_landing_match = reward("wheel_landing_match", 4.0)

    torques = Go2WParkourRewardsCfg().torques.replace(weight=-1.5e-3)
    dof_acc = Go2WParkourRewardsCfg().dof_acc.replace(weight=-2.5e-7)
    action_rate = Go2WParkourRewardsCfg().action_rate.replace(weight=-0.30)
    action_smoothness = Go2WParkourRewardsCfg().action_smoothness.replace(weight=-0.08)
    landing_vertical_velocity = reward("landing_vz", -8.0)
    contact_impact = reward("contact_impact", -2.5e-3)
    soft_vel_margin = reward("soft_vel_margin", -0.5)
    soft_torque_margin = reward("soft_torque_margin", -0.15)


@configclass
class Go2WParkourGoalGridEnvCfg(Go2WParkourFixedTargetTunedEnvCfg):
    command_semantics_version: int = 4
    training_stage: str = "goal_grid_real_ready"
    reference_bank_path: str = str(GOAL_GRID_BANK_PATH)
    required_reference_bank_version: int = 2
    scene: Go2WParkourGoalGridSceneCfg = Go2WParkourGoalGridSceneCfg(num_envs=4096, env_spacing=32.0)
    commands: Go2WParkourGoalGridCommandsCfg = Go2WParkourGoalGridCommandsCfg()
    events: Go2WParkourGoalGridEventsCfg = Go2WParkourGoalGridEventsCfg()
    rewards: Go2WParkourGoalGridRewardsCfg = Go2WParkourGoalGridRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 12.0


@configclass
class Go2WParkourGoalGridPlayEnvCfg(Go2WParkourGoalGridEnvCfg):

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 40
        self.episode_length_s = 20.0
        self.events.reset_base.params["reference_probability"] = 0.0
        self.events.reset_base.params["resample_flat_motion"] = True
        self.events.reset_base.params["approach_start_x_range"] = (-1.2, -1.2)
        self.events.reset_base.params["approach_start_y_range"] = (0.0, 0.0)
        self.events.reset_base.params["approach_yaw_range"] = (0.0, 0.0)
        self.events.reset_base.params["locomotion_yaw_range"] = (0.0, 0.0)
        self.commands.parkour.debug_vis = True
        self.commands.parkour.adaptive_flat_sampling = False
        self.commands.parkour.fixed_jump_trigger = True
        self.commands.parkour.approach_timeout = 15.0
        self.commands.parkour.initial_position_x = -1.2
        self.viewer.eye = (0.0, -2.5, 0.8)
        self.viewer.lookat = (0.0, 0.0, 0.35)
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"
        self.viewer.env_index = 0
        self.observations.policy.enable_corruption = False
        self.observations.critic.enable_corruption = False
        for name in (
            "physics_material",
            "add_base_mass",
            "base_external_force_torque",
            "randomize_joint_default_pos",
            "randomize_joint_armature",
            "randomize_actuator_effort",
            "wheel_resistance",
            "push_robot_stochastic",
        ):
            setattr(self.events, name, None)
