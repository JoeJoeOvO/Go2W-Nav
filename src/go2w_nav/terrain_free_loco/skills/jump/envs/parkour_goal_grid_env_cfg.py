from __future__ import annotations

from isaaclab.utils import configclass
from go2w_nav.terrain_free_loco.skills.jump.mdp.parkour_reference import GOAL_GRID_BANK_PATH
from go2w_nav.terrain_free_loco.skills.jump.envs.parkour_env_cfg import Go2WParkourFixedTargetTunedEnvCfg


@configclass
class Go2WParkourGoalGridEnvCfg(Go2WParkourFixedTargetTunedEnvCfg):
    training_stage: str = "goal_grid_single_stage"
    reference_bank_path: str = str(GOAL_GRID_BANK_PATH)
    required_reference_bank_version: int = 2

    def __post_init__(self):
        super().__post_init__()
        self.events.reset_base.params["resample_flat_motion"] = True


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
        self.commands.parkour.debug_vis = True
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
