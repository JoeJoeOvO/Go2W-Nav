from __future__ import annotations

import math
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sensors import RayCasterCfg
from isaaclab.sensors import patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import randomize_rigid_body_material
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import randomize_rigid_body_mass
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import randomize_joint_parameters
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import randomize_actuator_gains
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import apply_external_force_torque
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import reset_root_state_uniform
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import reset_joints_by_scale
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import UniformVelocityCommandCfg
from go2w_nav.common.skill_components.mdp.command.velocity_command import UniformVelocityCommandYawFrame
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import base_ang_vel
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import projected_gravity
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import generated_commands
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import joint_pos_rel
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import joint_vel_rel
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import last_action
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import base_lin_vel
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import joint_pos
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import joint_vel
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import joint_effort
from go2w_nav.common.skill_components.mdp.observations import joint_acc
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import height_scan
from go2w_nav.common.skill_components.mdp.observations import terrain_height_stats
from go2w_nav.terrain_free_loco.skills.climb.mdp.rewards import track_lin_vel_xy_exp
from go2w_nav.terrain_free_loco.skills.climb.mdp.rewards import track_ang_vel_z_exp
from go2w_nav.terrain_free_loco.skills.climb.mdp.rewards import base_height_tolerance
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import lin_vel_z_l2
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import ang_vel_xy_l2
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import flat_orientation_l2
from go2w_nav.terrain_free_loco.skills.climb.mdp.rewards import stand_still
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import joint_vel_l2
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import joint_acc_l2
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import joint_torques_l2
from go2w_nav.terrain_free_loco.skills.climb.mdp.rewards import dof_power_l1
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import action_rate_l2
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import undesired_contacts
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import time_out
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import illegal_contact
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import bad_orientation
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import terrain_levels_vel


@configclass
class LocomotionSceneCfg(InteractiveSceneCfg):
    """Base configuration for the terrain scene with a legged robot.

    Subclasses should override the `robot` attribute with the specific robot configuration.
    """

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        terrain_generator=None,
        max_init_terrain_level=10,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    robot: ArticulationCfg = None
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class LocomotionEventCfg:
    """Base configuration for events."""

    physics_material = EventTerm(
        func=randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.5, 1.25),
            "dynamic_friction_range": (0.5, 1.25),
            "restitution_range": (0.0, 0.15),
            "num_buckets": 64,
        },
    )
    add_base_mass = EventTerm(
        func=randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (-1.0, 3.0),
            "operation": "add",
        },
    )
    randomize_joint_friction = EventTerm(
        func=randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "friction_distribution_params": (0.5, 1.5),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    randomize_actuator_gains = EventTerm(
        func=randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    base_external_force_torque = EventTerm(
        func=apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "force_range": (-5.0, 5.0),
            "torque_range": (-2.0, 2.0),
        },
    )
    reset_base = EventTerm(
        func=reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )
    reset_robot_joints = EventTerm(
        func=reset_joints_by_scale, mode="reset", params={"position_range": (0.8, 1.2), "velocity_range": (-1.0, 1.0)}
    )


@configclass
class LocomotionCommandsCfg:
    """Base command specifications for the MDP."""

    base_velocity = UniformVelocityCommandCfg(
        asset_name="robot",
        class_type=UniformVelocityCommandYawFrame,
        resampling_time_range=(5.0, 10.0),
        rel_standing_envs=0.2,
        rel_heading_envs=0.8,
        heading_command=True,
        heading_control_stiffness=2.0,
        debug_vis=True,
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.5, 1.5), lin_vel_y=(-0.1, 0.1), ang_vel_z=(-1.5, 1.5), heading=(-math.pi, math.pi)
        ),
    )


@configclass
class LocomotionObservationsCfg:
    """Base observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        base_ang_vel = ObsTerm(func=base_ang_vel, scale=0.2, clip=(-100, 100), noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=projected_gravity, clip=(-100, 100), noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=generated_commands, clip=(-100, 100), params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=joint_pos_rel, clip=(-100, 100), noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=joint_vel_rel, scale=0.05, clip=(-100, 100), noise=Unoise(n_min=-1.5, n_max=1.5))
        last_action = ObsTerm(func=last_action, clip=(-100, 100))

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Observations for critic group."""

        base_lin_vel = ObsTerm(func=base_lin_vel, clip=(-100, 100))
        base_ang_vel = ObsTerm(func=base_ang_vel, scale=0.2, clip=(-100, 100))
        projected_gravity = ObsTerm(func=projected_gravity, clip=(-100, 100))
        velocity_commands = ObsTerm(func=generated_commands, clip=(-100, 100), params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=joint_pos, clip=(-100, 100))
        joint_vel = ObsTerm(func=joint_vel, scale=0.05, clip=(-100, 100))
        last_action = ObsTerm(func=last_action, clip=(-100, 100))
        joint_effort = ObsTerm(func=joint_effort, scale=0.01, clip=(-100, 100))
        joint_acc = ObsTerm(func=joint_acc, scale=0.01, clip=(-100, 100))
        height_scanner = ObsTerm(
            func=height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner")}, clip=(-1.0, 1.0)
        )
        terrain_height_stats = ObsTerm(
            func=terrain_height_stats,
            clip=(-1.0, 1.0),
            params={"sensor_cfg": SceneEntityCfg("height_scanner"), "offset": 0.5},
        )

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class LocomotionRewardsCfg:
    """Base reward terms for the MDP — only velocity tracking (shared by all envs).

    Robot-specific rewards (survival, orientation, regularization, etc.)
    are defined in subclasses (Go2WRewardsCfg, Go2WRoughRewardsCfg).
    """

    track_lin_vel_xy = RewTerm(
        func=track_lin_vel_xy_exp, weight=2.0, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    track_ang_vel_z = RewTerm(
        func=track_ang_vel_z_exp, weight=1.0, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    base_height = RewTerm(
        func=base_height_tolerance,
        weight=-5.0,
        params={"target_height": 0.42, "tolerance": 0.01, "sensor_cfg": SceneEntityCfg("height_scanner")},
    )
    lin_vel_z = RewTerm(func=lin_vel_z_l2, weight=-1.0)
    ang_vel_xy = RewTerm(func=ang_vel_xy_l2, weight=-0.05)
    orientation = RewTerm(func=flat_orientation_l2, weight=-0.5)
    stand_still = RewTerm(
        func=stand_still,
        weight=-0.5,
        params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    dof_vel = RewTerm(
        func=joint_vel_l2, weight=-1e-07, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])}
    )
    dof_acc = RewTerm(
        func=joint_acc_l2, weight=-1e-07, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])}
    )
    torques = RewTerm(
        func=joint_torques_l2, weight=-0.0005, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])}
    )
    dof_power_l1 = RewTerm(
        func=dof_power_l1, weight=-2e-05, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])}
    )
    action_rate = RewTerm(func=action_rate_l2, weight=-0.01)
    collision = RewTerm(
        func=undesired_contacts,
        weight=-1.0,
        params={"threshold": 1.0, "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base"])},
    )


@configclass
class LocomotionTerminationsCfg:
    """Base termination terms for the MDP."""

    time_out = DoneTerm(func=time_out, time_out=True)
    base_contact = DoneTerm(
        func=illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"), "threshold": 1.0},
    )
    bad_orientation = DoneTerm(func=bad_orientation, params={"limit_angle": 1.0})


@configclass
class LocomotionCurriculumCfg:
    """Base curriculum terms for the MDP."""

    terrain_levels = CurrTerm(func=terrain_levels_vel)


@configclass
class LocomotionEnvCfg(ManagerBasedRLEnvCfg):
    """Base configuration for the locomotion velocity-tracking environment.

    Subclasses should set the `scene` attribute with the specific robot configuration.
    """

    scene: LocomotionSceneCfg = None
    observations: LocomotionObservationsCfg = LocomotionObservationsCfg()
    commands: LocomotionCommandsCfg = LocomotionCommandsCfg()
    rewards: LocomotionRewardsCfg = LocomotionRewardsCfg()
    terminations: LocomotionTerminationsCfg = LocomotionTerminationsCfg()
    events: LocomotionEventCfg = LocomotionEventCfg()
    curriculum: LocomotionCurriculumCfg = LocomotionCurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = True
        elif self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.curriculum = False
