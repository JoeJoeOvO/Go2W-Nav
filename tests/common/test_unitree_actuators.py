"""Regression tests for UnitreeActuator migration across all Go2W-Nav tasks."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def _import_isaaclab_actuators():
    pytest.importorskip("omni.log")
    from go2w_nav.common.skill_components.unitree_actuators import (
        UnitreeActuator,
        UnitreeActuatorCfg,
    )

    return UnitreeActuator, UnitreeActuatorCfg


def test_no_implicit_actuator_remains_in_source():
    src_root = Path(__file__).resolve().parents[2] / "src"
    hits = [
        str(p.relative_to(src_root))
        for p in src_root.rglob("*.py")
        if "ImplicitActuator" in p.read_text(encoding="utf-8")
    ]
    assert hits == [], f"Unexpected ImplicitActuator references remain in: {hits}"


def test_unitree_actuator_torque_speed_curve_and_friction():
    UnitreeActuator, UnitreeActuatorCfg = _import_isaaclab_actuators()
    from isaaclab.utils.types import ArticulationActions

    cfg = UnitreeActuatorCfg(
        joint_names_expr=[".*_calf_joint"],
        effort_limit_sim=35.0,
        velocity_limit_sim=20.0,
        X1=11.0,
        X2=20.0,
        Y1=31.5,
        Y2=35.0,
        stiffness=40.0,
        damping=1.0,
        armature=0.01,
        Fs=0.3,
        Fd=0.03,
        Va=0.01,
        min_delay=0,
        max_delay=0,
    )
    actuator = UnitreeActuator(
        cfg=cfg,
        joint_names=["FR_calf_joint"],
        joint_ids=[0],
        num_envs=4,
        device="cpu",
        stiffness=40.0,
        damping=1.0,
        effort_limit=35.0,
        velocity_limit=20.0,
    )
    # Four regimes:
    # 0: motoring below X1 (vel=+5, cmd pos=+10 -> large +effort) -> clipped to Y1=31.5, minus friction
    # 1: braking below X1 (vel=-5, cmd pos=+10 -> large +effort) -> clipped to Y2=35.0, minus friction
    # 2: motoring midway between X1=11 and X2=20 (vel=+15.5) -> clipped to 0.5*Y1=15.75, minus friction
    # 3: motoring at/beyond X2=20 (vel=+20.0) -> clipped to 0.0, minus friction
    joint_pos = torch.zeros((4, 1))
    joint_vel = torch.tensor([[5.0], [-5.0], [15.5], [20.0]])
    action = ArticulationActions(
        joint_positions=torch.full((4, 1), 10.0),
        joint_velocities=torch.zeros((4, 1)),
        joint_efforts=torch.zeros((4, 1)),
    )
    out = actuator.compute(action, joint_pos, joint_vel)
    assert out.joint_positions is None
    assert out.joint_velocities is None
    assert out.joint_efforts is not None

    friction = 0.3 * torch.tanh(joint_vel / 0.01) + 0.03 * joint_vel
    expected = torch.tensor([[31.5], [35.0], [15.75], [0.0]]) - friction
    torch.testing.assert_close(out.joint_efforts, expected, atol=1e-5, rtol=1e-5)


def test_align_actuators_delay_synchronizes_all_groups():
    from go2w_nav.common.skill_components.mdp.events import align_actuators_delay

    def _buf(lags):
        return SimpleNamespace(time_lags=torch.tensor(lags, dtype=torch.long))

    act_a = SimpleNamespace(
        positions_delay_buffer=_buf([1, 2, 3, 4]),
        velocities_delay_buffer=_buf([1, 2, 3, 4]),
        efforts_delay_buffer=_buf([1, 2, 3, 4]),
    )
    act_b = SimpleNamespace(
        positions_delay_buffer=_buf([4, 4, 1, 1]),
        velocities_delay_buffer=_buf([4, 4, 1, 1]),
        efforts_delay_buffer=_buf([4, 4, 1, 1]),
    )
    act_c = SimpleNamespace(
        positions_delay_buffer=_buf([2, 1, 4, 2]),
        velocities_delay_buffer=_buf([2, 1, 4, 2]),
        efforts_delay_buffer=_buf([2, 1, 4, 2]),
    )
    env = SimpleNamespace(scene={"robot": SimpleNamespace(actuators={"a": act_a, "b": act_b, "c": act_c})})
    env_ids = torch.tensor([0, 2], dtype=torch.long)

    align_actuators_delay(env, env_ids)

    for act in (act_b, act_c):
        for buf in (act.positions_delay_buffer, act.velocities_delay_buffer, act.efforts_delay_buffer):
            assert torch.equal(buf.time_lags[env_ids], torch.tensor([1, 3]))
    # Non-reset environments remain untouched.
    assert act_b.positions_delay_buffer.time_lags[1].item() == 4
    assert act_c.positions_delay_buffer.time_lags[3].item() == 2


def test_robot_cfg_uses_unified_real_unitree_actuators_and_friction():
    _, UnitreeActuatorCfg = _import_isaaclab_actuators()
    from go2w_nav.common.skill_components.envs.base_velocity import (
        LocomotionEventCfg as CommonEventCfg,
    )
    from go2w_nav.common.skill_components.envs.base_velocity import (
        LocomotionSceneCfg as CommonSceneCfg,
    )
    from go2w_nav.common.skill_components.robot import GO2W_CFG as COMMON_CFG
    from go2w_nav.terrain_free_loco.skills.climb.envs.base_velocity import (
        LocomotionEventCfg as ClimbEventCfg,
    )
    from go2w_nav.terrain_free_loco.skills.climb.envs.base_velocity import (
        LocomotionSceneCfg as ClimbSceneCfg,
    )
    from go2w_nav.terrain_free_loco.skills.jump.robot import GO2W_CFG as JUMP_CFG

    assert JUMP_CFG is COMMON_CFG
    expected_groups = {
        "legs_hip_thigh": (23.5, 30.0, 15.0, 30.0, 21.0, 23.5, 40.0, 1.0, 0.2, 0.02),
        "legs_calf": (35.0, 20.0, 11.0, 20.0, 31.5, 35.0, 40.0, 1.0, 0.3, 0.03),
        "wheels": (23.5, 30.0, 15.0, 30.0, 18.0, 23.5, 0.0, 0.5, 0.1, 0.01),
    }
    assert set(COMMON_CFG.actuators.keys()) == set(expected_groups.keys())
    for name, (eff, vel, x1, x2, y1, y2, kp, kd, fs, fd) in expected_groups.items():
        act = COMMON_CFG.actuators[name]
        assert isinstance(act, UnitreeActuatorCfg)
        assert act.effort_limit_sim == eff
        assert act.velocity_limit_sim == vel
        assert act.X1 == x1 and act.X2 == x2
        assert act.Y1 == y1 and act.Y2 == y2
        assert act.stiffness == kp and act.damping == kd
        assert act.armature == 0.01
        assert act.Fs == fs and act.Fd == fd and act.Va == 0.01
        assert act.min_delay == 1 and act.max_delay == 4

    for scene_cls, event_cls in ((CommonSceneCfg, CommonEventCfg), (ClimbSceneCfg, ClimbEventCfg)):
        pm = scene_cls().terrain.physics_material
        assert pm.friction_combine_mode == "multiply"
        assert pm.static_friction == pm.dynamic_friction == 0.8
        ev = event_cls().physics_material.params
        assert ev["static_friction_range"] == (0.5, 1.25)
        assert ev["dynamic_friction_range"] == (0.5, 1.25)


def test_jump_cfg_hides_goal_before_active_and_enforces_default_posture():
    _import_isaaclab_actuators()
    from go2w_nav.terrain_free_loco.tasks import configs

    cfg, agent = configs("Go2W-Nav-Jump-v0", play=False)
    assert cfg.commands.parkour.body_velocity_mode is True
    assert cfg.commands.parkour.hide_goal_before_active is True
    assert cfg.commands.parkour.rolling_exit_duration == 2.0
    assert cfg.commands.parkour.rolling_exit_stop_prob == 0.35
    assert cfg.commands.parkour.early_rolling_exit_on_stable is True
    assert cfg.commands.parkour.locomotion_wz_range == (-0.6, 0.6)
    assert cfg.commands.parkour.adaptive_flat_sampling is True
    play_cfg, _ = configs("Go2W-Nav-Jump-v0", play=True)
    assert play_cfg.commands.parkour.adaptive_flat_sampling is False
    assert play_cfg.events.physics_material is None
    assert play_cfg.events.align_actuators_delay is not None
    assert play_cfg.events.randomize_actuator_gains is not None
    assert play_cfg.events.randomize_joint_friction is not None
    for act in play_cfg.scene.robot.actuators.values():
        assert act.min_delay == 1 and act.max_delay == 4
    assert cfg.commands.parkour.latch_stable_success is True
    assert cfg.scene.terrain.locomotion_tile_size == (28.0, 28.0)
    assert cfg.scene.terrain.obstacle_repeat == 1
    assert cfg.events.reset_base.params["ground_reference_pose"] is False
    assert cfg.events.reset_base.params["resample_flat_motion"] is True
    assert cfg.events.randomize_joint_default_pos is not None
    assert cfg.events.randomize_joint_armature is not None
    assert cfg.events.randomize_actuator_effort is not None
    assert cfg.events.wheel_resistance is not None
    assert cfg.events.push_robot_stochastic is not None
    assert cfg.rewards.hip_default.weight == -3.0
    assert cfg.rewards.thigh_calf_default.params["kind"] == "inactive_default_thigh_calf"
    assert cfg.rewards.thigh_calf_default.weight == -1.0
    assert cfg.rewards.leg_symmetry.params["kind"] == "inactive_leg_symmetry"
    assert cfg.rewards.leg_symmetry.weight == -1.0
    assert cfg.rewards.approach_joint_position.params["kind"] == "inactive_default_joint_pos"
    assert cfg.rewards.stand_still.params["kind"] == "locomotion_stand_still"
    assert cfg.rewards.inactive_wheel_airborne.weight == -1.5
    assert cfg.rewards.inactive_leg_vel.weight == -0.05
    assert cfg.rewards.inactive_leg_action_rate.weight == -0.2
    assert cfg.commands.parkour.phase_in_jump_flag is False
    assert cfg.commands.parkour.immediate_touchdown_pose_relax is True
    assert cfg.commands.parkour.level_four_wheel_landing is True
    assert cfg.commands.parkour.imitation_min_scale == 0.35
    assert cfg.rewards.reference_attitude.weight == -16.0
    assert cfg.rewards.reference_angular_velocity.weight == -3.0
    assert cfg.rewards.straight_jump_leg_symmetry.weight == -1.2
    assert cfg.rewards.four_wheel_coplanar.weight == -180.0
    assert cfg.rewards.four_wheel_touchdown.weight == 12.0
    assert cfg.rewards.partial_wheel_contact.weight == -10.0
    assert cfg.rewards.ballistic_apex.weight == 18.0
    assert cfg.rewards.ballistic_landing.weight == 28.0
    assert cfg.rewards.wheel_landing_match.weight == 4.0
    assert cfg.rewards.foot_hurdle_clearance.weight == -120.0
    assert cfg.rewards.prelanding_level.weight == -14.0
    assert agent.algorithm.symmetry_cfg is not None
    assert agent.algorithm.symmetry_cfg["mirror_loss_coef"] == 0.5
    assert cfg.rewards.soft_vel_margin.weight == -0.5
    assert cfg.rewards.soft_torque_margin.weight == -0.15
    assert cfg.rewards.contact_impact.weight == -2.5e-3
    assert cfg.rewards.action_rate.weight == -0.30
    assert cfg.rewards.action_smoothness.weight == -0.08
    assert cfg.rewards.torques.weight == -1.5e-3
    assert cfg.episode_length_s == 12.0
    assert agent.max_iterations == 6000
    assert agent.policy.noise_std_type == "log"
    assert agent.algorithm.entropy_coef == 0.002


def test_climb_cfg_retains_mixed_rough_locomotion_with_reg2x_and_unitree_actuators():
    import math
    from types import SimpleNamespace

    import torch

    _, UnitreeActuatorCfg = _import_isaaclab_actuators()
    from go2w_nav.terrain_free_loco.skills.climb.envs.high_platform_env_cfg import (
        HighPlatformMixedVelocityCommand,
        high_platform_env_mask,
        reset_mixed_platform_root,
    )
    from go2w_nav.terrain_free_loco.tasks import configs

    cfg, agent = configs("Go2W-Nav-Climb-v0", play=False)
    tgen = cfg.scene.terrain.terrain_generator
    assert tgen.num_rows == 36 and tgen.num_cols == 40
    assert tgen.curriculum is True
    assert "high_platform" in tgen.sub_terrains
    weights = [sub.proportion for sub in tgen.sub_terrains.values()]
    assert math.isclose(tgen.sub_terrains["high_platform"].proportion / sum(weights), 0.25, rel_tol=1e-6)

    fake_env = SimpleNamespace(
        num_envs=40,
        device="cpu",
        scene=SimpleNamespace(
            terrain=SimpleNamespace(
                cfg=cfg.scene.terrain,
                terrain_types=torch.arange(40, dtype=torch.long),
            )
        ),
    )
    mask = high_platform_env_mask(fake_env)
    assert int(mask.sum().item()) == 10
    assert int((~mask).sum().item()) == 30

    assert cfg.episode_length_s == 20.0
    assert cfg.scene.robot.spawn.articulation_props.enabled_self_collisions is True
    for act in cfg.scene.robot.actuators.values():
        assert isinstance(act, UnitreeActuatorCfg)
        assert (act.min_delay, act.max_delay) == (1, 4)

    cmd = cfg.commands.base_velocity
    assert cmd.class_type is HighPlatformMixedVelocityCommand
    assert cmd.rel_standing_envs == 0.25
    assert cmd.ranges.lin_vel_x == (-1.5, 1.5)
    assert cmd.ranges.lin_vel_y == (-0.4, 0.4)
    assert cmd.ranges.ang_vel_z == (-1.0, 1.0)
    assert cmd.platform_command.ranges.lin_vel_x == (0.5, 1.0)
    assert cmd.platform_command.ranges.lin_vel_y == (0.0, 0.0)
    assert cmd.platform_command.ranges.heading == (0.0, 0.0)
    assert cfg.events.reset_base.func is reset_mixed_platform_root
    assert cfg.events.reset_base.params["pose_range"]["yaw"] == (-3.14, 3.14)

    assert cfg.rewards.torques.weight == -1.0e-3
    assert cfg.rewards.action_rate.weight == -0.02
    assert cfg.rewards.action_smoothness.weight == -0.004
    assert cfg.rewards.feet_stumble.weight == -0.1
    assert not hasattr(cfg.rewards, "wheel_overlift")
    assert cfg.rewards.calf_joint_pos_penalty.params["high_terrain_penalty_scale"] == 0.1
    assert "platform_uniform_level_prob" not in cfg.events.reset_base.params
    assert agent.max_iterations == 5000

    play_cfg, _ = configs("Go2W-Nav-Climb-v0", play=True)
    assert "high_platform_sequence" in play_cfg.scene.terrain.terrain_generator.sub_terrains
    assert play_cfg.commands.base_velocity.class_type is not HighPlatformMixedVelocityCommand


@pytest.mark.parametrize("task", ["Gait", "Climb", "Jump", "Climb-Pretrain"])
def test_skill_contact_friction_in_train_and_play(task):
    _import_isaaclab_actuators()
    from go2w_nav.terrain_free_loco.tasks import configs

    for play in (False, True):
        cfg, _ = configs(f"Go2W-Nav-{task}-v0", play=play)
        for material in (cfg.scene.terrain.physics_material, cfg.sim.physics_material):
            assert material.static_friction == material.dynamic_friction == 0.8
            assert material.friction_combine_mode == "multiply"
        if play:
            assert cfg.events.physics_material is None
        else:
            params = cfg.events.physics_material.params
            assert params["static_friction_range"] == params["dynamic_friction_range"] == (0.5, 1.25)


@pytest.mark.parametrize("num_envs, curriculum", [(36, True), (9, False), (1, False)])
def test_planner_randomizes_contact_friction_in_train_and_play(num_envs, curriculum):
    _import_isaaclab_actuators()
    from go2w_nav.planner.config import PlannerConfig
    from go2w_nav.tasks.environment import NavigationEnv

    config = PlannerConfig(num_envs=num_envs, curriculum=curriculum, single_robot_playback=num_envs == 1)
    planner = NavigationEnv._env_cfg(config, "cuda:0")
    for material in (planner.scene.terrain.physics_material, planner.sim.physics_material):
        assert material.static_friction == material.dynamic_friction == 0.8
        assert material.friction_combine_mode == "multiply"
    event = planner.events.physics_material
    assert event.mode == "startup"
    assert event.params["static_friction_range"] == event.params["dynamic_friction_range"] == (0.5, 1.25)
