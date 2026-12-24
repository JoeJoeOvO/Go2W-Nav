"""Regression tests for per-terrain settings and pre-refactor checkpoints."""

import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from go2w_nav.algorithms.hybrid_ppo.config import DEFAULTS, apply_ppo
from go2w_nav.planner import config
from go2w_nav.planner.config import TERRAINS, PlannerConfig, resolve_run
from go2w_nav.tasks.navigation.curriculum import curriculum
from go2w_nav.tasks.navigation.gates import Course
from go2w_nav.tasks.terrains import generate


@pytest.mark.parametrize("terrain", TERRAINS)
def test_original_checkpoint_preserves_geometry_and_other_defaults(terrain):
    cfg = asdict(PlannerConfig(terrain=terrain))
    del cfg["geometry"], cfg["course"], cfg["randomize_navigation"], cfg["legacy_skill_commands"]
    del cfg["reward"]["pit_contact"], cfg["reward"]["pit_wall"]
    original = {"config": cfg, "ppo": DEFAULTS}
    settings, ppo = resolve_run(terrain, None, None)
    frozen, old_ppo = resolve_run(None, None, original)
    current = PlannerConfig.from_mapping(settings)
    current.validate()
    legacy = PlannerConfig.from_mapping(frozen)
    legacy.validate()
    if terrain in ("hf_pyramid_slope", "hf_pyramid_slope_inv", "gap", "high_platform", "low_pass"):
        assert legacy.geometry == {
            "gap": {"widths": [0.4, 0.4, 0.45, 0.5, 0.55, 0.6], "depth": 1.0},
            "high_platform": {"heights": [0.2, 0.25, 0.3, 0.4, 0.5, 0.6]},
            "low_pass": {"clearance": 0.65, "decrement": 0.05},
        }.get(terrain, {"rise": 0.12, "increment": 0.056})
        assert current.geometry != legacy.geometry
        current.geometry = legacy.geometry
    assert legacy.course.goal_radii is None
    assert current.randomize_navigation and not current.legacy_skill_commands
    assert not legacy.randomize_navigation and legacy.legacy_skill_commands
    current.randomize_navigation = False
    current.legacy_skill_commands = True
    assert current.course.goal_radii == [0.8, 0.65, 0.5, 0.4, 0.3, 0.2]
    assert current.course.navigation_version == 3 and legacy.course.navigation_version == 1
    current.course.navigation_version = 1
    assert current.course.final_stop_speed == 0.2 and legacy.course.final_stop_speed is None
    assert current.course.strict_finish and not legacy.course.strict_finish
    assert not current.course.terminate_pit_contacts and legacy.course.terminate_pit_contacts
    assert current.reward.pit_contact == 0.05 and legacy.reward.pit_contact == 0.0
    assert current.reward.pit_wall == legacy.reward.pit_wall == 0.0
    current.reward.pit_contact = 0.0
    current.course.terminate_pit_contacts = True
    current.course.strict_finish = False
    current.course.final_stop_speed = None
    current.course.goal_radii = None
    assert (
        current.reward.power == 0.2
        and current.reward.angular_pitch == 0.005
        and current.reward.impact_threshold == 1.5
        and current.reward.leg_vel == 0.0
        and current.reward.base_collision == 0.0
        and current.reward.leg_collision == 0.0
        and current.reward.time == 0.2
    )
    assert current == legacy
    assert ppo == old_ppo == DEFAULTS
    assert "geometry" not in original["config"]


@pytest.mark.parametrize("angles", [[5] * 5, [90] * 6, [-5] * 6, [float("nan")] * 6])
def test_invalid_slope_angles(angles):
    with pytest.raises(ValueError, match="angles_deg"):
        PlannerConfig(terrain="hf_pyramid_slope", geometry={"angles_deg": angles}).validate()


def test_gait_speed_and_radii_follow_checkpoint_on_resume():
    settings, ppo = resolve_run("gap", None, None)
    cfg = PlannerConfig.from_mapping(settings)
    assert cfg.gait_vx_max == 1.5
    saved = dict(config=asdict(cfg), ppo=ppo)
    assert PlannerConfig.from_mapping(resolve_run(None, None, saved)[0]) == cfg
    del saved["config"]["gait_vx_max"]
    saved["config"]["course"]["goal_radii"] = [0.8, 0.7, 0.6, 0.5, 0.4, 0.3]
    old = PlannerConfig.from_mapping(resolve_run(None, None, saved)[0])
    assert old.gait_vx_max == 2.0
    assert old.course.goal_radii == saved["config"]["course"]["goal_radii"]
    assert "gait_vx_max" not in saved["config"]


def test_climb_speed_limit_round_trips_and_old_checkpoints_keep_their_range():
    settings, ppo = resolve_run("high_platform", None, None)
    cfg = PlannerConfig.from_mapping(settings)
    assert cfg.climb_vx_max == 1.5
    saved = dict(config=asdict(cfg), ppo=ppo)
    assert resolve_run(None, None, saved)[0]["climb_vx_max"] == 1.5
    del saved["config"]["climb_vx_max"]
    assert resolve_run(None, None, saved)[0]["climb_vx_max"] == 1.0
    assert "climb_vx_max" not in saved["config"]


def test_rough_speed_control_only_changes_reward_mode_and_survives_resume():
    default, ppo = resolve_run("random_rough", None, None)
    variant, control_ppo = resolve_run(None, config.CONFIG_ROOT / "rough_legacy_speed.yaml", None)
    assert default["reward"]["legacy_speed_terms"] is False
    default["reward"]["legacy_speed_terms"] = True
    assert variant == default and control_ppo == ppo
    cfg = PlannerConfig.from_mapping(variant)
    cfg.validate()
    loaded, _ = resolve_run(None, None, {"config": asdict(cfg), "ppo": ppo})
    assert PlannerConfig.from_mapping(loaded) == cfg


def test_legacy_speed_settings_removed_without_mutating_checkpoint():
    cfg = asdict(PlannerConfig(terrain="gap"))
    cfg["reward"].update(target_speed=1.0, speed=2.0, progress=0.7)
    with pytest.warns(UserWarning, match="uncapped progress"):
        settings, _ = resolve_run(None, None, {"config": cfg, "ppo": DEFAULTS})
    assert PlannerConfig.from_mapping(settings).reward.progress == 0.7
    assert cfg["reward"]["speed"] == 2.0


@pytest.mark.parametrize("radii", [[1] * 5, [1] * 5 + [0], [1] * 5 + [1.1], [float("nan")] * 6, [True] * 6])
def test_invalid_goal_radii(radii):
    cfg = PlannerConfig(terrain="gap")
    cfg.course.goal_radii = radii
    with pytest.raises(ValueError, match="goal_radii"):
        cfg.validate()


def test_legacy_course_without_radius_keeps_area_scoring():
    cfg = asdict(PlannerConfig(terrain="gap"))
    del cfg["course"]["goal_radii"]
    cfg["course"]["hold_steps"] = 21
    loaded, _ = resolve_run(None, None, {"config": cfg, "ppo": DEFAULTS})
    assert loaded["course"]["goal_radii"] is None and loaded["course"]["hold_steps"] == 21
    assert "goal_radii" not in cfg["course"]


def test_layout_overrides_shared_by_mesh_and_gate(tmp_path):
    path = tmp_path / "case.yaml"
    path.write_text("""terrain: high_platform
geometry:
  heights: [0.32, 0.33, 0.34, 0.35, 0.36, 0.37]
reward:
  finish: 13.0
course:
  window_size: 4
  promote_wins: 3
  demote_wins: 1
ppo:
  epochs: 2
  horizon: 10
""")
    settings, ppo = resolve_run(None, path, None)
    cfg = PlannerConfig.from_mapping(settings)
    cfg.validate()
    assert cfg.reward.finish == 13 and cfg.reward.intermediate == 0.4
    course = Course(cfg, torch.arange(1))
    course.reset(torch.arange(1), torch.arange(1), torch.arange(1))
    meshes, _ = generate(
        0.0,
        SimpleNamespace(family=cfg.terrain, layout_seed=cfg.map_seed, split="train", variant=0, geometry=cfg.geometry),
    )
    assert course.gate[0, 1].item() == pytest.approx(0.32)
    assert meshes[1].bounds[1, 2] == pytest.approx(0.32)
    level, *_ = curriculum(torch.tensor([0]), torch.tensor([3]), torch.tensor([2]), torch.tensor([True]), cfg.course)
    assert level.item() == 1
    args = SimpleNamespace(**dict.fromkeys(DEFAULTS))
    args.epochs = 3
    apply_ppo(args, ppo)
    assert args.epochs == 3 and args.horizon == 10
    assert resolve_run(cfg.terrain, None, None)[0]["geometry"]["heights"][0] == 0.05


def test_json_commands_and_resume_without_profiles(tmp_path, monkeypatch):
    path = tmp_path / "case.json"
    path.write_text(json.dumps({"terrain": "gap", "reward": {"progress": 0.9}}))
    settings, ppo = resolve_run("high_platform", path, None)
    cfg = PlannerConfig.from_mapping(settings)
    assert cfg.reward.progress == 0.9 and cfg.terrain == "high_platform"
    settings = asdict(cfg)
    settings["geometry"]["heights"][0] = 0.39

    def no_profile(*_):
        raise AssertionError("Resume must ignore new YAML defaults")

    monkeypatch.setattr(config, "_profile", no_profile)
    for old in (False, True):
        if old:
            del settings["geometry"], settings["course"]
        loaded, _ = resolve_run(None, None, {"config": settings, "ppo": ppo})
        assert PlannerConfig.from_mapping(loaded).geometry["heights"][0] == (0.2 if old else 0.39)


@pytest.mark.parametrize("invalid", [{"horizons": 1}, {"horizon": 1.5}, {"lr": float("nan")}])
def test_bad_ppo_settings(invalid):
    with pytest.raises(ValueError):
        apply_ppo(SimpleNamespace(**dict.fromkeys(DEFAULTS)), invalid)


def test_base_collision_cost_for_new_and_saved_runs():
    for name in TERRAINS:
        settings, ppo = resolve_run(name, None, None)
        assert settings["reward"]["base_collision"] == 0.0
        assert settings["reward"]["leg_collision"] == 0.0
        assert settings["reward"]["power"] == 0.2
        assert settings["reward"]["time"] == 0.2
    settings["reward"]["base_collision"] = 2.0
    settings["reward"]["skill_switch"] = 0.04
    settings["course"]["goal_radii"] = [0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
    restored, _ = resolve_run(None, None, {"config": settings, "ppo": ppo})
    saved = PlannerConfig.from_mapping(restored)
    assert saved.reward.base_collision == 2.0 and not hasattr(saved.reward, "skill_switch")
    assert saved.course.goal_radii == [0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
    del settings["reward"]["base_collision"]
    restored, _ = resolve_run(None, None, {"config": settings, "ppo": ppo})
    assert PlannerConfig.from_mapping(restored).reward.base_collision == 0.0
    assert "base_collision" not in settings["reward"]


@pytest.mark.parametrize("overrides", [{"skill_set": "gait3"}, {"disable_climb": True}, {"disable_jump": True}])
def test_training_only_accepts_dual_planner(overrides):
    PlannerConfig(terrain="flat").validate_training()
    with pytest.raises(ValueError, match="V3 Gait"):
        PlannerConfig(terrain="flat", **overrides).validate_training()


def test_v4_checkpoint_only_for_evaluation(tmp_path):
    from go2w_nav.algorithms.common.checkpoint import load
    from go2w_nav.planner.skill_interface.gait3 import GAIT3_HASHES

    path = tmp_path / "v4.pt"
    torch.save(dict(version=config.GAIT3_VERSION, skills=GAIT3_HASHES), path)
    with pytest.raises(ValueError, match="V4"):
        load(path)
    assert load(path, evaluation=True)["version"] == config.GAIT3_VERSION


def test_new_runs_require_strict_finish(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("course: {strict_finish: false}")
    with pytest.raises(ValueError, match="strict_finish"):
        resolve_run("flat", path, None)


def test_new_runs_require_stop(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("course: {final_stop_speed: null}")
    with pytest.raises(ValueError, match="final_stop_speed"):
        resolve_run("flat", path, None)
