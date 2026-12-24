"""Dual-skill Mixed uses the same commands, terrain resets and scoring as Single."""

from dataclasses import asdict

import pytest
import torch

from go2w_nav.algorithms.common.checkpoint import load
from go2w_nav.planner.config import ARCHIVE_VERSION, TERRAINS, VERSION, PlannerConfig, resolve_run
from go2w_nav.planner.skill_interface.contracts import CMD_DIMS, SKILL_NAMES
from go2w_nav.planner.skill_interface.loader import ARCHIVE_HASHES, HASHES
from go2w_nav.tasks.mixed16 import MixedCourse, profiles, reward_weights
from go2w_nav.tasks.rewards.manager import reward_terms


def test_dual_checkpoint_cannot_resume_jump_or_swapped_heads(tmp_path):
    assert SKILL_NAMES == ("gait", "climb") and CMD_DIMS == (12, 3) and len(HASHES) == 2
    file = tmp_path / "last.pt"
    torch.save(dict(version=ARCHIVE_VERSION, skills=ARCHIVE_HASHES), file)
    with pytest.raises(ValueError, match="Three-skill"):
        load(file)
    assert load(file, evaluation=True)["version"] == ARCHIVE_VERSION
    torch.save(dict(version=VERSION, skills=HASHES, enabled_skills=["climb", "gait"]), file)
    with pytest.raises(ValueError, match="order"):
        load(file)


def test_mixed_profiles_are_the_single_configs_and_resume_from_saved():
    cfg = PlannerConfig(terrain="flat", num_envs=8192)
    families = profiles(cfg)
    assert tuple(families) == TERRAINS
    for name, c in families.items():
        single = PlannerConfig.from_mapping(resolve_run(name, None, None)[0])
        single.num_envs = 512
        assert c == single
    saved = {"mixed16": True, "terrain_configs": {n: asdict(c) for n, c in families.items()}}
    assert profiles(cfg, saved) == families
    saved["terrain_configs"]["gap"]["climb_vx_max"] = 1.0
    with pytest.raises(ValueError, match="gap"):
        profiles(cfg, saved)
    cfg.num_envs -= 1
    with pytest.raises(ValueError, match="divisible"):
        profiles(cfg)


def test_mixed_unified_rewards_and_legacy_per_terrain_resume():
    cfg = PlannerConfig(terrain="flat", num_envs=8192)
    families = profiles(cfg)
    family = torch.arange(cfg.num_envs) // 512
    weights = reward_weights(families, family)
    assert weights.intermediate == 0.4 and weights.finish == 3.0
    assert weights.time == 0.2 and weights.power == 0.2 and weights.load == 0.1
    assert weights.angular == 0.02 and weights.angular_pitch == 0.005 and weights.impact_threshold == 1.5
    saved = {"mixed16": True, "terrain_configs": {n: asdict(c) for n, c in families.items()}}
    saved["terrain_configs"]["gap"]["reward"].update(time=0.3, intermediate=5.0, finish=20.0)
    gap = profiles(cfg, saved)["gap"]
    assert gap.reward.intermediate == 5.0 and gap.reward.finish == 20.0
    expected = torch.where(family == TERRAINS.index("gap"), 0.3, 0.2)
    torch.testing.assert_close(reward_weights(profiles(cfg, saved), family).time, expected)


def test_mixed_reward_terms_match_single_after_partial_reset():
    ids = torch.arange(6 * len(TERRAINS))
    cfg = PlannerConfig(num_envs=len(ids))
    saved = {"mixed16": True, "terrain_configs": {n: asdict(c) for n, c in profiles(cfg).items()}}
    # Make every term differ across groups, including the optional speed ablation.
    for i, settings in enumerate(saved["terrain_configs"].values()):
        settings["reward"].update(
            progress=0.1 + i, intermediate=3.0 + i, finish=10.0 + i, failure=2.0 + i,
            time=0.2 + i / 100, load=0.1 + i / 10, power=0.02 * i, leg_vel=0.05 * i,
            angular=0.02 + i / 100, angular_pitch=0.005 + i / 200,
            impact=0.1 + i, impact_threshold=1.2 + 0.05 * i,
            base_collision=float(i), leg_collision=0.5 * i, legacy_speed_terms=bool(i % 2),
            pit_contact=0.05 if i % 2 else 0., pit_wall=0. if i % 2 else 0.2 * i,
        )
    families = profiles(cfg, saved)
    mixed = MixedCourse(families, ids)
    weights = reward_weights(families, mixed.family)
    mixed.reset(ids, ids % 6, ids % 4)
    mixed.reset(ids[::3], (ids[::3] + 1) % 6, ids[::3] % 4)
    values = ids.float()[:, None] / 50 + 0.5
    forces_hist = (1.1 + values[:, None, :]).expand(-1, 4, 4)
    args = (torch.where(ids % 2 == 0, 0.3, -0.1), ids % 3 == 1, ids % 6 == 4, ids % 6 == 2,
            values.expand(-1, 3), values.expand(-1, 3), values.expand(-1, 16), forces_hist)
    collision = ids % 2 == 1
    leg_col = ids % 3 == 0
    leg_v = values.expand(-1, 12) * 3.0
    j_pow = values.squeeze(-1) * 1.5
    wall = torch.linspace(0, 1, len(ids))
    actual = reward_terms(
        weights, *args, base_collision=collision, joint_power=j_pow, leg_vel=leg_v, leg_collision=leg_col,
        pit_contact_count=ids % 4, pit_wall_severity=wall,
    )
    for i, name in enumerate(TERRAINS):
        group = slice(i * 6, (i + 1) * 6)
        single = reward_terms(
            families[name].reward,
            *(v[group] for v in args),
            base_collision=collision[group],
            joint_power=j_pow[group],
            leg_vel=leg_v[group],
            leg_collision=leg_col[group],
            pit_contact_count=ids[group] % 4, pit_wall_severity=wall[group],
        )
        assert single.keys() <= actual.keys()
        for key, term in actual.items():
            torch.testing.assert_close(term[group], single.get(key, torch.zeros(6)))
        torch.testing.assert_close(sum(actual.values())[group], sum(single.values()))


def test_all_mixed_exits_require_uninterrupted_four_wheel_support():
    # Cover every terrain, level and layout, including both lengths of the stones course.
    ids = torch.arange(24 * len(TERRAINS))
    mixed = MixedCourse(profiles(PlannerConfig(num_envs=len(ids))), ids)
    mixed.reset(ids, ids % 6, (ids // 6) % 4)
    mixed.stage.copy_(mixed.counts[mixed.tile] - 1)
    assert mixed.gate[:, 4].bool().all()
    root = mixed.goal().clone()
    feet = root[:, None].repeat(1, 4, 1)
    feet[:, :, 2] += 0.086
    root[:, 2] += 0.38
    z = torch.zeros(len(ids))
    contact = torch.ones(len(ids), 4, dtype=torch.bool)

    def step(vz=0.0, rear=True):
        contact[:, 3] = rear
        _, won, failed, _ = mixed.advance(
            root, feet, contact, z - 1, z + vz, z, ids * 0, ids >= 0, speed_xy=z
        )
        assert not failed.any()
        assert not mixed.new_wheels.any()  # Exits and padding never pay intermediate bonuses.
        return won

    for _ in range(14):
        assert not step().any()
    assert not step(rear=False).any()
    for _ in range(14):
        assert not step().any()
    assert not step(vz=-0.3).any()
    for _ in range(14):
        assert not step().any()
    assert not mixed.reached_finish.any()
    assert step(vz=0.299).all()
    assert mixed.reached_finish.all()


def test_mixed_resets_and_scoring_match_each_family():
    size = 24
    ids = torch.arange(size * len(TERRAINS))
    mixed = MixedCourse(profiles(PlannerConfig(num_envs=len(ids))), ids)
    torch.manual_seed(42)
    mixed.reset(ids, ids % 6, (ids // 6) % 4)
    original = mixed.spawn.clone()
    some = ids[::3]
    mixed.reset(some, (some + 1) % 6, some % 4)
    assert torch.equal(original[ids % 3 != 0], mixed.spawn[ids % 3 != 0])
    for i, part in enumerate(mixed.parts):
        batch = slice(i * size, (i + 1) * size)
        assert torch.equal(part.spawn, mixed.spawn[batch])
        assert torch.equal(part.goal(), mixed.goal()[batch])
        assert torch.equal(part.goal_radius, mixed.goal_radius[batch])
        assert torch.equal(mixed.col_offset[batch], torch.full((size,), i * part.c.variants))
    finish = mixed.targets[ids, mixed.counts[mixed.tile] - 1].clone()
    torch.testing.assert_close(mixed.goal(), finish)
    root = mixed.targets[:, 0].clone()
    feet = root[:, None].repeat(1, 4, 1)
    root[:, 2] += 0.38
    feet[:, :, 2] += 0.086
    contact = torch.ones(len(ids), 4, dtype=torch.bool)
    z = torch.zeros(len(ids))
    inputs = (root, feet, contact, z - 1, z, z, ids * 0, ids >= 0)
    for _ in range(15):
        gate, won, failed, _ = mixed.advance(*inputs, speed_xy=z)
        torch.testing.assert_close(mixed.goal(), finish)
        for i, part in enumerate(mixed.parts):
            batch = slice(i * size, (i + 1) * size)
            expected = part.advance(*(v[batch] for v in inputs), speed_xy=z[batch])
            if part.new_wheels is None:
                assert not mixed.new_wheels[batch].any()
            else:
                torch.testing.assert_close(mixed.new_wheels[batch], part.new_wheels)
            for value, reference in zip((gate, won, failed, mixed.stage), (*expected[:3], part.stage)):
                assert torch.equal(value[batch], reference), part.c.terrain


def test_mixed16_dual_profiles_and_record_mixed_metrics(tmp_path):
    """Verify dual-skill training works end-to-end with Mixed16 profiles, Rollout group_stats, and record_mixed."""
    import json
    from types import SimpleNamespace

    from go2w_nav.algorithms.common.metrics import aggregate, record_mixed
    from go2w_nav.algorithms.common.rollout import Rollout
    from go2w_nav.planner.networks.actor_critic import NavigationActorCritic

    n = 32  # 2 envs per terrain across 16 terrains
    with pytest.raises(ValueError, match="V3 Gait"):
        profiles(PlannerConfig(terrain="flat", num_envs=n, skill_set="gait3"))
    cfg = PlannerConfig(terrain="flat", num_envs=n)
    families = profiles(cfg)
    assert len(families) == 16 and all(p.skill_set == "default" and p.course.final_stop_speed == 0.2 for p in families.values())

    model = NavigationActorCritic(4)
    env = SimpleNamespace(
        mixed=True,
        family_count=16,
        ids=torch.arange(n),
        level=torch.arange(n) % 6,
        course=SimpleNamespace(size=2, family=torch.arange(n) // 2),
        config=cfg,
    )
    r = Rollout.__new__(Rollout)
    r.env = env
    r.model = model
    r.stats = {}
    r.group_stats = {}
    action = {"skill": torch.arange(n) % 2}
    allowed = torch.ones((n, 2), dtype=torch.bool)
    result = {
        "ticks": torch.full((n,), 5),
        "stage_before": torch.zeros(n, dtype=torch.long),
        "gates_passed": torch.ones(n, dtype=torch.long),
        "level": env.level,
        "done": (torch.arange(n) % 2) == 0,
        "won": (torch.arange(n) % 4) == 0,
    }
    step_stats = {
        "episodes": result["done"].reshape(16, 2).sum(1),
        "wins": result["won"].reshape(16, 2).sum(1),
        "return_sum": (result["won"].float() * cfg.reward.finish).reshape(16, 2).sum(1),
        "ticks": result["ticks"].reshape(16, 2).sum(1),
        "gates": result["gates_passed"].reshape(16, 2).sum(1),
    }
    # Dual-skill mode counters come from NavigationEnv, not the two-way skill head.
    for i, name in enumerate(("rolling", "trot", "bound")):
        selected = (action["skill"] == 0) & (torch.arange(n) % 3 == i)
        step_stats[name + "_ticks"] = (selected * result["ticks"]).reshape(16, 2).sum(1)
    r._accumulate_step_stats(action, allowed, result, step_stats)
    r.stats.update({k: v.sum() for k, v in r.group_stats.items()})
    r.group_stats["decisions"] = torch.full((16,), 2)
    r.group_stats["duration_sum"] = torch.full((16,), 2)
    r.stats["decisions"] = torch.tensor(32)
    r.stats["duration_sum"] = torch.tensor(32)
    r.transitions = {"env": torch.arange(n)}
    data = {"sample_uses": torch.ones(n, dtype=torch.int32)}
    total = aggregate(r.stats, env.level)
    total["iteration"] = 1
    record_mixed(env, r, data, total, tmp_path, None)

    gap_row = json.loads((tmp_path / "terrains" / "gap" / "metrics.jsonl").read_text().strip())
    assert gap_row["gait_share"] == pytest.approx(0.5)
    assert gap_row["gait_share"] == pytest.approx(
        gap_row["rolling_share"] + gap_row["trot_share"] + gap_row["bound_share"]
    )
    assert gap_row["gait_share"] + gap_row["climb_share"] == pytest.approx(1.0)
