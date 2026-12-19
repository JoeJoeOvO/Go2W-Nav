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


def test_mixed_gap_time_cost_and_legacy_resume():
    cfg = PlannerConfig(terrain="flat", num_envs=8192)
    families = profiles(cfg)
    family = torch.arange(cfg.num_envs) // 512
    weights = reward_weights(families, family)
    expected = torch.where(family == TERRAINS.index("gap"), 0.3, 0.2)
    torch.testing.assert_close(weights.time, expected)
    assert weights.load == 0.1
    saved = {"mixed16": True, "terrain_configs": {n: asdict(c) for n, c in families.items()}}
    saved["terrain_configs"]["gap"]["reward"]["time"] = 0.2
    assert reward_weights(profiles(cfg, saved), family).time == 0.2


def test_mixed_reward_terms_match_single_after_partial_reset():
    ids = torch.arange(6 * len(TERRAINS))
    cfg = PlannerConfig(num_envs=len(ids))
    saved = {"mixed16": True, "terrain_configs": {n: asdict(c) for n, c in profiles(cfg).items()}}
    # Make every term differ across groups, including the optional speed ablation.
    for i, settings in enumerate(saved["terrain_configs"].values()):
        settings["reward"].update(
            progress=0.1 + i, intermediate=3.0 + i, finish=10.0 + i, failure=2.0 + i,
            time=0.2 + i / 100, load=0.1 + i / 10, angular=0.02 + i / 100,
            impact=0.1 + i, base_collision=float(i), legacy_speed_terms=bool(i % 2),
        )
    families = profiles(cfg, saved)
    mixed = MixedCourse(families, ids)
    weights = reward_weights(families, mixed.family)
    mixed.reset(ids, ids % 6, ids % 4)
    mixed.reset(ids[::3], (ids[::3] + 1) % 6, ids[::3] % 4)
    values = ids.float()[:, None] / 50 + 0.5
    args = (torch.where(ids % 2 == 0, 0.3, -0.1), ids % 3 == 1, ids % 6 == 4, ids % 6 == 2,
            values.expand(-1, 3), values.expand(-1, 3), values.expand(-1, 16), (1 + values).expand(-1, 4))
    collision = ids % 2 == 1
    actual = reward_terms(weights, *args, base_collision=collision)
    for i, name in enumerate(TERRAINS):
        group = slice(i * 6, (i + 1) * 6)
        single = reward_terms(families[name].reward, *(v[group] for v in args), base_collision=collision[group])
        assert single.keys() <= actual.keys()
        for key, term in actual.items():
            torch.testing.assert_close(term[group], single.get(key, torch.zeros(6)))
        torch.testing.assert_close(sum(actual.values())[group], sum(single.values()))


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
    root = mixed.goal().clone()
    feet = root[:, None].repeat(1, 4, 1)
    root[:, 2] += 0.38
    feet[:, :, 2] += 0.086
    contact = torch.ones(len(ids), 4, dtype=torch.bool)
    z = torch.zeros(len(ids))
    inputs = (root, feet, contact, z - 1, z, z, ids * 0, ids >= 0)
    for _ in range(15):
        gate, won, failed, _ = mixed.advance(*inputs)
        for i, part in enumerate(mixed.parts):
            batch = slice(i * size, (i + 1) * size)
            expected = part.advance(*(v[batch] for v in inputs))
            for value, reference in zip((gate, won, failed, mixed.stage), (*expected[:3], part.stage)):
                assert torch.equal(value[batch], reference), part.c.terrain
