"""Dual-skill Mixed uses the same commands, terrain resets and scoring as Single."""

from dataclasses import asdict

import pytest
import torch

from go2w_nav.algorithms.common.checkpoint import load
from go2w_nav.planner.config import ARCHIVE_VERSION, TERRAINS, VERSION, PlannerConfig, resolve_run
from go2w_nav.planner.skill_interface.contracts import CMD_DIMS, SKILL_NAMES
from go2w_nav.planner.skill_interface.loader import ARCHIVE_HASHES, HASHES
from go2w_nav.tasks.mixed16 import MixedCourse, profiles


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
