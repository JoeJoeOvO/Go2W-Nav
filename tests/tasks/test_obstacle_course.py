import numpy as np
import pytest
import torch

from go2w_nav.planner.config import NINE_FAMILIES, PlannerConfig, Rewards
from go2w_nav.tasks.navigation.curriculum import curriculum
from go2w_nav.tasks.navigation.gates import Course
from go2w_nav.tasks.rewards.manager import reward_terms
from go2w_nav.tasks.terrains import make_lane


@pytest.mark.parametrize("name", NINE_FAMILIES)
def test_six_levels_ordered_gates_distinct_layouts(name):
    for level in range(6):
        a = make_lane(name, level, 0, 123, "train")
        b = make_lane(name, level, 0, 123, "validation")
        assert a.gates != b.gates
        assert len(a.gates) == (2 if name in ("high_platform", "low_pass") else 1)
        assert all(left < x < right for x, z, left, right, strict, ceiling in a.gates)
        assert all(np.isfinite(m.vertices).all() and len(m.faces) for m in a.meshes)
        assert a.gates == make_lane(name, level, 0, 123, "train").gates


@pytest.mark.parametrize("level", range(6))
def test_curriculum_dimensions_and_goals(level):
    platform = make_lane("high_platform", level, 0, 123, "train")
    height = [0.05, 0.10, 0.20, 0.30, 0.45, 0.60][level]
    assert platform.meshes[1].bounds[1, 2] == pytest.approx(height)
    assert platform.gates[0][:2] == pytest.approx([5.0, height])
    assert platform.gates[1][:2] == pytest.approx([8.0, 0.0])
    gap = make_lane("gap", level, 0, 123, "train")
    near, far = gap.pit
    assert far - near == pytest.approx(0.05 * (level + 1))
    assert gap.meshes[2].bounds[0, 0] == pytest.approx(far)
    assert gap.gates[0][0] == pytest.approx(far + 1)
    tunnel = make_lane("low_pass", level, 0, 123, "train")
    clearance = 0.60 - level * 0.05
    assert tunnel.meshes[1].bounds[0, 2] == pytest.approx(clearance)
    assert tunnel.gates[0][-1] == pytest.approx(clearance)
    for name, sign in (("hf_pyramid_slope", -1), ("hf_pyramid_slope_inv", 1)):
        lane = make_lane(name, level, 0, 123, "train")
        _, ramp, landing = lane.meshes
        z = landing.bounds[1, 2]
        assert ramp.extents[0] == pytest.approx(2.0)
        assert np.degrees(np.arctan2(z, ramp.extents[0])) == pytest.approx(sign * 5 * (level + 1))
        assert lane.gates[0][1] == pytest.approx(z)
        assert np.allclose(ramp.vertices[ramp.vertices[:, 0] == landing.bounds[0, 0], 2], z)


def episode(name):
    ids = torch.zeros(1, dtype=torch.long)
    c = Course(PlannerConfig(terrain=name, num_envs=1, variants=1), ids)
    c.reset(ids, ids, ids)
    return c


def advance(c, x, z, contacts=4, back=None, y=0.0, steps=1, height=0.38):
    root = torch.tensor([[x, y, z + height]])
    feet = torch.tensor([[[x, y, z + 0.086]] * 4])
    if back is not None:
        feet[:, 2:, 0] = back
    return c.advance(
        root,
        feet,
        (torch.arange(4) < contacts)[None],
        torch.tensor([-1.0]),
        torch.zeros(1),
        torch.zeros(1),
        torch.tensor([steps]),
        torch.tensor([True]),
    )


def test_strict_platform_two_gates_once_no_skipping():
    c = episode("high_platform")
    height = c.gate[0, 1].item()
    for _ in range(20):
        assert not advance(c, 8.0, 0.0)[0]
    for _ in range(14):
        assert not advance(c, 5.0, height)[0]
    gate, win, fail, _ = advance(c, 5.0, height)
    assert gate and not win and not fail
    assert not advance(c, 5.0, height)[0] and c.stage == 1
    for _ in range(15):
        gate, win, fail, _ = advance(c, 8.0, 0.0)
    assert gate and win and not fail


def test_gap_requires_all_wheels_and_contact_but_no_airborne_event():
    c = episode("gap")
    for _ in range(20):
        assert not advance(c, 7.0, 0.0, back=c.gate[0, 2].item() - 0.05)[0]
    for _ in range(20):
        assert not advance(c, 7.0, 0.0, contacts=3)[0]
    for _ in range(15):
        _, win, _, _ = advance(c, 7.0, 0.0)
    assert win


def test_low_pass_cannot_exit_back_or_over_roof():
    c = episode("low_pass")
    for _ in range(20):
        assert not advance(c, 7.5, 0.0)[0]
        assert not advance(c, 5.0, 0.0, height=0.6)[0]
    for i in range(15):
        gate, win, _, _ = advance(c, 5.0, 0.0, contacts=0 if i % 3 == 0 else 2)
    assert gate and not win
    for _ in range(20):
        assert not advance(c, 3.0, 0.0)[0]
    assert advance(c, 7.0, 0.0, y=1.51)[2]


def test_no_negative_world_height_failure_on_descent():
    c = episode("pyramid_stairs")
    c.tile[:] = 5
    for _ in range(15):
        _, win, failed, _ = advance(c, 6.5, -1.0)
        assert not failed
    assert win


def test_uncapped_signed_progress_and_no_speed_penalty():
    progress = torch.tensor([0.0, 0.01, 0.02, 0.06, -0.06])
    no_event = torch.zeros_like(progress, dtype=torch.bool)
    costs = reward_terms(
        Rewards(),
        progress,
        no_event,
        no_event,
        no_event,
        torch.zeros(5, 3),
        torch.zeros(5, 3),
        torch.zeros(5, 16),
        torch.zeros(5, 4),
    )
    assert "speed" not in costs
    torch.testing.assert_close(costs["progress"], 0.5 * progress)
    torch.testing.assert_close(sum(costs.values()), 0.5 * progress - 0.004)


def test_legacy_speed_terms_restore_only_cap_and_horizontal_speed_cost():
    progress = torch.tensor([0.06, 0.01, -0.04, 0.0])
    velocity = torch.tensor([[3., 0., 0.], [0., 0.5, 0.], [-1., 0., 1.], [0., 0., 4.]])
    off = torch.zeros(4, dtype=torch.bool)
    args = (progress, off, off, off, velocity, torch.ones(4, 3), torch.ones(4, 16), torch.ones(4, 4))
    new = reward_terms(Rewards(), *args)
    old = reward_terms(Rewards(legacy_speed_terms=True), *args)
    torch.testing.assert_close(old["progress"], torch.tensor([0.01, 0.005, -0.02, 0.0]))
    torch.testing.assert_close(old["speed"], torch.tensor([-0.16, -0.01, 0.0, -0.04]))
    for key in new.keys() - {"progress"}:
        assert torch.equal(new[key], old[key])


def test_timeout_cost_once_and_gate_replaces_target_without_bonus():
    c = episode("gap")
    gate, win, failed, flags = advance(c, 6.025, -0.4, steps=1500)
    assert flags["timeout"] and flags["pit"]
    costs = reward_terms(
        Rewards(),
        torch.tensor([10.0]),
        gate,
        win,
        failed,
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        torch.zeros(1, 16),
        torch.zeros(1, 4),
    )
    assert sum(costs.values()).item() == pytest.approx(-5.004)


def test_full_episodes_drive_curriculum_only():
    l, e, w = curriculum(
        torch.tensor([0, 3, 4, 5]),
        torch.tensor([7, 7, 6, 7]),
        torch.tensor([5, 2, 6, 7]),
        torch.tensor([True, False, True, True]),
    )
    assert l.tolist() == [1, 2, 4, 5] and e.tolist() == [0, 0, 7, 0] and w.tolist() == [0, 0, 7, 0]
    with pytest.raises(ValueError):
        PlannerConfig(terrain="mixed").validate()
