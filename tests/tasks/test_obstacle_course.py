import numpy as np
import pytest
import torch

from go2w_nav.planner.config import NINE_FAMILIES, PlannerConfig, Rewards
from go2w_nav.tasks.navigation.curriculum import curriculum
from go2w_nav.tasks.navigation.gates import Course
from go2w_nav.tasks.navigation.goals import navigation_bounds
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
    height = [0.05, 0.15, 0.25, 0.40, 0.60, 0.80][level]
    assert platform.meshes[1].bounds[1, 2] == pytest.approx(height)
    assert platform.gates[0][:2] == pytest.approx([5.0, height])
    assert platform.gates[1][:2] == pytest.approx([8.0, 0.0])
    gap = make_lane("gap", level, 0, 123, "train")
    near, far = gap.pit
    assert far - near == pytest.approx([0.05, 0.10, 0.15, 0.25, 0.35, 0.50][level])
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
    c = Course(PlannerConfig(terrain=name, num_envs=1, variants=1, randomize_navigation=False), ids)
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
    assert not advance(c, 5.0, height, contacts=0)[0]
    gate, win, fail, _ = advance(c, 5.0, height, contacts=1)
    assert gate and not win and not fail
    assert not advance(c, 5.0, height)[0] and c.stage == 1
    for _ in range(14):
        assert not advance(c, 8.0, 0.0)[0]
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


def test_goal_radius_tracks_each_reset_and_nav_level_override():
    ids = torch.arange(6)
    cfg = PlannerConfig(terrain="gap", num_envs=6)
    course = Course(cfg, ids)
    course.reset(ids, ids, ids % cfg.variants)
    radii = torch.tensor([0.8, 0.7, 0.6, 0.5, 0.4, 0.3])
    torch.testing.assert_close(course.goal_radius, radii)
    course.reset(ids[1:2], ids[5:], ids[:1])
    radii[1] = 0.30
    torch.testing.assert_close(course.goal_radius, radii)
    cfg.curriculum = False
    cfg.nav_level = 0
    cfg.validate()
    course.reset(ids, ids, ids % cfg.variants)
    torch.testing.assert_close(course.goal_radius, torch.full((6,), 0.8))


def test_gap_distance_uses_horizontal_norm_and_preserves_support_window():
    c = episode("gap")
    ids = torch.tensor([0])
    c.reset(ids, torch.tensor([5]), ids)
    x = c.goal()[0, 0].item()
    for _ in range(15):
        assert not advance(c, 8.8, 0.0, y=1.0)[1]
    # Both offsets are below 0.3 m, but their Euclidean norm is larger.
    assert not advance(c, x + 0.24, 0.0, y=0.24)[1]
    assert advance(c, x, 0.0, y=0.3)[1]


def test_platform_enforces_radius_on_both_goals():
    c = episode("high_platform")
    height = c.gate[0, 1].item()
    for _ in range(15):
        assert not advance(c, 5.0, height, y=1.1)[0]
    assert not advance(c, 5.0, height, y=0.81)[0]
    assert advance(c, 5.0, height, y=0.80)[0]
    for _ in range(15):
        assert not advance(c, 8.0, 0.0, y=1.1)[1]
    assert advance(c, 8.0, 0.0, y=0.80)[1]


def test_legacy_area_only_gap():
    ids = torch.tensor([0])
    cfg = PlannerConfig(terrain="gap", num_envs=1, randomize_navigation=False)
    cfg.course.goal_radii = None
    c = Course(cfg, ids)
    c.reset(ids, torch.tensor([5]), ids)
    for _ in range(15):
        _, win, _, _ = advance(c, 8.8, 0.0, y=1.0)
    assert win


@pytest.mark.parametrize("terrain", NINE_FAMILIES)
def test_random_routes_by_level_and_partial_reset(terrain):
    ids = torch.arange(6 * 128)
    levels = ids % 6
    cfg = PlannerConfig(terrain=terrain, num_envs=len(ids))
    c = Course(cfg, ids)
    variants = (ids // 6) % cfg.variants
    c.reset(ids, levels, variants)
    spawn, goals = c.spawn.clone(), c.targets.clone()
    x, y, yaw = spawn.unbind(-1)
    bounds = torch.tensor(navigation_bounds(terrain))[levels]
    edge = c.edges[c.tile]
    assert ((x >= 0.85) & (x <= edge - 1.25)).all()
    assert (y.abs() <= bounds[:, 1]).all()
    assert (yaw.abs() <= torch.deg2rad(bounds[:, 2]) + 1e-6).all()
    assert (goals[:, :, 1].abs() <= bounds[:, 3:4] + 1e-6).all()
    assert torch.equal(goals[:, :, 2], c.table[c.tile, :, 1])
    assert (goals[:, :, 0] >= c.route_gates[:, :, 2] + 0.44).all()
    assert (goals[:, :, 0] <= c.route_gates[:, :, 3] - 0.44).all()
    direction = torch.atan2(goals[:, 0, 1] - y, goals[:, 0, 0] - x)
    assert ((direction - yaw).abs() <= torch.deg2rad(bounds[:, 6]) + 1e-6).all()
    if terrain == "gap":
        assert (edge - x >= bounds[:, 8] - 1e-6).all()
        assert (direction.abs() <= torch.deg2rad(bounds[:, 9]) + 1e-6).all()
        assert (goals[:, 0, 0] > c.pits[c.tile, 1]).all()
    if terrain in ("low_pass", "high_platform"):
        end = edge + (2.4 if terrain == "low_pass" else 2.0)
        assert ((goals[:, 0, 0] > edge) & (goals[:, 0, 0] < end) & (goals[:, 1, 0] > end)).all()
    c.reset(ids[::2], levels[::2], variants[::2])
    assert torch.equal(c.spawn[1::2], spawn[1::2]) and torch.equal(c.targets[1::2], goals[1::2])
    assert not torch.equal(c.spawn[::2], spawn[::2]) and not torch.equal(c.targets[::2], goals[::2])


def test_random_goal_uses_its_own_y_and_switches_without_resampling():
    ids = torch.tensor([0])
    c = Course(PlannerConfig(terrain="high_platform", num_envs=1), ids)
    c.reset(ids, torch.tensor([5]), ids)
    c.targets[0, 0, 1] = 0.85
    goals = c.targets.clone()
    x, y, z = c.goal()[0].tolist()
    for _ in range(15):
        assert not advance(c, x, z, y=0)[0]
    assert advance(c, x, z, y=y)[0]
    assert torch.equal(c.goal(), goals[:, 1])


def test_low_pass_cannot_exit_back_or_over_roof():
    c = episode("low_pass")
    for _ in range(20):
        assert not advance(c, 7.5, 0.0)[0]
        assert not advance(c, 5.0, 0.0, height=0.6)[0]
    gate, win, _, _ = advance(c, 5.0, 0.0, contacts=1)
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
        base_collision=no_event,
    )
    assert "speed" not in costs
    torch.testing.assert_close(costs["progress"], 0.5 * progress)
    torch.testing.assert_close(sum(costs.values()), 0.5 * progress - 0.004)


def test_legacy_speed_terms_restore_only_cap_and_horizontal_speed_cost():
    progress = torch.tensor([0.06, 0.01, -0.04, 0.0])
    velocity = torch.tensor([[3., 0., 0.], [0., 0.5, 0.], [-1., 0., 1.], [0., 0., 4.]])
    off = torch.zeros(4, dtype=torch.bool)
    args = (progress, off, off, off, velocity, torch.ones(4, 3), torch.ones(4, 16), torch.ones(4, 4))
    new = reward_terms(Rewards(), *args, base_collision=off)
    old = reward_terms(Rewards(legacy_speed_terms=True), *args, base_collision=off)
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
        base_collision=torch.zeros_like(failed),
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


def test_base_impact_is_once_per_contact_even_between_controller_ticks():
    from go2w_nav.tasks.rewards.contact import base_collision_onset

    was_touching = torch.zeros(3, dtype=torch.bool)
    off = torch.zeros_like(was_touching)
    z = torch.zeros(3)
    history = torch.zeros(3, 4, 3)
    history[0, 2, :2] = 0.8  # One transient sample with norm > 1 N.
    history[1, :, 2] = 1.0  # Exactly at threshold.
    history[2, :, 0] = -100

    def tick(forces, rewards):
        nonlocal was_touching
        hit, was_touching = base_collision_onset(forces, was_touching)
        costs = reward_terms(
            rewards, z, off, off, off, torch.zeros(3, 3), torch.zeros(3, 3),
            torch.zeros(3, 16), torch.zeros(3, 4), base_collision=hit,
        )
        return costs["base_collision"].tolist()

    assert tick(history, Rewards()) == [0, 0, 0]
    was_touching.zero_()
    legacy = Rewards(base_collision=2.0)
    assert tick(history, legacy) == [-2, 0, -2]
    for _ in range(6):
        assert tick(history, legacy) == [0, 0, 0]
    was_touching[0] = False  # Reset only the first environment.
    assert tick(history, legacy) == [-2, 0, 0]
    assert tick(torch.zeros_like(history), legacy) == [0, 0, 0]
    assert tick(history, legacy) == [-2, 0, -2]
