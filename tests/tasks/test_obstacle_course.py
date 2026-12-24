import numpy as np
import pytest
import torch

from go2w_nav.planner.config import NINE_FAMILIES, PlannerConfig, Rewards, resolve_run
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


def episode(name, version=3):
    ids = torch.zeros(1, dtype=torch.long)
    cfg = PlannerConfig(terrain=name, num_envs=1, variants=1, randomize_navigation=False)
    cfg.course.navigation_version = version
    c = Course(cfg, ids)
    c.reset(ids, ids, ids)
    return c


def advance(c, x, z, contacts=4, back=None, y=0.0, steps=1, height=0.38, speed=0.0):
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
        speed_xy=torch.tensor([speed]),
    )


@pytest.mark.parametrize("terrain", ["bar", "high_platform"])
def test_finish_stop_only_on_last_gate(terrain):
    cfg, _ = resolve_run(terrain, None, None)
    assert cfg["course"]["final_stop_speed"] == 0.2
    c = PlannerConfig.from_mapping(cfg)
    c.randomize_navigation = False
    c.validate()
    ids = torch.tensor([0])
    course = Course(c, ids)
    course.reset(ids, ids, ids)
    if terrain == "high_platform":
        x, z = course.gate[0, :2].tolist()
        gate, win, failed, _ = advance(course, x, z, contacts=4, speed=1.5)
        assert gate and not win and not failed and course.stop_ticks.item() == 0
    x, _, z = course.goal()[0].tolist()
    for _ in range(15):
        assert not advance(course, x, z, speed=1.5)[0]
    assert course.reached_finish.item()
    for speed, y in [(0.2, 0), (0.0, 0.81)]:
        for _ in range(14):
            assert not advance(course, x, z, speed=0.19)[1]
        assert not advance(course, x, z, speed=speed, y=y)[1]
        assert course.stop_ticks.item() == 0
    for _ in range(14):
        assert not advance(course, x, z, speed=0.19)[1]
    assert advance(course, x, z, speed=0.19)[1]
    course.reset(ids, ids, ids)
    assert not course.reached_finish.item() and course.stop_ticks.item() == 0
    if terrain == "bar":
        for _ in range(15):
            assert not advance(course, x, z, speed=0.0, contacts=0)[1]
        assert advance(course, x, z, speed=0.8, steps=1500)[3]["timeout"]


def test_flat_finish_preserves_historical_support_only_for_old_checkpoints():
    from dataclasses import asdict

    ids = torch.tensor([0])
    cfg = PlannerConfig(terrain="flat", num_envs=1, randomize_navigation=False)
    saved = asdict(cfg)
    del saved["course"]["strict_finish"]
    previous = PlannerConfig.from_mapping(resolve_run(None, None, {"config": saved, "ppo": {}})[0])
    for settings, expected in ((cfg, False), (previous, True)):
        course = Course(settings, ids)
        course.reset(ids, ids, ids)
        x = course.goal()[0, 0].item()
        for _ in range(15):
            _, win, _, _ = advance(course, x, 0.0, contacts=2)
        assert win.item() is expected


def test_legacy_strict_platform_two_gates_once_no_skipping():
    c = episode("high_platform", version=2)
    height = c.gate[0, 1].item()
    for _ in range(20):
        assert not advance(c, 8.0, 0.0)[0]
    assert not advance(c, 5.0, height, contacts=0)[0]
    # Strict elevated summit requires all 4 wheels grounded on the platform top before switching to Gate 2.
    assert not advance(c, 5.0, height, contacts=1)[0]
    assert not advance(c, 5.0, height, contacts=3)[0]
    gate, win, fail, _ = advance(c, 5.0, height, contacts=4)
    assert gate and not win and not fail
    assert not advance(c, 5.0, height)[0] and c.stage == 1
    for _ in range(14):
        assert not advance(c, 8.0, 0.0)[0]
    gate, win, fail, _ = advance(c, 8.0, 0.0)
    assert gate and win and not fail


def test_platform_one_wheel_passes_and_later_wheels_earn_only_their_share():
    from go2w_nav.tasks.rewards.navigation import navigation_terms

    c = episode("high_platform")
    h = c.gate[0, 1].item()
    for _ in range(16):
        assert not advance(c, 8.0, 0.0)[0]  # Cannot skip the platform.
    for contacts, passed, bonus in [(0, False, 0), (1, True, .1), (0, False, 0), (1, False, 0),
                                    (3, False, .2), (4, False, .1), (4, False, 0)]:
        gate, win, failed, _ = advance(c, 5.0, h, contacts=contacts, speed=1.2)
        assert gate.item() == passed and not win and not failed
        terms = navigation_terms(c.c.reward, torch.zeros(1), gate, win, failed, new_wheels=c.new_wheels)
        assert terms["gate"].item() == pytest.approx(bonus)
    assert c.stage.item() == 1
    assert c.stop_ticks.item() == 0
    for _ in range(15):
        assert not advance(c, 8.0, 0.0, contacts=1)[0]
    for _ in range(14):
        assert not advance(c, 8.0, 0.0)[0]
    gate, win, failed, _ = advance(c, 8.0, 0.0)
    terms = navigation_terms(c.c.reward, torch.zeros(1), gate, win, failed, new_wheels=c.new_wheels)
    assert win and terms["gate"].item() == 0 and terms["finish"].item() == 3


@pytest.mark.parametrize("legacy", [True, False])
def test_rear_wheel_drop_only_terminates_legacy_runs(legacy):
    c = episode("gap")
    c.c.course.terminate_pit_contacts = legacy
    ids = torch.tensor([0])
    c.reset(ids, torch.tensor([5]), ids)
    a, b = c.pits[c.tile[0]].tolist()
    # Root and front wheels on far bank (x = b + 0.05, z = 0.20), rear wheels inside pit at z = -0.25 (< -0.12)
    root = torch.tensor([[b + 0.05, 0.0, 0.20]])
    feet = torch.tensor(
        [[[b + 0.18, 0.15, 0.086], [b + 0.18, -0.15, 0.086], [b - 0.15, 0.15, -0.25], [b - 0.15, -0.15, -0.25]]]
    )
    _, win, failed, flags = c.advance(
        root,
        feet,
        torch.tensor([[True, True, False, False]]),
        torch.tensor([-0.95]),
        torch.zeros(1),
        torch.zeros(1),
        torch.tensor([10]),
        torch.tensor([True]),
        speed_xy=torch.zeros(1),
    )
    assert flags["pit"].item() == failed.item() == legacy and not win.item()


@pytest.mark.parametrize("terrain", ["gap", "high_platform", "pyramid_stairs_inv", "pyramid_stairs"])
def test_legacy_pit_wall_per_tick_cost_and_recovery(terrain):
    from go2w_nav.tasks.rewards.contact import contact_terms

    c = episode(terrain)
    c.c.reward.pit_contact = 0.0
    c.c.reward.pit_wall = 2.5
    x = c.pits[c.tile[0]].mean().item() if terrain == "gap" else 5.0
    root = torch.tensor([[x, 0., 0.32]])
    feet = torch.tensor([[[x, 0., 0.086]] * 4])
    force = torch.zeros(1, 4, 4, 3)
    force[0, 2, :, 0] = 0.6
    z = torch.zeros(1)

    def tick():
        _, _, failed, flags = c.advance(
            root, feet, torch.ones(1, 4, dtype=torch.bool), z - 1, z, z, torch.ones(1, dtype=torch.long),
            torch.ones(1, dtype=torch.bool), speed_xy=z, foot_forces_hist=force, leg_forces_hist=torch.ones(1, 4, 12),
        )
        assert not failed.item() and not flags["pit"].item()
        return contact_terms(
            c.c.reward, force[..., 2], z, pit_wall_severity=c.pit_wall_severity
        )["pit_wall"].item()

    feet[..., 2] = 0.056
    assert tick() == pytest.approx(0., abs=1e-7)
    feet[..., 2] = 0.036
    assert tick() == pytest.approx(-0.02 if terrain == "gap" else 0.)
    feet[..., 2] = -0.03
    assert sum(tick() for _ in range(10)) == pytest.approx(-0.5 if terrain == "gap" else 0.)
    force[..., 2] = 0.5  # Vertical support dominates, despite high horizontal force.
    assert tick() == 0
    force.zero_()
    force[0, 0, 0, 0] = 0.6
    feet[0, 0, 2] = 0.086  # Other wheels are low, but only the raised wheel has force.
    assert tick() == 0
    feet[..., 2] = 0.086
    assert tick() == 0


@pytest.mark.parametrize("terrain", ["gap", "slanted_landing", "high_platform", "pyramid_stairs_inv", "pyramid_stairs"])
def test_any_pit_contact_costs_once_per_tick_and_clears(terrain):
    from go2w_nav.tasks.rewards.contact import contact_terms

    c = episode(terrain)
    has_void = terrain in ("gap", "slanted_landing")
    span = c.exit_pits if terrain == "slanted_landing" else c.pits
    x = span[c.tile[0]].mean().item() if has_void else 5.0
    root = torch.tensor([[x, 0., 0.32]])
    z = torch.zeros(1)
    active = torch.ones(1, dtype=torch.bool)

    def tick(height, push, hook, expected):
        feet = torch.tensor([[[x, 0., height]] * 4])
        force = torch.zeros(1, 4, 4, 3)
        force[:, 0, :, 0] = 0.31 if push else 0.30
        leg = torch.full((1, 4, 12), 0.26 if hook else 0.25)
        _, _, failed, flags = c.advance(
            root, feet, active[:, None].expand(-1, 4), z - 1, z, z, active.long(), active, speed_xy=z,
            prev_feet=feet, foot_forces_hist=force, leg_forces_hist=leg,
        )
        assert not failed.item() and not flags["pit"].item()
        assert c.pit_contact_count.item() == (expected if has_void else 0)
        terms = contact_terms(
            c.c.reward, force[..., 2], z, pit_contact_count=c.pit_contact_count,
            pit_wall_severity=c.pit_wall_severity,
        )
        assert "pit_wall" not in terms
        assert terms["pit_contact"].item() == pytest.approx(-0.05 if has_void and expected else 0.)

    tick(-0.011, False, False, 1)  # Drop only.
    tick(0.044, True, False, 1)  # The original wall condition pays the full fixed cost.
    tick(0.045, True, True, 0)  # Exactly at the lip threshold.
    tick(0.036, False, True, 1)
    tick(-0.011, True, False, 2)
    tick(-0.011, False, True, 2)
    tick(0.036, True, True, 2)
    tick(-0.011, True, True, 3)
    tick(-0.011, True, True, 3)
    tick(0.086, True, True, 0)
    if has_void:
        root[:, 2] = 0.03
        flags = c.advance(root, torch.zeros(1, 4, 3), active[:, None].expand(-1, 4),
                          z - 1, z, z, active.long(), active, speed_xy=z)[-1]
        assert flags["pit"].item()


def test_pit_sweep_preserves_recovery_and_excludes_stone_tops():
    from go2w_nav.tasks.terminations import physical_failures

    z = torch.zeros(1)
    root = torch.tensor([[4., 0., 0.32]])
    forces = torch.zeros(1, 4, 4, 3)
    forces[..., 0] = 0.4
    for name in ("gap", "stepping_stones"):
        c = episode(name)
        if name == "gap":
            x, y = c.pits[c.tile[0]].mean().item(), 0.
        else:
            deck = c.decks[c.tile[0], 0]
            x, y = deck[:2].mean().item(), deck[2:4].mean().item()
        prev = torch.tensor([[[x, y, -0.06]] * 4])
        feet = prev.clone()
        feet[..., 2] = 0.086
        flags = physical_failures(
            c, root, feet, torch.ones(1, 4, dtype=torch.bool), z - 1, z, z, prev_feet=prev,
            foot_forces_hist=forces, leg_forces_hist=torch.ones(1, 4, 12),
        )
        assert not flags["pit"].item()
        assert c.pit_contact_count.item() == (3 if name == "gap" else 0)
        assert c.pit_wall_severity.item() == 0.0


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
    radii = torch.tensor([0.8, 0.65, 0.5, 0.4, 0.3, 0.2])
    torch.testing.assert_close(course.goal_radius, radii)
    course.reset(ids[1:2], ids[5:], ids[:1])
    radii[1] = 0.20
    torch.testing.assert_close(course.goal_radius, radii)
    cfg.curriculum = False
    cfg.nav_level = 0
    cfg.validate()
    course.reset(ids, ids, ids % cfg.variants)
    torch.testing.assert_close(course.goal_radius, torch.full((6,), 0.8))


def test_gap_stop_window_requires_horizontal_distance_inside_radius():
    c = episode("gap")
    ids = torch.tensor([0])
    c.reset(ids, torch.tensor([5]), ids)
    x = c.goal()[0, 0].item()
    for _ in range(15):
        assert not advance(c, 8.8, 0.0, y=1.0)[1]
    # Both offsets are below 0.2 m, but their Euclidean norm is larger.
    assert not advance(c, x + 0.16, 0.0, y=0.16)[1]
    for _ in range(14):
        assert not advance(c, x, 0.0, y=0.2)[1]
    assert advance(c, x, 0.0, y=0.2)[1]


def test_legacy_platform_enforces_radius_on_both_goals():
    c = episode("high_platform", version=2)
    height = c.gate[0, 1].item()
    for _ in range(15):
        assert not advance(c, 5.0, height, y=1.1)[0]
    assert not advance(c, 5.0, height, y=0.81)[0]
    assert advance(c, 5.0, height, y=0.80)[0]
    for _ in range(15):
        assert not advance(c, 8.0, 0.0, y=1.1)[1]
    for _ in range(14):
        assert not advance(c, 8.0, 0.0, y=0.80)[1]
    assert advance(c, 8.0, 0.0, y=0.80)[1]


def test_legacy_area_only_gap():
    ids = torch.tensor([0])
    cfg = PlannerConfig(terrain="gap", num_envs=1, randomize_navigation=False)
    cfg.course.goal_radii = None
    cfg.course.final_stop_speed = None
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
    direction = torch.atan2(goals[:, -1, 1] - y, goals[:, -1, 0] - x)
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


def test_platform_observation_and_progress_keep_exit_while_scoring_surface_once():
    from types import SimpleNamespace

    from go2w_nav.tasks.observations import observation
    from go2w_nav.tasks.rewards.navigation import navigation_terms

    ids = torch.tensor([0])
    c = Course(PlannerConfig(terrain="high_platform", num_envs=1), ids)
    c.reset(ids, ids + 5, ids)
    finish = c.targets[:, 1].clone()
    x, z = c.gate[0, :2].tolist()
    pos = torch.tensor([[x, 1.1, z + 0.38]])
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    env = SimpleNamespace(
        course=c, origin=torch.zeros_like(pos), occ=None, skills=SimpleNamespace(proprio=lambda: None),
        robot=SimpleNamespace(data=SimpleNamespace(root_pos_w=pos, root_quat_w=quat)),
        vision_queue=SimpleNamespace(scan_pos_w=pos, scan_quat_w=quat),
    )
    # Same robot pose, different gate state. No intermediate coordinate or stage in the observation.
    for bonus in (0.4, 0.0):
        obs = observation(env)
        assert set(obs) == {"occ", "proprio", "goal", "scan_delta"}
        torch.testing.assert_close(obs["goal"], finish - pos)
        before = (c.goal() - pos)[:, :2].norm(dim=-1)
        gate, won, failed, _ = advance(c, x, z, y=1.1, speed=1.0)
        progress = before - (c.goal() - pos)[:, :2].norm(dim=-1)
        terms = navigation_terms(c.c.reward, progress, gate, won, failed, new_wheels=c.new_wheels)
        assert terms["gate"].item() == pytest.approx(bonus) and terms["progress"].item() == 0
        assert c.stage.item() == 1 and not won and not failed


def test_legacy_random_goal_uses_its_own_y_and_switches_without_resampling():
    ids = torch.tensor([0])
    cfg = PlannerConfig(terrain="high_platform", num_envs=1)
    cfg.course.navigation_version = 2
    c = Course(cfg, ids)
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


def test_usd_wheel_centers_true_void_decks_and_pit_wall_climb():
    import math
    from go2w_nav.tasks.terminations import wheel_center_offsets, wheel_cylinder_centers

    offsets = torch.tensor(wheel_center_offsets(("FR_foot", "FL_foot", "RR_foot", "RL_foot")))
    assert offsets.tolist() == pytest.approx([-0.048, 0.048, -0.048, 0.048])
    pos = torch.zeros(1, 4, 3)
    angle = math.radians(25.0)
    quat = torch.tensor([[[math.cos(angle / 2), math.sin(angle / 2), 0.0, 0.0]] * 4])
    shifted = wheel_cylinder_centers(pos, quat, offsets)
    assert shifted[0, 1, 2].item() == pytest.approx(0.048 * math.sin(angle), abs=1e-6)
    assert shifted[0, 0, 2].item() == pytest.approx(-0.048 * math.sin(angle), abs=1e-6)

    # Stepping stones: wheel on stone pad is safe even if slightly depressed; wheel in inter-stone void below -0.01 fails.
    ids = torch.zeros(1, dtype=torch.long)
    stones = Course(PlannerConfig(terrain="stepping_stones", num_envs=1, variants=1, randomize_navigation=False), ids)
    stones.c.course.terminate_pit_contacts = True
    stones.reset(ids, torch.tensor([5]), ids)
    d0 = stones.decks[stones.tile[0], 0]
    pad_cx, pad_cy = float((d0[0] + d0[1]) * 0.5), float((d0[2] + d0[3]) * 0.5)
    root = torch.tensor([[pad_cx, pad_cy, 0.35]])
    on_pad_feet = torch.tensor([[[pad_cx, pad_cy, -0.005]] * 4])
    _, _, failed_pad, flags_pad = stones.advance(
        root, on_pad_feet, torch.ones(1, 4, dtype=torch.bool), torch.tensor([-1.0]),
        torch.zeros(1), torch.zeros(1), torch.tensor([5]), torch.tensor([True]), speed_xy=torch.zeros(1),
    )
    assert not flags_pad["pit"].item() and not failed_pad.item()

    in_void_feet = on_pad_feet.clone()
    in_void_feet[0, 2, 0] = float(d0[0]) - 0.15  # 15 cm before stone 0 inside pit void
    in_void_feet[0, 2, 2] = -0.02
    _, _, failed_void, flags_void = stones.advance(
        root, in_void_feet, torch.ones(1, 4, dtype=torch.bool), torch.tensor([-1.0]),
        torch.zeros(1), torch.zeros(1), torch.tensor([5]), torch.tensor([True]), speed_xy=torch.zeros(1),
    )
    assert flags_void["pit"].item() and failed_void.item()

    # Gap 5 ms swept trajectory + pit-wall climbing caught even when end-of-tick wheel bounced back above lip.
    gap = episode("gap")
    gap.c.course.terminate_pit_contacts = True
    gap.reset(ids, torch.tensor([5]), ids)
    a, b = gap.pits[gap.tile[0]].tolist()
    prev_feet = torch.tensor([[[b - 0.08, 0.19, 0.02]] * 4])
    end_feet = torch.tensor([[[b + 0.01, 0.19, 0.04]] * 4])
    foot_hist = torch.zeros(1, 4, 4, 3)
    foot_hist[0, 2, 0, 0] = -0.60  # Horizontal pit-wall slam > 0.30 W_env & > 1.5 F_z while z < +0.045 m
    _, _, failed_wall, flags_wall = gap.advance(
        torch.tensor([[b - 0.05, 0.0, 0.32]]), end_feet, torch.ones(1, 4, dtype=torch.bool),
        torch.tensor([-0.98]), torch.zeros(1), torch.zeros(1), torch.tensor([8]), torch.tensor([True]),
        prev_feet=prev_feet, foot_forces_hist=foot_hist, speed_xy=torch.zeros(1),
    )
    assert flags_wall["pit"].item() and failed_wall.item()


def test_gait3_vanilla_ppo_routing_logprob_and_entropy_consistency():
    import math
    from types import SimpleNamespace
    from go2w_nav.algorithms.hybrid_ppo.optimizer import update
    from go2w_nav.planner.networks.actor_critic import NavigationActorCritic

    model = NavigationActorCritic(4, skill_set="gait3")
    obs = {
        "occ": torch.zeros(4, 2, 18, 32, 48),
        "proprio": torch.zeros(4, 65),
        "goal": torch.zeros(4, 3),
        "scan_delta": torch.zeros(4, 4),
    }
    # 1 free decision (all 4 skills legal) + 3 locked decisions (only skill 0 legal).
    allowed = torch.tensor(
        [[True, True, True, True], [True, False, False, False], [True, False, False, False], [True, False, False, False]]
    )
    sampled = model.sample(obs, allowed=allowed, deterministic=False)
    eval_lp, _, ent = model.evaluate(
        obs, sampled["skill"], sampled["raw_command"], allowed=allowed,
        command_mask=sampled["command_mask"], return_entropy_components=True,
    )
    torch.testing.assert_close(eval_lp, sampled["log_prob"], atol=1e-6, rtol=1e-6)

    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    args = SimpleNamespace(
        epochs=1, batch_size=4, microbatch_size=2, target_kl=1.0,
        skill_entropy=0.005, command_entropy=0.0, mode_entropy=0.0, amp_bf16=False,
    )
    data = {
        "proprio": obs["proprio"], "goal": obs["goal"], "scan_delta": obs["scan_delta"],
        "occ_id": torch.arange(4), "skill": sampled["skill"], "raw_command": sampled["raw_command"],
        "allowed": allowed, "command_mask": sampled["command_mask"],
        "log_prob": sampled["log_prob"].detach(), "value": sampled["value"].detach(),
        "adv": torch.tensor([1.0, -0.5, 0.2, -0.7]), "returns": torch.zeros(4),
    }
    stats = update(model, SimpleNamespace(read=lambda idx: obs["occ"][idx]), args, data, opt)
    assert stats["skill_entropy"] == pytest.approx(0.25 * math.log(4.0), abs=1e-3)
