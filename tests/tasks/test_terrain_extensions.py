"""Geometry, placement and gate semantics for the seven additional Planner tasks."""

import math

import numpy as np
import pytest
import torch

from go2w_nav.planner.config import NEW_FAMILIES, PlannerConfig, resolve_run
from go2w_nav.tasks.navigation.gates import Course
from go2w_nav.tasks.terrains import make_lane


@pytest.mark.parametrize("name", ("flat", *NEW_FAMILIES))
def test_training_tiles_and_ordered_targets(name):
    cfg = PlannerConfig.from_mapping(resolve_run(name, None, None)[0])
    cfg.validate()
    ids = torch.arange(6 * cfg.variants)
    course = Course(cfg, ids)
    course.reset(ids, ids // cfg.variants, ids % cfg.variants)
    for i in ids.tolist():
        level, variant = divmod(i, cfg.variants)
        lane = make_lane(name, level, variant, cfg.map_seed, "train", cfg.geometry)
        pts = np.concatenate([mesh.vertices for mesh in lane.meshes])
        assert np.isfinite(pts).all()
        np.testing.assert_allclose(pts[:, :2].min(0), [0, 0], atol=1e-6)
        np.testing.assert_allclose(pts[:, :2].max(0), [16, 6], atol=1e-6)
        gates = course.route_gates[i, : len(lane.gates)]
        targets = course.targets[i, : len(lane.gates)]
        assert (gates[:, 2] < targets[:, 0]).all() and (targets[:, 0] < gates[:, 3]).all()
        assert (targets[:, 0].diff() > 0).all()
        x, y, yaw = course.spawn[i].tolist()
        assert 0.3 < x < targets[0, 0] < 15.7 and abs(y) < course.half_width
        assert targets[-1, 0] < 15.7
        if name == "double_bridge":
            assert yaw == 0
            a, b = lane.pit
            assert x + 0.4 < a < b < targets[0, 0] and gates[0, 2] > b and gates[0, 4] == 1
            assert b - a == pytest.approx(cfg.geometry["distances"][level])
            beams = lane.meshes[3:]
            assert len(beams) == 2 and beams[0].bounds[1, 1] < beams[1].bounds[0, 1]
            for beam, sign in zip(beams, (-1, 1)):
                np.testing.assert_allclose(beam.bounds[:, 0], [a, b])
                assert beam.bounds[1, 2] == pytest.approx(0)
                assert beam.extents[1] == pytest.approx(cfg.geometry["widths"][level])
                assert beam.bounds[:, 1].mean() == pytest.approx(3 + sign * cfg.geometry["spacing"] / 2)
        if name == "flat":
            assert targets[0, 0] - x == pytest.approx([3, 4.5, 6, 7.5, 9, 11][level])
        if name == "stepping_stones":
            assert len(lane.gates) == cfg.geometry["counts"][level] + 1
            spacing = targets[:-1, 0].diff()
            expected = cfg.geometry["sides"][level] + cfg.geometry["gaps"][level]
            torch.testing.assert_close(spacing, torch.full_like(spacing, expected))
            assert (targets[:-1, 1].diff().abs() > 0.3).all()
            for pad in lane.meshes[3:]:
                np.testing.assert_allclose(pad.extents[:2], cfg.geometry["sides"][level])
        if name == "bar":
            bar = lane.meshes[1]
            assert bar.extents[0] == pytest.approx(0.02)
            assert np.count_nonzero(bar.vertices[:, 2] == bar.bounds[1, 2]) == 2
        if name == "slanted_landing":
            a, b = lane.pit
            c, d = lane.exit_pit
            assert c - b == pytest.approx(cfg.geometry["deck"])
            assert d - c == pytest.approx(b - a)
            assert lane.surfaces[0][2] > 0
            assert lane.meshes[2].bounds[1, 0] == pytest.approx(c)
            assert lane.meshes[3].bounds[0, 0] == pytest.approx(d)


def surface_center(course):
    x, z = course.gate[:, :2].unbind(-1)
    y = course.surfaces[course.tile, course.stage, 0]
    return torch.stack((x, y, z), -1)


def stand(course, xy, grade=0.0, *, steps=1, distance=None):
    root = course.targets[course.ids, course.stage].clone()
    root[:, 2] += 0.38
    feet = root[:, None].repeat(1, 4, 1)
    feet[:, :, :2] += xy
    feet[:, :, 2] = 0.086 + grade * feet[:, :, 1]
    zeros = torch.zeros(len(root))
    for step in range(1, steps + 1):
        result = course.advance(
            root,
            feet,
            torch.ones_like(feet[:, :, 0], dtype=torch.bool),
            -torch.ones_like(zeros),
            zeros,
            zeros,
            zeros + step,
            torch.ones_like(zeros, dtype=torch.bool),
            goal_distance=distance,
            speed_xy=zeros,
        )
    return result[:2]


def test_stones_wheel_credits_span_regions_and_reset_independently():
    ids = torch.arange(2)
    c = Course(PlannerConfig(terrain="stepping_stones"), ids)
    c.reset(ids, ids * 0, ids * 0)
    z = torch.zeros(2)
    root = c.targets[:, 0].clone()
    root[:, 2] += 0.38

    def touch(indices, *, steps=1, alive=None):
        idx = torch.tensor(indices)
        feet = c.targets[:, idx.clamp_min(0)].clone()
        feet[:, :, 2] += 0.086
        contacts = (idx >= 0).expand(2, -1)
        return c.advance(root, feet, contacts, z - 1, z, z, z + steps, ids >= 0 if alive is None else alive, speed_xy=z)

    # A later pad cannot award credit before the first one. Timeout also suppresses credit.
    assert not touch([1, -1, -1, -1])[0].any() and not c.new_wheels.any()
    assert touch([0, -1, -1, -1], steps=1500)[2].all() and not c.wheel_history.any()
    c.reset(ids, ids * 0, ids * 0)
    assert touch([0, -1, -1, -1])[0].all() and c.new_wheels.tolist() == [1, 1]
    # Same front wheel on the next pad, two new rear wheels on the previous one.
    assert touch([1, -1, 0, 0])[0].all() and c.new_wheels.tolist() == [3, 3]
    assert not touch([1, -1, 0, 0])[0].any() and not c.new_wheels.any()
    assert not touch([1, 0, 0, 0], alive=ids == 1)[0].any() and c.new_wheels.tolist() == [0, 1]
    assert c.stage.tolist() == [2, 2]
    c.reset(ids[:1], ids[:1], ids[:1])
    assert c.new_wheels.tolist() == [0, 1]
    assert touch([0, 0, 0, 0])[0].tolist() == [True, False]
    assert c.new_wheels.tolist() == [4, 0]
    assert c.stage.tolist() == [1, 2]


def test_stones_use_square_support_and_stop_at_actual_exit():
    ids = torch.arange(3)
    course = Course(PlannerConfig(terrain="stepping_stones"), ids)
    course.reset(ids, torch.tensor([0, 2, 5]), ids * 0)
    off_pad = torch.tensor([0.10, 0.41])
    gate, _ = stand(course, off_pad)
    assert not gate[2]
    course.reset(ids, torch.tensor([0, 2, 5]), ids * 0)
    xy = torch.tensor([[0.33, 0.31], [0.33, -0.31], [-0.33, 0.31], [-0.33, -0.31]])
    finish = course.targets[ids, course.counts[course.tile] - 1].clone()
    for _ in range(3):
        torch.testing.assert_close(course.goal(), finish)
        gate, won = stand(course, xy)
        assert gate.all() and not won.any()
    gate, won = stand(course, xy)
    assert gate.tolist() == [False, False, True] and not won.any()
    assert course.stage.tolist() == [3, 3, 4]
    torch.testing.assert_close(course.goal(), finish)
    assert not stand(course, xy, steps=13)[0].any()
    assert stand(course, xy)[1].tolist() == [True, True, False]
    assert stand(course, xy)[1].tolist() == [False, False, True]


@pytest.mark.parametrize("terrain", ["stepping_stones", "slanted_landing"])
@pytest.mark.parametrize("randomized", [True, False])
def test_dynamic_touch_must_match_current_surface_and_wheel(terrain, randomized):
    ids = torch.arange(8)
    c = Course(PlannerConfig(terrain=terrain, randomize_navigation=randomized), ids)
    c.reset(ids, ids * 0 + 5, ids * 0)
    root = surface_center(c)
    root[:, 0] -= 0.5  # Outside the N5 goal radius, even on the valid touch.
    root[:, 2] = 0.38
    root[6, 1] = 2.6  # Physical failure overrides the touch.
    feet = surface_center(c)[:, None].repeat(1, 4, 1)
    feet[:, :, 2] = 0.086
    contacts = torch.zeros_like(feet[:, :, 0], dtype=torch.bool)
    contacts[:, 0] = True
    contacts[1] = False
    feet[2, 0, 0] = c.table[c.tile[2], 0, 3] + 0.01  # Just past the physical edge.
    feet[3, 0, 2] -= 0.12  # Side contact below the top.
    feet[4, 0, 0] = c.table[c.tile[4], 1, 0]  # A later gate.
    feet[5, 0, 1] += 0.41 if terrain == "stepping_stones" else 2.6
    z = torch.zeros_like(ids, dtype=torch.float32)
    gate, won, failed, _ = c.advance(root, feet, contacts, z - 1, z - 1.2, z, ids, ids != 7, speed_xy=z)
    assert gate.tolist() == [True] + [False] * 7
    assert c.new_wheels.tolist() == [1] + [0] * 7
    assert not won.any() and failed[6] and c.stage.tolist() == gate.long().tolist()
    assert not c.advance(root, feet, contacts, z - 1, z - 1.2, z, ids, ids != 7, speed_xy=z)[0].any()


@pytest.mark.parametrize("terrain", ["stepping_stones", "slanted_landing"])
def test_touch_does_not_bypass_exit_radius_or_hold(terrain):
    ids = torch.tensor([0])
    c = Course(PlannerConfig(terrain=terrain), ids)
    c.reset(ids, ids + 5, ids)
    c.stage[:] = c.counts[c.tile] - 1
    xy = torch.zeros(4, 2)
    assert not stand(c, xy, steps=14)[0].item()
    assert not stand(c, xy, distance=c.goal_radius + 0.01)[0].item()
    assert not stand(c, xy, steps=14)[1].item()
    assert stand(c, xy)[1].item()


def test_cross_slope_checks_height_under_each_wheel():
    ids = torch.tensor([0])
    course = Course(PlannerConfig(terrain="slanted_landing"), ids)
    course.reset(ids, ids + 5, ids)
    xy = torch.tensor([[0.22, 0.32], [0.22, -0.32], [-0.22, 0.32], [-0.22, -0.32]])
    assert not stand(course, xy)[0].item()
    assert stand(course, xy, math.tan(math.radians(12)))[0].item()


def test_both_slanted_landing_gaps_fail_but_low_side_is_not_a_pit():
    from go2w_nav.tasks.terminations import physical_failures

    ids = torch.arange(3)
    c = Course(PlannerConfig(terrain="slanted_landing", variants=1), ids)
    c.reset(ids, torch.full_like(ids, 5), torch.zeros_like(ids))
    x = torch.stack([c.pits[5].mean(), c.exit_pits[5].mean(), c.table[5, 0, 0]])
    zeros = torch.zeros(3)
    root = torch.stack((x, zeros - 1.4, zeros + 0.04), -1)
    flags = physical_failures(
        c, root, torch.zeros(3, 4, 3), torch.zeros(3, 4, dtype=torch.bool), zeros - 1, zeros, zeros
    )
    assert flags["pit"].tolist() == [True, True, False]


@pytest.mark.parametrize("level", range(6))
def test_pillars_preserve_an_unobstructed_route(level):
    from go2w_nav.tasks.terrains.obstacle_field import layout
    from go2w_nav.planner.config import SPLITS, default_geometry

    params = default_geometry("obstacle_field")
    for split in SPLITS:
        for variant in range(4):
            rng = np.random.default_rng([123, SPLITS[split], level, variant])
            shift = 0 if split == "train" and variant == 0 else rng.uniform(-0.35, 0.35)
            posts, path = layout(level, shift, rng, params)
            assert len(posts) == params["counts"][level]
            margin = params["widths"][level] / 2
            assert np.max(abs(path[:, 1])) + margin <= 1.5 + 1e-8
            for a, b in zip(path, path[1:]):
                u = b - a
                t = ((posts[:, :2] - a) @ u / (u @ u)).clip(0, 1)
                clearance = np.linalg.norm(posts[:, :2] - a - t[:, None] * u, axis=1) - posts[:, 2]
                assert clearance.min() >= margin
            lane = make_lane("obstacle_field", level, variant, 123, split)
            assert len(lane.gates) == 1 and len(lane.meshes) == 1 + len(posts)
            for m, post in zip(lane.meshes[1:], posts):
                np.testing.assert_allclose(m.bounds.mean(0)[:2] - [0, 3], post[:2])
                assert m.extents[2] >= 1.6


def test_legacy_boulder_sampling_is_inside_summit_and_uses_collision_height():
    from go2w_nav.tasks.terrains.boulder import WHEEL_MARGIN

    cfg = PlannerConfig(terrain="boulder")
    cfg.course.navigation_version = 2
    ids = torch.arange(6 * cfg.variants * 64)
    course = Course(cfg, ids)
    course.reset(ids, ids // cfg.variants % 6, ids % cfg.variants)
    p = course.goal()
    left, right = course.gate[:, 2:4].T
    assert ((p[:, 0] - left >= WHEEL_MARGIN) & (right - p[:, 0] >= WHEEL_MARGIN)).all()
    assert (p[:, 1].abs() + WHEEL_MARGIN <= course.surfaces[course.tile, 0, 1]).all()
    for tile in range(6 * cfg.variants):
        level, variant = divmod(tile, cfg.variants)
        points = p[course.tile == tile].numpy()
        assert (np.ptp(points[:, :2], axis=0) > 0.01).all()
        rock = make_lane("boulder", level, variant, cfg.map_seed, cfg.split, cfg.geometry).meshes[1]
        # Verify the point lies on the hull using all original 3D face equations.
        dist = ((points[:, None, :] + [0, 3, 0] - rock.triangles[:, 0]) * rock.face_normals).sum(-1)
        np.testing.assert_allclose(dist.max(axis=1), 0.0, atol=1e-5)


@pytest.mark.parametrize("randomized", [True, False])
def test_boulder_requires_ordered_summit_and_exit(randomized):
    from go2w_nav.tasks.navigation.support import summit_height

    ids = torch.arange(6)
    c = Course(PlannerConfig(terrain="boulder", randomize_navigation=randomized), ids)
    c.reset(ids, ids, ids * 0)
    root = surface_center(c)
    root[:, 2] += 0.38
    feet = root[:, None].repeat(1, 4, 1)
    feet[:, :, :2] += torch.tensor([[0.2, 0.19], [0.2, -0.19], [-0.2, 0.19], [-0.2, -0.19]])
    feet[:, :, 2] = summit_height(c.summit_planes[c.tile], feet[:, :, :2]) + 0.086
    z = torch.zeros(len(ids))
    contacts = torch.ones(len(ids), 4, dtype=torch.bool)

    def hold(pos, wheels, duration):
        for step in range(duration):
            gate, won, failed, _ = c.advance(pos, wheels, contacts, z - 1, z, z, z + step, z == 0, speed_xy=z)
            assert not failed.any()
        return gate, won

    exit_root = c.targets[:, 1].clone() if randomized else torch.stack((c.table[c.tile, 1, 0], z, z), -1)
    torch.testing.assert_close(c.goal(), exit_root)
    exit_root[:, 2] = 0.38
    exit_feet = feet.clone()
    exit_feet[:, :, :2] += (exit_root - root)[:, None, :2]
    exit_feet[:, :, 2] = 0.086
    assert not hold(exit_root, exit_feet, 15)[0].any()
    off_edge = feet.clone()
    off_edge[:, :, 1] = 0.75
    assert not hold(root, off_edge, 15)[0].any()
    contacts[:, 1:] = False
    gate, won = hold(root, feet, 1)
    assert gate.all() and not won.any()
    torch.testing.assert_close(c.goal()[:, :2], exit_root[:, :2])
    contacts[:] = True
    assert not hold(exit_root, exit_feet, 14)[1].any()
    assert hold(exit_root, exit_feet, 1)[1].all()


@pytest.mark.parametrize("name", ["bar", "gap", "high_platform", "random_rough", "boulder", "stepping_stones"])
def test_wide_y_sampling_and_boundaries(name):
    from go2w_nav.tasks.terminations import physical_failures

    ids = torch.arange(1024)
    c = Course(PlannerConfig(terrain=name), ids)
    c.reset(ids, ids * 0 + 5, ids % 4)
    assert c.half_width == c.support.half_width == 2.5
    for y in (c.spawn[:, 1], c.targets[:, -1, 1]):
        assert y.min() < -2 and y.max() > 2 and y.abs().max() <= 2.1
    z = torch.zeros(len(ids))
    root = torch.stack((z + 1.5, z + 2.49, z + 0.38), -1)
    root[::2, 1] = -2.51
    flags = physical_failures(c, root, root[:, None], (z > 0)[:, None], z - 1, z, z)
    assert torch.equal(flags["outside"], ids % 2 == 0)


@pytest.mark.parametrize("name", ["low_pass", "boxes", "double_bridge", "obstacle_field"])
def test_narrow_routes_randomize_within_safe_limits(name):
    ids = torch.arange(128)
    c = Course(PlannerConfig(terrain=name), ids)
    c.reset(ids, ids * 0 + 5, ids % 4)
    assert c.half_width == c.support.half_width == 1.5
    assert c.spawn[:, 1].abs().max() <= 1.2
    assert c.targets[:, :, 1].abs().max() <= 1.15
    assert c.spawn[:, 1].std() > 0.05 and c.targets[:, -1, 1].std() > 0.2


@pytest.mark.parametrize("name", ["flat", "double_bridge", "obstacle_field"])
def test_endpoint_sampling_respects_approach_exit_and_partial_reset(name):
    ids = torch.arange(6 * 4 * 8)
    c = Course(PlannerConfig(terrain=name), ids)
    levels, variants = ids % 6, (ids // 6) % 4
    c.reset(ids, levels, variants)
    spawn, targets = c.spawn.clone(), c.targets.clone()
    assert (spawn[:, 0] >= 0.85).all()
    assert (targets[:, 0, 0] > c.gate[:, 2] + 0.44).all()
    assert (targets[:, 0, 0] < c.gate[:, 3] - 0.44).all()
    if name == "double_bridge":
        assert (spawn[:, 2] == 0).all()
        assert (spawn[:, 0] <= c.pits[c.tile, 0] - 0.65 + 1e-6).all()
        assert spawn[:, 1].abs().max() <= 0.30
    elif name == "obstacle_field":
        assert (spawn[:, 0] < c.edges[c.tile] - 0.60).all()
    c.reset(ids[::2], levels[::2], variants[::2])
    for prev, now in ((spawn, c.spawn), (targets, c.targets)):
        assert torch.equal(prev[1::2], now[1::2])
        assert not torch.equal(prev[::2], now[::2])


def test_legacy_bridge_heading_and_platform_hold():
    ids = torch.arange(12)
    for name in ("double_bridge", "high_platform"):
        cfg = PlannerConfig(terrain=name)
        cfg.course.navigation_version = 1
        c = Course(cfg, ids)
        c.reset(ids, ids % 6, ids % 4)
        if name == "double_bridge":
            assert torch.allclose(c.spawn[:, 2].abs(), torch.full((12,), math.pi / 2))
            assert not c.spawn[:, 1].any() and not c.goal()[:, 1].any()
        else:
            root = c.goal().clone()
            feet = root[:, None, :].repeat(1, 4, 1)
            root[:, 2] += 0.38
            feet[:, :, 2] += 0.086
            z = torch.zeros(len(ids))
            for step in range(15):
                gate, won, _, _ = c.advance(root, feet, feet[:, :, 2] > 0, z - 1, z, z, z + step, z == 0, speed_xy=z)
                assert bool(gate.all()) == (step == 14) and not won.any()
