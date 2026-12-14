from dataclasses import replace

import pytest
import torch

from go2w_nav.multi_terrain_nav.config import NINE_FAMILIES, PlannerConfig, training_settings
from go2w_nav.multi_terrain_nav.course import ObstacleCourse, assign_families
from go2w_nav.multi_terrain_nav.ppo import terrain_statistics
from go2w_nav.multi_terrain_nav.regularization import action_differences
from go2w_nav.multi_terrain_nav.terrains.layout import course_layout


def isolated(name, **kwargs):
    cfg = PlannerConfig(**training_settings(kwargs, name))
    cfg.validate()
    return cfg


def test_explicit_assignment_and_split_safeguards():
    with pytest.raises(ValueError):
        training_settings({}, None)
    for args in (dict(cross_terrain_probability=.1), dict(navigation_version=1),
                 dict(split='test'), dict(conditional_flow=False), dict(initial_course=5)):
        with pytest.raises(ValueError):
            isolated('gap', **args)
    mixed = isolated('mixed', cross_terrain_probability=0.)
    assert assign_families(torch.arange(9), mixed).tolist() == list(range(9))
    assert not isolated('gap', action_mapping='direct').conditional_flow


def build(cfg):
    ids = torch.arange(cfg.num_envs)
    course = ObstacleCourse(cfg, ids)
    centers = torch.tensor([[(t.slot//9-2.5)*16, (t.slot%9-4)*16, 0.] for t in course.tiles])

    def cast(points, from_above=True):
        xy = points[:, :, :2] - centers[:, None, :2]
        shape = course.geometry
        delta = (xy - shape[:, None, :2]).abs() - shape[:, None, 2:4]
        floor = torch.zeros_like(points[:, :, 2])
        if cfg.terrain == 'high_platform':
            return (delta < 0).all(-1) * shape[:, None, 4]
        if cfg.terrain == 'low_pass' and from_above:
            return (delta < 0).all(-1) * (shape[:, None, 4]+.15)
        if cfg.terrain == 'gap':
            return -(delta < 0).any(-1).float()
        return floor

    course.build(centers.view(6, 9, 3), cast)
    return course


@pytest.mark.parametrize('name', NINE_FAMILIES)
def test_shuffled_layout_splits_and_rank_reproducibility(name):
    cfg = isolated(name, num_envs=18, env_offset=101, initial_course=3)
    ids = torch.arange(18)
    assert assign_families(ids, cfg).eq(NINE_FAMILIES.index(name)).all()
    course = build(cfg)
    slots = [t.slot for t in course.tiles]
    assert sorted(slots) == list(range(54)) and slots != sorted(slots)
    for level in range(6):
        group = [t for t in course.tiles if t.level == level]
        assert len(group) == len({t.difficulty for t in group}) == 9
        assert all(int(t.difficulty*6) == level for t in group)
    val = replace(cfg, curriculum=False, split='validation')
    test = replace(val, split='test')
    assert course.tiles != course_layout(name, val.map_seed) != course_layout(name, test.map_seed)
    rank = build(replace(cfg, env_offset=110, num_envs=9))
    levels = ids % 6
    spawn = course.reset(ids, levels, .45)
    rank.reset(ids[:9], levels[9:], .45)
    assert torch.equal(course.tile//9, levels)
    assert course.yaw.eq(torch.pi / 4 if name == 'gap' else 0.).all()
    for field in ['tile', 'yaw', 'goal', 'start']:
        torch.testing.assert_close(getattr(course, field)[9:], getattr(rank, field))
    tile = course.tile.clone()
    course.reset(ids[:9], levels, .45)
    assert (course.tile[:9] != tile[:9]).any()
    torch.testing.assert_close(course.start[9:], spawn[9:])
    assert torch.equal(course.tile[9:], tile[9:])
    assert course.segment.eq(1).all()


@pytest.mark.parametrize('name', NINE_FAMILIES)
def test_distance_and_alternation_from_actual_pose(name):
    course = build(isolated(name, num_envs=54))
    ids = torch.arange(54)
    levels = ids//9
    course.reset(ids, levels, .45)
    course.tile[:] = ids  # exercise every physical instance
    course.stage[:] = ids%5
    course.segment.zero_()
    position = course.spawn.clone()
    position[:, 2] += .45
    for j in range(4):
        course.new_goal(ids, position, course.yaw)
        target = course.goal - course.centers
        source = position - course.centers
        assert torch.equal(course.tile, ids)
        torch.testing.assert_close(course.start, position)
        assert target[:, :2].abs().max() <= 7.
        dist = (target-source).norm(dim=1)
        assert (dist >= .5-1e-5).all()
        assert (dist[~course.extended] <= course.cap[course.stage[~course.extended]]+1e-5).all()
        geom = course.geometry
        diff = target[:, :2]-geom[:, :2]
        if name == 'gap':
            assert ((diff * (source[:, :2]-geom[:, :2]) < 0).any(1)).all()
            assert (diff.abs()-geom[:, 2:4] >= .8-1e-5).all()
            assert course.extended[course.stage == 0].all()
        elif name in ('low_pass', 'high_platform'):
            assert ((diff.abs() < geom[:, 2:4]).all(-1) == (j%2 == 0)).all()
            if j%2 == 0 and name == 'low_pass':
                assert (target[:, 2] < geom[:, 4]).all()
            if j%2 == 0 and name == 'high_platform':
                torch.testing.assert_close(target[:, 2], geom[:, 4]+.43)
        else:
            assert not course.extended.any()
        position = course.goal.clone()
        position[:, 0] += .01


@pytest.mark.parametrize('name', NINE_FAMILIES)
def test_initial_forward_goals_across_tiles(name):
    ids = torch.arange(54)
    course = build(isolated(name, num_envs=len(ids)))
    course.reset(ids, ids // 9, .45)
    course.tile[:] = ids
    course.segment.zero_()
    position = course.spawn.clone()
    position[:, 2] += .45
    course.new_goal(ids, position, course.yaw)
    dx, dy = (course.goal - position)[:, :2].unbind(-1)
    along = dx * course.yaw.cos() + dy * course.yaw.sin()
    assert (along >= torch.hypot(dx, dy) * 2**-.5 - 1e-5).all()
    assert torch.unique((course.goal - position)[:, :2].round(decimals=2), dim=0).shape[0] > 5


def test_new_goal_uses_measured_heading_and_opens_to_full_circle():
    from go2w_nav.multi_terrain_nav.geometry import yaw_from_quat
    ids = torch.arange(512)
    course = build(isolated('random_rough', num_envs=len(ids)))
    position = course.reset(ids, ids % 6, .45)
    half = (ids % 4).float() * (torch.pi / 4)
    zero = torch.zeros_like(half)
    heading = yaw_from_quat(torch.stack((half.cos(), zero, zero, half.sin()), -1))
    for stage, limit in enumerate((45, 60, 90, 135, 180)):
        course.stage.fill_(stage)
        course.new_goal(ids, position, heading)
        dx, dy = (course.goal - position)[:, :2].unbind(-1)
        diff = torch.atan2(dy, dx) - heading
        angles = torch.rad2deg(torch.atan2(diff.sin(), diff.cos()).abs())
        assert limit-10 < angles.max() <= limit+.001
        assert torch.equal(course.segment_yaw, heading)
        assert course.yaw.eq(0.).all()


def test_forward_sampling_falls_back_without_leaving_tile_and_preserves_legacy():
    ids = torch.arange(128)
    cfg = isolated('random_rough', num_envs=len(ids))
    course = build(cfg)
    position = course.reset(ids, ids % 6, .45)
    # With only 0.2 m of forward room the 45-degree cone is empty, but
    # several lateral candidates still lie in the forward half-plane.
    position[:, 0] += 6.7
    course.new_goal(ids, position, course.yaw)
    assert (course.goal[:, 0] >= position[:, 0]-1e-5).all()
    assert (course.initial_distance <= 1.5).all()
    position[:, 0] += .4  # Facing out, every legal target is behind the robot.
    course.new_goal(ids, position, course.yaw)
    assert (course.goal[:, 0] < position[:, 0]).all()
    assert (course.initial_distance <= 1.5).all()
    assert (course.goal[:, 0] - course.centers[course.tile, 0] < 7.).all()
    legacy = build(replace(cfg, forward_goal_curriculum=False))
    legacy.reset(ids, ids % 6, .45)
    assert legacy.yaw.std() > .5
    assert not PlannerConfig().forward_goal_curriculum


def test_five_consecutive_control_steps_required_on_new_courses():
    for name in NINE_FAMILIES:
        assert isolated(name).success_hold_seconds == .10
    assert isolated('mixed').success_hold_seconds == .20
    assert isolated('gap', success_hold_seconds=.20).success_hold_seconds == .20
    course = build(isolated('gap', num_envs=1))
    steps = round(course.cfg.success_hold_seconds / .02)
    true = torch.tensor([True])
    for i in range(10):
        # Lose support after four ticks. Only the next five count.
        supported = true if i != 4 else ~true
        won = course.score(true, true, supported, ~true, steps)
        assert won.item() == (i == 9)


def test_course_counters_are_independent_and_partial():
    course = build(isolated('gap', num_envs=3, initial_course=1))
    ids = torch.arange(3)
    for _ in range(8):
        course.record(ids[:2], torch.tensor([True, False, True]))
    assert course.stage.tolist() == [2, 0, 1]
    assert course.stage_trials.eq(0).all()
    course.cfg.curriculum = False
    for _ in range(8):
        course.record(ids, ids == 1)
    assert course.stage.tolist() == [2, 0, 1]


def test_fresh_course_reward_defaults_and_overrides():
    for name in NINE_FAMILIES:
        cfg = isolated(name)
        assert (cfg.progress_weight, cfg.success_bonus, cfg.failure_penalty, cfg.time_cost_per_second) == (2, 10, 10, .1)
        assert (cfg.stagnation_seconds, cfg.stagnation_progress, cfg.stagnation_penalty,
                cfg.goal_timeout_penalty) == (10, .15, 5, 5)
        assert (cfg.smoothness_weight, cfg.second_difference_weight) == (.01, .005)
        assert (cfg.load_weight, cfg.collision_weight,
                cfg.joint_limit_weight, cfg.undesired_contact_weight) == (.05, 1., 1., .5)
        assert (cfg.tilt_weight, cfg.angular_velocity_weight, cfg.joint_acceleration_weight,
                cfg.hip_deviation_weight, cfg.tilt_limit_degrees) == (.5, .01, 1e-6, 0, 35)
    assert isolated('gap', progress_weight=3.).progress_weight == 3.
    assert isolated('gap', second_difference_weight=0.).second_difference_weight == 0.
    assert PlannerConfig(terrain='gap', cross_terrain_probability=0.).second_difference_weight == 0.
    mixed = isolated('mixed')
    assert (mixed.smoothness_weight, mixed.second_difference_weight) == (.002, 0.)
    assert mixed.stagnation_seconds == 0 and mixed.goal_timeout_penalty is None
    assert (mixed.progress_weight, mixed.failure_penalty, mixed.tilt_weight) == (.5, 5., .5)
    for changes in [dict(stagnation_seconds=-1), dict(stagnation_progress=0),
                    dict(stagnation_penalty=-.1), dict(goal_timeout_penalty=-.1),
                    dict(second_difference_weight=-.01), dict(smoothness_weight=float('nan'))]:
        with pytest.raises(ValueError):
            isolated('gap', **changes)


def test_decoded_action_differences_normalize_and_mask_partial_resets():
    scale = torch.tensor([2., .5])
    previous = torch.zeros(2, 2)
    delta = torch.zeros_like(previous)
    steps = torch.zeros(2, dtype=torch.long)
    for i in range(5):
        if i == 2:
            # Only the first robot physically restarts. The second keeps moving.
            previous[0] = delta[0] = 0
            steps[0] = 0
        action = torch.tensor([[2. * ((i+1) % 2), 0.], [0., .5 * (i+1)]])
        delta, first, second = action_differences(action, previous, delta, scale, steps)
        torch.testing.assert_close(first, torch.tensor([.5, .5]))
        torch.testing.assert_close(second, torch.tensor([2. if i == 4 else 0., 0.]))
        previous = action
        steps += 1


def test_stagnation_uses_new_records_and_resets_per_goal_and_robot():
    course = build(isolated('gap', num_envs=3))
    ids = torch.arange(3)
    false = torch.zeros_like(ids, dtype=torch.bool)
    course.reset(ids, ids, .45)
    start = course.initial_distance.clone()
    for step in range(1, 501):
        # Retreat then recover without beating the best. Other robots make
        # cumulative progress in small increments or exactly at the deadline.
        progress = torch.tensor([.1 if step % 2 else -.3, step*.0004, .15 if step == 500 else 0.])
        steps = torch.full_like(ids, step)
        term, timeout, penalty = course.finish_step(start-progress, false, false, steps, steps, .02)
        if step < 500:
            assert not term.any() and not penalty.any()
    assert term.tolist() == [True, False, False] and not timeout.any()
    assert penalty.tolist() == [5, 0, 0]
    assert course.stagnation_steps[2] == 0
    torch.testing.assert_close(course.best_distance, start-torch.tensor([.1, .2, .15]))
    other = course.stagnation_steps[1].item()
    assert 0 < other < 500
    course.new_goal(ids[:1], course.goal[:1].clone(), course.yaw[:1])
    assert course.stagnation_steps.tolist() == [0, other, 0] and not course.stagnated.any()
    assert course.reference_distance[0] == course.best_distance[0] == course.initial_distance[0]
    course.reset(ids[1:2], ids, .45)
    assert not course.stagnation_steps.any()
    assert course.reference_distance[1] == course.best_distance[1] == course.initial_distance[1]


def test_simultaneous_endings_have_one_penalty_and_correct_bootstrap():
    course = build(isolated('boxes', num_envs=6))
    ids = torch.arange(6)
    course.reset(ids, ids, .45)
    course.stagnation_steps[:] = torch.tensor([499, 499, 499, 499, 0, 0])
    segments = torch.tensor([500, 500, 1500, 500, 100, 1500])
    steps = torch.tensor([500, 500, 1500, 500, 6000, 1500])
    term, timeout, penalty = course.finish_step(course.initial_distance, ids == 0, ids == 1, segments, steps, .02)
    assert term.tolist() == [False, True, True, True, False, True]
    assert timeout.tolist() == [False, False, False, False, True, False]
    assert penalty.tolist() == [0, 10, 5, 5, 0, 5]
    assert course.goal_timed_out.tolist() == [False, False, True, False, False, True]
    assert torch.equal(course.stagnated, ids == 3)


def test_legacy_course_time_limit_remains_a_truncation():
    cfg = PlannerConfig(terrain='gap', cross_terrain_probability=0., num_envs=1)
    course = build(cfg)
    ids = torch.arange(1)
    course.reset(ids, ids, .45)
    course.stagnation_steps.fill_(1499)
    term, timeout, penalty = course.finish_step(course.initial_distance, ids.bool(), ids.bool(),
                                                ids+1500, ids+1500, .02)
    assert not term.item() and timeout.item() and not penalty.item()


def observe(course, xy, height, wheels=4, foot_z=.1):
    local = torch.tensor([[*xy, height]], dtype=torch.float32)
    feet = local[:, None].expand(-1, 4, -1).clone()
    feet[:, :, 2] = foot_z
    contacts = torch.arange(4)[None] < wheels
    return course.observe(local, feet, contacts, torch.tensor([0]))


def test_gap_requires_crossing_and_supported_landing():
    course = build(isolated('gap', num_envs=1))
    course.reset(torch.arange(1), torch.zeros(1, dtype=torch.long), .45)
    t = course.tiles[course.tile.item()]
    xy = (course.goal[0]-course.centers[course.tile[0]])[:2].tolist()
    assert not observe(course, xy, .43)[2].item()
    assert observe(course, (t.x, t.y), -.3)[1].item()
    course.entered.zero_()
    assert not observe(course, (t.x, t.y), .6, wheels=0)[2].item()
    assert not observe(course, xy, .43, wheels=0)[2].item()
    assert observe(course, xy, .43)[2].item()
    assert observe(course, (8., 0.), .43)[0].item()


@pytest.mark.parametrize('name', ['gap', 'low_pass', 'high_platform'])
def test_obstacle_routes_on_all_tiles_and_stages(name):
    ids = torch.arange(54)
    course = build(isolated(name, num_envs=len(ids)))
    geom = course.geometry
    for stage in range(5):
        course.stage.fill_(stage)
        course.reset(ids, ids // 9, .45)
        course.tile[:] = ids
        course.segment.zero_()
        position = course.spawn.clone()
        position[:, 2] += .45
        if name == 'high_platform':
            torch.testing.assert_close(position[:, 1] - course.centers[:, 1], geom[:, 1])
        for step in range(6):
            start = position[:, :2] - course.centers[:, :2] - geom[:, :2]
            if name == 'low_pass' and step % 2:
                course.entry_side[:] = source[:, 0].sign().long()
            course.new_goal(ids, position, course.yaw)
            torch.testing.assert_close(course.initial_distance, (course.goal - position).norm(dim=1))
            dest = course.goal[:, :2] - course.centers[:, :2] - geom[:, :2]
            if name == 'gap':
                assert ((start * dest < 0).sum(1) == 1).all()
                outer = dest.sign()*8
                lip = geom[:, :2] + dest.sign()*geom[:, 2:4]
                errors = (dest + geom[:, :2] - (outer+lip)/2).abs()
                if stage <= 1:
                    assert errors.max() < 1e-5
                else:
                    assert errors.max() > .25
                    if stage <= 3:
                        assert errors.max() <= (.8 if stage == 2 else 1.6) + 1e-5
            else:
                if step % 2 == 0:
                    source = start
                    assert (dest.abs() < geom[:, 2:4]).all()
                else:
                    if name == 'low_pass' or stage <= 1:
                        assert (source[:, 0] * dest[:, 0] < 0).all()
                        assert (dest[:, 0].abs() >= geom[:, 2]+.8-1e-5).all()
                    else:
                        assert ((source * dest).sum(1) < 0).all()
                if name == 'high_platform':
                    if stage <= 1:
                        assert dest[:, 1].abs().max() < 1e-5
                    else:
                        assert dest[:, 1].abs().max() > .3
            position = course.goal.clone()


@pytest.mark.parametrize('entry', [-1, 1])
@pytest.mark.parametrize('stage', range(5))
def test_low_pass_requires_opposite_exit_even_when_facing_back(entry, stage):
    for direction in (entry, -entry):
        course = build(isolated('low_pass', num_envs=1, initial_course=stage))
        ids = torch.arange(1)
        course.reset(ids, ids, .45)
        t = course.tiles[course.tile.item()]
        assert not observe(course, (t.x, t.y), t.height+.5)[2].item()
        observe(course, (t.x+2*entry, t.y), .3)
        assert observe(course, (t.x, t.y), .3)[2].item()
        course.new_goal(ids, course.goal.clone(), torch.tensor([torch.pi if entry < 0 else 0.]))
        target = course.goal[0] - course.centers[course.tile[0]]
        assert (target[0] - t.x) * -entry >= t.width_x/2 + .8 - 1e-5
        assert (target[1] - t.y).abs() <= t.width_y/2 - .45 + 1e-5
        supported = observe(course, (t.x+2*direction, t.y), .3)[2]
        assert bool(supported[0]) == (direction != entry)
        assert bool(course.crossed[0]) == (direction != entry)
        if direction == entry:
            # Even reaching the intended goal from outside after a detour is insufficient.
            assert not observe(course, target[:2].tolist(), .3)[2].item()
            assert not course.crossed.item()


def test_legacy_low_pass_can_return_to_entry_without_a_passage():
    course = build(isolated('low_pass', num_envs=1, forward_goal_curriculum=False))
    ids = torch.arange(1)
    course.reset(ids, ids, .45)
    t = course.tiles[course.tile.item()]
    observe(course, (t.x-2., t.y), .3)
    observe(course, (t.x, t.y), .3)
    course.new_goal(ids, course.goal.clone(), course.yaw)
    assert observe(course, (t.x-2., t.y), .3)[2].item()
    assert not course.crossed.item()


def test_low_pass_reentry_and_roof_detour_do_not_count_as_traversal():
    course = build(isolated('low_pass', num_envs=1))
    ids = torch.arange(1)
    course.reset(ids, ids, .45)
    t = course.tiles[course.tile.item()]
    for dx in (-2., -.5, -2., 2., .5):
        observe(course, (t.x+dx, t.y), .3)
    course.new_goal(ids, course.goal.clone(), course.yaw)
    observe(course, (t.x+2., t.y), .3)
    assert not course.crossed.item()
    observe(course, (t.x, t.y), .3)
    observe(course, (t.x, t.y), t.height+.5)
    observe(course, (t.x-2., t.y), .3)
    assert not course.crossed.item()


def test_platform_requires_sustained_two_wheel_support_and_descent():
    course = build(isolated('high_platform', num_envs=1))
    ids = torch.arange(1)
    course.reset(ids, ids, .45)
    t = course.tiles[course.tile.item()]
    point = (t.x, t.y)
    true = torch.tensor([True])
    valid = observe(course, point, t.height+.43, wheels=1, foot_z=t.height+.1)[2]
    assert not course.score(true, true, valid, ~true, 2).item()
    assert course.arrived.item()
    valid = observe(course, point, t.height+.43, wheels=2, foot_z=t.height+.1)[2]
    assert not course.score(true, true, valid, ~true, 2).item()
    assert course.score(true, true, valid, ~true, 2).item()
    assert not course.crossed.item()
    course.new_goal(ids, course.goal.clone(), course.yaw)
    assert not observe(course, point, t.height+.43, foot_z=t.height+.1)[2].item()
    assert observe(course, (t.x+3, t.y), .43)[2].item()
    assert course.crossed.item()


def test_arrivals_and_complete_passages_have_separate_counts():
    base = dict(terrain='gap', level=0, seconds=1., energy_j=1., final_distance=0., failure=False,
                distance_extended=False, timeout=False)
    rows = [dict(base, outcome='target', success=True, reached=True, passage=v) for v in (True, False)]
    stats = terrain_statistics(rows)['gap']
    assert (stats['successes'], stats['arrivals'], stats['passages'], stats['episodes']) == (2, 2, 1, 2)
