"""No policies, hardware or Isaac runtime. Compare compiled MJCF against training geometry."""
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

mj = pytest.importorskip("mujoco")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "hardware"))

from go2w_nav.planner.config import LEVELS, PROFILE_NAMES, SPLITS, TERRAINS, PlannerConfig, resolve_run
from go2w_nav.tasks.navigation.gates import Course
from go2w_nav.tasks.terrains import make_lane
from sim2sim import supervisor
from sim2sim.course import CourseMonitor
from sim2sim.plant import MuJoCoGo2WPlant, STAND_Q_SDK
from sim2sim.robot_xml import build_sim2sim_scene, scene_xml_for_route
from sim2sim.terrain import make_route


def check_collision(model, data, index, mesh):
    assert model.geom_group[index] == 0 and model.geom_contype[index] == 1
    if model.geom_type[index] == mj.mjtGeom.mjGEOM_BOX:
        c, size = data.geom_xpos[index], model.geom_size[index]
        np.testing.assert_allclose([c-size, c+size], mesh.bounds-[0, 3, 0], atol=1e-8, rtol=0)
        assert mesh.volume == pytest.approx(8 * np.prod(size))
        return
    grid = model.geom_type[index] == mj.mjtGeom.mjGEOM_HFIELD
    ray = mj.mj_rayHfield if grid else mj.mj_rayMesh
    # Sample inside every face, including both halves of every rough-ground cell.
    for point, normal in zip(mesh.triangles_center - [0, 3, 0], mesh.face_normals):
        if grid:
            normal = np.array([0., 0., 1.])
        dist = ray(model, data, index, point + 0.2 * normal, -normal)
        assert abs(dist - 0.2) < 1e-5


@pytest.mark.parametrize("family", TERRAINS)
def test_compiled_lane_matches_training(family):
    cfg = PlannerConfig.from_mapping(resolve_run(family, None, None)[0])
    for level in range(LEVELS):
        variant, split = level % cfg.variants, tuple(SPLITS)[level % len(SPLITS)]
        lane = make_lane(family, level, variant, cfg.map_seed, split, cfg.geometry)
        xml, goals, spawn = build_sim2sim_scene(family, level, split=split, variant=variant)
        model = mj.MjModel.from_xml_string(xml)
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        assert sum(model.geom_group == 0) == len(lane.meshes)
        np.testing.assert_allclose(data.qpos[:2], spawn[:2])
        np.testing.assert_allclose(goals, [[g[0], s[0], g[1]] for g, s in zip(lane.gates, lane.surfaces)])
        for i, mesh in enumerate(lane.meshes):
            check_collision(model, data, i, mesh)


@pytest.mark.parametrize("family", TERRAINS)
def test_sampled_navigation_matches_training(family):
    cfg = PlannerConfig.from_mapping(resolve_run(family, None, None)[0])
    cfg.split, cfg.map_seed = "test", 824
    ids = torch.zeros(1, dtype=torch.long)
    course = Course(cfg, ids)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(19)
        course.reset(ids, ids+1, ids+3)
    state = torch.get_rng_state()
    r = make_route(family, 1, split=cfg.split, map_seed=cfg.map_seed, variant=3, navigation_seed=19)
    assert torch.equal(state, torch.get_rng_state())
    np.testing.assert_allclose(r.spawn, course.spawn[0])
    np.testing.assert_allclose(r.waypoints, course.targets[0, :int(course.counts[course.tile].item())])
    np.testing.assert_allclose(r.waypoints[-1], course.goal()[0])
    np.testing.assert_allclose(r.training_course().route_gates, course.route_gates)


def test_aliases_and_deployment_override():
    for family, alias in PROFILE_NAMES.items():
        assert build_sim2sim_scene(family)[0] == build_sim2sim_scene(alias)[0]
    assert make_route("flat", 3).waypoints[0, 0] == 1.5 + 7.5
    assert make_route("flat", 3, flat_distance=3).waypoints[0, 0] == 1.5 + 3
    for kwargs in (dict(variant=4), dict(split="unknown"), dict(flat_distance=3, navigation_seed=9)):
        with pytest.raises(ValueError):
            make_route("flat", 3, **kwargs)
    with pytest.raises(ValueError):
        make_route("flat", 6)


def test_measured_support_and_stop_window():
    route = make_route("flat", 3)
    plant = MuJoCoGo2WPlant(scene_xml_for_route(route, 0.8, False))
    monitor = CourseMonitor(route, plant)
    plant.data.qpos[:2] = route.waypoints[-1, :2]
    plant._mj.mj_forward(plant.model, plant.data)
    for i in range(4 * route.config.course.hold_steps):
        assert monitor.outcome is None
        plant.step_physics_5ms(STAND_Q_SDK, np.zeros(16), np.array([60., 80., 80.] * 4 + [0.] * 4),
                               np.array([5., 4., 4.] * 4 + [3.] * 4))
        before = plant.data.qacc_warmstart.copy()
        monitor.sample()
        np.testing.assert_array_equal(plant.data.qacc_warmstart, before)
    assert monitor.outcome == "success"
    assert monitor.steps == 15


def test_supervisor_routes_without_weights(monkeypatch):
    class FixedStand:
        def __init__(self, nets, goals, **kwargs):
            self.final_goal_only = True
            self.goal = goals[-1]
            self.k = self.waypoint_index = 0
            self._last_pair = None
            self.h = SimpleNamespace(skill_names=["stand"], skill=0)
            self.park = SimpleNamespace(ticks=0, entered_goal=False, status="none")

        def predict(self, *_):
            self.k += 1
            return STAND_Q_SDK

    monkeypatch.setattr(supervisor, "Policy", FixedStand)
    monkeypatch.setattr(supervisor, "verified_models",
                        lambda *a, **k: nullcontext({"__abi__": "dummy", "__planner__": "dummy"}))
    for family in TERRAINS:
        result = supervisor.run_onboard_sim2sim(
            "", terrain=family, level=5, envelope="parkour", max_walk_seconds=.04,
            variant=2, split="validation", navigation_seed=42,
        )
        assert result.training_outcome == "incomplete" and not result.success
        assert result.policy_steps_50hz == 2 and result.route["map_seed"] == 123
        assert result.waypoints_total == len(result.route["waypoints"])


@pytest.mark.parametrize("family", ["stairs_down", "slope_down", "gap"])
def test_fall_reference_on_negative_elevations(family):
    route = make_route(family, 5)
    plant = MuJoCoGo2WPlant(scene_xml_for_route(route, 0.8, False))
    monitor = CourseMonitor(route, plant)
    if family == "gap":
        plant.data.qpos[:3] = [np.mean(route.lane.pit), 0., -0.1]
        assert route.fall_height == -0.35
    else:
        plant.data.qpos[:3] = route.waypoints[-1] + [0., 0., 0.42]
        assert route.fall_height < plant.data.qpos[2] < -0.35
    for _ in range(4):
        monitor.sample()
    assert monitor.outcome == ("pit" if family == "gap" else None)
