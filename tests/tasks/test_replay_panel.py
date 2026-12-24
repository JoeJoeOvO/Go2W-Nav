"""Offline checks for the single-terrain Isaac Lab replay selector."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from go2w_nav.planner.config import TERRAINS, VERSION
from go2w_nav.planner.skill_interface.loader import HASHES
from go2w_nav.tasks.evaluation.replay import LABELS, catalog, mixed_batches, policy, profile


def test_catalog_keeps_pending_terrains_and_refreshes(tmp_path):
    assert set(LABELS) == set(TERRAINS)
    assert catalog(tmp_path) == {name: {} for name in TERRAINS}
    for name in ("stairs_up", "stairs_up.try02", "mixed16"):
        folder = tmp_path / name
        folder.mkdir()
        for file in ("last.pt", "checkpoint_000500.pt", "checkpoint_000600.pt.tmp"):
            (folder / file).touch()
    files = catalog(tmp_path)
    assert files["pyramid_stairs_inv"] == {500: tmp_path / "stairs_up.try02/checkpoint_000500.pt"}
    assert sum(map(len, files.values())) == 1


def test_rank0_catalog_merges_flat_and_skips_other_ranks(tmp_path):
    folder = tmp_path / "mixed16384"
    for rank in ("rank0", "rank1"):
        (folder / rank).mkdir(parents=True)
    (folder / "rank1/checkpoint_002100.pt").touch()
    (folder / "rank0/last.pt").touch()
    assert not mixed_batches(tmp_path)
    latest = folder / "rank0/checkpoint_002000.pt"
    latest.touch()
    assert mixed_batches(tmp_path) == [16384]
    assert catalog(tmp_path, 16384)["gap"] == {2000: latest}
    earlier = folder / "checkpoint_000500.pt"
    earlier.touch()
    flat = folder / latest.name
    flat.touch()
    assert catalog(tmp_path, 16384)["gap"] == {500: earlier, 2000: flat}


def test_fixed_replay_profiles_and_checkpoint_mismatch(tmp_path):
    args = SimpleNamespace(level=4, nav_level=2, seed=1042, split="validation")
    for name in TERRAINS:
        cfg = profile(name, args)
        assert cfg.terrain == name and cfg.num_envs == 1 and not cfg.curriculum
        assert (cfg.initial_level, cfg.nav_level) == (4, 2)
    file = tmp_path / "checkpoint_000100.pt"
    saved = dict(version=VERSION, skills=HASHES, config={"terrain": "gap"}, iteration=100)
    torch.save(saved, file)
    with pytest.raises(ValueError, match="single-terrain"):
        policy(file, "bar", 100, args)
    with pytest.raises(ValueError, match="Iteration"):
        policy(file, "gap", 200, args)
    torch.save(dict(saved, mixed16=True), file)
    with pytest.raises(ValueError, match="single-terrain"):
        policy(file, "gap", 100, args)


def test_stop_checkpoint_replay_preserves_final_condition(tmp_path):
    from go2w_nav.planner.networks.actor_critic import NavigationActorCritic

    args = SimpleNamespace(level=5, nav_level=5, seed=1042, split="validation")
    cfg = profile("bar", args)
    assert cfg.course.final_stop_speed == 0.2
    file = tmp_path / "checkpoint_000100.pt"
    torch.save(dict(version=VERSION, skills=HASHES, iteration=100, config=asdict(cfg),
                    model=NavigationActorCritic().state_dict()), file)
    new = policy(file, "bar", 100, args)
    assert new.replay_course.final_stop_speed == 0.2 and new.replay_course.strict_finish
    assert new.replay_course.navigation_version == 3
    assert not new.replay_course.terminate_pit_contacts and new.replay_rewards["bar"].pit_contact == 0.05
    assert new.gait_vx_max == 1.5 and new.replay_course.goal_radii[-1] == 0.2
    saved = torch.load(file, map_location="cpu", weights_only=False)
    assert new.replay_rewards["bar"].pit_wall == 0
    del saved["config"]["reward"]["pit_contact"]
    saved["config"]["reward"]["pit_wall"] = 2.5
    torch.save(saved, file)
    wall_only = policy(file, "bar", 100, args)
    assert not wall_only.replay_course.terminate_pit_contacts
    rewards = wall_only.replay_rewards["bar"]
    assert rewards.pit_wall == 2.5 and rewards.pit_contact == 0
    saved["config"]["course"]["navigation_version"] = 2
    del saved["config"]["gait_vx_max"]
    saved["config"]["course"]["goal_radii"] = [0.8, 0.7, 0.6, 0.5, 0.4, 0.3]
    del saved["config"]["course"]["final_stop_speed"]
    del saved["config"]["course"]["strict_finish"]
    del saved["config"]["course"]["terminate_pit_contacts"], saved["config"]["reward"]["pit_wall"]
    torch.save(saved, file)
    old = policy(file, "bar", 100, args)
    assert old.replay_course.final_stop_speed is None and not old.replay_course.strict_finish
    assert old.replay_course.navigation_version == 2
    assert old.replay_course.terminate_pit_contacts and old.replay_rewards["bar"].pit_wall == 0.0
    assert old.gait_vx_max == 2.0 and old.replay_course.goal_radii[-1] == 0.3


def test_mixed_catalog_and_profile_guards(tmp_path):
    args = SimpleNamespace(level=5, nav_level=5, seed=1042, split="validation")
    folder = tmp_path / "mixed16384"
    folder.mkdir()
    file = folder / "checkpoint_000800.pt"
    saved = dict(version=VERSION, skills=HASHES, mixed16=True, iteration=800,
                 terrain_configs={}, ppo={"batch_size": 16384})
    torch.save(saved, file)
    assert all(v == {800: file} for v in catalog(tmp_path, 16384).values())
    assert not any(catalog(tmp_path, 1024).values())
    assert not any(catalog(tmp_path).values())
    with pytest.raises(ValueError, match="16-terrain"):
        policy(file, "gap", 800, args, 16384)
    saved["terrain_configs"] = {t: asdict(profile(t, args)) for t in TERRAINS}
    saved["terrain_configs"]["bar"]["map_seed"] += 1
    torch.save(saved, file)
    with pytest.raises(ValueError, match="mini-batch"):
        policy(file, "gap", 800, args, 1024)
    with pytest.raises(ValueError, match="bar"):
        policy(file, "gap", 800, args, 16384)


def test_replay_uses_saved_weights_for_each_mixed_terrain(tmp_path):
    from go2w_nav.planner.networks.actor_critic import NavigationActorCritic

    args = SimpleNamespace(level=5, nav_level=5, seed=1042, split="validation")
    configs = {name: asdict(profile(name, args)) for name in TERRAINS}
    configs["gap"]["reward"]["time"] = 0.2
    configs["bar"]["reward"]["load"] = 0.5
    file = tmp_path / "checkpoint_000500.pt"
    torch.save(dict(version=VERSION, skills=HASHES, mixed16=True, iteration=500,
                    terrain_configs=configs, ppo={"batch_size": 1024},
                    model=NavigationActorCritic().state_dict()), file)
    model = policy(file, "flat", 500, args, 1024)
    for name in TERRAINS:
        assert asdict(model.replay_rewards[name]) == configs[name]["reward"]


def test_archive_catalog_keeps_single_and_shared_separate(tmp_path):
    single = tmp_path / "single/gap/checkpoint_000200.pt"
    shared = tmp_path / "mixed1024/checkpoint_001000.pt"
    for path in (single, shared):
        path.parent.mkdir(parents=True)
        path.touch()
    assert catalog(tmp_path)["gap"] == {200: single}
    assert catalog(tmp_path, 1024)["gap"] == {1000: shared}


@pytest.mark.parametrize("count,version", [
    (1, "go2w-gait-only-f4f5d7e/10hz/67+3/12"),
    (2, "go2w-gait-climb-v3/10hz/67+3/12-3"),
])
def test_replay_reduced_skill_heads(tmp_path, count, version):
    from go2w_nav.planner.networks.actor_critic import NavigationActorCritic

    args = SimpleNamespace(level=5, nav_level=5, seed=1042, split="validation")
    model = NavigationActorCritic(archive_jump=True)
    # Build the on-disk layout from a full policy. The Gait-only actor has no router.
    state = model.state_dict()
    for i in range(count, 3):
        for key in (f"cmd_heads.{i}.weight", f"cmd_heads.{i}.bias", f"log_std.{i}"):
            del state[key]
    for key in ("skill_head.weight", "skill_head.bias"):
        if count == 1:
            del state[key]
        else:
            state[key] = state[key][:count]
    file = tmp_path / "last.pt"
    torch.save(dict(version=version, skills=HASHES[:count], iteration=500, model=state,
                    config=asdict(profile("gap", args))), file)
    replay = policy(file, "gap", 500, args)
    assert len(replay.cmd_heads) == len(replay.log_std) == count
    obs = dict(proprio=torch.zeros(4, 67), goal=torch.zeros(4, 3), scan_delta=torch.zeros(4, 4))
    vis = torch.zeros(4, 128)
    prediction = replay.forward_from_vis(vis, obs)
    assert prediction[0].shape == (4, count)
    for deterministic in (False, True):
        allowed = torch.ones(4, 3, dtype=torch.bool)
        allowed[0, 1:] = False
        act = replay.sample(obs, allowed[:, :count], deterministic=deterministic, prediction=prediction)
        assert act["skill"][0] == 0 and (act["skill"] < count).all()
        assert torch.isfinite(act["command"]).all()


def test_route_map_world_coordinates_reset_and_targets():
    from go2w_nav.tasks.evaluation.route_map import RouteMap
    from go2w_nav.tasks.navigation.gates import Course

    args = SimpleNamespace(level=5, nav_level=5, seed=1042, split="validation")
    plot = RouteMap()
    assert plot.point(8, 0) == (plot.width, plot.height)
    ids = torch.tensor([0])
    origin = torch.tensor([[100., -56., 0.]])
    root = SimpleNamespace(root_quat_w=torch.tensor([[1., 0., 0., 0.]]))
    for name in TERRAINS:
        cfg = profile(name, args)
        course = Course(cfg, ids)
        level, variant = torch.tensor([5]), torch.tensor([1])
        course.reset(ids, level, variant)
        env = SimpleNamespace(config=cfg, course=course, level=level, variant=variant, origin=origin,
                              robot=SimpleNamespace(data=root))
        root.root_pos_w = origin + torch.tensor([[1., 1., 0.]])
        plot.reset(env)
        assert plot.update(env).size == (304, 114)
        assert plot.path == [plot.point(1, 1)]
        root.root_pos_w[0, 0] += 0.5
        plot.update(env)
        assert plot.path[-1] == plot.point(1.5, 1)


def test_stairs_use_surface_shading_without_modifying_geometry():
    import numpy as np
    import trimesh

    from go2w_nav.tasks.evaluation.replay import surface_colors
    from go2w_nav.tasks.terrains import make_lane

    for name in ("pyramid_stairs_inv", "pyramid_stairs"):
        assert LABELS[name] in ("Stairs Up", "Stairs Down")
        lane = make_lane(name, 5, 2, 123, "validation")
        mesh = trimesh.util.concatenate(lane.meshes)
        triangles = mesh.triangles.copy()
        colors = surface_colors(triangles)
        np.testing.assert_array_equal(triangles, mesh.triangles)
        tops = colors[mesh.face_normals[:, 2] > 0.99]
        sides = colors[abs(mesh.face_normals[:, 2]) < 1e-6]
        assert np.all(tops.min(axis=0) > sides.max(axis=0))
        assert np.unique(tops[:, 0].round(4)).size == 6


def test_replay_readout_uses_delivered_commands_and_wheel_names():
    from go2w_nav.tasks.evaluation.replay import ReplayTelemetry

    skills = SimpleNamespace(
        sensor=SimpleNamespace(body_names=["RR_foot", "RL_foot", "FR_foot", "FL_foot"]),
        contact_ids=[0, 1, 2, 3],
        contacts=lambda: torch.tensor([[True, False, True, False]]),
        models=[torch.nn.Identity() for _ in range(3)],
        command=torch.tensor([[1., .2, -.1, .34, 3., 0, 0, 0, .5, 0, 0, 0]]),
        skill=torch.tensor([0]), air_time=torch.tensor([.12]),
    )
    data = SimpleNamespace(root_lin_vel_b=torch.tensor([[.7, -.3, 1.]]),
                           root_ang_vel_b=torch.tensor([[0., 0., .5]]),
                           projected_gravity_b=torch.tensor([[.5, 0., -.866]]))
    env = SimpleNamespace(skills=skills, robot=SimpleNamespace(data=data), episode_return=torch.tensor([4.5]))
    monitor = ReplayTelemetry(skills)
    cmd, actual, roll, pitch, contacts, score, detail = monitor.read(env)
    assert cmd == pytest.approx([1., .2, -.1])
    assert actual == pytest.approx([.7, -.3, .5])
    assert (roll, pitch, score) == pytest.approx((0, 30, 4.5))
    assert contacts == [False, True, False, True]
    assert "3.0 Hz" in detail
    for index, expected in ((1, [.6, 0, -.1]), (2, [1.2, 0, .4])):
        skills.skill.fill_(index)
        obs = torch.zeros(1, 53 if index == 1 else 57)
        obs[0, 6:9] = torch.tensor(expected)
        assert skills.models[index](obs) is obs
        assert monitor.read(env)[0] == pytest.approx(expected)
    assert "Air 0.12 s" in monitor.read(env)[-1]
    monitor.close()


def test_replay_policy_loads_gait3_four_skill_mixed_checkpoint(tmp_path):
    from go2w_nav.planner.config import GAIT3_VERSION
    from go2w_nav.planner.networks.actor_critic import NavigationActorCritic
    from go2w_nav.planner.skill_interface.gait3 import GAIT3_HASHES, GAIT3_SKILL_NAMES
    from go2w_nav.tasks.evaluation.replay import ReplayTelemetry

    args = SimpleNamespace(level=5, nav_level=5, seed=1042, split="validation")
    configs = {}
    for name in TERRAINS:
        c = asdict(profile(name, args))
        c["skill_set"] = "gait3"
        c["terrains"] = None
        c["reward"]["skill_switch"] = 0.04
        configs[name] = c
    file = tmp_path / "checkpoint_000500.pt"
    actor = NavigationActorCritic(skill_set="gait3")
    torch.save(
        dict(
            version=GAIT3_VERSION,
            skills=list(GAIT3_HASHES),
            enabled_skills=list(GAIT3_SKILL_NAMES),
            mixed16=True,
            iteration=500,
            world=4,
            terrain_configs=configs,
            ppo={"batch_size": 1024},
            model=actor.state_dict(),
        ),
        file,
    )
    loaded = policy(file, "gap", 500, args, 4096)
    assert loaded.skill_set == "gait3" and len(loaded.cmd_heads) == 4

    skills = SimpleNamespace(
        skill_set="gait3",
        sensor=SimpleNamespace(body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"]),
        contact_ids=[0, 1, 2, 3],
        contacts=lambda: torch.ones(1, 4, dtype=torch.bool),
        models=[torch.nn.Identity() for _ in range(4)],
        command=torch.tensor([[1.4, 0.0, -0.2, 2.2, 0.38, 0.12, 0, 0, 0, 0, 0, 0]]),
        skill=torch.tensor([2]),
        air_time=torch.tensor([0.0]),
    )
    data = SimpleNamespace(
        root_lin_vel_b=torch.tensor([[1.3, 0.0, 0.0]]),
        root_ang_vel_b=torch.tensor([[0.0, 0.0, -0.2]]),
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]),
    )
    env = SimpleNamespace(skills=skills, robot=SimpleNamespace(data=data), episode_return=torch.tensor([12.0]))
    monitor = ReplayTelemetry(skills)
    cmd, _, _, _, _, _, detail = monitor.read(env)
    assert cmd == pytest.approx([1.4, 0.0, -0.2]) and "Bound" in detail
    skills.skill.fill_(3)
    climb_obs = torch.zeros(1, 53)
    climb_obs[0, 6:9] = torch.tensor([0.9, 0.0, 0.3])
    skills.models[3](climb_obs)
    assert monitor.read(env)[0] == pytest.approx([0.9, 0.0, 0.3])
    monitor.close()
