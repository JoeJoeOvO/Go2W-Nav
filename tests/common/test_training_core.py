"""CPU regressions for update, checkpoint transfer, and distributed synchronization."""

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp
from tensordict import TensorDict
from go2w_nav.common.rl.modules import ActorCritic
from go2w_nav.common.rl.algorithms import PPO
from go2w_nav.common.rl.storage import RolloutStorage
from go2w_nav.common.rl.runner import SkillRunner
from go2w_nav.common.rl.skill_metrics import SkillMetrics
from go2w_nav.terrain_free_loco.skills.climb.mdp.checkpoint import (
    climb_curriculum_state,
    restore_climb_curriculum,
)
from go2w_nav.terrain_free_loco.skills.jump.mdp.curriculum import (
    imitation_scale_at,
    jump_curriculum_state,
    restore_jump_curriculum,
)


def make_algorithm(rank=0, world=1):
    torch.set_num_threads(1)
    torch.manual_seed(42 + rank)
    obs = TensorDict({"policy": torch.randn(4, 6), "critic": torch.randn(4, 8)}, [4])
    policy = ActorCritic(
        obs, {"policy": ["policy"], "critic": ["critic"]}, 2, actor_hidden_dims=[16], critic_hidden_dims=[16]
    )
    storage = RolloutStorage("rl", 4, 4, obs, [2], "cpu")
    algorithm = PPO(
        policy,
        storage,
        num_mini_batches=2,
        num_learning_epochs=2,
        multi_gpu_cfg={"global_rank": rank, "world_size": world} if world > 1 else None,
    )
    return algorithm, obs


def update(algorithm, obs):
    with torch.inference_mode():
        for _ in range(4):
            algorithm.act(obs)
            obs = TensorDict({key: torch.randn_like(value) for key, value in obs.items()}, [4])
            algorithm.process_env_step(obs, torch.randn(4), torch.zeros(4, dtype=torch.long), {})
        algorithm.compute_returns(obs)
    return algorithm.update()


def test_update_changes_weights_and_has_finite_losses():
    algorithm, obs = make_algorithm()
    before = [p.clone() for p in algorithm.policy.parameters()]
    losses = update(algorithm, obs)
    assert all(torch.isfinite(torch.tensor(v)) for v in losses.values())
    assert any(not torch.equal(a, b) for a, b in zip(before, algorithm.policy.parameters()))


def test_resume_restores_optimizer_and_climb_transfer_resets_counter(tmp_path):
    algorithm, obs = make_algorithm()
    update(algorithm, obs)
    algorithm.optimizer.param_groups[0]["lr"] = 0.00023
    path = tmp_path / "pretrain.pt"
    torch.save(
        {
            "task": "Go2W-Nav-Climb-Pretrain-v0",
            "updates": 12,
            "model_state_dict": algorithm.policy.state_dict(),
            "optimizer_state_dict": algorithm.optimizer.state_dict(),
        },
        path,
    )
    runner = object.__new__(SkillRunner)
    runner.alg, _ = make_algorithm()
    runner.device = "cpu"
    runner.task = "Go2W-Nav-Climb-v0"
    runner.env = ClimbEnv()
    runner.rank, runner.world = 0, 1
    runner.load(path, pretrain=True)
    assert runner.updates == runner.total_samples == 0
    assert runner.total_samples_complete
    assert runner.alg.learning_rate == 0.001
    assert runner.alg.optimizer.param_groups[0]["lr"] == 0.00023
    assert len(runner.alg.optimizer.state) > 0
    for a, b in zip(algorithm.policy.parameters(), runner.alg.policy.parameters()):
        torch.testing.assert_close(a, b)
    runner.task = "Go2W-Nav-Climb-Pretrain-v0"
    with pytest.warns(UserWarning, match="Legacy Climb"), pytest.warns(UserWarning, match="Incomplete sample history"):
        runner.load(path)
    assert runner.env.reset_count == 0
    assert runner.updates == 12
    assert runner.alg.learning_rate == runner.alg.optimizer.param_groups[0]["lr"] == 0.00023


class ClimbEnv:
    """Small terrain grid with two Rough columns and one platform column."""

    def __init__(self, count=6):
        self.unwrapped = self
        self.reset_count = 0
        self.common_step_counter = 0
        cfg = SimpleNamespace(
            num_rows=36,
            num_cols=3,
            sub_terrains={"rough": SimpleNamespace(proportion=2), "high_platform": SimpleNamespace(proportion=1)},
        )
        self.scene = SimpleNamespace(terrain=SimpleNamespace(
            cfg=SimpleNamespace(terrain_generator=cfg),
            terrain_levels=torch.zeros(count, dtype=torch.long),
            terrain_types=torch.arange(count) * 3 // count,
            terrain_origins=torch.arange(36 * 3 * 3).view(36, 3, 3).float(),
            env_origins=torch.zeros(count, 3),
        ))

    def reset(self):
        assert self.common_step_counter == 0
        self.reset_count += 1
        self.spawn_origins = self.scene.terrain.env_origins.clone()


class JumpEnv:
    """Expose the Jump command and record which weights the first reset sees."""

    def __init__(self):
        self.unwrapped = self
        self.common_step_counter = 0
        self.command_manager = self
        self.term = SimpleNamespace(
            cfg=SimpleNamespace(
                imitation_anneal_start_steps=800 * 24,
                imitation_anneal_end_steps=3800 * 24,
                imitation_min_scale=0.35,
            ),
            bank=SimpleNamespace(names=["near", "far"], flat_sampling_weights=torch.tensor([0.5, 0.5])),
            motion_success_ema=torch.tensor([0.5, 0.5]),
            imitation_scale=1.0,
        )

    def get_term(self, name):
        assert name == "parkour"
        return self.term

    def reset(self):
        self.first_weights = self.term.bank.flat_sampling_weights.clone()


def skill_runner(tmp_path, skill="Jump"):
    runner = object.__new__(SkillRunner)
    runner.alg, _ = make_algorithm()
    if skill == "Jump":
        runner.env = JumpEnv()
    elif skill in ("Climb", "Climb-Pretrain"):
        runner.env = ClimbEnv()
    runner.task = f"Go2W-Nav-{skill}-v0"
    runner.rank, runner.world = 0, 1
    runner.device, runner.output = "cpu", tmp_path
    runner.cfg = {"num_steps_per_env": 24}
    runner.updates = 6000
    runner.total_samples = 123456
    runner.total_samples_complete = True
    return runner


@pytest.mark.parametrize("skill", ["Gait", "Climb", "Jump"])
def test_resume_matches_uninterrupted_ppo_update(tmp_path, skill):
    source = skill_runner(tmp_path, skill)
    obs = TensorDict({"policy": torch.randn(4, 6), "critic": torch.randn(4, 8)}, [4])
    update(source.alg, obs)
    source.alg.learning_rate = source.alg.optimizer.param_groups[0]["lr"] = 0.0000225
    source.save()

    resumed = skill_runner(tmp_path, skill)
    resumed.total_samples = 0
    resumed.load(tmp_path / "model_006000.pt")
    assert resumed.total_samples == source.total_samples
    assert resumed.alg.learning_rate == source.alg.learning_rate

    # Replay identical synthetic batches to isolate the optimizer and KL schedule.
    torch.manual_seed(81)
    update(source.alg, obs)
    torch.manual_seed(81)
    update(resumed.alg, obs)
    assert resumed.alg.learning_rate == source.alg.learning_rate
    for actual, expected in zip(resumed.alg.policy.parameters(), source.alg.policy.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("skill", ["Climb", "Climb-Pretrain"])
def test_climb_resume_restores_levels_before_reset(tmp_path, skill):
    source = skill_runner(tmp_path, skill)
    levels = torch.tensor([0, 1, 3, 4, 30, 35])
    source.env.scene.terrain.terrain_levels.copy_(levels)
    source.save()
    path = tmp_path / "model_006000.pt"
    restored = skill_runner(tmp_path, skill)
    restored.load(path)
    terrain = restored.env.scene.terrain
    assert torch.equal(terrain.terrain_levels, levels)
    assert torch.equal(restored.env.spawn_origins, terrain.terrain_origins[levels, terrain.terrain_types])
    assert restored.env.reset_count == 1
    if skill == "Climb-Pretrain":
        mixed = skill_runner(tmp_path, "Climb")
        mixed.load(path, pretrain=True)
        assert mixed.updates == mixed.total_samples == mixed.env.reset_count == 0
        assert mixed.total_samples_complete
        assert not mixed.env.scene.terrain.terrain_levels.any()


def test_climb_resize_keeps_difficulty_by_terrain_type():
    source = ClimbEnv()
    source.scene.terrain.terrain_levels[:] = torch.tensor([0, 1, 2, 3, 30, 35])
    state = dict(world_size=1, climb_curriculum=climb_curriculum_state(source, 1))
    for world, count in [(1, 12), (2, 3)]:
        rows = []
        for rank in range(world):
            target = ClimbEnv(count)
            terrain = target.scene.terrain
            columns = terrain.terrain_types.clone()
            restore_climb_curriculum(target, state, rank, world)
            assert torch.equal(columns, terrain.terrain_types)
            assert torch.equal(terrain.terrain_levels >= 30, columns == 2)
            rows.append(terrain.terrain_levels)
        expected = source.scene.terrain.terrain_levels.repeat(world * count // 6)
        assert torch.equal(torch.cat(rows).sort().values, expected.sort().values)


def test_climb_invalid_levels_rejected_before_reset():
    env = ClimbEnv()
    saved = climb_curriculum_state(env, 1)
    saved["terrain_levels"][0, 0] = 36
    with pytest.raises(ValueError, match="Invalid Climb"):
        restore_climb_curriculum(env, dict(world_size=1, climb_curriculum=saved), 0, 1)
    assert env.reset_count == 0


def test_legacy_jump_resume_uses_original_horizon(tmp_path):
    runner = skill_runner(tmp_path)
    path = tmp_path / "legacy.pt"
    torch.save(dict(task=runner.task, updates=6000, cfg=runner.cfg,
                    model_state_dict=runner.alg.policy.state_dict(),
                    optimizer_state_dict=runner.alg.optimizer.state_dict()), path)
    runner.cfg["num_steps_per_env"] = 12
    with pytest.warns(UserWarning, match="144000"), pytest.warns(UserWarning, match="Incomplete sample history"):
        runner.load(path)
    assert runner.env.common_step_counter == 144000
    assert runner.env.term.imitation_scale == pytest.approx(0.35)
    assert imitation_scale_at(runner.env.term.cfg, 144001) == pytest.approx(0.35)
    torch.testing.assert_close(runner.env.term.motion_success_ema, torch.tensor([0.5, 0.5]))


def test_jump_resume_preserves_actual_progress_and_sampling(tmp_path):
    source = skill_runner(tmp_path)
    source.env.common_step_counter = 2300 * 24  # Explicit progress takes precedence over update count.
    source.env.term.motion_success_ema[:] = torch.tensor([0.2, 0.9])
    source.env.term.bank.flat_sampling_weights[:] = torch.tensor([0.7, 0.3])
    source.save()
    restored = skill_runner(tmp_path)
    path = tmp_path / "model_006000.pt"
    restored.load(path)
    assert restored.env.common_step_counter == 2300 * 24
    assert restored.env.term.imitation_scale == pytest.approx(0.675)
    torch.testing.assert_close(restored.env.term.motion_success_ema, source.env.term.motion_success_ema)
    torch.testing.assert_close(restored.env.first_weights, source.env.term.bank.flat_sampling_weights)
    restored.env.term.bank.names.reverse()
    with pytest.raises(ValueError, match="motion order"):
        restored.load(path)


def test_legacy_sample_count_uses_original_run_only(tmp_path):
    runner = skill_runner(tmp_path, "Gait")
    path = tmp_path / "legacy.pt"
    torch.save(dict(task=runner.task, updates=10, world_size=4, cfg={"num_steps_per_env": 12},
                    model_state_dict=runner.alg.policy.state_dict(),
                    optimizer_state_dict=runner.alg.optimizer.state_dict()), path)
    run = dict(task=runner.task, checkpoint=None, world_size=4, environments_per_gpu=8, total_environments=32)
    metadata = tmp_path / "run.json"
    metadata.write_text(json.dumps(run))
    runner.load(path)
    assert runner.total_samples == 10 * 12 * 32
    assert runner.total_samples_complete

    # A resumed legacy run may itself have changed scale.
    metadata.write_text(json.dumps(dict(run, checkpoint="earlier.pt")))
    with pytest.warns(UserWarning, match="Incomplete sample history"):
        runner.load(path)
    assert runner.total_samples == 0
    assert not runner.total_samples_complete
    runner.total_samples = 64
    runner.save()
    restored = skill_runner(tmp_path, "Gait")
    with pytest.warns(UserWarning, match="Incomplete sample history"):
        restored.load(tmp_path / "model_000010.pt")
    assert restored.total_samples == 64
    assert not restored.total_samples_complete


def _small_runner(output, count):
    obs = TensorDict({"policy": torch.randn(count, 6), "critic": torch.randn(count, 8)}, [count])
    env = SimpleNamespace(
        device="cpu", num_envs=count, num_actions=2, max_episode_length=10,
        episode_length_buf=torch.zeros(count, dtype=torch.long),
        get_observations=lambda: obs,
        step=lambda actions: (obs, torch.randn(count), torch.zeros(count, dtype=torch.long), {}),
    )
    cfg = dict(
        policy=dict(class_name="ActorCritic", actor_hidden_dims=[16], critic_hidden_dims=[16]),
        algorithm=dict(class_name="PPO", num_learning_epochs=1, num_mini_batches=2),
        obs_groups={"policy": ["policy"], "critic": ["critic"]}, num_steps_per_env=4, save_interval=10,
    )
    return SkillRunner(env, cfg, output, "Go2W-Nav-Gait-v0")


def test_skill_logs_ignore_stale_episodes_and_keep_latest_snapshots():
    metrics = SkillMetrics(4)
    first = {"log": {
        "Episode_Reward/track": torch.tensor(2.0),
        "Episode_Termination/time_out": 0.25,
        "Curriculum/terrain_levels": 1,
        "Metrics/parkour/ground_attempt_count": 0,
        "Metrics/parkour/ground_success_count": 0,
        "Metrics/parkour/ground_success_rate": 0,
        "Metrics/parkour/ground_peak_height": 0,
    }}
    metrics.add(first, 1)
    metrics.add(first, 0)
    metrics.add({"log": {
        "Episode_Reward/track": torch.tensor(6.0),
        "Episode_Termination/time_out": 0.75,
        "Curriculum/terrain_levels": 3,
    }}, 3)
    assert metrics.reduce(1) == {
        "Episode_Reward/track": 5.0,
        "Episode_Termination/time_out": 0.75,
        "Curriculum/terrain_levels": 3,
        "Metrics/parkour/ground_attempt_count": 0,
        "Metrics/parkour/ground_success_count": 0,
    }


def _distributed_worker(rank, rendezvous):
    torch.set_num_threads(1)
    torch.distributed.init_process_group("gloo", init_method="file://" + rendezvous, rank=rank, world_size=2)
    try:
        algorithm, obs = make_algorithm(rank, 2)
        algorithm.broadcast_parameters()
        update(algorithm, obs)
        for p in algorithm.policy.parameters():
            expected = p.detach().clone()
            torch.distributed.broadcast(expected, src=0)
            torch.testing.assert_close(p, expected, rtol=0, atol=0)
        lr = torch.tensor(algorithm.learning_rate)
        expected = lr.clone()
        torch.distributed.broadcast(expected, src=0)
        torch.testing.assert_close(lr, expected)

        env = JumpEnv()
        env.term.motion_success_ema[0] = rank
        env.term.bank.flat_sampling_weights[:] = torch.tensor([rank, 1 - rank])
        checkpoint = dict(world_size=2, jump_curriculum=jump_curriculum_state(env, 2))
        restored = JumpEnv()
        restore_jump_curriculum(restored, checkpoint, rank, 2)
        torch.testing.assert_close(restored.term.motion_success_ema, env.term.motion_success_ema)
        torch.testing.assert_close(restored.first_weights, env.term.bank.flat_sampling_weights)
        restore_jump_curriculum(restored, checkpoint, 0, 1)
        torch.testing.assert_close(restored.first_weights, torch.tensor([0.5, 0.5]))
        torch.testing.assert_close(restored.term.motion_success_ema, torch.tensor([0.5, 0.5]))

        climb = ClimbEnv()
        climb.scene.terrain.terrain_levels.fill_(rank + 4)
        state = dict(world_size=2, climb_curriculum=climb_curriculum_state(climb, 2))
        target = ClimbEnv()
        restore_climb_curriculum(target, state, rank, 2)
        assert (target.scene.terrain.terrain_levels == rank + 4).all()
        target = ClimbEnv(12)
        restore_climb_curriculum(target, state, 0, 1)
        assert (target.scene.terrain.terrain_levels == 4).sum() == 6
        assert (target.scene.terrain.terrain_levels == 5).sum() == 6

        os.environ.update(RANK=str(rank), WORLD_SIZE="2")
        runner = _small_runner(Path(rendezvous).parent / "distributed", 4)
        step = runner.env.step
        steps = iter(range(8))

        def step_with_metrics(actions):
            obs, rewards, dones, extras = step(actions)
            index = next(steps)
            if index >= 4 and rank == 0:
                return obs, rewards, dones, extras
            if index % 4 == 0:
                dones[:1 if rank == 0 else 3] = 1
            # The same log remains visible for three more steps without resets.
            extras["log"] = {
                "Episode_Reward/track": torch.tensor(2.0 if rank == 0 else 6.0),
                "Metrics/gait/velocity_error": 0.0 if rank == 0 else 1.0,
                "Curriculum/terrain_levels": 2 if rank == 0 else 6,
                "Metrics/parkour/ground_attempt_count": 1 if rank == 0 else 2,
                "Metrics/parkour/ground_success_count": 1,
                "Metrics/parkour/ground_success_rate": 1.0 if rank == 0 else 0.5,
                "Metrics/parkour/ground_peak_height": 0.3 if rank == 0 else 0.6,
                "Metrics/parkour/success_dx60": 0.3 if rank == 0 else 0.7,
                "Metrics/parkour/adaptive_weight_max": 0.2 if rank == 0 else 0.4,
            }
            if rank == 1:
                extras["log"]["Metrics/worker_only"] = 7
            return obs, rewards, dones, extras

        runner.env.step = step_with_metrics
        runner.learn(2)
        assert runner.total_samples == 2 * 4 * 4 * 2
    finally:
        torch.distributed.destroy_process_group()


def test_two_process_gradient_and_parameter_sync(tmp_path):
    mp.spawn(_distributed_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2, join=True)
    first, second = [json.loads(line) for line in (tmp_path / "distributed" / "metrics.jsonl").read_text().splitlines()]
    assert first["Episode_Reward/track"] == 5.0
    assert first["Metrics/gait/velocity_error"] == 0.75
    assert first["Curriculum/terrain_levels"] == 4
    assert first["Metrics/parkour/ground_attempt_count"] == 3
    assert first["Metrics/parkour/ground_success_count"] == 2
    assert first["Metrics/parkour/ground_success_rate"] == pytest.approx(2 / 3)
    assert first["Metrics/parkour/ground_peak_height"] == pytest.approx(0.5)
    assert first["Metrics/parkour/success_dx60"] == 0.5
    assert first["Metrics/parkour/adaptive_weight_max"] == 0.4
    assert first["Metrics/worker_only"] == 7
    assert second["Episode_Reward/track"] == 6.0
    assert second["Metrics/parkour/ground_attempt_count"] == 2
    assert second["Metrics/parkour/ground_success_rate"] == 0.5
    runner = _small_runner(tmp_path / "resumed", 6)
    runner.load(tmp_path / "distributed" / "model_000002.pt")
    runner.learn(2)
    metrics = [json.loads(line) for line in (runner.output / "metrics.jsonl").read_text().splitlines()]
    assert [row["total_samples"] for row in metrics] == [64 + 24, 64 + 48]
    assert all(row["total_samples_complete"] for row in metrics)
    saved = torch.load(runner.output / "model_000004.pt", map_location="cpu", weights_only=False)
    assert saved["total_samples"] == runner.total_samples == 112


def test_ppo_mirror_symmetry_loss_reduces_asymmetry():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    sym_cfg = {
        "mirror_loss_coef": 2.0,
        "mirror_obs_perm": [1, 0, 2, 3],
        "mirror_obs_sign": [-1.0, -1.0, 1.0, -1.0],
        "mirror_act_perm": [1, 0],
        "mirror_act_sign": [-1.0, -1.0],
    }
    obs = TensorDict({"policy": torch.randn(4, 4), "critic": torch.randn(4, 6)}, [4])
    policy = ActorCritic(
        obs, {"policy": ["policy"], "critic": ["critic"]}, 2, actor_hidden_dims=[16], critic_hidden_dims=[16]
    )
    storage = RolloutStorage("rl", 4, 4, obs, [2], "cpu")
    algorithm = PPO(policy, storage, num_mini_batches=2, num_learning_epochs=4, symmetry_cfg=sym_cfg)
    probe = torch.randn(16, 4)
    with torch.no_grad():
        asym_before = (
            policy.actor(probe[:, [1, 0, 2, 3]] * torch.tensor([-1.0, -1.0, 1.0, -1.0]))
            - policy.actor(probe)[:, [1, 0]] * torch.tensor([-1.0, -1.0])
        ).square().mean().item()
    losses = update(algorithm, obs)
    with torch.no_grad():
        asym_after = (
            policy.actor(probe[:, [1, 0, 2, 3]] * torch.tensor([-1.0, -1.0, 1.0, -1.0]))
            - policy.actor(probe)[:, [1, 0]] * torch.tensor([-1.0, -1.0])
        ).square().mean().item()
    assert "mirror" in losses and losses["mirror"] > 0.0
    assert asym_after < asym_before
