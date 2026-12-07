"""CPU regressions for update, checkpoint transfer, and distributed synchronization."""

import copy
from pathlib import Path
import torch
import torch.multiprocessing as mp
from tensordict import TensorDict
from go2w_nav.common.rl.modules import ActorCritic
from go2w_nav.common.rl.algorithms import PPO
from go2w_nav.common.rl.storage import RolloutStorage
from go2w_nav.common.rl.runner import SkillRunner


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
    runner.load(path, pretrain=True)
    assert runner.updates == 0
    assert runner.alg.learning_rate == 0.001
    assert runner.alg.optimizer.param_groups[0]["lr"] == 0.00023
    assert len(runner.alg.optimizer.state) > 0
    for a, b in zip(algorithm.policy.parameters(), runner.alg.policy.parameters()):
        torch.testing.assert_close(a, b)
    runner.task = "Go2W-Nav-Climb-Pretrain-v0"
    runner.load(path)
    assert runner.updates == 12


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
    finally:
        torch.distributed.destroy_process_group()


def test_two_process_gradient_and_parameter_sync(tmp_path):
    mp.spawn(_distributed_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2, join=True)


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
