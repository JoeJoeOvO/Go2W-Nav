import torch
from go2w_nav.multi_terrain_nav.config import PlannerConfig
from go2w_nav.multi_terrain_nav.network import LatentActorCritic
from go2w_nav.multi_terrain_nav.ppo import generalized_advantage
from go2w_nav.multi_terrain_nav.pointcloud_occupancy import SlidingWindowPointCloudGrid
from go2w_nav.terrain_free_loco.autoencoder.model import ActionAutoencoder


def test_timeout_bootstrap_stops_at_episode_boundary():
    rewards = torch.tensor([[1., 1.], [100., 100.]])
    values = torch.zeros_like(rewards)
    next_values = torch.tensor([[10., 10.], [0., 0.]])
    terminated = torch.tensor([[True, False], [True, True]])
    done = torch.ones_like(terminated)
    advantage, returns = generalized_advantage(rewards, values, next_values, terminated, done, .9, .95)
    assert torch.allclose(advantage[0], torch.tensor([1., 10.]))
    assert torch.equal(advantage, returns)


def test_policy_gradients_reach_visual_but_not_frozen_decoder():
    torch.set_num_threads(2)
    torch.manual_seed(7)
    policy = LatentActorCritic()
    decoder = ActionAutoencoder(torch.zeros(16), torch.ones(16)).requires_grad_(False)
    obs = {'occ': torch.randint(2, (2, 2, 18, 32, 48), dtype=torch.uint8),
           'proprio': torch.randn(2, 50), 'goal': torch.randn(2, 3)}
    raw, logprob, value = policy.sample(obs)
    distribution, replay_value = policy(obs)
    assert torch.allclose(logprob, distribution.log_prob(raw).sum(-1))
    assert torch.equal(value, replay_value)
    assert decoder.decode(raw.tanh()).shape == (2, 16)
    loss = -distribution.log_prob(raw).sum(-1).mean() + value.square().mean()
    loss.backward()
    assert policy.visual.net[0].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in decoder.parameters())


def test_pointcloud_reset_clears_selected_environment_history():
    grid = SlidingWindowPointCloudGrid(2, 'cpu')
    grid.kf_valid[:] = True
    grid.sim_time[:] = 10
    grid.reset(torch.tensor([1]))
    assert grid.kf_valid[0].all()
    assert not grid.kf_valid[1].any()
    assert grid.sim_time[1] == 0


def test_all_nine_terrain_streams_required():
    import pytest
    with pytest.raises(ValueError):
        PlannerConfig(num_envs=8).validate()
    PlannerConfig(num_envs=18).validate()
    PlannerConfig(num_envs=2699).validate()


def test_uneven_partition_and_terrain_balance():
    from go2w_nav.multi_terrain_nav.distributed import partition
    parts = [partition(8096, 3, rank) for rank in range(3)]
    assert parts == [(2699, 0), (2699, 2699), (2698, 5398)]
    ids = torch.cat([torch.arange(offset, offset+n) for n, offset in parts])
    assert torch.equal(ids, torch.arange(8096))
    counts = torch.bincount(ids % 9)
    assert counts.max() - counts.min() == 1
