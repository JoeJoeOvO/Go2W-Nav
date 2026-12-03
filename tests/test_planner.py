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


def test_bev_encoder_cached_coords_keep_state_dict_keys_and_match_reference():
    from go2w_nav.multi_terrain_nav.network import Mid360BevEncoder
    from go2w_nav.multi_terrain_nav.pointcloud_occupancy import stack_bev_with_coords

    enc = Mid360BevEncoder().eval()
    assert '_coords' not in enc.state_dict()
    occ = torch.randint(2, (3, 2, 18, 32, 48), dtype=torch.uint8)
    with torch.no_grad():
        fast = enc(occ)
        ref = enc.net(stack_bev_with_coords(occ, include_coords=True))
    assert torch.allclose(fast, ref, atol=1e-6)


def test_frame_grouped_ppo_update_matches_expanded_gradients_and_handles_timeouts(tmp_path):
    from types import SimpleNamespace
    from go2w_nav.multi_terrain_nav.ppo import PlannerPPO

    class DummyEnv:
        def __init__(self):
            self.device = torch.device('cpu')
            self.config = PlannerConfig(num_envs=9, horizon=6, epochs=1, minibatches=1, batch_size=32, target_kl=0.0)
            self.scan_version = torch.zeros(9, dtype=torch.long)
            self.occ = torch.randint(2, (9, 2, 18, 32, 48), dtype=torch.uint8)
            self.level = torch.zeros(9, dtype=torch.long)
            self.episodes = torch.zeros(9, dtype=torch.long)
            self.wins = torch.zeros(9, dtype=torch.long)
            self.step_i = 0

        def observe(self):
            g = torch.Generator().manual_seed(100 + self.step_i)
            return {
                'occ': self.occ,
                'proprio': torch.randn(9, 50, generator=g),
                'goal': torch.randn(9, 3, generator=g),
            }

        def step(self, latent):
            self.step_i += 1
            if self.step_i % 5 == 0:
                self.occ = torch.randint(2, (9, 2, 18, 32, 48), dtype=torch.uint8)
                self.scan_version += 1
            reward = torch.ones(9) * 0.25
            terminated = torch.zeros(9, dtype=torch.bool)
            done = torch.zeros(9, dtype=torch.bool)
            if self.step_i == 3:
                done[0] = True  # timeout (done & ~terminated)
                done[1] = True
                terminated[1] = True
            return self.observe(), reward, terminated, done, [], torch.zeros(9, dtype=torch.bool)

        def finish_episodes(self, done, success):
            if done.any():
                ids = done.nonzero(as_tuple=False).flatten()
                self.occ[ids] = torch.randint(2, (len(ids), 2, 18, 32, 48), dtype=torch.uint8)
                self.scan_version[ids] += 1

    torch.manual_seed(0)
    env = DummyEnv()
    runner = PlannerPPO(env, tmp_path, {}, 'hash')
    data, _ = runner.collect()
    # 9 initial frames + 2 reset frames (step 3) + 9 scan frames (step 5) = 20 unique frames vs 54 total steps
    assert len(data['unique_occ']) == 20
    assert data['occ_uid'].shape == (54,)

    # Verify grouped forward/backward matches ungrouped expanded forward/backward exactly
    import copy
    ref_policy = copy.deepcopy(runner.policy)
    res = runner.update(data)
    assert res['unique_occ_frames'] == 20
    assert res['optimizer_steps'] == 1

    # Compare single-step gradient direction against naive expanded evaluation
    ref_opt = torch.optim.Adam(ref_policy.parameters(), lr=env.config.learning_rate)
    ref_opt.zero_grad()
    expanded_occ = data['unique_occ'][data['occ_uid']]
    dist, val = ref_policy({'occ': expanded_occ, 'proprio': data['proprio'], 'goal': data['goal']})
    lp = dist.log_prob(data['raw']).sum(-1)
    ratio = (lp - data['logprob']).exp()
    adv = data['advantage']
    surr = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
    loss = -surr.mean() + 0.5 * (val - data['returns']).square().mean() - env.config.entropy_weight * dist.entropy().sum(-1).mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(ref_policy.parameters(), env.config.max_grad_norm)
    ref_opt.step()
    for p_fast, p_ref in zip(runner.policy.parameters(), ref_policy.parameters()):
        assert torch.allclose(p_fast, p_ref, atol=1e-5, rtol=1e-4)


def test_warp_carve_matches_torch_reference_on_gpu():
    import pytest
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    try:
        import warp as wp
        wp.init()
    except Exception:
        pytest.skip('Warp unavailable')
    from go2w_nav.multi_terrain_nav.pointcloud_occupancy import (
        carve_known_from_rays,
        _carve_known_from_rays_torch,
        mid360_rays_in_base,
    )

    device = 'cuda:0'
    pos_b, dirs_b, occ_mask = mid360_rays_in_base(device=device)
    n = 16
    origins = pos_b.unsqueeze(0).expand(n, -1).contiguous()
    dirs = dirs_b.unsqueeze(0).expand(n, -1, -1).contiguous()
    torch.manual_seed(123)
    dists = torch.empty((n, dirs.shape[1]), device=device).uniform_(0.2, 9.0)
    dists[dists > 7.5] = float('inf')
    dists[:, occ_mask] = float('nan')
    dists[0, :10] = 0.0

    fast = carve_known_from_rays(origins, dirs, dists)
    ref = _carve_known_from_rays_torch(origins, dirs, dists)
    assert torch.equal(fast, ref)
