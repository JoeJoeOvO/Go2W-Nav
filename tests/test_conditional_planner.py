from pathlib import Path
from types import SimpleNamespace
import torch
from go2w_nav.multi_terrain_nav.config import PlannerConfig
from go2w_nav.multi_terrain_nav.ppo import PlannerPPO
from go2w_nav.multi_terrain_nav.network import LatentActorCritic


def test_history_conditioned_mapping_does_not_mutate_history():
    from go2w_nav.terrain_free_loco.latent_flow.conditional import ConditionalLatentFlow
    torch.manual_seed(7)
    runner=PlannerPPO.__new__(PlannerPPO)
    runner.cfg=PlannerConfig(action_mapping='flow',conditional_flow=True,flow_bound=3.)
    runner.flow=ConditionalLatentFlow(torch.zeros(12),torch.ones(12),torch.zeros(12),torch.ones(12),direct_history=True)
    for block in runner.flow.blocks:torch.nn.init.normal_(block.net[-1].weight,std=.02)
    h=torch.randn(2,3,12)*.1;runner.env=SimpleNamespace(latent_history=h.clone())
    x=torch.zeros(2,12);z=runner.map_latent(x)
    torch.testing.assert_close(runner.env.latent_history,h)
    runner.env.latent_history=h.flip(1);other=runner.map_latent(x)
    assert not torch.allclose(z,other)
    assert torch.isfinite(other).all()


def test_policy_uses_stored_history_and_old_policy_shape_compatible():
    torch.manual_seed(7)
    old=LatentActorCritic(12);new=LatentActorCritic(12,36)
    assert old.state[0].in_features==53 and new.state[0].in_features==89
    proprio=torch.randn(2,86);goal=torch.zeros(2,3);visual=torch.zeros(2,128)
    mean,value=new.forward_tensors(proprio,goal,visual)
    (mean.sum()+value.sum()).backward()
    assert torch.isfinite(new.state[0].weight.grad).all()
    assert new.state[0].weight.grad[:,50:86].abs().sum()>0


def test_global_std_checkpoint_compatibility(tmp_path):
    from go2w_nav.multi_terrain_nav.config import training_settings
    settings = training_settings(dict(num_envs=2), 'random_rough')
    assert settings.pop('state_dependent_std') is True
    cfg = PlannerConfig(**settings)  # Old config without the new field.
    env = SimpleNamespace(config=cfg, device='cpu', scan_version=torch.arange(2))
    runner = PlannerPPO(env, tmp_path, {'latent_dim': 16}, 'hash')
    assert 'log_std' in runner.policy.state_dict() and runner.policy.log_std_head is None
    with torch.no_grad():
        runner.policy.log_std.copy_(torch.linspace(-1, 0, 16))
    dist, _ = runner.policy(dict(proprio=torch.randn(2, 98), goal=torch.randn(2, 3)), torch.randn(2, 128))
    torch.testing.assert_close(dist.scale, runner.policy.log_std.exp().expand(2, 16))


def test_published_prior16_pipeline_and_checkpoint(tmp_path):
    import hashlib
    import pytest
    import numpy as np
    from go2w_nav.multi_terrain_nav.config import training_settings
    from go2w_nav.terrain_free_loco.autoencoder.model import load_autoencoder

    root = Path(__file__).resolve().parents[1]
    path = root / 'outputs/sota_model/autoencoder/best.pt'
    ae, metadata = load_autoencoder(path)
    ae.requires_grad_(False)
    cfg = PlannerConfig(**training_settings(dict(num_envs=2), 'gap'))
    cfg.flow_path = str(root / cfg.flow_path)
    cfg.validate()
    obs_ids = torch.arange(2)
    env = SimpleNamespace(config=cfg, device=torch.device('cpu'), dt=.02, scan_version=obs_ids,
                          latent_history=torch.zeros(2, 3, 16), initial_latent_history=torch.zeros(3, 16),
                          level=obs_ids, episodes=obs_ids, wins=obs_ids, interface=[], ids=obs_ids,
                          reset=lambda ids: None)
    runner = PlannerPPO(env, tmp_path, metadata, hashlib.sha256(path.read_bytes()).hexdigest())
    runner.configure_flow()
    assert runner.policy.state[0].in_features == 101
    assert cfg.state_dependent_std and 'log_std' not in runner.policy.state_dict()
    obs = dict(proprio=torch.randn(2, 98), goal=torch.randn(2, 3))
    initial, _ = runner.policy(obs, torch.randn(2, 128))
    assert initial.mean.eq(0).all() and initial.scale.eq(1).all()
    assert all(not p.requires_grad for p in runner.flow.parameters())
    torch.testing.assert_close(env.initial_latent_history, ae.encode(torch.zeros(3, 16)))
    raw = torch.linspace(-6., 6., 32).view(2, 16)
    torch.testing.assert_close(runner.flow_coordinates(raw), raw)
    z = runner.map_latent(raw)
    assert torch.isfinite(ae.decode(z)).all()
    with pytest.raises(ValueError, match='provenance'):
        runner.configure_flow(dict(runner.flow_artifact, config={'ae_sha256': 'wrong'}))
    runner.save(tmp_path / 'last.pt')
    saved = torch.load(tmp_path / 'last.pt', map_location='cpu', weights_only=False)
    clone = PlannerPPO(env, tmp_path, metadata, runner.ae_sha256)
    clone.configure_flow(saved['flow'], saved['flow_sha256'])
    clone.restore(saved)
    torch.testing.assert_close(clone.map_latent(raw), z)
    with pytest.raises(ValueError, match='prior hash'):
        clone.restore(dict(saved, flow_sha256='wrong'))

    # The optimizer must be able to replay the density from the actual stored samples.
    env.occ = torch.zeros(2, 2, 18, 32, 48, dtype=torch.uint8)
    env.observe = lambda: dict(occ=env.occ, proprio=torch.cat((torch.zeros(2, 50),
                               env.latent_history.flatten(1)), -1), goal=torch.zeros(2, 3))
    generated = []

    def advance(latent):
        generated.append(latent.clone())
        env.latent_history.copy_(torch.cat((env.latent_history[:, 1:], latent[:, None]), 1))
        done = torch.zeros(2, dtype=torch.bool)
        return env.observe(), torch.zeros(2), done, done, [], done

    env.step = advance
    env.finish_episodes = lambda done, success: None
    cfg.horizon = 4
    rollout, _ = runner.collect()
    dist, _ = runner.policy(dict(occ=rollout['unique_occ'][rollout['occ_uid']],
                                 proprio=rollout['proprio'], goal=rollout['goal']))
    torch.testing.assert_close(dist.log_prob(rollout['raw']).sum(-1), rollout['logprob'])
    replayed = runner.flow.inverse(rollout['raw'], rollout['proprio'][:, 50:].reshape(-1, 3, 16))
    torch.testing.assert_close(replayed, torch.cat(generated))

    # After an update, vary H alone. Both heads must respond to the stored history.
    assert runner.flow_metrics['flow_policy_std_across_envs'] == 0.
    cfg.epochs = cfg.minibatches = 1
    rollout['advantage'] = torch.linspace(-1., 1., len(rollout['raw']))
    assert runner.update(rollout)['optimizer_steps'] == 1
    state = torch.zeros(2, 98)
    state[1, 50:] = torch.linspace(-1., 1., 48)
    learned, _ = runner.policy(dict(proprio=state, goal=torch.zeros(2, 3)), torch.zeros(2, 128))
    assert not torch.allclose(learned.mean[0], learned.mean[1])
    assert not torch.allclose(learned.scale[0], learned.scale[1])
    second, _ = runner.collect()
    assert runner.flow_metrics['flow_policy_std_across_envs'] > 0.
    dist, _ = runner.policy(dict(occ=second['unique_occ'][second['occ_uid']],
                                 proprio=second['proprio'], goal=second['goal']))
    torch.testing.assert_close(dist.log_prob(second['raw']).sum(-1), second['logprob'])
    assert abs(runner.update(second)['approx_kl']) < 1e-6

    # The archive fixture is local only. The published pair is exercised even without it.
    fixture = root / 'outputs/conditional_flow/20261214_prior16/interface.npz'
    if fixture.exists():
        with np.load(fixture) as data:
            ref = {k: torch.from_numpy(data[k]) for k in data.files}
        env.latent_history.copy_(ref['history'])
        torch.testing.assert_close(runner.flow_coordinates(ref['raw']), ref['w'])
        z = runner.map_latent(ref['raw'])
        torch.testing.assert_close(z, ref['z'])
        torch.testing.assert_close(ae.decode(z), ref['actions'])
        history = torch.cat((env.latent_history[:, 1:], z[:, None]), 1)
        history[0] = env.initial_latent_history
        torch.testing.assert_close(history, ref['next_reset0'])


def test_bounded_coordinates_preserve_ppo_ratio():
    runner = PlannerPPO.__new__(PlannerPPO)
    runner.cfg = PlannerConfig(action_mapping='flow', conditional_flow=True, flow_bound=3.)
    raw = torch.randn(5, 16)
    w = runner.flow_coordinates(raw)
    torch.testing.assert_close(w, 3 * torch.tanh(raw / 3))
    old = torch.distributions.Normal(torch.zeros_like(raw), torch.ones_like(raw))
    new = torch.distributions.Normal(torch.ones_like(raw)*.2, torch.ones_like(raw)*.9)
    jac = torch.log1p(-(w/3).square()).sum(-1)
    direct = new.log_prob(raw).sum(-1) - old.log_prob(raw).sum(-1)
    transformed = (new.log_prob(raw).sum(-1)-jac) - (old.log_prob(raw).sum(-1)-jac)
    torch.testing.assert_close(direct, transformed)
