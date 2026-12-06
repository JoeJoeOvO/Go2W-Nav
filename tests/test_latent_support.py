import torch
import pytest
from go2w_nav.multi_terrain_nav.latent_support import LatentSupport


def artifact(bank, k=3, tau=.1):
    return dict(bank=bank,labels=torch.zeros(len(bank),dtype=torch.long),k=k,tau=[tau])


def test_chunked_knn_matches_exact_and_gradient():
    torch.manual_seed(4)
    bank=torch.randn(4101,16)
    q=torch.randn(4,16,requires_grad=True)
    support=LatentSupport(artifact(bank))
    actual=support.distance(q)
    expected=torch.cdist(q,bank,compute_mode='donot_use_mm_for_euclid_dist').topk(3,largest=False).values.mean(-1)/4
    assert torch.allclose(actual,expected,atol=1e-6)
    ga=torch.autograd.grad(actual.sum(),q,retain_graph=True)[0]
    ge=torch.autograd.grad(expected.sum(),q)[0]
    assert torch.allclose(ga,ge,atol=1e-6)
    assert list(support.parameters())==[]


def test_hinge_zero_inside_and_pushes_outside_back():
    support=LatentSupport(artifact(torch.zeros(8,16),tau=.2))
    mean=torch.zeros(2,16,requires_grad=True)
    loss,_=support(mean,torch.zeros_like(mean),noise=torch.zeros_like(mean))
    loss.backward()
    assert loss.item()==0 and mean.grad.abs().sum()==0
    mean=torch.full((2,16),.7,requires_grad=True)
    std=torch.full((2,16),.1,requires_grad=True)
    loss,stats=support(mean,std,noise=torch.ones_like(mean))
    loss.backward()
    assert loss>0 and (mean.grad>0).all() and (std.grad>0).all()
    assert stats[1]==1 and stats[2]==1


def test_per_skill_union_and_invalid_threshold():
    bank=torch.cat([torch.full((4,16),float(i)) for i in range(3)])
    a=dict(bank=bank,labels=torch.arange(3).repeat_interleave(4),k=2,mode='per_skill',tau=[.1,.2,.3])
    assert LatentSupport(a).ratio(bank).max()==0
    with pytest.raises(ValueError):
        LatentSupport(artifact(bank,tau=0))


def test_real_ppo_update_and_embedded_bank(tmp_path):
    from types import SimpleNamespace
    from go2w_nav.multi_terrain_nav.config import PlannerConfig
    from go2w_nav.multi_terrain_nav.ppo import PlannerPPO
    torch.set_num_threads(2)
    cfg = PlannerConfig(num_envs=9, epochs=1, minibatches=1, target_kl=0,
                        latent_support_weight=.001, latent_support_path='missing.pt')
    env = SimpleNamespace(device=torch.device('cpu'), config=cfg,
        scan_version=torch.zeros(9, dtype=torch.long), level=torch.zeros(9),
        episodes=torch.zeros(9), wins=torch.zeros(9), interface={})
    runner = PlannerPPO(env, tmp_path, {}, 'ae-hash')
    a = artifact(torch.zeros(20,16)); a['ae_sha256'] = 'ae-hash'
    runner.configure_support(a)
    obs = dict(occ=torch.zeros(2,2,18,32,48,dtype=torch.uint8),
               proprio=torch.randn(2,50), goal=torch.randn(2,3))
    with torch.no_grad():
        raw, lp, value = runner.policy.sample(obs)
    data = dict(unique_occ=obs['occ'], occ_uid=torch.arange(2),
        proprio=obs['proprio'], goal=obs['goal'], raw=raw, logprob=lp,
        advantage=torch.zeros(2), returns=value)
    before = runner.policy.log_std.detach().clone()
    metrics = runner.update(data)
    assert metrics['optimizer_steps'] == 1
    assert metrics['latent_support_loss'] > 0
    assert not torch.equal(before, runner.policy.log_std)
    assert runner.support.bank.grad is None
    runner.save(tmp_path/'checkpoint.pt')
    saved = torch.load(tmp_path/'checkpoint.pt', weights_only=False)
    restored = PlannerPPO(env, tmp_path, {}, 'ae-hash')
    restored.configure_support(saved['latent_support'])  # no external bank file needed
    assert torch.equal(restored.support.bank, runner.support.bank)
    with pytest.raises(ValueError, match='hash mismatch'):
        restored.configure_support(dict(a, ae_sha256='other-ae'))


@pytest.mark.parametrize('dim', [8, 12, 16])
def test_planner_dimensions_follow_ae(dim, tmp_path):
    from types import SimpleNamespace
    from go2w_nav.multi_terrain_nav.config import PlannerConfig
    from go2w_nav.multi_terrain_nav.ppo import PlannerPPO
    from go2w_nav.terrain_free_loco.autoencoder.model import ActionAutoencoder
    env = SimpleNamespace(device=torch.device('cpu'), config=PlannerConfig(num_envs=9),
                          scan_version=torch.zeros(9, dtype=torch.long))
    runner = PlannerPPO(env, tmp_path, {'latent_dim': dim}, 'hash')
    mean, value = runner.policy.forward_tensors(torch.zeros(2,50), torch.zeros(2,3), torch.zeros(2,128))
    assert mean.shape == (2,dim) and runner.policy.log_std.shape == (dim,)
    decoder = ActionAutoencoder(torch.zeros(16), torch.ones(16), dim).requires_grad_(False)
    assert decoder.decode(mean.tanh()).shape == (2,16)
    assert LatentSupport(artifact(torch.zeros(10,dim))).distance(torch.ones(2,dim)).tolist() == [1.,1.]
    copy = type(runner.policy)(dim)
    copy.load_state_dict(runner.policy.state_dict())


def test_cluster_balls_ratio_and_gradient():
    from go2w_nav.multi_terrain_nav.cluster_support import ClusterSupport
    a=dict(bank=torch.stack([torch.zeros(16),torch.ones(16)]),tau=torch.tensor([.4,.8]))
    support=ClusterSupport(a)
    q=torch.stack([torch.zeros(16),torch.full((16,),.5)]).requires_grad_()
    expected=(torch.cdist(q,a['bank'])/a['tau']).min(-1).values
    ratio=support.ratio(q)
    assert torch.allclose(ratio,expected,atol=1e-5)
    torch.relu(ratio-1).square().mean().backward()
    assert torch.isfinite(q.grad).all() and q.grad[0].abs().sum()==0
    assert (q.grad[1]<0).all()
    assert list(support.parameters())==[]
