import torch
from go2w_nav.terrain_free_loco.latent_flow import LatentFlow, load_flow

def test_inverse_jacobian_and_checkpoint(tmp_path):
    torch.manual_seed(42)
    model=LatentFlow(torch.zeros(4),torch.ones(4)*.3,layers=4,hidden=16).double()
    for block in model.blocks:
        torch.nn.init.normal_(block.net[-1].weight,std=.03)
    z=torch.randn(5,4,dtype=torch.float64).tanh()*.8
    w,ld=model(z)
    torch.testing.assert_close(model.inverse(w),z,rtol=1e-9,atol=1e-9)
    jac=torch.autograd.functional.jacobian(lambda v:model(v[None])[0][0],z[0])
    torch.testing.assert_close(torch.linalg.slogdet(jac)[1],ld[0])
    loss=-model.log_prob(z).mean();loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    path=tmp_path/'flow.pt';torch.save({'model':model.float().state_dict(),'layers':4,'hidden':16},path)
    loaded,_=load_flow(path);torch.testing.assert_close(loaded(z.float())[0],model(z.float())[0])


def test_planner_flow_mapping_and_provenance(tmp_path):
    import pytest
    from types import SimpleNamespace
    from go2w_nav.multi_terrain_nav.config import PlannerConfig
    from go2w_nav.multi_terrain_nav.ppo import PlannerPPO
    from go2w_nav.terrain_free_loco.latent_flow.model import LatentFlow
    cfg=PlannerConfig(num_envs=9,action_mapping='flow')
    env=SimpleNamespace(config=cfg,device=torch.device('cpu'),scan_version=torch.zeros(9,dtype=torch.long))
    runner=PlannerPPO(env,tmp_path,{'latent_dim':16},'hash')
    f=LatentFlow(torch.zeros(16),torch.ones(16))
    artifact=dict(model=f.state_dict(),layers=8,hidden=128,latent_dim=16,config={'ae_sha256':'hash'})
    runner.configure_flow(artifact,'flowhash')
    assert runner.policy.log_std.eq(0).all() and runner.policy.actor.weight.eq(0).all()
    w=torch.randn(5,16)*2
    assert torch.allclose(runner.map_latent(w),f.inverse(w))
    assert all(not p.requires_grad for p in runner.flow.parameters())
    with pytest.raises(ValueError):
        runner.configure_flow(dict(artifact,config={'ae_sha256':'wrong'}))
    with pytest.raises(ValueError):
        PlannerConfig(action_mapping='flow',latent_support_weight=5).validate()


def test_bounded_flow_pipeline_and_ppo_ratio(tmp_path):
    from types import SimpleNamespace
    from go2w_nav.multi_terrain_nav.config import PlannerConfig
    from go2w_nav.multi_terrain_nav.ppo import PlannerPPO
    from go2w_nav.terrain_free_loco.autoencoder.model import ActionAutoencoder
    cfg=PlannerConfig(num_envs=9,action_mapping='flow',flow_bound=3.)
    cfg.validate()
    env=SimpleNamespace(config=cfg,device=torch.device('cpu'),scan_version=torch.zeros(9,dtype=torch.long))
    runner=PlannerPPO(env,tmp_path,{'latent_dim':16},'hash')
    f=LatentFlow(torch.zeros(16),torch.ones(16)*.3)
    artifact=dict(model=f.state_dict(),layers=8,hidden=128,latent_dim=16,config={'ae_sha256':'hash'})
    runner.configure_flow(artifact,'flowhash')
    raw=torch.linspace(-100,100,160).reshape(10,16)
    w=runner.flow_coordinates(raw)
    assert w.abs().max()<=3
    torch.testing.assert_close(runner.map_latent(raw),f.inverse(3*torch.tanh(raw/3)))
    ae=ActionAutoencoder(torch.zeros(16),torch.ones(16)).eval().requires_grad_(False)
    torch.testing.assert_close(ae.decode(runner.map_latent(raw)),ae.decode(f.inverse(w)))
    raw=torch.randn(5,16)
    w=runner.flow_coordinates(raw)
    torch.testing.assert_close(3*torch.atanh(w/3),raw,atol=1e-6,rtol=1e-5)
    old=torch.distributions.Normal(torch.zeros_like(raw),torch.ones_like(raw))
    new=torch.distributions.Normal(torch.ones_like(raw)*.2,torch.ones_like(raw)*.9)
    jac=torch.log1p(-torch.tanh(raw/3).square()).sum(-1)
    direct=new.log_prob(raw).sum(-1)-old.log_prob(raw).sum(-1)
    transformed=(new.log_prob(raw).sum(-1)-jac)-(old.log_prob(raw).sum(-1)-jac)
    torch.testing.assert_close(direct,transformed)
