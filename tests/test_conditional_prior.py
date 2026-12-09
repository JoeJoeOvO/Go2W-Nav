import importlib.util
from pathlib import Path
import numpy as np
import torch
from go2w_nav.terrain_free_loco.latent_flow.conditional import ConditionalLatentFlow,load_conditional_flow

def test_direct_history_inverse_jacobian_and_loading(tmp_path):
    torch.manual_seed(1)
    m=ConditionalLatentFlow(torch.zeros(4),torch.ones(4),torch.zeros(4),torch.ones(4),layers=2,hidden=16,direct_history=True).double()
    for b in m.blocks:torch.nn.init.normal_(b.net[-1].weight,std=.05)
    z=torch.randn(3,4,dtype=torch.double).tanh()*.7;h=torch.randn(3,3,4,dtype=torch.double).tanh()
    w,ld=m(z,h);torch.testing.assert_close(m.inverse(w,h),z,atol=1e-10,rtol=1e-10)
    jac=torch.autograd.functional.jacobian(lambda v:m(v[None],h[:1])[0][0],z[0]);torch.testing.assert_close(torch.linalg.slogdet(jac)[1],ld[0])
    assert not torch.allclose(m(z,h)[0],m(z,h.flip(1))[0])
    (-m.log_prob(z,h).mean()).backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    path=tmp_path/'model.pt';torch.save({'model':m.float().state_dict(),'architecture':dict(layers=2,hidden=16,direct_history=True)},path)
    loaded,_=load_conditional_flow(path);torch.testing.assert_close(loaded(z.float(),h.float())[0],m(z.float(),h.float())[0])

def test_windows_exclude_reset_gap_split_and_environment_changes():
    path=Path(__file__).resolve().parents[1]/'scripts/train_conditional_flow.py';spec=importlib.util.spec_from_file_location('train_prior',path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    ep=np.array([0]*5+[1]*5);env=np.zeros(10);step=np.array([0,1,2,3,4,0,1,2,3,4]);sp=np.zeros(10)
    assert mod.contiguous_indices(ep,env,step,sp).tolist()==[[0,1,2,3],[1,2,3,4],[5,6,7,8],[6,7,8,9]]
    step[3]=9;sp[8]=1;assert len(mod.contiguous_indices(ep,env,step,sp))==0
