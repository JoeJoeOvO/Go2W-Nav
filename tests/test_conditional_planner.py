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
