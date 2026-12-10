from types import SimpleNamespace as NS
import torch
from tensordict import TensorDict
from go2w_nav.terrain_free_loco.datasets.skill_handoff import SkillHandoff


def test_departure_requires_landing_updates_observation_and_stays_latched():
    class Scene(dict): pass
    data = NS(root_pos_w=torch.tensor([[3.4,0.,.8]]),
              projected_gravity_b=torch.tensor([[0.,0.,-1.]]), root_lin_vel_w=torch.zeros(1,3))
    scene = Scene(robot=NS(data=data)); scene.env_origins=torch.zeros(1,3)
    forces=torch.zeros(1,4,3);forces[:,:,2]=10.
    scene.sensors={'contact_forces':NS(data=NS(net_forces_w=forces))}
    command=torch.zeros(1,12)
    term=NS(category=torch.zeros(1,dtype=torch.long),set_command=lambda c,ids:command.__setitem__(ids,c))
    base=NS(scene=scene,command_manager=NS(get_term=lambda name:term),_climb_departure_start=torch.tensor([-1]),episode_length_buf=torch.tensor([100]))
    def obs():
        return TensorDict({'gait_policy':command.clone(),'gait_critic':command.clone()},batch_size=[1])
    controller=SkillHandoff.__new__(SkillHandoff)
    controller.skill='climb'
    controller.env=NS(unwrapped=base,get_observations=obs)
    controller.stage=torch.tensor([1]);controller.active=torch.tensor([True])
    controller.line=.7;controller.exit_line=3.3;controller.foot_ids=[0,1,2,3]
    controller.departure_category=torch.tensor([2]);controller.departure_command=torch.ones(1,12)
    controller.gait_policy=NS(act_inference=lambda o:o['policy'][:,:1])
    controller.specialist_policy=NS(act_inference=lambda o:torch.full((1,1),2.))
    assert controller.act(obs()).item()==2.  # Airborne: specialist retains control.
    data.root_pos_w[:,2]=.34
    assert controller.act(obs()).item()==1.  # First departure action sees new command.
    assert controller.stage.item()==2 and term.category.item()==2
    data.root_pos_w[:,0]=3.2
    assert controller.act(obs()).item()==1.  # Moving back cannot reactivate Climb.
