from types import SimpleNamespace
import torch
from go2w_nav.multi_terrain_nav.config import PlannerConfig
from go2w_nav.multi_terrain_nav.network import LatentActorCritic
from go2w_nav.multi_terrain_nav.ppo import PlannerPPO
from go2w_nav.multi_terrain_nav.goal_curriculum import GoalCurriculum


def bank():
    centers=torch.zeros(54,3);centers[:,0]=torch.arange(54)*16
    local=torch.tensor([[-2.,0.,.8],[1.5,0.,.43],[-4.,0.,.43],[-1.,0.,.4],[-1.,0.,1.]])
    positions=centers[:,None,:]+local[None]
    kinds=torch.zeros(54,5,dtype=torch.long)
    for tile in range(54):
        if tile%9==8:kinds[tile]=torch.tensor([1,2,2,1,1])
        if tile%9==7:kinds[tile]=torch.tensor([3,5,5,3,4])
    b=SimpleNamespace(device='cpu',centers=centers,positions=positions,kind=kinds,
        support=positions[:,:,2]-.43,valid=torch.ones(54,5,dtype=torch.bool),family=torch.arange(54)%9,
        connections=torch.eye(54,dtype=torch.bool).roll(1,1))
    b.locate=lambda p:(p[:,None,:2]-centers[None,:,:2]).square().sum(-1).argmin(-1)
    return b


def test_platform_collision_diagnostics_match_base_only_rule():
    from go2w_nav.multi_terrain_nav.goal_curriculum import task_collision_outcomes
    cfg=PlannerConfig(platform_base_contact_only=True)
    history=torch.zeros(3,4,2,3)
    history[:,:,1,0]=2000.  # Exempt limb force must not leak into platform diagnostics.
    history[1,:,0,0]=2.
    result=task_collision_outcomes(history,torch.zeros(3,2,dtype=torch.long),
        torch.tensor([True,False]),torch.tensor([True,True,False]),cfg)
    failure,_,hard,sustained,peak,bodies=result
    assert failure.tolist()==[False,True,True]
    assert peak.tolist()==[0.,2.,2000.]
    assert bodies.tolist()==[[False,False],[True,False],[False,True]]
    assert hard.tolist()==failure.tolist()


def test_complete_task_statistics_exclude_intermediate_success():
    from go2w_nav.multi_terrain_nav.ppo import task_statistics
    def event(end,complete,failed=False):
        return dict(terrain='high_platform',episode_end=end,task_complete=complete,failure=failed,timeout=False)
    result=task_statistics([event(False,False),event(True,False,True),event(False,False),event(True,True)])
    assert result['high_platform']==dict(tasks=2,successes=1,failures=1,timeouts=0,success_rate=.5)


def test_explicit_env_count_overrides_checkpoint_total():
    from go2w_nav.multi_terrain_nav.distributed import environment_total
    saved=dict(total_envs=8096,num_envs=2024)
    assert environment_total(saved,1,num_envs=9)==9
    assert environment_total(saved,4,num_envs=36)==144
    assert environment_total(saved,4,total_envs=108)==108
    assert environment_total(saved,4)==8096


def test_unbounded_coordinates_and_state_std_receive_gradients():
    policy=LatentActorCritic(12,36,state_dependent_std=True)
    # Initialization is N(0,I) scale; training learns state dependence.
    with torch.no_grad():policy.std_head.weight.normal_(std=.05)
    prop=torch.randn(2,86,requires_grad=True);goal=torch.randn(2,3);visual=torch.randn(2,128)
    d,v=policy.distribution_tensors(prop,goal,visual)
    assert not torch.allclose(d.scale[0],d.scale[1])
    (-d.log_prob(torch.randn(2,12)).mean()+v.mean()).backward()
    assert prop.grad[:,50:].abs().sum()>0
    assert policy.std_head.weight.grad.abs().sum()>0
    runner=PlannerPPO.__new__(PlannerPPO);runner.cfg=PlannerConfig(action_mapping='flow',flow_activation='identity')
    w=torch.tensor([[-8.,9.]])
    torch.testing.assert_close(runner.flow_coordinates(w),w)


def test_ordered_targets_and_no_phase_skip_on_retry():
    b=bank();cfg=PlannerConfig(goal_curriculum=True);tasks=GoalCurriculum(b,3,cfg)
    ids=torch.arange(3);tiles=torch.tensor([6,7,8]);tasks.reset(ids,tiles)
    pos=b.centers[tiles]+torch.tensor([-4.,0.,.43]);levels=torch.zeros(3,dtype=torch.long)
    goals,target,kind,_,_=tasks.sample(pos,levels,ids)
    assert kind.tolist()==[0,3,1]
    assert torch.equal(target,tiles)
    tasks.sample(pos,levels,ids)
    assert tasks.phase.tolist()==[0,0,0]  # retries do not advance
    tasks.advance(torch.tensor([True,True,True]))
    _,_,kind,_,_=tasks.sample(goals,levels,ids)
    assert kind.tolist()==[0,5,2]


def test_local_boundary_and_stage_upgrade_checkpoint_state():
    b=bank();cfg=PlannerConfig(goal_curriculum=True,navigation_stage_trials=8);tasks=GoalCurriculum(b,1,cfg)
    ids=torch.tensor([0]);tasks.reset(ids,torch.tensor([6]))
    assert tasks.violation(b.centers[[6]]+torch.tensor([0.,2.,.4]),ids).item()
    assert tasks.violation(b.centers[[7]],ids).item()
    for _ in range(8):tasks.update(ids,torch.tensor([True]),True)
    assert tasks.stage.item()==1 and tasks.trials.item()==0
    tasks.stage[:]=3
    assert tasks.violation(b.centers[[7]],ids).item()
    tasks.phase[:]=2
    assert not tasks.violation(b.centers[[7]],ids).item()


def test_local_only_never_crosses_and_keeps_boundary_at_high_stages():
    b=bank();cfg=PlannerConfig(goal_curriculum=True,local_navigation_only=True,
        cross_terrain_probability=1.,navigation_stage_trials=8)
    tasks=GoalCurriculum(b,1,cfg);ids=torch.tensor([0]);tasks.reset(ids,torch.tensor([6]))
    tasks.stage[:]=4;tasks.phase[:]=2
    pos=b.centers[[6]]+torch.tensor([-4.,0.,.43])
    for _ in range(20):
        _,target,_,_,_=tasks.sample(pos,torch.tensor([5]),ids)
        assert target.item()==6
    assert tasks.violation(b.centers[[7]],ids).item()
    assert tasks.violation(b.centers[[6]]+torch.tensor([0.,2.,.4]),ids).item()
    for _ in range(8):tasks.update(ids,torch.tensor([True]),True)
    assert tasks.stage.item()==2


def test_task_success_failure_and_timeout_are_exclusive_and_independent():
    from go2w_nav.multi_terrain_nav.goal_curriculum import curriculum_outcomes
    failure=torch.tensor([False,True,False,False])
    success=torch.tensor([True,True,True,False])
    # Completed ordinary task; collision; intermediate platform target at deadline; timeout.
    s,term,done,timeout,complete=curriculum_outcomes(success,failure,
        torch.tensor([False,False,True,False]),torch.tensor([False,False,False,True]),
        torch.zeros(4,dtype=torch.long),torch.tensor([0,0,8,8]),torch.zeros(4,dtype=torch.long))
    assert failure.tolist()==[False,True,False,False]
    assert complete.tolist()==[True,False,False,False]
    assert term.tolist()==[True,True,False,False]
    assert done.all() and timeout.tolist()==[False,False,True,True]
    assert not (s&failure).any()
    reward=20*s.float()-5*failure.float()
    assert reward[0]==20 and reward[1]==-5


def test_contact_duration_is_per_body_and_respects_substep_release():
    from go2w_nav.multi_terrain_nav.goal_curriculum import collision_outcomes
    counters=torch.zeros(1,2,dtype=torch.long)
    h=torch.zeros(1,4,2,3);h[:,:,0,0]=40
    for _ in range(2):
        fail,counters,*_=collision_outcomes(h,counters,30,150,.06,.005)
        assert not fail.any()
    fail,counters,hard,sustained,peak=collision_outcomes(h,counters,30,150,.06,.005)
    assert fail.item() and sustained.item() and not hard.item()
    h.zero_();h[:,:,1,0]=40
    fail,counters,*_=collision_outcomes(h,counters,30,150,.06,.005)
    assert not fail.any() and counters.tolist()==[[0,4]]
    # A threshold crossed before release within one control step must still terminate.
    h.zero_();h[:,1:,1,0]=40;counters[:]=0;counters[:,1]=10
    fail,_,_,sustained,_=collision_outcomes(h,counters,30,150,.06,.005)
    assert fail.item() and sustained.item()
    h.zero_();h[:,2,0,0]=151
    fail,_,hard,_,_=collision_outcomes(h,torch.zeros_like(counters),30,150,.06,.005)
    assert fail.item() and hard.item()


def test_advanced_special_task_stays_anchored_until_sequence_complete():
    b=bank();tasks=GoalCurriculum(b,1,PlannerConfig(goal_curriculum=True))
    ids=torch.tensor([0]);tasks.reset(ids,torch.tensor([8]));tasks.stage[:]=3
    # Even if robot is observed in a neighboring tile, its top goal must not change.
    _,target,kind,_,_=tasks.sample(b.centers[[9]],torch.tensor([1]),ids)
    assert target.item()==8 and kind.item()==1


def test_platform_filter_preserves_other_and_unmatched_contacts():
    from go2w_nav.multi_terrain_nav.goal_curriculum import without_platform_contacts
    matrix=torch.zeros(3,4,2,2,3)
    matrix[0,:,:,0,2]=200  # platform only
    matrix[1,:,:,1,2]=200  # ordinary ground
    matrix[2,:,:,0,2]=200;matrix[2,:,:,1,2]=-180  # opposing contacts
    total=matrix.sum(-2)
    result=without_platform_contacts(total,matrix)
    assert result[0].eq(0).all()
    assert result[1,:,:,2].eq(200).all()
    assert result[2,:,:,2].eq(-180).all()
    # Unmatched contacts are not discarded by the platform whitelist.
    matrix.zero_();total.fill_(100)
    torch.testing.assert_close(without_platform_contacts(total,matrix),total)
