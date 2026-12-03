from types import SimpleNamespace
import math
import torch
import pytest
from go2w_nav.multi_terrain_nav.config import PlannerConfig
from go2w_nav.multi_terrain_nav.goals import navigation_distance
from go2w_nav.multi_terrain_nav.regularization import motion_costs
from go2w_nav.multi_terrain_nav.ppo import generalized_advantage, terrain_statistics


def test_vertical_goal_progress_and_no_switch_distance_reward():
    old_goal = torch.tensor([[0., 0., 1.]])
    before, after = torch.tensor([[0., 0., 0.]]), torch.tensor([[0., 0., .2]])
    assert torch.allclose(navigation_distance(old_goal, before)-navigation_distance(old_goal, after), torch.tensor([.2]))


def test_success_continues_value_but_failure_terminates():
    rewards = torch.tensor([[20., -5.], [1., 1.]])
    terminated = torch.tensor([[False, True], [False, False]])
    adv, _ = generalized_advantage(rewards, torch.zeros_like(rewards), torch.ones_like(rewards),
                                  terminated, terminated, .9, 1.)
    assert adv[0, 0] > 20.9  # future goals contribute beyond this success
    assert adv[0, 1] == -5


def test_regularization_deadzone_limits_and_leg_only_acceleration():
    cfg = PlannerConfig()
    d = SimpleNamespace(joint_pos=torch.zeros(2, 3), default_joint_pos=torch.zeros(2, 3),
        soft_joint_pos_limits=torch.tensor([[[-1., 1.]]*3]*2), joint_acc=torch.zeros(2, 3),
        projected_gravity_b=torch.tensor([[0., 0., -1.], [0., 0., -math.cos(math.radians(20))]]),
        root_ang_vel_b=torch.zeros(2, 3))
    d.joint_acc[:, 2] = 1e6  # wheel excluded
    cost = motion_costs(d, [0, 1], [0], torch.zeros(2, 2), cfg)
    assert all((v == 0).all() for v in cost.values())
    d.joint_pos[0, 0] = 1.5
    assert motion_costs(d, [0, 1], [0], torch.zeros(2, 2), cfg)['joint_limit'][0] > 0


def test_statistics_separate_levels():
    base = dict(terrain='stairs', energy_j=0., seconds=1., final_distance=0., failure=False, timeout=False)
    episodes = [dict(base, level=0, success=True), dict(base, level=2, success=False, timeout=True)]
    stats = terrain_statistics(episodes, ('terrain', 'level'))
    assert stats['stairs|0']['success_rate'] == 1
    assert stats['stairs|2']['success_rate'] == 0


def test_invalid_navigation_config():
    for changes in ({'cross_terrain_probability': 2}, {'goal_min_distance': 40}, {'goal_timeout_seconds': 0}):
        with pytest.raises(ValueError):
            PlannerConfig(**changes).validate()
