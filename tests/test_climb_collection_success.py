from types import SimpleNamespace as NS
import torch
from go2w_nav.terrain_free_loco.datasets.trajectory_rules import climb_success


class Scene(dict):
    pass


def test_climb_requires_crossing_stable_landing_and_resets_history():
    data = NS(root_pos_w=torch.tensor([[2.,0.,.45]]),
              projected_gravity_b=torch.tensor([[0.,0.,-1.]]), root_lin_vel_w=torch.zeros(1,3))
    forces = torch.zeros(1,4,3); forces[:,:,2] = 10.
    sensor = NS(data=NS(net_forces_w=forces), find_bodies=lambda pattern: ([0,1,2,3], []))
    scene = Scene(robot=NS(data=data))
    scene.env_origins = torch.zeros(1,3)
    scene.terrain = NS(terrain_levels=torch.zeros(1,dtype=torch.long))
    scene.sensors = {'contact_forces':sensor}
    env = NS(scene=scene, num_envs=1, device='cpu', episode_length_buf=torch.tensor([2]),step_dt=.02)
    def check():
        return bool(climb_success(env,1.5,3.,1.,3.6,(.1,.8),36)[0])
    assert not check()  # On platform, not yet at exit.
    data.root_pos_w[:] = torch.tensor([3.7,0.,.34])
    for _ in range(14): assert not check()
    assert check()
    # Loss of support interrupts stability; it must accumulate again.
    forces.zero_()
    assert not check()
    forces[:,:,2] = 10.
    for _ in range(14): assert not check()
    assert check()
    # A fresh episode cannot succeed merely by being beyond the platform.
    env.episode_length_buf[:] = 1
    assert not check()
    env.episode_length_buf[:] = 2
    for _ in range(20): assert not check()
    # Traversing outside platform width invalidates the trajectory.
    data.root_pos_w[:] = torch.tensor([2.,1.2,.45])
    assert not check()
    data.root_pos_w[:] = torch.tensor([2.,0.,.45])
    assert not check()
    data.root_pos_w[:] = torch.tensor([3.7,0.,.34])
    for _ in range(20): assert not check()

    # Departure timing is independent of periodic foot support.
    env._climb_departure_start = torch.tensor([100])
    forces.zero_()
    env.episode_length_buf[:] = 124
    assert not check()
    env.episode_length_buf[:] = 125
    assert check()
    env._climb_departure_start[:] = -1
    assert not check()


def test_jump_departure_timing_and_quality_latch():
    from go2w_nav.terrain_free_loco.datasets.trajectory_rules import jump_success, no_reference_failure
    env = NS(_jump_departure_start=torch.tensor([100,100,-1]),
             _jump_departure_valid=torch.tensor([True,False,True]),
             episode_length_buf=torch.tensor([124,124,500]), step_dt=.02)
    assert not jump_success(env).any()
    assert not no_reference_failure(env).any()
    env.episode_length_buf[:2] = 125
    assert jump_success(env).tolist() == [True,False,False]
    assert no_reference_failure(env).tolist() == [False,True,False]
