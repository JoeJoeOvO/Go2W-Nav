"""Generate fixed numerical reference inputs for exporting V3 (dual-skill) or V4 (4-skill gait3) networks."""
import re
from types import SimpleNamespace as NS

import torch
from go2w_nav.perception.geometry import quat_to_matrix
from go2w_nav.perception.sliding_window import SlidingWindowPointCloudGrid
from go2w_nav.planner.skill_interface.executor import FrozenSkills
from go2w_nav.tasks.observations import observation

try:
    from inference.contract import NAMES, Q0, check_contract, require
except ImportError:
    from contract import NAMES, Q0, check_contract, require


def synthetic(n=120):
    """Analytic floor and wall. The pose trajectory does not respond to model outputs."""
    t = torch.arange(n) * .02
    yaw = .2 * t
    zero = torch.zeros_like(t)
    pos = torch.stack((1.5 * yaw.sin(), 1.5 * (1 - yaw.cos()), zero + .45), 1)
    quat = torch.stack(((yaw/2).cos(), zero, zero, (yaw/2).sin()), 1)
    grid = SlidingWindowPointCloudGrid(len(t[::5]), "cpu")
    o, d = grid.world_rays(pos[::5], quat[::5])
    floor = torch.where(d[..., 2] < 0, -o[..., 2] / d[..., 2], torch.inf)
    wall = torch.where(d[..., 0] > 0, (2.5 - o[..., 0]) / d[..., 0], torch.inf)
    ranges = torch.minimum(floor, wall)
    ranges[ranges >= 8] = torch.inf
    a = t[:, None] * 3 + torch.arange(16) * .2
    stamps = torch.arange(n) * 20_000_000
    return dict(t_ns=stamps, state_ns=stamps.clone(), odom_ns=stamps.clone(),
                scan_ns=stamps[::5].clone(), delivered_ns=stamps[::5].clone(),
                pos_w=pos, quat_w=quat, scan_pos_w=pos[::5].clone(), scan_quat_w=quat[::5].clone(),
                omega_b=torch.stack((zero, zero, zero+.2), 1),
                q=Q0+.01*a.sin(), dq=.03*a.cos(), ranges=ranges,
                goal_w=torch.tensor([[2., 0., 0.]]).repeat(n//5, 1),
                valid=torch.ones(n, dtype=torch.bool), estop=torch.zeros(n, dtype=torch.bool))


def validate_record(r):
    n = len(r["t_ns"])
    require(n >= 5 and n % 5 == 0, "whole 100 ms windows required")
    m = n // 5
    for k, shape in dict(pos_w=(n,3), quat_w=(n,4), omega_b=(n,3),
                         q=(n,16), dq=(n,16), scan_pos_w=(m,3), scan_quat_w=(m,4),
                         goal_w=(m,3), ranges=(m,3840)).items():
        x = r[k]
        require(x.shape == shape and x.dtype == torch.float32, k)
        if k == "ranges":
            require(((x >= .1) | x.isnan()).all() and (~x.isnan()).any(1).all(), k)
        else:
            require(x.isfinite().all(), k)
        if "quat" in k:
            require((x.norm(dim=1) - 1).abs().max() < 1e-4, k)
    for k, count in (("t_ns",n), ("state_ns",n), ("odom_ns",n), ("scan_ns",m), ("delivered_ns",m)):
        x = r[k]
        require(x.dtype == torch.int64 and x.shape == (count,) and (x >= 0).all() and
                (x.diff() > 0).all(), k)
    t = r["t_ns"]
    require((t.diff() == 20_000_000).all(), "resample onto 50 Hz timebase")
    for k, now, limit in (("state_ns",t,20), ("odom_ns",t,40), ("scan_ns",t[::5],100)):
        age = now - r[k]
        require(((age >= 0) & (age <= limit*1_000_000)).all(), k+" age")
    require(((r["scan_ns"] <= r["delivered_ns"]) & (r["delivered_ns"] <= t[::5])).all(), "delivery")
    for k, expected in (("valid",True), ("estop",False)):
        require(r[k].shape == (n,) and r[k].dtype == torch.bool and (r[k] == expected).all(), k)


def offline_skills(*, skill_set="default"):
    """Supply only the scene metadata and feedback tensors used by FrozenSkills."""
    def joints(patterns):
        patterns = [patterns] if isinstance(patterns, str) else patterns
        ids = [i for i, name in enumerate(NAMES) if any(re.fullmatch(p, name) for p in patterns)]
        return ids, [NAMES[i] for i in ids]

    def feet(_):
        return list(range(4)), []

    def term(scale, names):
        return NS(cfg=NS(scale=scale, clip=None), _joint_names=names)

    data = NS(default_joint_pos=Q0, default_joint_vel=torch.zeros_like(Q0), root_lin_vel_b=torch.zeros(1, 3))
    robot = NS(data=data, joint_names=NAMES, find_joints=joints, find_bodies=feet)
    terms = dict(joint_pos=term(.25, NAMES[:12]), joint_vel=term(10., NAMES[12:]))
    scene = dict(robot=robot, contact_forces=NS(find_bodies=feet))
    skills = FrozenSkills(
        NS(scene=scene, step_dt=.02, num_envs=1, device="cpu", action_manager=NS(get_term=terms.__getitem__)),
        skill_set=skill_set,
    )
    skills.reset(torch.tensor([0]))
    return skills


def fixed(i, allowed):
    j = i % 16
    mode = 1 if j in (4,5,14,15) else 0
    require(allowed[0, mode], "unexpected hold")
    u = torch.zeros(1,12)
    u[0,0] = .2
    if j < 4:
        u[0,8] = 1
    elif mode == 0:
        u[0,4] = -.2
        u[0,5 if j < 10 else 7] = 1
    return torch.tensor([mode]), u


def fixed_v4(i, allowed):
    """Cycle across Rolling(0), Trot(1), Bound(2), and Climb(3), respecting gait/dwell locks."""
    desired_order = (0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 0, 0, 0, 0)
    desired = desired_order[i % len(desired_order)]
    if not allowed[0, desired]:
        desired = int(allowed[0].nonzero().flatten()[0].item())
    u = torch.zeros(1, 6)
    u[0, 0] = 0.25
    u[0, 2] = 0.10 * ((i % 5) - 2)
    u[0, 3] = 0.15
    u[0, 4] = -0.20
    u[0, 5] = 0.10
    return torch.tensor([desired]), u


@torch.inference_mode()
def collect_inputs(skills, names, planner_inputs, *, abi="v3"):
    is_v4 = abi == "v4"
    r = synthetic(120 if is_v4 else 80)
    check_contract("v4" if is_v4 else "v3")
    validate_record(r)
    d = skills.robot.data
    grid = SlidingWindowPointCloudGrid(1, "cpu")
    proprio_dim = 65 if is_v4 else 67
    for i in range(len(r["t_ns"])):
        d.root_pos_w, d.root_quat_w = r["pos_w"][i:i+1], r["quat_w"][i:i+1]
        d.root_ang_vel_b = r["omega_b"][i:i+1]
        d.projected_gravity_b = -quat_to_matrix(d.root_quat_w)[:,2,:]
        d.joint_pos, d.joint_vel = r["q"][i:i+1], r["dq"][i:i+1]
        if i % 5 == 0:
            j = i // 5
            scan = NS(scan_pos_w=r["scan_pos_w"][j:j+1], scan_quat_w=r["scan_quat_w"][j:j+1])
            dt = 0. if j == 0 else (r["scan_ns"][j]-r["scan_ns"][j-1]).item()*1e-9
            occ = grid.update(scan.scan_pos_w, scan.scan_quat_w, r["ranges"][j:j+1], dt=dt)
            require(occ.dtype == torch.uint8 and occ.shape == (1,2,18,32,48) and
                    (occ[:,0] <= occ[:,1]).all() and occ[:,1].any(), "invalid/empty OCC")
            obs = observation(NS(robot=skills.robot, skills=skills, occ=occ, origin=torch.zeros(1,3),
                                 course=NS(goal=lambda: r["goal_w"][j:j+1]), vision_queue=scan))
            for k, dim in (("proprio",proprio_dim), ("goal",3), ("scan_delta",4)):
                require(obs[k].shape == (1,dim) and obs[k].isfinite().all(), k)
            if is_v4:
                require((obs["proprio"][:, [-1]] == 0).all(), "reserved busy field")
            else:
                require((obs["proprio"][:,[52,53,66]] == 0).all(), "reserved Jump fields")
            planner_inputs.append(tuple(obs[k].detach().clone().float() for k in names))
            skill, cmd = fixed_v4(j, skills.allowed()) if is_v4 else fixed(j, skills.allowed())
            skills.select(skill, cmd)
        action = skills.act()
        targets = torch.cat((Q0[:,:12]+.25*action[:,:12], 10*action[:,12:]), 1)
        require(targets.shape == (1,16) and targets.isfinite().all(), "nonfinite virtual targets")
        skills.after_step()
