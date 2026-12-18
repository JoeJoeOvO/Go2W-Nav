"""CPU-only file replay. No transport, publisher, actuator or device control."""
import argparse
import json
import re
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch
from go2w_nav.perception.geometry import quat_to_matrix
from go2w_nav.perception.sliding_window import SlidingWindowPointCloudGrid
from go2w_nav.planner.skill_interface.executor import FrozenSkills
from go2w_nav.tasks.observations import observation

from contract import ABI, NAMES, PINNED, Q0, check_contract, load_planner, require


def synthetic(n=80):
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
                omega_b=torch.stack((zero, zero, zero+.2), 1), vx_com_b=zero+.3,
                q=Q0+.01*a.sin(), dq=.03*a.cos(), ranges=ranges,
                goal_w=torch.tensor([[2., 0., 0.]]).repeat(n//5, 1),
                valid=torch.ones(n, dtype=torch.bool), estop=torch.zeros(n, dtype=torch.bool))


def read_record(path):
    with np.load(path, allow_pickle=False) as data:
        require(data["schema"].item() == "go2w-offline-1", "record format")
        require(data["names"].tolist() == NAMES, "joint order")
        return {k: torch.from_numpy(data[k]) for k in data.files if k not in ("schema", "names")}


def validate_record(r):
    n = len(r["t_ns"])
    require(n >= 5 and n % 5 == 0, "whole 100 ms windows required")
    m = n // 5
    for k, shape in dict(pos_w=(n,3), quat_w=(n,4), omega_b=(n,3), vx_com_b=(n,),
                         q=(n,16), dq=(n,16), scan_pos_w=(m,3), scan_quat_w=(m,4),
                         goal_w=(m,3), ranges=(m,3840)).items():
        x = r[k]
        require(x.shape == shape and x.dtype == torch.float32, k)
        if k == "ranges":
            # NaN means unknown, +inf means explicitly verified clear to 8 m.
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


def offline_skills():
    """Supply only the scene metadata and feedback tensors used by dual FrozenSkills."""
    def joints(patterns):
        patterns = [patterns] if isinstance(patterns, str) else patterns
        ids = [i for i, name in enumerate(NAMES) if any(re.fullmatch(p, name) for p in patterns)]
        return ids, [NAMES[i] for i in ids]

    def feet(_):
        return list(range(4)), []

    def term(scale, names):
        return NS(cfg=NS(scale=scale, clip=None), _joint_names=names)

    data = NS(default_joint_pos=Q0, default_joint_vel=torch.zeros_like(Q0))
    robot = NS(data=data, joint_names=NAMES, find_joints=joints, find_bodies=feet)
    terms = dict(joint_pos=term(.25, NAMES[:12]), joint_vel=term(10., NAMES[12:]))
    scene = dict(robot=robot, contact_forces=NS(find_bodies=feet))
    skills = FrozenSkills(NS(scene=scene, step_dt=.02, num_envs=1, device="cpu",
                             action_manager=NS(get_term=terms.__getitem__)))
    skills.reset(torch.tensor([0]))
    return skills


def fixed(i, allowed):
    # Rolling (4 decisions), Climb (2), Trot (4), Bound (4), Climb (2).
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


@torch.inference_mode()
def replay(r, model=None):
    check_contract()
    validate_record(r)
    skills = offline_skills()
    d = skills.robot.data
    grid = SlidingWindowPointCloudGrid(1, "cpu")
    history, decisions = [], []
    for i in range(len(r["t_ns"])):
        d.root_pos_w, d.root_quat_w = r["pos_w"][i:i+1], r["quat_w"][i:i+1]
        d.root_ang_vel_b = r["omega_b"][i:i+1]
        d.projected_gravity_b = -quat_to_matrix(d.root_quat_w)[:,2,:]
        d.root_lin_vel_b = r["vx_com_b"][i:i+1,None]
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
            for k, dim in (("proprio",67), ("goal",3), ("scan_delta",4)):
                require(obs[k].shape == (1,dim) and obs[k].isfinite().all(), k)
            require((obs["proprio"][:,[52,53,66]] == 0).all(), "reserved Jump fields")
            allowed = skills.allowed()
            if model is None:
                skill, cmd = fixed(j, allowed)
            else:
                out = model.sample(obs, allowed=allowed, deterministic=True)
                skill, cmd = out["skill"], out["command"]
            skills.select(skill, cmd)
            decisions.append(dict(skill=skill.item(), cmd=skills.command.clone(),
                                  voxels=occ.sum((2,3,4))[0].tolist(),
                                  delta=obs["scan_delta"].clone(), goal=obs["goal"].clone(),
                                  proprio=obs["proprio"].clone()))
        action = skills.act()
        targets = torch.cat((Q0[:,:12]+.25*action[:,:12], 10*action[:,12:]), 1)
        require(targets.shape == (1,16) and targets.isfinite().all(), "nonfinite virtual targets")
        history.append(torch.cat((action, targets, skills.vx_slew[:,None]),1))
        skills.after_step()
    return decisions, torch.cat(history)


def summary(result):
    rows, trace = result
    return dict(decisions=len(rows), ticks=len(trace), skill_ids=[x["skill"] for x in rows],
                first_occupied_known=rows[0]["voxels"], finite_target_values=len(trace)*16,
                max_abs_scan_delta=torch.cat([x["delta"] for x in rows]).abs().amax(0).tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", type=Path)
    p.add_argument("--planner", type=Path, help="trusted project checkpoint only")
    p.add_argument("--sha256", help="independently verified digest for --planner")
    args = p.parse_args()
    if bool(args.planner) != bool(args.sha256):
        p.error("supply both --planner and --sha256")
    torch.set_num_threads(1)
    record = read_record(args.record) if args.record else synthetic()
    model, info = load_planner(args.planner.read_bytes(), args.sha256) if args.planner else (None, "fixed")
    print(json.dumps(dict(input="external-unverified" if args.record else "synthetic",
                          version=ABI, skills=PINNED, planner=info, transport="none",
                          **summary(replay(record, model))), indent=2))


if __name__ == "__main__":
    main()
