import torch

from go2w_nav.planner.config import DT


def motion_terms(r, velocity, angular, load, *, joint_power=None, leg_vel=None):
    terms = {}
    legacy = r.legacy_speed_terms
    if torch.is_tensor(legacy) or legacy:
        speed = -DT * 2.0 * (velocity[:, :2].norm(dim=-1) - 1.0).square()
        terms["speed"] = torch.where(legacy, speed, 0.0) if torch.is_tensor(legacy) else speed
    r_power = getattr(r, "power", 0.0)
    if joint_power is not None and (torch.is_tensor(r_power) or r_power):
        terms["power"] = -DT * r_power * joint_power
    if leg_vel is not None and (torch.is_tensor(r.leg_vel) or r.leg_vel):
        terms["leg_vel"] = -DT * r.leg_vel * (leg_vel * 0.04).square().sum(-1)
    r_pitch = getattr(r, "angular_pitch", r.angular)
    return {
        **terms,
        "load": -DT * r.load * load.square().sum(-1),
        "angular": -DT * (r.angular * angular[:, 0].square() + r_pitch * angular[:, 1].square()),
    }
