import torch

from go2w_nav.planner.config import DT


def motion_terms(r, velocity, angular, load):
    terms = {}
    legacy = r.legacy_speed_terms
    if torch.is_tensor(legacy) or legacy:
        speed = -DT * 2.0 * (velocity[:, :2].norm(dim=-1) - 1.0).square()
        terms["speed"] = torch.where(legacy, speed, 0.0) if torch.is_tensor(legacy) else speed
    return {
        **terms,
        "load": -DT * r.load * load.square().sum(-1),
        "angular": -DT * r.angular * angular[:, :2].square().sum(-1),
    }
