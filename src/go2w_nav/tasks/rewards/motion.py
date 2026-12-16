from go2w_nav.planner.config import DT


def motion_terms(r, velocity, angular, load):
    terms = {}
    if r.legacy_speed_terms:
        terms["speed"] = -DT * 2.0 * (velocity[:, :2].norm(dim=-1) - 1.0).square()
    return {
        **terms,
        "load": -DT * r.load * load.square().sum(-1),
        "angular": -DT * r.angular * angular[:, :2].square().sum(-1),
    }
