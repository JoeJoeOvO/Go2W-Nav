from go2w_nav.planner.config import DT


def motion_terms(r, velocity, angular, load):
    return {
        "speed": -DT * r.speed * (velocity[:, :2].norm(dim=-1) - r.target_speed).square(),
        "load": -DT * r.load * load.square().sum(-1),
        "angular": -DT * r.angular * angular[:, :2].square().sum(-1),
    }
