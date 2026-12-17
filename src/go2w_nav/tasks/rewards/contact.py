from go2w_nav.planner.config import DT


def base_collision_onset(base_history, was_touching):
    """One event per run of 20 ms windows with any Base contact above 1 N."""
    touching = base_history.norm(dim=-1).amax(dim=1) > 1.0
    return touching & ~was_touching, touching


def contact_terms(r, forces, base_collision):
    return {
        "base_collision": -r.base_collision * base_collision,
        "impact": -DT * r.impact * (forces - 1).relu().square().sum(-1),
    }
