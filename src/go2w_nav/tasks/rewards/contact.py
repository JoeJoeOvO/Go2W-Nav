from go2w_nav.planner.config import DT


def contact_terms(r, forces):
    return {
        "impact": -DT * r.impact * (forces - 1).relu().square().sum(-1),
    }
