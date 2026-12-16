import torch

from go2w_nav.planner.config import DT


def navigation_terms(r, progress, gate, win, failed):
    return {
        "progress": r.progress * progress.clamp_max(DT) * ~failed,
        "gate": r.intermediate * (gate & ~win),
        "finish": r.finish * win,
        "failure": -r.failure * failed,
        "time": torch.full_like(progress, -DT * r.time),
    }
