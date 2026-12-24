import torch

from go2w_nav.planner.config import DT


def navigation_terms(r, progress, gate, win, failed, *, new_wheels=None):
    if torch.is_tensor(r.legacy_speed_terms):
        progress = torch.where(r.legacy_speed_terms, progress.clamp_max(DT), progress)
    elif r.legacy_speed_terms:
        progress = progress.clamp_max(DT)
    # The configured intermediate reward is the four-wheel total for each region.
    credit = (gate & ~win) if new_wheels is None else new_wheels * 0.25
    return {
        "progress": r.progress * progress * ~failed,
        "gate": r.intermediate * credit,
        "finish": r.finish * win,
        "failure": -r.failure * failed,
        "time": -DT * r.time if torch.is_tensor(r.time) else torch.full_like(progress, -DT * r.time),
    }
