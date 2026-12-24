import torch

from go2w_nav.planner.config import DT


def base_collision_onset(base_history, was_touching, *, threshold: float = 1.0):
    """One event per run of 20 ms windows with any contact above threshold N."""
    touching = base_history.norm(dim=-1).amax(dim=1) > threshold
    return touching & ~was_touching, touching


def contact_terms(
    r, forces, base_collision, *, leg_collision=None, pit_contact_count=None, pit_wall_severity=None
):
    thresh = getattr(r, "impact_threshold", 1.0)
    if torch.is_tensor(thresh) and forces.ndim == 3:
        excess = (forces - thresh[:, None, None]).relu().square()
    elif torch.is_tensor(thresh):
        excess = (forces - thresh[:, None]).relu().square()
    else:
        excess = (forces - thresh).relu().square()
    per_tick = excess.mean(dim=1).sum(dim=-1) if excess.ndim == 3 else excess.sum(dim=-1)
    out = {
        "base_collision": -r.base_collision * base_collision,
        "impact": -DT * r.impact * per_tick,
    }
    if leg_collision is not None and (torch.is_tensor(r.leg_collision) or r.leg_collision):
        out["leg_collision"] = -r.leg_collision * leg_collision
    if pit_contact_count is not None and (torch.is_tensor(r.pit_contact) or r.pit_contact):
        out["pit_contact"] = -r.pit_contact * (pit_contact_count > 0)
    if pit_wall_severity is not None and (torch.is_tensor(r.pit_wall) or r.pit_wall):
        out["pit_wall"] = -DT * r.pit_wall * pit_wall_severity
    return out
