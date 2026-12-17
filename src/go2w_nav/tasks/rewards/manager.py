"""Only physical measurements enter scoring. No policy identity or action labels."""

from .contact import contact_terms
from .motion import motion_terms
from .navigation import navigation_terms


def reward_terms(r, progress, gate, win, failed, velocity, angular, load, forces, *, base_collision):
    return {
        **navigation_terms(r, progress, gate, win, failed),
        **motion_terms(r, velocity, angular, load),
        **contact_terms(r, forces, base_collision),
    }
