"""Only physical measurements enter scoring. No policy identity or action labels."""

from .contact import contact_terms
from .motion import motion_terms
from .navigation import navigation_terms


def reward_terms(
    r,
    progress,
    gate,
    win,
    failed,
    velocity,
    angular,
    load,
    forces,
    *,
    base_collision,
    new_wheels=None,
    joint_power=None,
    leg_vel=None,
    leg_collision=None,
    pit_contact_count=None,
    pit_wall_severity=None,
):
    return {
        **navigation_terms(r, progress, gate, win, failed, new_wheels=new_wheels),
        **motion_terms(r, velocity, angular, load, joint_power=joint_power, leg_vel=leg_vel),
        **contact_terms(
            r, forces, base_collision, leg_collision=leg_collision,
            pit_contact_count=pit_contact_count, pit_wall_severity=pit_wall_severity,
        ),
    }
