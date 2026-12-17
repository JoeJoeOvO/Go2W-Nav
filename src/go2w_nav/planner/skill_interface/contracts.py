"""Planner command schema and dispatch, adapted from OmniBot 3d878f3."""

import math

from .climb import climb_command
from .gait import gait_bounds, gait_command
from .jump import jump_command, jump_tensors

CMD_DIMS = (12, 3, 3)
SKILL_NAMES = ("gait", "climb", "jump")
GAIT_PROPRIO_DIM = 67
GAIT_REMAINING_INDEX = GAIT_PROPRIO_DIM - 8  # Remaining time, six gait parameters, busy flag.


def command_tensors(reference, legacy=False):
    """Allocate immutable command constants once on the executor's device/dtype."""
    low, high = gait_bounds(reference, legacy)
    return {
        "gait_low": low,
        "gait_high": high,
        "gait_centers": reference.new_tensor([[0.5, 0, 0], [0, 0, 0.5]]),
        **jump_tensors(reference, legacy),
    }


def decode_command(skill, normalized, *, tensors=None, max_yaw_rate=None):
    if not normalized.isfinite().all():
        raise ValueError("Planner actions must be finite")
    u = normalized.clamp(-1, 1)
    yaw_limit = math.pi if max_yaw_rate is None else float(max_yaw_rate)
    if skill == 0:
        return gait_command(u, tensors, max_yaw_rate, yaw_limit)
    if skill == 1:
        return climb_command(u, yaw_limit)
    if skill == 2:
        return jump_command(u, tensors)
    raise ValueError("Unknown skill")
