"""Planner command schema and dispatch, adapted from OmniBot 3d878f3."""

import math

from go2w_nav.planner.config import CLIMB_VX_MAX, GAIT_VX_LIMIT

from .climb import climb_command
from .gait import gait_bounds, gait_command
from .jump import jump_command, jump_tensors

CMD_DIMS = (12, 3)
SKILL_NAMES = ("gait", "climb")
ARCHIVE_CMD_DIMS = (*CMD_DIMS, 3)
ARCHIVE_SKILL_NAMES = (*SKILL_NAMES, "jump")
GAIT_PROPRIO_DIM = 67
GAIT_REMAINING_INDEX = GAIT_PROPRIO_DIM - 8  # Remaining time, six gait parameters, busy flag.


def command_tensors(reference, legacy=False, *, archive_jump=False, gait_vx_max=GAIT_VX_LIMIT):
    """Allocate immutable command constants once on the executor's device/dtype."""
    low, high = gait_bounds(reference, legacy, gait_vx_max=gait_vx_max)
    return {
        "gait_low": low,
        "gait_high": high,
        "gait_centers": reference.new_tensor([[0.5, 0, 0], [0, 0, 0.5]]),
        **(jump_tensors(reference, legacy) if archive_jump or legacy else {}),
    }


def decode_command(skill, normalized, *, tensors=None, max_yaw_rate=None, climb_vx_max=CLIMB_VX_MAX):
    if not normalized.isfinite().all():
        raise ValueError("Planner actions must be finite")
    u = normalized.clamp(-1, 1)
    yaw_limit = math.pi if max_yaw_rate is None else float(max_yaw_rate)
    if skill == 0:
        return gait_command(u, tensors, max_yaw_rate, yaw_limit)
    if skill == 1:
        return climb_command(u, yaw_limit, climb_vx_max)
    if skill == 2 and tensors is not None and 'jump_low' in tensors:
        return jump_command(u, tensors)
    raise ValueError("Unknown skill")
