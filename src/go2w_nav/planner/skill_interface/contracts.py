"""Planner command schema and dispatch, adapted from OmniBot 3d878f3."""

import math

from .climb import climb_command
from .gait import gait_command
from .jump import JUMP_GOALS, jump_command

CMD_DIMS = (12, 3, 4)
SKILL_NAMES = ("gait", "climb", "jump")
GAIT_PROPRIO_DIM = 70
GAIT_REMAINING_INDEX = 62


def command_tensors(reference):
    """Allocate immutable command constants once on the executor's device/dtype."""
    goals = reference.new_tensor(JUMP_GOALS)
    return {
        "gait_low": reference.new_tensor([-1, -0.5, -math.pi, 0.22, 1.5, 0, 0, 0, 0.5, 0]),
        "gait_high": reference.new_tensor([1, 0.5, math.pi, 0.46, 4, 0.5, 0.5, 0.5, 1, 0.1]),
        "gait_centers": reference.new_tensor([[0.5, 0, 0], [0, 0, 0.5]]),
        "jump_goals": goals,
        "jump_scale": reference.new_tensor([0.05, 0.6, 0.45]),
        "jump_low": goals.amin(0),
        "jump_high": goals.amax(0),
    }


def decode_command(skill, normalized, forward_velocity=None, *, tensors=None, max_yaw_rate=None):
    if not normalized.isfinite().all():
        raise ValueError("Planner actions must be finite")
    u = normalized.clamp(-1, 1)
    yaw_limit = math.pi if max_yaw_rate is None else float(max_yaw_rate)
    if skill == 0:
        return gait_command(u, tensors, max_yaw_rate, yaw_limit)
    if skill == 1:
        return climb_command(u, yaw_limit)
    if skill == 2:
        return jump_command(u, forward_velocity, tensors)
    raise ValueError("Unknown skill")
