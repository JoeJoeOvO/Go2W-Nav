"""4-skill (Rolling, Trot, Bound, Climb) command decoding and frozen policy packing for 10 Hz Planner."""

from __future__ import annotations

import math

import torch

from go2w_nav.planner.config import CLIMB_VX_MAX

from .climb import climb_command

GAIT3_SKILL_NAMES = ("rolling", "trot", "bound", "climb")
GAIT3_CMD_DIMS = (6, 6, 6, 3)
GAIT3_ACTOR_OBS_DIMS = (56, 58, 58, 53)
GAIT3_PROPRIO_DIM = 65
GAIT3_REMAINING_INDEX = GAIT3_PROPRIO_DIM - 9  # gait_remaining(1) + cmd6(6) + vx_slew(1) + busy(1)
GAIT3_STEPS = (1400, 1600, 1600, 5000)
GAIT3_HASHES = (
    "464eb04fa9f580d80954f88e78b1eefb816c74b2dd4e395412002373db4cb617",
    "52b9c8dedb1644c1ff0905d36815d480363f62fbc48c27161740b3307ce7a40c",
    "7355905cf86afe695ace7f5d2cbaf7247456ee5353223e620b19c5f38d849d95",
    "2dda2b0773dd8e64aad4bddd47dadd2e948b4a1692d129c4848aba99b6ac833b",
)

_ROLLING_LOW = (-1.0, -0.15, -2.4, 0.22, -0.25, -0.25)
_ROLLING_HIGH = (2.4, 0.15, 2.4, 0.46, 0.25, 0.25)

_TROT_LOW = (-1.4, -0.55, -2.2, 0.28, 2.0, 0.06)
_TROT_HIGH = (2.4, 0.55, 2.2, 0.40, 3.4, 0.18)

_BOUND_LOW = (-1.0, -0.20, -1.4, 1.9, 0.35, 0.08)
_BOUND_HIGH = (2.4, 0.20, 1.4, 2.5, 0.42, 0.14)

_ROLLING_SCALES = (2.0, 2.0, 0.25, 2.0, 1.0, 1.0)
_TROT_SCALES = (2.0, 2.0, 0.25, 2.0, 0.5, 5.0)
_BOUND_SCALES = (2.0, 2.0, 0.25, 0.5, 2.0, 5.0)


def _affine_decode(u: torch.Tensor, low: tuple[float, ...], high: tuple[float, ...], yaw_limit: float) -> torch.Tensor:
    lo = u.new_tensor(low)
    hi = u.new_tensor(high)
    lo[2] = max(float(lo[2]), -yaw_limit)
    hi[2] = min(float(hi[2]), yaw_limit)
    return 0.5 * (u + 1.0) * (hi - lo) + lo


def decode_gait3_command(skill: int, normalized: torch.Tensor, *, max_yaw_rate: float | None = None) -> torch.Tensor:
    """Decode squashed [-1, 1] planner action into physical command for Rolling(0), Trot(1), Bound(2), Climb(3)."""
    if not normalized.isfinite().all():
        raise ValueError("Planner actions must be finite")
    u = normalized.clamp(-1.0, 1.0)
    yaw_limit = math.pi if max_yaw_rate is None else float(max_yaw_rate)
    if skill == 0:
        return _affine_decode(u[:, :6], _ROLLING_LOW, _ROLLING_HIGH, yaw_limit)
    if skill == 1:
        return _affine_decode(u[:, :6], _TROT_LOW, _TROT_HIGH, yaw_limit)
    if skill == 2:
        return _affine_decode(u[:, :6], _BOUND_LOW, _BOUND_HIGH, min(1.4, yaw_limit))
    if skill == 3:
        return climb_command(u[:, :3], yaw_limit, vx_max=CLIMB_VX_MAX)
    raise ValueError(f"Unknown gait3 skill index: {skill}")


def trot_clocks(phase: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
    """2-D (sin, cos) Trot clock, zeroed during quiet stand matching TrotCommand._refresh_targets."""
    raw = torch.stack((torch.sin(2.0 * math.pi * phase), torch.cos(2.0 * math.pi * phase)), dim=-1)
    quiet = (command[:, :3].norm(dim=-1) < 0.06) & (command[:, 5] < 0.01)
    return torch.where(quiet[:, None], torch.zeros_like(raw), raw)


def bound_clocks(phase: torch.Tensor) -> torch.Tensor:
    """2-D (sin, cos) Bound clock."""
    return torch.stack((torch.sin(2.0 * math.pi * phase), torch.cos(2.0 * math.pi * phase)), dim=-1)


def pack_gait3_actor_observation(
    skill_index: int,
    prefix: torch.Tensor,
    suffix: torch.Tensor,
    command: torch.Tensor,
    clocks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack 50 Hz frozen skill Actor input for Rolling(56D), Trot(58D), Bound(58D), or Climb(53D)."""
    if skill_index == 0:
        scales = command.new_tensor(_ROLLING_SCALES)
        return torch.cat((prefix, command[:, :6] * scales, suffix), dim=-1)
    if skill_index == 1:
        if clocks is None:
            raise ValueError("Trot requires 2-D (sin, cos) phase clock")
        scales = command.new_tensor(_TROT_SCALES)
        return torch.cat((prefix, command[:, :6] * scales, suffix, clocks), dim=-1)
    if skill_index == 2:
        if clocks is None:
            raise ValueError("Bound requires 2-D (sin, cos) phase clock")
        scales = command.new_tensor(_BOUND_SCALES)
        return torch.cat((prefix, command[:, :6] * scales, suffix, clocks), dim=-1)
    if skill_index == 3:
        return torch.cat((prefix, command[:, :3].clamp(-100.0, 100.0), suffix), dim=-1)
    raise ValueError(f"Unknown gait3 skill index: {skill_index}")
