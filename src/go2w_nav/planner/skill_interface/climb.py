"""Climb forward and yaw command with fixed lateral velocity."""

import torch

from go2w_nav.planner.config import CLIMB_VX_MAX


def climb_command(u, yaw_limit, vx_max=CLIMB_VX_MAX):
    half_range = (vx_max - 0.5) / 2
    vx = (0.5 + half_range) + half_range * u[:, 0]
    return torch.stack((vx, torch.zeros_like(u[:, 1]), yaw_limit * u[:, 2]), -1)
