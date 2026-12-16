"""Climb forward and yaw command with fixed lateral velocity."""

import torch


def climb_command(u, yaw_limit):
    return torch.stack((0.75 + 0.25 * u[:, 0], torch.zeros_like(u[:, 1]), yaw_limit * u[:, 2]), -1)
