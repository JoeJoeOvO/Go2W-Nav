from __future__ import annotations

import torch


def target_gravity(roll, pitch):
    """Gravity in body coordinates for Rz(yaw) Ry(pitch) Rx(roll)."""
    return torch.stack((pitch.sin(), -pitch.cos() * roll.sin(), -pitch.cos() * roll.cos()), dim=-1)


def pose_tracking_cost(projected_gravity, roll, pitch):
    return (projected_gravity - target_gravity(roll, pitch)).square().sum(-1)
