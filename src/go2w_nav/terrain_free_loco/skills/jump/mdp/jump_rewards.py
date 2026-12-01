from __future__ import annotations

import torch
from isaaclab.managers import SceneEntityCfg


def jump_wheel_velocity_l2(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, sensor_cfg: SceneEntityCfg, contact_force_threshold: float = 1.0
) -> torch.Tensor:
    """Penalize each airborne wheel, including flight beyond the fixed jump clock.

    The two entity configs must use the same explicit leg order. Grounded wheels
    remain free to track forward velocity even inside the scheduled flight phase.
    """
    asset = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    wheel_velocity = asset.data.joint_vel[:, asset_cfg.joint_ids]
    forces = sensor.data.net_forces_w[:, sensor_cfg.body_ids]
    airborne = torch.linalg.vector_norm(forces, dim=-1) <= contact_force_threshold
    if wheel_velocity.shape != airborne.shape or wheel_velocity.shape[-1] != 4:
        raise ValueError("Expected four wheel velocities and four matching contact states.")
    return (wheel_velocity.square() * airborne.to(wheel_velocity.dtype)).mean(dim=-1)
