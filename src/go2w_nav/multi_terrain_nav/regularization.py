"""Dimensionless/body regularizers; weights are per second."""
import math
import torch


def motion_costs(data, leg_ids, hip_ids, contact_forces, cfg):
    pos = data.joint_pos[:, leg_ids]
    limits = data.soft_joint_pos_limits[:, leg_ids]
    limit = (limits[..., 0]-pos).clamp_min(0) + (pos-limits[..., 1]).clamp_min(0)
    # Dead zone allows normal slopes, crouching and takeoff pitch.
    tilt = (-data.projected_gravity_b[:, 2]).clamp(-1, 1)
    tilt_excess = (math.cos(math.radians(cfg.tilt_limit_degrees))-tilt).clamp_min(0)
    return {
        'tilt': cfg.tilt_weight * tilt_excess.square(),
        'angular_velocity': cfg.angular_velocity_weight * data.root_ang_vel_b[:, :2].square().sum(-1),
        'joint_limit': cfg.joint_limit_weight * limit.square().sum(-1),
        'joint_acceleration': cfg.joint_acceleration_weight * data.joint_acc[:, leg_ids].square().mean(-1),
        'hip_deviation': cfg.hip_deviation_weight * (data.joint_pos[:, hip_ids]-data.default_joint_pos[:, hip_ids]).abs().mean(-1),
        'undesired_contact': cfg.undesired_contact_weight * (contact_forces > 10.).float().sum(-1),
    }
