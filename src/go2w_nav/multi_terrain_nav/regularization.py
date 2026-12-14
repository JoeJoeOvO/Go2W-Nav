"""Action differences are per control step. Body regularizers are per second."""
import math
import torch


def action_differences(action, previous, previous_delta, scale, steps):
    """Measure decoded commands. steps counts prior commands since physical reset."""
    delta = (action - previous) / scale
    first = delta.square().mean(-1)
    second = (delta - previous_delta).square().mean(-1)
    # A second difference requires three real commands, even after a partial reset.
    return delta, first, torch.where(steps >= 2, second, 0.)


def motion_costs(data, leg_ids, hip_ids, contact_forces, cfg, metrics=None):
    pos = data.joint_pos[:, leg_ids]
    limits = data.soft_joint_pos_limits[:, leg_ids]
    limit = (limits[..., 0]-pos).clamp_min(0) + (pos-limits[..., 1]).clamp_min(0)
    # Dead zone allows normal slopes, crouching and takeoff pitch.
    tilt = (-data.projected_gravity_b[:, 2]).clamp(-1, 1)
    tilt_excess = (math.cos(math.radians(cfg.tilt_limit_degrees))-tilt).clamp_min(0)
    terms = {
        'tilt': tilt_excess.square(),
        'angular_velocity': data.root_ang_vel_b[:, :2].square().sum(-1),
        'joint_limit': limit.square().sum(-1),
        'joint_acceleration': data.joint_acc[:, leg_ids].square().mean(-1),
        'hip_deviation': (data.joint_pos[:, hip_ids]-data.default_joint_pos[:, hip_ids]).abs().mean(-1),
        'undesired_contact': (contact_forces > 10.).float().sum(-1),
    }
    if metrics is not None:
        metrics.update({name: value.mean().detach() for name, value in terms.items()})
    return {name: getattr(cfg, name + '_weight') * value for name, value in terms.items()}
