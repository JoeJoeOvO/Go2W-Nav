from __future__ import annotations

import math
from collections.abc import Sequence
import torch
from isaaclab.assets import Articulation
from isaaclab.assets import RigidObject
from isaaclab.managers import ManagerTermBase
from isaaclab.managers import RewardTermCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor


def stay_alive_startup(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reward for staying alive during the startup phase."""
    mean_episode_length = env.episode_length_buf.float().mean()
    max_episode_length = env.max_episode_length
    ratio = ((max_episode_length - mean_episode_length * 2) / max_episode_length).clip(0, 1)
    return torch.ones(env.num_envs, device=env.device) * ratio


def track_lin_vel_xy_exp(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of linear velocity commands (xy) in the base frame using exponential kernel."""
    asset: RigidObject = env.scene[asset_cfg.name]
    lin_vel_error = torch.sum(
        torch.square(env.command_manager.get_command(command_name)[:, :2] - asset.data.root_lin_vel_b[:, :2]), dim=1
    )
    return torch.exp(-lin_vel_error / std**2)


def track_ang_vel_z_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of angular velocity commands (yaw) in the base frame using exponential kernel."""
    asset: RigidObject = env.scene[asset_cfg.name]
    ang_vel_error = torch.square(env.command_manager.get_command(command_name)[:, 2] - asset.data.root_ang_vel_b[:, 2])
    return torch.exp(-ang_vel_error / std**2)


def penalize_ang_vel_z(
    env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Squared yaw-rate tracking error in the same base frame as the positive reward.

    No command gate: zero-yaw lateral, forward, and standing commands also incur
    a cost for unintended rotation. Apply a negative reward weight to penalize.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    error = env.command_manager.get_command(command_name)[:, 2] - asset.data.root_ang_vel_b[:, 2]
    return error.square()


def stand_still_joint_deviation_se2(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    command_threshold: float = 0.06,
    angular_command_threshold: float = 0.06,
) -> torch.Tensor:
    """Penalize selected joint offsets only when translation and yaw commands are small."""
    command = env.command_manager.get_command(command_name)
    standing = (torch.linalg.vector_norm(command[:, :2], dim=1) < command_threshold) & (
        command[:, 2].abs() < angular_command_threshold
    )
    asset = env.scene[asset_cfg.name]
    deviation = (
        asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    ).abs()
    return deviation.sum(dim=1) * standing


def wheel_air_time_excess(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    max_air_time: float = 0.5,
    lin_vel_threshold: float = 0.5,
    ang_vel_threshold: float = 0.05,
) -> torch.Tensor:
    """Sum each wheel's ongoing air-time excess during low-speed turning.

    Requires contact-sensor air-time tracking. Landing and environment reset clear
    the sensor timers; no last-air-time, diagonal averaging, or gait scaling is used.
    Timers include airtime before a command change, so an already suspended wheel
    is penalized immediately on entering the turn gate.
    """
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    air_time = sensor.data.current_air_time[:, sensor_cfg.body_ids]
    excess = (air_time - max_air_time).clamp(min=0.0).sum(dim=1)
    command = env.command_manager.get_command(command_name)
    turning = (torch.linalg.vector_norm(command[:, :2], dim=1) < lin_vel_threshold) & (
        command[:, 2].abs() > ang_vel_threshold
    )
    return excess * turning


def velocity_slack(
    env: ManagerBasedRLEnv,
    command_name: str,
    min_ratio: float = 0.3,
    max_ratio: float = 1.5,
    command_threshold: float = 0.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward body-x speed inside an inclusive band in the commanded direction.

    Uses the same body-frame velocity as the existing tracking rewards. Reverse
    commands use a sign-adjusted interval; zero-x commands and stopped or
    wrong-direction motion never receive this bonus. No gait-level scaling.
    """
    if not (math.isfinite(min_ratio) and math.isfinite(max_ratio) and (0.0 < min_ratio <= max_ratio)):
        raise ValueError("Velocity-slack ratios must be finite, positive, and ordered.")
    if not (math.isfinite(command_threshold) and command_threshold >= 0.0):
        raise ValueError("Velocity-slack command threshold must be finite and nonnegative.")
    command_x = env.command_manager.get_command(command_name)[:, 0]
    velocity_x = env.scene[asset_cfg.name].data.root_lin_vel_b[:, 0]
    speed_command = command_x.abs()
    aligned_speed = velocity_x * command_x.sign()
    in_band = (
        torch.isfinite(command_x)
        & torch.isfinite(velocity_x)
        & (speed_command > command_threshold)
        & (aligned_speed > 0.0)
        & (aligned_speed >= min_ratio * speed_command)
        & (aligned_speed <= max_ratio * speed_command)
    )
    return in_band.to(dtype=velocity_x.dtype)


def penalize_lin_vel_xy(
    env: ManagerBasedRLEnv, command_name: str = "base_velocity", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize planar velocity tracking error in the base frame."""
    asset: RigidObject = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)[:, :2]
    return torch.sum(torch.abs(command - asset.data.root_lin_vel_b[:, :2]), dim=1)


def base_height_tolerance(
    env: ManagerBasedRLEnv,
    target_height: float,
    tolerance: float,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize base height deviation from target with a tolerance band (ETH-style r_h).

    No penalty when height is within [target - tolerance, target + tolerance].
    Penalty = max(0, |h - target| - tolerance) outside the band.

    Args:
        env: The environment object.
        target_height: Desired base height above ground.
        tolerance: Tolerance band half-width (no penalty within this range).
        sensor_cfg: Configuration for height scanner sensor.
        asset_cfg: Configuration for the robot asset.
    """
    from isaaclab.sensors import RayCaster

    asset: RigidObject = env.scene[asset_cfg.name]
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    height = asset.data.root_pos_w[:, 2].unsqueeze(1) - sensor.data.ray_hits_w[:, :, 2]
    height = torch.nan_to_num(height, nan=target_height, posinf=target_height, neginf=target_height)
    mean_height = height.mean(dim=1)
    return torch.clamp(torch.abs(mean_height - target_height) - tolerance, min=0.0)


def stand_still(
    env: ManagerBasedRLEnv, command_name: str = "base_velocity", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize joint deviation from default when command is near zero."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids if asset_cfg.joint_ids is not None else slice(None)
    reward = torch.sum(
        torch.abs(asset.data.joint_pos[:, joint_ids] - asset.data.default_joint_pos[:, joint_ids]), dim=1
    )
    cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
    return reward * (cmd_norm < 0.1)


def feet_stumble(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, ratio_threshold: float = 3.0) -> torch.Tensor:
    """TrackinBIT/HIMLoco-for-Go2W feet stumble penalty.

    Penalize feet hitting near-vertical obstacle faces using only the contact
    force ratio test, without extra force gating or upright modulation.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact_forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids]
    forces_z = torch.abs(contact_forces[:, :, 2])
    forces_xy = torch.linalg.norm(contact_forces[:, :, :2], dim=2)
    return torch.any(forces_xy > ratio_threshold * forces_z, dim=1).float()


def dof_power_l1(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize joint power consumption using L1 kernel (|torque * velocity|)."""
    asset: Articulation = env.scene[asset_cfg.name]
    power = torch.abs(asset.data.applied_torque[:, asset_cfg.joint_ids]) * torch.abs(
        asset.data.joint_vel[:, asset_cfg.joint_ids]
    )
    return torch.sum(power, dim=-1)


def joint_deviation_l1(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize deviation from default joint positions using L1 kernel.

    Uses body_names to identify which joints to penalize based on connected links.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    if asset_cfg.joint_ids is not None:
        joint_ids = asset_cfg.joint_ids
    else:
        joint_ids = slice(None)
    deviation = torch.abs(asset.data.joint_pos[:, joint_ids] - asset.data.default_joint_pos[:, joint_ids])
    return torch.sum(deviation, dim=-1)


class ActionSmoothnessPenalty(ManagerTermBase):
    """Penalize action jerk while keeping reset-aware history inside the reward term."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        active_terms = list(env.action_manager.active_terms)
        term_dims = list(env.action_manager.action_term_dim)
        if len(active_terms) != len(term_dims):
            raise ValueError("Action term names and dimensions must have the same length.")
        total_action_dim = sum(term_dims)
        requested_terms = cfg.params.get("action_term_names")
        requested_indices = cfg.params.get("mask")
        if requested_terms is not None and requested_indices is not None:
            raise ValueError("Specify action term names or a direct action mask, not both.")
        if requested_indices is not None:
            action_indices = list(requested_indices)
            if len(action_indices) != len(set(action_indices)):
                raise ValueError("Action indices for smoothness must be unique.")
            invalid_indices = [index for index in action_indices if index < 0 or index >= total_action_dim]
            if invalid_indices:
                raise ValueError(f"Invalid action indices for smoothness: {invalid_indices}")
            self._action_term_names: tuple[str, ...] | None = None
        else:
            if requested_terms is None:
                requested_terms = active_terms
            if len(requested_terms) != len(set(requested_terms)):
                raise ValueError("Action term names for smoothness must be unique.")
            unknown_terms = set(requested_terms).difference(active_terms)
            if unknown_terms:
                raise ValueError(f"Unknown action terms for smoothness: {sorted(unknown_terms)}")
            requested_set = set(requested_terms)
            action_indices = []
            offset = 0
            for term_name, term_dim in zip(active_terms, term_dims):
                if term_name in requested_set:
                    action_indices.extend(range(offset, offset + term_dim))
                offset += term_dim
            self._action_term_names = tuple(requested_terms)
        if not action_indices:
            raise ValueError("At least one action term is required for action smoothness.")
        first_index = action_indices[0]
        if action_indices == list(range(first_index, first_index + len(action_indices))):
            self._action_selector: slice | torch.Tensor = slice(first_index, first_index + len(action_indices))
        else:
            self._action_selector = torch.tensor(action_indices, device=env.device, dtype=torch.long)
        self._prev_prev_action = torch.zeros(env.num_envs, len(action_indices), device=env.device)
        self._cached_penalty = torch.zeros(env.num_envs, device=env.device)
        self._last_step: int | None = None

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        selected_envs = slice(None) if env_ids is None else env_ids
        self._prev_prev_action[selected_envs] = 0.0
        self._cached_penalty[selected_envs] = 0.0

    def __call__(
        self, env: ManagerBasedRLEnv, action_term_names: Sequence[str] | None = None, mask: Sequence[int] | None = None
    ) -> torch.Tensor:
        del action_term_names, mask
        step = int(env.common_step_counter)
        if step == self._last_step:
            return self._cached_penalty
        current_action = env.action_manager.action[:, self._action_selector]
        previous_action = env.action_manager.prev_action[:, self._action_selector]
        second_difference = current_action - 2.0 * previous_action + self._prev_prev_action
        penalty = torch.sum(torch.square(second_difference), dim=1)
        penalty.masked_fill_(env.episode_length_buf < 3, 0.0)
        self._cached_penalty.copy_(penalty)
        self._prev_prev_action.copy_(previous_action)
        self._last_step = step
        return self._cached_penalty


def no_leg_ground_contact(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float = 1.0) -> torch.Tensor:
    """Penalize leg bodies (hip, thigh, calf) for contacting the ground.

    For a wheeled robot, only wheels should contact the ground.

    Args:
        env: The environment object.
        sensor_cfg: Configuration for contact sensor with leg body names (hip, thigh, calf).
        threshold: Force threshold to consider as contact.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact_forces = torch.norm(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids], dim=-1)
    leg_contact = (contact_forces > threshold).float()
    return torch.sum(leg_contact, dim=1)
