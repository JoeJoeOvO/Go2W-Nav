"""Sim-to-real hardware and disturbance randomization events for Unitree Go2W."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def _randomize_prop_by_op(
    data: torch.Tensor,
    distribution_parameters: tuple[float | torch.Tensor, float | torch.Tensor],
    dim_0_ids: torch.Tensor | None,
    dim_1_ids: torch.Tensor | slice,
    operation: Literal["add", "scale", "abs"],
    distribution: Literal["uniform", "log_uniform", "gaussian"],
) -> torch.Tensor:
    if dim_0_ids is None:
        n_dim_0 = data.shape[0]
        dim_0_ids = slice(None)
    else:
        n_dim_0 = len(dim_0_ids)
        if not isinstance(dim_1_ids, slice):
            dim_0_ids = dim_0_ids[:, None]

    n_dim_1 = data.shape[1] if isinstance(dim_1_ids, slice) else len(dim_1_ids)

    if distribution == "uniform":
        dist_fn = math_utils.sample_uniform
    elif distribution == "log_uniform":
        dist_fn = math_utils.sample_log_uniform
    elif distribution == "gaussian":
        dist_fn = math_utils.sample_gaussian
    else:
        raise NotImplementedError(f"Unknown distribution: '{distribution}'")

    if operation == "add":
        data[dim_0_ids, dim_1_ids] += dist_fn(*distribution_parameters, (n_dim_0, n_dim_1), device=data.device)
    elif operation == "scale":
        data[dim_0_ids, dim_1_ids] *= dist_fn(*distribution_parameters, (n_dim_0, n_dim_1), device=data.device)
    elif operation == "abs":
        data[dim_0_ids, dim_1_ids] = dist_fn(*distribution_parameters, (n_dim_0, n_dim_1), device=data.device)
    else:
        raise NotImplementedError(f"Unknown operation: '{operation}'")
    return data


def randomize_unitree_effort_limits(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    scale_range: tuple[float, float] = (0.85, 1.05),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Scale peak torque envelopes per environment on Unitree actuators."""
    asset = env.scene[asset_cfg.name]
    ids = slice(None) if env_ids is None else env_ids
    for actuator in asset.actuators.values():
        if not (hasattr(actuator, "_effort_y1") and hasattr(actuator, "_effort_y2")):
            continue
        if not hasattr(actuator, "_base_effort_y1"):
            actuator._base_effort_y1 = actuator._effort_y1.clone()
            actuator._base_effort_y2 = actuator._effort_y2.clone()
        scale = torch.empty_like(actuator._base_effort_y1[ids]).uniform_(*scale_range)
        actuator._effort_y1[ids] = actuator._base_effort_y1[ids] * scale
        actuator._effort_y2[ids] = actuator._base_effort_y2[ids] * scale


def apply_external_force_torque_stochastic(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    force_range: dict[str, tuple[float, float]],
    torque_range: dict[str, tuple[float, float]],
    probability: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Apply a one-step stochastic external wrench to the configured bodies."""
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]

    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)

    # Clear the previous one-step wrench on only the configured bodies.  Do not
    # reset the whole composer: the wheel-resistance event writes independent
    # forces to the feet during the same interval step.
    num_bodies = len(asset_cfg.body_ids) if isinstance(asset_cfg.body_ids, list) else asset.num_bodies
    zeros = torch.zeros((len(env_ids), num_bodies, 3), device=asset.device)
    asset.permanent_wrench_composer.set_forces_and_torques(
        forces=zeros,
        torques=zeros,
        env_ids=env_ids,
        body_ids=asset_cfg.body_ids,
    )

    random_values = torch.rand(env_ids.shape, device=env_ids.device)
    masked_env_ids = env_ids[random_values < probability]
    if len(masked_env_ids) == 0:
        return

    size = (len(masked_env_ids), num_bodies, 3)

    force_bounds = torch.tensor([force_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z"]], device=asset.device)
    torque_bounds = torch.tensor([torque_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z"]], device=asset.device)
    forces = math_utils.sample_uniform(force_bounds[:, 0], force_bounds[:, 1], size, asset.device)
    torques = math_utils.sample_uniform(torque_bounds[:, 0], torque_bounds[:, 1], size, asset.device)
    asset.permanent_wrench_composer.set_forces_and_torques(
        forces=forces,
        torques=torques,
        env_ids=masked_env_ids,
        body_ids=asset_cfg.body_ids,
    )


def randomize_joint_default_pos(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    pos_distribution_params: tuple[float, float] | None = None,
    operation: Literal["add", "scale", "abs"] = "abs",
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
) -> None:
    """Randomize default joint positions to model encoder calibration offsets."""
    asset: Articulation = env.scene[asset_cfg.name]

    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)

    if asset_cfg.joint_ids == slice(None):
        joint_ids = slice(None)
    else:
        joint_ids = torch.tensor(asset_cfg.joint_ids, dtype=torch.int, device=asset.device)

    if pos_distribution_params is None:
        return

    joint_pos = asset.data.default_joint_pos.to(asset.device).clone()
    joint_pos = _randomize_prop_by_op(
        joint_pos,
        pos_distribution_params,
        env_ids,
        joint_ids,
        operation=operation,
        distribution=distribution,
    )[env_ids][:, joint_ids]
    env_index = env_ids
    if not isinstance(env_ids, slice) and not isinstance(joint_ids, slice):
        env_index = env_ids[:, None]
    asset.data.default_joint_pos[env_index, joint_ids] = joint_pos


def randomize_joint_armature(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    armature_distribution_params: tuple[float, float] | None = None,
    operation: Literal["add", "scale", "abs"] = "abs",
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
) -> None:
    """Randomize joint rotor reflected inertia (armature)."""
    asset: Articulation = env.scene[asset_cfg.name]

    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)

    if asset_cfg.joint_ids == slice(None):
        joint_ids = slice(None)
    else:
        joint_ids = torch.tensor(asset_cfg.joint_ids, dtype=torch.int, device=asset.device)

    if armature_distribution_params is None:
        return

    armature = asset.data.joint_armature.to(asset.device).clone()
    armature = _randomize_prop_by_op(
        armature,
        armature_distribution_params,
        env_ids,
        joint_ids,
        operation=operation,
        distribution=distribution,
    )[env_ids][:, joint_ids]
    asset.write_joint_armature_to_sim(armature, joint_ids=joint_ids, env_ids=env_ids)


class wheel_resistance_xy(ManagerTermBase):
    """Apply random viscous and quadratic wheel rolling resistance in the contact plane."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.linear_resistance = torch.zeros(env.num_envs, device=self.device)
        self.quadratic_resistance = torch.zeros(env.num_envs, device=self.device)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        resample_probability: float,
        linear_res_coef_range: tuple[float, float] = (0.0, 0.0),
        quadratic_res_coef_range: tuple[float, float] = (0.0, 0.0),
        sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> None:
        asset: RigidObject | Articulation = env.scene[asset_cfg.name]

        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=self.device)
        else:
            env_ids = env_ids.to(device=self.device, dtype=torch.long)
        if env_ids.numel() == 0:
            return

        resample_mask = torch.rand(env_ids.numel(), device=self.device) < resample_probability
        resample_ids = env_ids[resample_mask]
        if resample_ids.numel() > 0:
            self.linear_resistance[resample_ids] = (
                torch.rand(resample_ids.numel(), device=self.device)
                * (linear_res_coef_range[1] - linear_res_coef_range[0])
                + linear_res_coef_range[0]
            ).clip(min=0.0)
            self.quadratic_resistance[resample_ids] = (
                torch.rand(resample_ids.numel(), device=self.device)
                * (quadratic_res_coef_range[1] - quadratic_res_coef_range[0])
                + quadratic_res_coef_range[0]
            ).clip(min=0.0)

        wheel_vel_w = asset.data.body_lin_vel_w[env_ids][:, asset_cfg.body_ids]
        linear_force = wheel_vel_w * self.linear_resistance[env_ids, None, None]
        quadratic_force = wheel_vel_w.square() * wheel_vel_w.sign() * self.quadratic_resistance[env_ids, None, None]
        wheel_force_w = -(linear_force + quadratic_force)
        wheel_force_w[..., 2] = 0.0
        wheel_force_b = math_utils.quat_apply_inverse(
            asset.data.body_quat_w[env_ids][:, asset_cfg.body_ids], wheel_force_w
        )

        contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
        contact_history = contact_sensor.data.net_forces_w_history[env_ids]
        contact_mask = contact_history[:, :, sensor_cfg.body_ids, 2].clip(min=0.0, max=1.0).mean(dim=1)
        wheel_force_b *= contact_mask.unsqueeze(-1)

        asset.permanent_wrench_composer.set_forces_and_torques(
            wheel_force_b,
            torch.zeros_like(wheel_force_b),
            env_ids=env_ids,
            body_ids=asset_cfg.body_ids,
        )
