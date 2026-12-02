from __future__ import annotations

from dataclasses import MISSING

import torch
from isaaclab.actuators import DelayedPDActuator, DelayedPDActuatorCfg
from isaaclab.utils import configclass
from isaaclab.utils.types import ArticulationActions


class UnitreeActuator(DelayedPDActuator):
    """Unitree actuator model implementing a torque-speed curve, armature, friction, and delay.

    The torque-speed envelope is piecewise linear:
      - Y1: peak motoring torque (torque and velocity in the same direction)
      - Y2: peak braking torque (torque and velocity in opposite directions)
      - X1: knee speed at full torque (rad/s)
      - X2: no-load speed (rad/s)
      - Fs, Fd, Va: static/dynamic friction and tanh activation velocity
    """

    cfg: UnitreeActuatorCfg

    armature: torch.Tensor

    def __init__(self, cfg: UnitreeActuatorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)

        self._joint_vel = torch.zeros_like(self.computed_effort)
        self._effort_y1 = self._parse_joint_parameter(cfg.Y1, 1e9)
        self._effort_y2 = self._parse_joint_parameter(cfg.Y2, cfg.Y1)
        self._velocity_x1 = self._parse_joint_parameter(cfg.X1, 1e9)
        self._velocity_x2 = self._parse_joint_parameter(cfg.X2, 1e9)
        self._friction_static = self._parse_joint_parameter(cfg.Fs, 0.0)
        self._friction_dynamic = self._parse_joint_parameter(cfg.Fd, 0.0)
        self._activation_vel = self._parse_joint_parameter(cfg.Va, 0.01)

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        self._joint_vel[:] = joint_vel
        control_action = super().compute(control_action, joint_pos, joint_vel)

        self.applied_effort -= (
            self._friction_static * torch.tanh(joint_vel / self._activation_vel) + self._friction_dynamic * joint_vel
        )

        control_action.joint_positions = None
        control_action.joint_velocities = None
        control_action.joint_efforts = self.applied_effort

        return control_action

    def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
        same_direction = (self._joint_vel * effort) > 0
        max_effort = torch.where(same_direction, self._effort_y1, self._effort_y2)
        max_effort = torch.where(
            self._joint_vel.abs() < self._velocity_x1, max_effort, self._compute_effort_limit(max_effort)
        )
        return torch.clip(effort, -max_effort, max_effort)

    def _compute_effort_limit(self, max_effort: torch.Tensor) -> torch.Tensor:
        k = -max_effort / (self._velocity_x2 - self._velocity_x1)
        limit = k * (self._joint_vel.abs() - self._velocity_x1) + max_effort
        return limit.clip(min=0.0)


@configclass
class UnitreeActuatorCfg(DelayedPDActuatorCfg):
    """Configuration for Unitree actuators."""

    class_type: type = UnitreeActuator

    X1: float = 1e9
    """Maximum speed at full torque (T-N curve knee point) [rad/s]."""

    X2: float = 1e9
    """No-load speed [rad/s]."""

    Y1: float = MISSING
    """Peak motoring torque (same direction as joint velocity) [N*m]."""

    Y2: float | None = None
    """Peak braking torque (opposite direction to joint velocity) [N*m]."""

    Fs: float = 0.0
    """Static friction coefficient [N*m]."""

    Fd: float = 0.0
    """Dynamic viscous friction coefficient [N*m*s/rad]."""

    Va: float = 0.01
    """Velocity scale for smooth static friction activation [rad/s]."""
