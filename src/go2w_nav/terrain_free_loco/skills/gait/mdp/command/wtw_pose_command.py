from __future__ import annotations

import math
import torch
from isaaclab.utils import configclass
from go2w_nav.terrain_free_loco.skills.gait.mdp.wtw_math import validate_commands
from go2w_nav.terrain_free_loco.skills.gait.mdp.command.wtw_command import WTWCommand
from go2w_nav.terrain_free_loco.skills.gait.mdp.command.wtw_command_cfg import WTWCommandCfg


class WTWPoseCommand(WTWCommand):
    command_dimension = 12

    def __init__(self, cfg, env):
        for name in ("body_roll", "body_pitch"):
            lower, upper = getattr(cfg, name)
            if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
                raise ValueError(f"Invalid {name} range")
        if not 0 <= cfg.level_probability <= 1:
            raise ValueError("Level probability must be in [0, 1]")
        super().__init__(cfg, env)
        self.metrics["roll_error"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["pitch_error"] = torch.zeros(self.num_envs, device=self.device)

    def _sample_extra_commands(self, sample):
        sample[:, 10].uniform_(*self.cfg.body_roll)
        sample[:, 11].uniform_(*self.cfg.body_pitch)
        level = torch.rand(len(sample), device=sample.device) < self.cfg.level_probability
        sample[level, 10:12] = 0

    def _validate_command(self, values):
        validate_commands(values[:, :10])
        for index, name in ((10, "body_roll"), (11, "body_pitch")):
            lower, upper = getattr(self.cfg, name)
            angle = values[:, index]
            if not torch.isfinite(angle).all():
                raise ValueError(f"{name} must be finite")
            if not self.cfg.allow_manual_command_extrapolation and ((angle < lower) | (angle > upper)).any():
                raise ValueError(f"{name} must be inside its configured range")

    def _update_metrics(self):
        super()._update_metrics()
        gravity = self.robot.data.projected_gravity_b
        roll = torch.atan2(-gravity[:, 1], -gravity[:, 2])
        pitch = torch.asin(gravity[:, 0].clamp(-1, 1))
        self.metrics["roll_error"] += (roll - self.command[:, 10]).abs() / self._env.max_episode_length
        self.metrics["pitch_error"] += (pitch - self.command[:, 11]).abs() / self._env.max_episode_length


@configclass
class WTWPoseCommandCfg(WTWCommandCfg):
    class_type: type = WTWPoseCommand
    body_roll: tuple[float, float] = (-math.pi / 9, math.pi / 9)
    body_pitch: tuple[float, float] = (-math.pi / 9, math.pi / 9)
    level_probability: float = 0.2
