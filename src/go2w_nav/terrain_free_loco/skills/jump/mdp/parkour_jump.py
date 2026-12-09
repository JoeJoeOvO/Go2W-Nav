from __future__ import annotations

import math
import torch
import isaaclab.sim as sim_utils
from isaaclab.managers import CommandTerm
from isaaclab.managers import CommandTermCfg
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.utils import configclass
from go2w_nav.terrain_free_loco.skills.jump.mdp.parkour_reference import ParkourReferenceBank
from go2w_nav.terrain_free_loco.skills.jump.mdp.parkour_reference import adaptive_flat_weights
from go2w_nav.terrain_free_loco.skills.jump.mdp.parkour_reference import sample_reset_phases


def bank_for(env):
    if not hasattr(env, "_parkour_bank"):
        env._parkour_bank = ParkourReferenceBank(env.cfg.reference_bank_path, env.device)
    required = getattr(getattr(env, "cfg", None), "required_reference_bank_version", None)
    if required is not None and env._parkour_bank.schema_version != required:
        raise ValueError("Task requires a validated goal-grid reference bank")
    return env._parkour_bank


def _yaw_quat(yaw: torch.Tensor) -> torch.Tensor:
    half = 0.5 * yaw
    return torch.stack((torch.cos(half), torch.zeros_like(half), torch.zeros_like(half), torch.sin(half)), dim=-1)


def _validate_range(cfg, name: str, positive_low: bool = False):
    value = getattr(cfg, name, None)
    if value is None:
        return None
    if len(value) != 2:
        raise ValueError(f"Expected 2-element range for {name}")
    low, high = float(value[0]), float(value[1])
    if not (math.isfinite(low) and math.isfinite(high) and low <= high):
        raise ValueError(f"Invalid {name}")
    if positive_low and low <= 0:
        raise ValueError(f"Invalid {name}")
    return (low, high)


def reset_parkour_state(
    env,
    env_ids,
    reference_probability=None,
    phase_range=(0.0, 1.8),
    reset_weights=(0.3, 0.4, 0.15, 0.1, 0.05),
    locomotion_slots=0,
    ground_reference_pose=False,
    resample_flat_motion=False,
    approach_start_x_range=None,
    approach_start_y_range=(-0.02, 0.02),
    locomotion_spawn_at_origin=False,
    locomotion_yaw_range=(0.0, 0.0),
    approach_yaw_range=(0.0, 0.0),
):
    """Reference phases stay on their own collision scene; normal starts stay grounded."""
    bank, robot = (bank_for(env), env.scene["robot"])
    ids = torch.as_tensor(env_ids, dtype=torch.long, device=env.device)
    if (
        reference_probability is not None
        and (not 0 <= reference_probability <= 1)
        or not 0 <= phase_range[0] <= phase_range[1] <= bank.duration
    ):
        raise ValueError("Invalid reference reset mixture or phase interval")
    obstacle_repeat = getattr(getattr(env.scene.terrain, "cfg", None), "obstacle_repeat", 1)
    motion, locomotion = bank.layout(ids, locomotion_slots, obstacle_repeat)
    if resample_flat_motion:
        motion = bank.resample_flat_motions(motion, locomotion)
    if not hasattr(env, "_parkour_motion_ids"):
        env._parkour_motion_ids = bank.layout(
            torch.arange(env.num_envs, device=env.device), locomotion_slots, obstacle_repeat
        )[0]
    env._parkour_motion_ids[ids] = motion
    if reference_probability is None:
        modes, times = sample_reset_phases(bank, motion, reset_weights)
        is_reference = modes != 0
    else:
        is_reference = torch.rand(len(ids), device=env.device) < reference_probability
        times = torch.empty(len(ids), device=env.device).uniform_(*phase_range) * is_reference
        modes = torch.where(times >= bank.times[motion, 2], 4, torch.where(times >= bank.times[motion, 0], 3, 2))
        modes = torch.where(times == 0, 1, modes)
        modes = torch.where(is_reference, modes, 0)
    is_reference &= ~locomotion
    times = torch.where(locomotion, 0, times)
    modes = torch.where(locomotion, 0, modes)
    sample = bank.sample(motion, times)
    pose = robot.data.default_root_state[ids, :7].clone()
    pose[:, :3] += env.scene.env_origins[ids]
    x_range = (
        ((-0.9, -0.7) if ground_reference_pose else (-1.2, -0.8))
        if approach_start_x_range is None
        else approach_start_x_range
    )
    pose[:, 0] += torch.empty(len(ids), device=env.device).uniform_(*x_range)
    pose[:, 1] += torch.empty(len(ids), device=env.device).uniform_(*approach_start_y_range)
    velocity = torch.zeros(len(ids), 6, device=env.device)
    q = robot.data.default_joint_pos[ids].clone()
    q_scale = (0.95, 1.05) if ground_reference_pose else (0.92, 1.08)
    q *= torch.empty_like(q).uniform_(*q_scale)
    qd = torch.zeros_like(q)
    leg_ids = robot.find_joints(bank.leg_names, preserve_order=True)[0]
    wheel_ids = robot.find_joints(bank.wheel_names, preserve_order=True)[0]
    if ground_reference_pose:
        initial = bank.sample(motion, torch.zeros_like(times))
        pose[:, 2] = env.scene.env_origins[ids, 2] + initial["position"][:, 2]
        pose[:, 3:7] = initial["quaternion"]
        q[:, leg_ids] = initial["joint_position"]
    if locomotion_spawn_at_origin:
        pose[locomotion, :2] = env.scene.env_origins[ids[locomotion], :2]
    else:
        pose[locomotion, 0] = env.scene.env_origins[ids[locomotion], 0] - 6.0
    if locomotion_yaw_range != (0.0, 0.0) and locomotion.any():
        yaw_loco = torch.empty(int(locomotion.sum()), device=env.device).uniform_(*locomotion_yaw_range)
        pose[locomotion, 3:7] = _yaw_quat(yaw_loco)
    approach_mask = ~locomotion & ~is_reference
    if approach_yaw_range != (0.0, 0.0) and approach_mask.any():
        yaw_app = torch.empty(int(approach_mask.sum()), device=env.device).uniform_(*approach_yaw_range)
        pose[approach_mask, 3:7] = _yaw_quat(yaw_app)
    chosen = is_reference.nonzero(as_tuple=False).flatten()
    pose[chosen, :3] = env.scene.env_origins[ids[chosen]] + sample["position"][chosen]
    pose[chosen, 3:7] = sample["quaternion"][chosen]
    velocity[chosen, :3] = sample["velocity"][chosen]
    velocity[chosen, 3:] = sample["omega"][chosen]
    q[chosen[:, None], leg_ids] = sample["joint_position"][chosen]
    qd[chosen[:, None], leg_ids] = sample["joint_velocity"][chosen]
    q[chosen[:, None], wheel_ids] = sample["wheel_position"][chosen]
    qd[chosen[:, None], wheel_ids] = sample["wheel_velocity"][chosen]
    limits = robot.data.joint_pos_limits[ids]
    q.clamp_(limits[..., 0], limits[..., 1])
    speed = robot.data.joint_vel_limits[ids]
    qd.clamp_(-speed, speed)
    robot.write_root_pose_to_sim(pose, env_ids=ids)
    robot.write_root_velocity_to_sim(velocity, env_ids=ids)
    robot.write_joint_state_to_sim(q, qd, env_ids=ids)
    if not hasattr(env, "_parkour_reset_reference"):
        env._parkour_reset_reference = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env._parkour_reset_time = torch.zeros(env.num_envs, device=env.device)
        env._parkour_reset_mode = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    env._parkour_reset_reference[ids] = is_reference
    env._parkour_reset_time[ids] = times
    env._parkour_reset_mode[ids] = modes


class ParkourJumpCommand(CommandTerm):
    """Public seven-column command; each environment has one matched terrain/motion."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if getattr(cfg, "landing_command_mode", "remaining") not in ("remaining", "fixed"):
            raise ValueError("landing_command_mode must be remaining or fixed")
        probability = getattr(cfg, "speed_endpoint_probability", 0.0)
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("speed_endpoint_probability must be within [0, 1]")
        for name, default, positive in (
            ("approach_velocity_std", 0.5, True),
            ("approach_speed_error_floor", 0.0, False),
            ("reference_xy_feedback_gain", 0.0, False),
            ("reference_xy_feedback_limit", 0.75, True),
            ("locomotion_boundary_xy", 13.0, True),
            ("approach_heading_stiffness", 2.0, False),
            ("approach_wz_limit", 1.0, True),
            ("trigger_speed_tolerance", 0.25, True),
            ("trigger_height_tolerance", 0.05, True),
            ("trigger_vz_limit", 0.20, True),
            ("trigger_y_tolerance", 0.12, True),
            ("latched_stable_duration", 0.25, True),
            ("early_rolling_exit_delay_after_landing", 0.30, False),
            ("phase_horizon_s", 1.10, True),
            ("imitation_min_scale", 1.0, True),
        ):
            value = getattr(cfg, name, default)
            if not math.isfinite(value) or (value <= 0 if positive else value < 0):
                raise ValueError(f"Invalid {name}")
        for name, default in (("locomotion_standing_prob", 0.20), ("rolling_exit_stop_prob", 0.0)):
            value = getattr(cfg, name, default)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be within [0, 1]")
        _validate_range(cfg, "locomotion_vx_range")
        _validate_range(cfg, "locomotion_vy_range")
        _validate_range(cfg, "locomotion_wz_range")
        _validate_range(cfg, "locomotion_resample_time_range", positive_low=True)
        self.bank = bank_for(env)
        self.robot = env.scene["robot"]
        self.sensor = env.scene["contact_forces"]
        self.leg_ids = self.robot.find_joints(self.bank.leg_names, preserve_order=True)[0]
        self.wheel_ids = self.robot.find_joints(self.bank.wheel_names, preserve_order=True)[0]
        self.all_joint_ids = list(self.leg_ids) + list(self.wheel_ids)
        all_names = list(self.bank.leg_names) + list(self.bank.wheel_names)
        self.soft_vel_limits = torch.tensor(
            [17.0 if "calf" in name else 25.5 for name in all_names],
            device=self.device,
            dtype=torch.float32,
        )
        self.soft_torque_limits = torch.tensor(
            [29.75 if "calf" in name else 20.0 for name in all_names],
            device=self.device,
            dtype=torch.float32,
        )
        foot_names = [name.replace("_joint", "") for name in self.bank.wheel_names]
        self.foot_ids = self.sensor.find_bodies(foot_names, preserve_order=True)[0]
        self.foot_body_ids = self.robot.find_bodies(foot_names, preserve_order=True)[0]
        self.nonfoot_ids = [i for i, name in enumerate(self.sensor.body_names) if name not in foot_names]
        obstacle_repeat = getattr(getattr(env.scene.terrain, "cfg", None), "obstacle_repeat", 1)
        self.motion_ids, self.locomotion_only = self.bank.layout(
            torch.arange(self.num_envs, device=self.device), getattr(cfg, "locomotion_slots", 0), obstacle_repeat
        )
        # Per-motion ground-jump success (EMA). Drives adaptive flat-motion sampling and logging.
        self.adaptive_sampling = bool(getattr(cfg, "adaptive_flat_sampling", False))
        self.motion_success_ema = torch.full((len(self.bank.names),), 0.5, device=self.device)
        self._base_flat_weights = self.bank.flat_sampling_weights.clone()
        dx = self.bank.descriptors[:, 1]
        flat = self.bank.is_flat
        self._group_masks = {
            "success_dx40": flat & (dx < 0.5),
            "success_dx60": flat & (dx >= 0.5) & (dx < 0.7),
            "success_dx80": flat & (dx >= 0.7),
        }
        for label, name in (("success_gap40", "gap_40cm"), ("success_gap60", "gap_60cm")):
            if name in self.bank.names:
                mask = torch.zeros_like(flat)
                mask[self.bank.names.index(name)] = True
                self._group_masks[label] = mask
        continuous_ranges = (
            getattr(cfg, "continuous_target_height_range", None),
            getattr(cfg, "continuous_target_x_range", None),
            getattr(cfg, "continuous_target_y_range", None),
        )
        command_schedule = getattr(cfg, "command_schedule", None)
        self.command_schedule = None
        if command_schedule is not None:
            self.command_schedule = torch.as_tensor(command_schedule, device=self.device, dtype=torch.float32)
            if (
                self.command_schedule.ndim != 2
                or self.command_schedule.shape[1] != 4
                or len(self.command_schedule) == 0
                or not torch.isfinite(self.command_schedule).all()
            ):
                raise ValueError("Command schedule must contain finite (height, x, y, speed) rows")
            if ((self.command_schedule[:, 3] < 0.1) | (self.command_schedule[:, 3] > 2.0)).any():
                raise ValueError("Scheduled speeds must be within [0.1, 2.0] m/s")
        self.continuous_target_enabled = self.command_schedule is not None or all(
            value is not None for value in continuous_ranges
        )
        if (
            self.command_schedule is None
            and any(value is not None for value in continuous_ranges)
            and not self.continuous_target_enabled
        ):
            raise ValueError("Continuous target evaluation requires height, x, and y ranges")
        if self.continuous_target_enabled and self.command_schedule is None:
            for name, bounds in zip(("height", "x", "y"), continuous_ranges):
                if len(bounds) != 2 or not all(math.isfinite(value) for value in bounds) or bounds[0] > bounds[1]:
                    raise ValueError(f"Invalid continuous target {name} range")
        self.continuous_target = torch.zeros(self.num_envs, 3, device=self.device)
        self.command_schedule_index = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.completed_evaluations = []
        self._evaluation_initialized = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.forward_speed = torch.ones(self.num_envs, device=self.device)
        self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.is_standing_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.cmd_time_left = torch.full((self.num_envs,), 1.0e9, device=self.device)
        self._rolling_exit_resampled = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.reference_time = torch.zeros(self.num_envs, device=self.device)
        self.exit_time = self.reference_time.clone()
        self.rolling_motion = torch.tensor(
            [entry["replay"]["motion_mode"] != "tilted_ramp" for entry in self.bank.entries], device=self.device
        )[self.motion_ids]
        self.active = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.started = self.active.clone()
        self.ground_attempt = self.active.clone()
        self.air_seen = self.active.clone()
        self.finished = self.active.clone()
        self.contact_state = torch.zeros(self.num_envs, 4, device=self.device, dtype=torch.bool)
        self.air_time = self.reference_time.clone()
        self.stable_time = self.reference_time.clone()
        self.stable_achieved = self.active.clone()
        self.ground_success = self.active.clone()
        self.task_success = self.active.clone()
        self.upward_takeoff = self.active.clone()
        self.support_seen = self.active.clone()
        self.touchdown_seen = self.active.clone()
        self.touchdown_event = self.active.clone()
        self.touchdown_error = torch.full_like(self.reference_time, float("inf"))
        self.touchdown_position = torch.full((self.num_envs, 2), float("nan"), device=self.device)
        self.trigger_speed = torch.full_like(self.reference_time, float("nan"))
        self.trigger_front_leg_x = torch.full_like(self.reference_time, float("nan"))
        self.launch_height = self.bank.states["position"][self.motion_ids, 0, 2].clone()
        self.launch_foot_z = torch.full((self.num_envs,), 0.086, device=self.device)
        self.imitation_scale = 1.0
        self.peak_height = self.reference_time.clone()
        self.flight_peak_height = self.reference_time.clone()
        self.reset_mode = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._last_step = -1
        self._sample = None
        for name in (
            "reference_position_error",
            "ground_attempt",
            "ground_takeoff",
            "ground_success",
            "jump_height",
            "task_success",
            "reference_recovery_success",
            "motion_id",
            "locomotion_only",
            "commanded_speed",
            "rolling_speed_error",
        ):
            self.metrics[name] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self):
        return self._command_with_landing(getattr(self.cfg, "landing_command_mode", "remaining"))

    @property
    def critic_command(self):
        """Legacy dynamic goal feedback, privileged when the actor uses fixed targets."""
        return self._command_with_landing("remaining")

    @property
    def target_descriptor(self):
        if self.continuous_target_enabled:
            return self.continuous_target
        return self.bank.descriptors[self.motion_ids]

    def _command_with_landing(self, mode):
        w, x, y, z = self.robot.data.root_quat_w.unbind(-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
        if mode == "fixed":
            landing = self.target_descriptor[:, 1:]
        else:
            local_xy = self.robot.data.root_pos_w[:, :2] - self._env.scene.env_origins[:, :2]
            remaining = self.target_descriptor[:, 1:] - local_xy
            c, s = (yaw.cos(), yaw.sin())
            landing = torch.stack(
                (c * remaining[:, 0] + s * remaining[:, 1], -s * remaining[:, 0] + c * remaining[:, 1]), -1
            )
        if mode == "fixed" and getattr(self.cfg, "hide_goal_before_active", False):
            has_goal = self.active
        else:
            has_goal = ~(self.locomotion_only | self.rolling_exit)
        if getattr(self.cfg, "body_velocity_mode", False):
            vel_cmd = self.vel_command_b
        else:
            vel_cmd = torch.cat(
                (
                    (self.forward_speed * yaw.cos())[:, None],
                    (-self.forward_speed * yaw.sin())[:, None],
                    torch.zeros_like(yaw[:, None]),
                ),
                -1,
            )
        if mode == "fixed" and getattr(self.cfg, "phase_in_jump_flag", False):
            horizon = max(float(getattr(self.cfg, "phase_horizon_s", 1.10)), 0.1)
            rem_phase = (1.0 - 0.95 * (self.reference_time / horizon)).clamp(0.05, 1.0)
            jump_flag = self.active.float() * rem_phase
        else:
            jump_flag = self.active.float()
        return torch.cat(
            (
                vel_cmd,
                jump_flag[:, None],
                self.target_descriptor[:, :1] * has_goal[:, None],
                landing * has_goal[:, None],
            ),
            -1,
        )

    @property
    def normalized_phase(self):
        return self.reference_time / self.bank.sequence_duration

    @property
    def rolling_exit(self):
        return (
            self.finished
            & self.task_success
            & self.rolling_motion
            & (getattr(self.cfg, "rolling_exit_duration", 0.0) > 0)
        )

    @property
    def completion_ready(self):
        return self.finished & (
            ~self.rolling_exit | (self.exit_time >= getattr(self.cfg, "rolling_exit_duration", 0.0))
        )

    @property
    def locomotion_active(self):
        return ~self.started | self.rolling_exit & (self.exit_time > 0)

    def sample(self):
        if self._sample is None:
            self._sample = self.bank.sample(self.motion_ids, self.reference_time)
        return self._sample

    def reset(self, env_ids=None):
        ids = self._ids(env_ids)
        if self.continuous_target_enabled and getattr(self.cfg, "collect_evaluation_records", False):
            completed = self._evaluation_initialized[ids]
            if completed.any():
                completed_ids = ids[completed]
                target = self.continuous_target[completed_ids]
                peak = self.flight_peak_height[completed_ids]
                landing_error = self.touchdown_error[completed_ids]
                height_ok = (peak >= (target[:, 0] - 0.05).clamp_min(0.04)) & (peak <= target[:, 0] + 0.08)
                success = (
                    self.ground_attempt[completed_ids]
                    & self.air_seen[completed_ids]
                    & self.touchdown_seen[completed_ids]
                    & (landing_error <= 0.2)
                    & height_ok
                )
                self.completed_evaluations.append(
                    {
                        "target": target.detach().cpu(),
                        "speed": self.forward_speed[completed_ids].detach().cpu(),
                        "approach": self.ground_attempt[completed_ids].detach().cpu(),
                        "takeoff": self.air_seen[completed_ids].detach().cpu(),
                        "touchdown": self.touchdown_seen[completed_ids].detach().cpu(),
                        "landing_error": landing_error.detach().cpu(),
                        "touchdown_position": self.touchdown_position[completed_ids].detach().cpu(),
                        "peak_height": peak.detach().cpu(),
                        "trigger_speed": self.trigger_speed[completed_ids].detach().cpu(),
                        "trigger_front_leg_x": self.trigger_front_leg_x[completed_ids].detach().cpu(),
                        "success": success.detach().cpu(),
                    }
                )
            self._evaluation_initialized[ids] = True
        attempts = self.ground_attempt[ids].sum().item()
        successes = self.ground_success[ids].sum().item()
        ground_peak = self.flight_peak_height[ids][self.ground_attempt[ids]]
        ground_peak_mean = ground_peak.mean().item() if len(ground_peak) else 0.0
        # Must run before motion IDs are overwritten: these flags still describe the ending episode.
        self._update_motion_success(ids)
        result = super().reset(ids)
        if hasattr(self._env, "_parkour_motion_ids"):
            selected = self._env._parkour_motion_ids[ids]
            old_obstacle = ~self.bank.is_flat[self.motion_ids[ids]]
            if ((selected != self.motion_ids[ids]) & old_obstacle).any():
                raise ValueError("Cannot change an obstacle reference without changing its physical terrain")
            if (self.bank.is_flat[self.motion_ids[ids]] & ~self.bank.is_flat[selected]).any():
                raise ValueError("Cannot sample an obstacle reference on a flat tile")
            self.motion_ids[ids] = selected
        self.reference_time[ids] = self._env._parkour_reset_time[ids]
        self.exit_time[ids] = 0
        self.active[ids] = self._env._parkour_reset_reference[ids]
        self.started[ids] = self.active[ids]
        self.ground_attempt[ids] = False
        self.air_seen[ids] = False
        self.finished[ids] = False
        self.ground_success[ids] = False
        self.task_success[ids] = False
        self.upward_takeoff[ids] = False
        self.support_seen[ids] = False
        self.touchdown_seen[ids] = False
        self.touchdown_event[ids] = False
        self.touchdown_error[ids] = float("inf")
        self.touchdown_position[ids] = float("nan")
        self.trigger_speed[ids] = float("nan")
        self.trigger_front_leg_x[ids] = float("nan")
        self._rolling_exit_resampled[ids] = False
        self.reset_mode[ids] = self._env._parkour_reset_mode[ids]
        self.launch_height[ids] = self.bank.states["position"][self.motion_ids[ids], 0, 2]
        self.launch_foot_z[ids] = 0.086
        local_z = self.robot.data.root_pos_w[ids, 2] - self._env.scene.env_origins[ids, 2]
        self.peak_height[ids] = (local_z - self.launch_height[ids]).clamp_min(0)
        self.flight_peak_height[ids] = 0
        self.contact_state[ids] = False
        self.air_time[ids] = 0
        self.stable_time[ids] = 0
        self.stable_achieved[ids] = False
        self._sample = None
        self._last_step = int(self._env.common_step_counter)
        result["ground_success_rate"] = successes / max(attempts, 1)
        result["ground_peak_height"] = ground_peak_mean
        result["ground_attempt_count"] = attempts
        result["ground_success_count"] = successes
        for label, mask in self._group_masks.items():
            result[label] = self.motion_success_ema[mask].mean().item()
        if self.adaptive_sampling:
            result["adaptive_weight_max"] = self.bank.flat_sampling_weights.max().item()
        return result

    def _update_motion_success(self, ids):
        attempted = self.ground_attempt[ids]
        if not attempted.any():
            return
        motions = self.motion_ids[ids][attempted]
        success = self.ground_success[ids][attempted].float()
        count = torch.bincount(motions, minlength=len(self.bank.names)).float()
        wins = torch.bincount(motions, weights=success, minlength=len(self.bank.names))
        seen = count > 0
        ema = float(getattr(self.cfg, "adaptive_sampling_ema", 0.01))
        alpha = 1.0 - (1.0 - ema) ** count[seen]
        self.motion_success_ema[seen] += alpha * (wins[seen] / count[seen] - self.motion_success_ema[seen])
        if self.adaptive_sampling:
            # The reset event samples the next flat teacher from this shared bank tensor.
            self.bank.flat_sampling_weights.copy_(
                adaptive_flat_weights(
                    self._base_flat_weights,
                    self.motion_success_ema,
                    self.bank.is_flat,
                    mix=float(getattr(self.cfg, "adaptive_sampling_mix", 0.5)),
                    floor=float(getattr(self.cfg, "adaptive_sampling_floor", 0.05)),
                )
            )

    def _ids(self, ids):
        all_ids = torch.arange(self.num_envs, device=self.device)
        return (
            all_ids
            if ids is None
            else all_ids[ids] if isinstance(ids, slice) else torch.as_tensor(ids, device=self.device)
        )

    def update_state(self):
        step = int(self._env.common_step_counter)
        if step == self._last_step:
            return
        self._last_step = step
        start_s = int(getattr(self.cfg, "imitation_anneal_start_steps", 0))
        end_s = int(getattr(self.cfg, "imitation_anneal_end_steps", 0))
        min_scale = float(getattr(self.cfg, "imitation_min_scale", 1.0))
        if end_s > start_s and min_scale < 1.0:
            prog = min(max((step - start_s) / float(end_s - start_s), 0.0), 1.0)
            self.imitation_scale = 1.0 - prog * (1.0 - min_scale)
        else:
            self.imitation_scale = 1.0
        self._sample = None
        self.touchdown_event.zero_()
        self.exit_time[self.rolling_exit] += self._env.step_dt
        self.contact_state[:] = self.sensor.data.net_forces_w[:, self.foot_ids].norm(dim=-1) > 1.0
        local = self.robot.data.root_pos_w - self._env.scene.env_origins
        advance = self.active.clone()
        self.reference_time[advance] += self._env.step_dt
        self.reference_time.clamp_(max=self.bank.sequence_duration)
        _, _, quat_y, quat_z = self.robot.data.root_quat_w.unbind(-1)
        cos_yaw = 1 - 2 * (quat_y.square() + quat_z.square())
        front_leg_x = local[:, 0] + self.cfg.front_leg_reference_offset_x * cos_yaw
        if getattr(self.cfg, "fixed_jump_trigger", False):
            ready = (
                ~self.started
                & ~self.locomotion_only
                & (front_leg_x >= self.cfg.front_leg_takeoff_line_x)
            )
        else:
            ready = (
                ~self.started
                & ~self.locomotion_only
                & (local[:, 0] >= 0)
                & (local[:, 0] <= 0.12)
                & (local[:, 1].abs() <= getattr(self.cfg, "trigger_y_tolerance", 0.12))
                & self.contact_state.all(-1)
                & (
                    (self.robot.data.root_lin_vel_b[:, 0] - self.forward_speed).abs()
                    <= getattr(self.cfg, "trigger_speed_tolerance", 0.25)
                )
                & (self.robot.data.root_lin_vel_b[:, 0] > 0.1)
                & (
                    (local[:, 2] - self.bank.states["position"][self.motion_ids, 0, 2]).abs()
                    <= getattr(self.cfg, "trigger_height_tolerance", 0.05)
                )
                & (self.robot.data.root_lin_vel_w[:, 2].abs() < getattr(self.cfg, "trigger_vz_limit", 0.2))
                & (self.robot.data.projected_gravity_b[:, 2] < -math.cos(0.5))
            )
        self.active[ready] = True
        self.started[ready] = True
        self.ground_attempt[ready] = True
        self.trigger_speed[ready] = self.robot.data.root_lin_vel_b[ready, 0]
        self.trigger_front_leg_x[ready] = front_leg_x[ready]
        self.launch_height[ready] = local[ready, 2]
        if ready.any():
            foot_z_ready = (
                self.robot.data.body_pos_w[ready][:, self.foot_body_ids, 2] - self._env.scene.env_origins[ready, None, 2]
            )
            self.launch_foot_z[ready] = foot_z_ready.mean(dim=-1)
        self.peak_height[ready] = 0
        self.flight_peak_height[ready] = 0
        self.reference_time[ready] = 0
        self.stable_time[ready] = 0
        self.stable_achieved[ready] = False
        airborne = advance & ~self.contact_state.any(-1)
        self.air_time = torch.where(airborne, self.air_time + self._env.step_dt, 0)
        self.peak_height = torch.where(
            self.active,
            torch.maximum(self.peak_height, (local[:, 2] - self.launch_height).clamp_min(0)),
            self.peak_height,
        )
        lift_off = (
            airborne
            & self.support_seen
            & ~self.upward_takeoff
            & (self.robot.data.root_lin_vel_w[:, 2] > 0.35)
            & (local[:, 2] > self.launch_height + 0.025)
            & (self.reference_time < self.bank.times[self.motion_ids, 2] - 0.06)
        )
        self.upward_takeoff |= lift_off
        self.support_seen |= self.active & self.contact_state.any(-1)
        main_air = airborne & self.upward_takeoff & ~self.touchdown_seen
        self.flight_peak_height = torch.where(
            main_air,
            torch.maximum(self.flight_peak_height, (local[:, 2] - self.launch_height).clamp_min(0)),
            self.flight_peak_height,
        )
        self.air_seen |= self.upward_takeoff & (self.air_time >= 0.08) & (self.flight_peak_height >= 0.04)
        touchdown = (
            advance & self.contact_state.any(-1) & ~self.touchdown_seen & (self.air_seen | (self.reset_mode == 3))
        )
        self.touchdown_event[:] = touchdown
        self.touchdown_seen |= touchdown
        self.touchdown_error[touchdown] = (
            local[touchdown, :2] - self.target_descriptor[touchdown, 1:]
        ).norm(dim=-1)
        self.touchdown_position[touchdown] = local[touchdown, :2]
        reference = self.sample()
        error = (local - reference["position"]).norm(dim=-1)
        velocity_error = (self.robot.data.root_lin_vel_w - reference["velocity"]).norm(dim=-1)
        orientation_error = 1 - (self.robot.data.root_quat_w * reference["quaternion"]).sum(-1).square().clamp(0, 1)
        stable = (
            advance
            & self.contact_state.all(-1)
            & (error < 0.2)
            & (velocity_error < 0.3)
            & (orientation_error < 0.04)
            & (self.reference_time > self.bank.times[self.motion_ids, 2])
        )
        foot_local = self.robot.data.body_pos_w[:, self.foot_body_ids] - self._env.scene.env_origins[:, None]
        on_ramp = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        for index, entry in enumerate(self.bank.entries):
            if entry["replay"]["motion_mode"] == "tilted_ramp":
                target = entry["replay"]["target"]
                origin = self.bank.origins[index]
                x0 = target["near_x"] + target["width"] - origin[0]
                y0 = target["side"] * target["offset_y"] - origin[1]
                inside = (
                    (foot_local[..., 0] > x0 + 0.09)
                    & (foot_local[..., 0] < x0 + target["platform_length"] - 0.09)
                    & ((foot_local[..., 1] - y0).abs() < target["platform_width"] / 2 - 0.07)
                ).all(-1)
                on_ramp &= (self.motion_ids != index) | inside
        stable &= on_ramp
        self.stable_time = torch.where(stable, self.stable_time + self._env.step_dt, 0)
        latched_dur = getattr(self.cfg, "latched_stable_duration", 0.25)
        self.stable_achieved |= self.stable_time >= latched_dur - self._env.step_dt * 1e-3
        required_height = (self.target_descriptor[:, 0] - 0.05).clamp_min(0.04)
        full_jump = (
            self.air_seen
            & (self.flight_peak_height >= required_height)
            & (self.flight_peak_height <= self.target_descriptor[:, 0] + 0.08)
            & self.touchdown_seen
            & (self.touchdown_error <= 0.2)
        )
        eligible = torch.where(
            self.reset_mode <= 2,
            full_jump,
            (self.reset_mode == 4) | self.touchdown_seen & (self.touchdown_error <= 0.2),
        )
        nonfoot_collision = self.sensor.data.net_forces_w[:, self.nonfoot_ids].norm(dim=-1).amax(-1) > 1.0
        upright = self.robot.data.projected_gravity_b[:, 2] < -math.cos(0.5)
        complete = advance & (self.reference_time >= self.bank.sequence_duration - self._env.step_dt * 0.001)
        if getattr(self.cfg, "early_rolling_exit_on_stable", False):
            min_exit_delay = getattr(self.cfg, "early_rolling_exit_delay_after_landing", 0.30)
            early_complete = (
                advance
                & self.rolling_motion
                & eligible
                & self.stable_achieved
                & upright
                & ~nonfoot_collision
                & (
                    self.reference_time
                    >= self.bank.times[self.motion_ids, 2] + min_exit_delay - self._env.step_dt * 1e-3
                )
            )
            complete = complete | early_complete
        self.reference_time[complete] = self.bank.sequence_duration
        self.finished |= complete
        if getattr(self.cfg, "latch_stable_success", False):
            stable_ok = (self.stable_time >= 0.10) | (self.stable_achieved & upright & (error < 0.25) & on_ramp)
        else:
            stable_ok = self.stable_time >= 0.10
        self.task_success |= complete & eligible & stable_ok & ~nonfoot_collision
        self.ground_success |= self.task_success & self.ground_attempt & self.completion_ready
        self.active[complete] = False
        if getattr(self.cfg, "body_velocity_mode", False):
            self._update_body_velocity_commands()
        self.metrics["reference_position_error"][:] = error * self.started
        self.metrics["ground_attempt"][:] = self.ground_attempt.float()
        self.metrics["ground_takeoff"][:] = (self.ground_attempt & self.air_seen).float()
        self.metrics["ground_success"][:] = self.ground_success.float()
        self.metrics["jump_height"][:] = self.flight_peak_height
        self.metrics["task_success"][:] = (self.task_success & (self.reset_mode <= 2)).float()
        self.metrics["reference_recovery_success"][:] = (self.task_success & (self.reset_mode >= 3)).float()
        self.metrics["motion_id"][:] = self.motion_ids.float()
        self.metrics["locomotion_only"][:] = self.locomotion_only.float()
        self.metrics["commanded_speed"][:] = self.forward_speed
        speed_error = (
            self.robot.data.root_lin_vel_b[:, 0] - self.vel_command_b[:, 0]
            if getattr(self.cfg, "body_velocity_mode", False)
            else self.robot.data.root_lin_vel_w[:, 0] - self.forward_speed
        )
        self.metrics["rolling_speed_error"][:] = speed_error.abs() * ~self.started

    def _update_metrics(self):
        self.update_state()

    def _update_command(self):
        self.update_state()

    def _update_body_velocity_commands(self):
        loco_ids = self.locomotion_only.nonzero(as_tuple=False).flatten()
        if len(loco_ids):
            self.cmd_time_left[loco_ids] -= self._env.step_dt
            expired = loco_ids[self.cmd_time_left[loco_ids] <= 0.0]
            if len(expired):
                self._resample_locomotion_command(expired)
        approach_mask = (~self.locomotion_only) & (~self.started)
        if approach_mask.any():
            a_ids = approach_mask.nonzero(as_tuple=False).flatten()
            w, x, y, z = self.robot.data.root_quat_w[a_ids].unbind(-1)
            yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
            heading_err = torch.atan2(-torch.sin(yaw), torch.cos(yaw))
            stiff = getattr(self.cfg, "approach_heading_stiffness", 2.0)
            wz_lim = getattr(self.cfg, "approach_wz_limit", 1.0)
            self.vel_command_b[a_ids, 0] = self.forward_speed[a_ids]
            self.vel_command_b[a_ids, 1] = 0.0
            self.vel_command_b[a_ids, 2] = (stiff * heading_err).clamp(-wz_lim, wz_lim)
            self.is_standing_env[a_ids] = False
        if self.active.any():
            act_ids = self.active.nonzero(as_tuple=False).flatten()
            self.vel_command_b[act_ids, 0] = self.forward_speed[act_ids]
            self.vel_command_b[act_ids, 1:] = 0.0
            self.is_standing_env[act_ids] = False
        entered_exit = self.rolling_exit & ~self._rolling_exit_resampled
        if entered_exit.any():
            exit_ids = entered_exit.nonzero(as_tuple=False).flatten()
            self._resample_exit_command(exit_ids)
            self._rolling_exit_resampled[exit_ids] = True

    def _resample_locomotion_command(self, ids: torch.Tensor):
        if not len(ids):
            return
        vx_lo, vx_hi = getattr(self.cfg, "locomotion_vx_range", (-1.0, 1.5))
        vy_lo, vy_hi = getattr(self.cfg, "locomotion_vy_range", (-0.3, 0.3))
        wz_lo, wz_hi = getattr(self.cfg, "locomotion_wz_range", (-1.5, 1.5))
        standing_prob = getattr(self.cfg, "locomotion_standing_prob", 0.20)
        t_lo, t_hi = getattr(self.cfg, "locomotion_resample_time_range", (2.0, 4.0))
        self.vel_command_b[ids, 0] = torch.empty(len(ids), device=self.device).uniform_(vx_lo, vx_hi)
        self.vel_command_b[ids, 1] = torch.empty(len(ids), device=self.device).uniform_(vy_lo, vy_hi)
        self.vel_command_b[ids, 2] = torch.empty(len(ids), device=self.device).uniform_(wz_lo, wz_hi)
        standing = torch.rand(len(ids), device=self.device) < standing_prob
        self.is_standing_env[ids] = standing
        if standing.any():
            self.vel_command_b[ids[standing]] = 0.0
        self.cmd_time_left[ids] = torch.empty(len(ids), device=self.device).uniform_(t_lo, t_hi)
        self.forward_speed[ids] = self.vel_command_b[ids, 0]

    def _resample_exit_command(self, ids: torch.Tensor):
        if not len(ids):
            return
        stop_prob = getattr(self.cfg, "rolling_exit_stop_prob", 0.0)
        if getattr(self.cfg, "level_four_wheel_landing", False):
            self.vel_command_b[ids, 0] = torch.empty(len(ids), device=self.device).uniform_(-0.4, 1.4)
            self.vel_command_b[ids, 1] = torch.empty(len(ids), device=self.device).uniform_(-0.25, 0.25)
            self.vel_command_b[ids, 2] = torch.empty(len(ids), device=self.device).uniform_(-0.6, 0.6)
        else:
            self.vel_command_b[ids, 0] = torch.empty(len(ids), device=self.device).uniform_(0.0, 1.2)
            self.vel_command_b[ids, 1] = 0.0
            self.vel_command_b[ids, 2] = torch.empty(len(ids), device=self.device).uniform_(-0.5, 0.5)
        stop = torch.rand(len(ids), device=self.device) < stop_prob
        self.is_standing_env[ids] = stop
        if stop.any():
            self.vel_command_b[ids[stop]] = 0.0
        self.forward_speed[ids] = self.vel_command_b[ids, 0]

    def _resample_command(self, env_ids):
        low, high = getattr(self.cfg, "forward_speed_range", (1.0, 1.0))
        if not all(math.isfinite(value) for value in (low, high)) or not 0.1 <= low <= high <= 2.0:
            raise ValueError("Expected forward speed range within [0.1, 2.0] m/s")
        ids = self._ids(env_ids)
        if self.command_schedule is not None:
            schedule_ids = self.command_schedule_index[ids] % len(self.command_schedule)
            scheduled = self.command_schedule[schedule_ids]
            self.continuous_target[ids] = scheduled[:, :3]
            self.forward_speed[ids] = scheduled[:, 3]
            self.vel_command_b[ids, 0] = scheduled[:, 3]
            self.vel_command_b[ids, 1:] = 0.0
            self.is_standing_env[ids] = False
            self.command_schedule_index[ids] += 1
            return
        if self.continuous_target_enabled:
            for column, bounds in enumerate(
                (
                    self.cfg.continuous_target_height_range,
                    self.cfg.continuous_target_x_range,
                    self.cfg.continuous_target_y_range,
                )
            ):
                self.continuous_target[ids, column] = torch.empty(len(ids), device=self.device).uniform_(*bounds)
        if not getattr(self.cfg, "body_velocity_mode", False):
            if low == high:
                self.forward_speed[ids] = low
                return
            speeds = torch.empty(len(ids), device=self.device).uniform_(low, high)
            probability = getattr(self.cfg, "speed_endpoint_probability", 0.0)
            if probability > 0:
                choose_endpoint = torch.rand(len(ids), device=self.device) < probability
                endpoints = torch.where(torch.rand(len(ids), device=self.device) < 0.5, low, high)
                speeds = torch.where(choose_endpoint, endpoints, speeds)
            self.forward_speed[ids] = speeds
            return
        loco_mask = self.locomotion_only[ids]
        loco_ids = ids[loco_mask]
        jump_ids = ids[~loco_mask]
        self._resample_locomotion_command(loco_ids)
        if len(jump_ids):
            if low == high:
                speeds = torch.full((len(jump_ids),), low, device=self.device)
            else:
                speeds = torch.empty(len(jump_ids), device=self.device).uniform_(low, high)
                probability = getattr(self.cfg, "speed_endpoint_probability", 0.0)
                if probability > 0:
                    choose_endpoint = torch.rand(len(jump_ids), device=self.device) < probability
                    endpoints = torch.where(torch.rand(len(jump_ids), device=self.device) < 0.5, low, high)
                    speeds = torch.where(choose_endpoint, endpoints, speeds)
            self.forward_speed[jump_ids] = speeds
            self.vel_command_b[jump_ids, 0] = speeds
            self.vel_command_b[jump_ids, 1:] = 0.0
            self.is_standing_env[jump_ids] = False

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "target_visualizer"):
                self.target_visualizer = VisualizationMarkers(self.cfg.target_visualizer_cfg)
                self.target_height_visualizer = VisualizationMarkers(self.cfg.target_height_visualizer_cfg)
                self.target_distance_visualizer = VisualizationMarkers(self.cfg.target_distance_visualizer_cfg)
                self.takeoff_line_visualizer = VisualizationMarkers(self.cfg.takeoff_line_visualizer_cfg)
                self.initial_position_visualizer = VisualizationMarkers(self.cfg.initial_position_visualizer_cfg)
                self.robot_position_visualizer = VisualizationMarkers(self.cfg.robot_position_visualizer_cfg)
            self.target_visualizer.set_visibility(True)
            self.target_height_visualizer.set_visibility(True)
            self.target_distance_visualizer.set_visibility(True)
            self.takeoff_line_visualizer.set_visibility(True)
            self.initial_position_visualizer.set_visibility(True)
            self.robot_position_visualizer.set_visibility(True)
        elif hasattr(self, "target_visualizer"):
            self.target_visualizer.set_visibility(False)
            self.target_height_visualizer.set_visibility(False)
            self.target_distance_visualizer.set_visibility(False)
            self.takeoff_line_visualizer.set_visibility(False)
            self.initial_position_visualizer.set_visibility(False)
            self.robot_position_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        target_position = torch.zeros(self.num_envs, 3, device=self.device)
        target_position[:, :2] = self._env.scene.env_origins[:, :2] + self.target_descriptor[:, 1:]
        target_position[:, 2] = self._env.scene.env_origins[:, 2] + 0.08
        self.target_visualizer.visualize(translations=target_position)
        target_height_position = target_position.clone()
        target_height_position[:, 2] = self._env.scene.env_origins[:, 2] + self.target_descriptor[:, 0] / 2
        target_height_scale = torch.ones_like(target_height_position)
        target_height_scale[:, 2] = self.target_descriptor[:, 0]
        self.target_height_visualizer.visualize(
            translations=target_height_position,
            scales=target_height_scale,
        )
        line_start = self._env.scene.env_origins.clone()
        line_start[:, 0] += self.cfg.front_leg_takeoff_line_x
        target_delta = target_position[:, :2] - line_start[:, :2]
        target_distance = target_delta.norm(dim=-1)
        target_distance_position = (line_start + target_position) / 2
        target_distance_position[:, 2] = self._env.scene.env_origins[:, 2] + 0.025
        target_distance_yaw = torch.atan2(target_delta[:, 1], target_delta[:, 0])
        target_distance_orientation = torch.zeros(self.num_envs, 4, device=self.device)
        target_distance_orientation[:, 0] = torch.cos(target_distance_yaw / 2)
        target_distance_orientation[:, 3] = torch.sin(target_distance_yaw / 2)
        target_distance_scale = torch.ones_like(target_distance_position)
        target_distance_scale[:, 0] = target_distance
        self.target_distance_visualizer.visualize(
            translations=target_distance_position,
            orientations=target_distance_orientation,
            scales=target_distance_scale,
        )
        takeoff_line_position = self._env.scene.env_origins.clone()
        takeoff_line_position[:, 0] += self.cfg.front_leg_takeoff_line_x
        takeoff_line_position[:, 2] += 0.01
        self.takeoff_line_visualizer.visualize(translations=takeoff_line_position)
        initial_position = self._env.scene.env_origins.clone()
        initial_position[:, 0] += self.cfg.initial_position_x
        initial_position[:, 2] += 0.08
        self.initial_position_visualizer.visualize(translations=initial_position)
        robot_position = self._env.scene.env_origins.clone()
        robot_position[:, :2] = self.robot.data.root_pos_w[:, :2]
        robot_position[:, 2] += 0.08
        self.robot_position_visualizer.visualize(translations=robot_position)


@configclass
class ParkourJumpCommandCfg(CommandTermCfg):
    class_type: type = ParkourJumpCommand
    resampling_time_range: tuple[float, float] = (1000000000.0, 1000000000.0)
    debug_vis: bool = False
    forward_speed_range: tuple[float, float] = (1.0, 1.0)
    locomotion_slots: int = 0
    approach_timeout: float = 3.0
    rolling_exit_duration: float = 0.0
    landing_command_mode: str = "remaining"
    body_velocity_mode: bool = False
    hide_goal_before_active: bool = False
    speed_endpoint_probability: float = 0.0
    approach_velocity_std: float = 0.5
    approach_speed_error_floor: float = 0.0
    reference_xy_feedback_gain: float = 0.0
    reference_xy_feedback_limit: float = 0.75
    locomotion_vx_range: tuple[float, float] = (-1.0, 1.5)
    locomotion_vy_range: tuple[float, float] = (-0.3, 0.3)
    locomotion_wz_range: tuple[float, float] = (-1.5, 1.5)
    locomotion_standing_prob: float = 0.20
    locomotion_resample_time_range: tuple[float, float] = (2.0, 4.0)
    locomotion_boundary_xy: float = 13.0
    approach_heading_stiffness: float = 2.0
    approach_wz_limit: float = 1.0
    rolling_exit_stop_prob: float = 0.0
    trigger_speed_tolerance: float = 0.25
    trigger_height_tolerance: float = 0.05
    trigger_vz_limit: float = 0.20
    trigger_y_tolerance: float = 0.12
    latch_stable_success: bool = False
    latched_stable_duration: float = 0.25
    early_rolling_exit_on_stable: bool = False
    early_rolling_exit_delay_after_landing: float = 0.30
    phase_in_jump_flag: bool = False
    phase_horizon_s: float = 1.10
    imitation_anneal_start_steps: int = 0
    imitation_anneal_end_steps: int = 0
    imitation_min_scale: float = 1.0
    immediate_touchdown_pose_relax: bool = False
    level_four_wheel_landing: bool = False
    adaptive_flat_sampling: bool = False
    adaptive_sampling_mix: float = 0.5
    adaptive_sampling_ema: float = 0.01
    adaptive_sampling_floor: float = 0.05
    continuous_target_height_range: tuple[float, float] | None = None
    continuous_target_x_range: tuple[float, float] | None = None
    continuous_target_y_range: tuple[float, float] | None = None
    command_schedule: tuple[tuple[float, float, float, float], ...] | None = None
    collect_evaluation_records: bool = False
    fixed_jump_trigger: bool = False
    front_leg_reference_offset_x: float = 0.1934
    front_leg_takeoff_line_x: float = 0.1934
    initial_position_x: float = -0.8
    target_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/parkour_landing_target",
        markers={
            "target": sim_utils.SphereCfg(
                radius=0.08,
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(1.0, 0.05, 0.05),
                    emissive_color=(0.4, 0.0, 0.0),
                ),
            ),
        },
    )
    target_height_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/parkour_target_height",
        markers={
            "height": sim_utils.CuboidCfg(
                size=(0.035, 0.035, 1.0),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.0, 0.9, 1.0),
                    emissive_color=(0.0, 0.3, 0.4),
                ),
            ),
        },
    )
    target_distance_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/parkour_target_distance",
        markers={
            "distance": sim_utils.CuboidCfg(
                size=(1.0, 0.018, 0.018),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(1.0, 1.0, 1.0),
                    emissive_color=(0.25, 0.25, 0.25),
                ),
            ),
        },
    )
    takeoff_line_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/parkour_takeoff_line",
        markers={
            "line": sim_utils.CuboidCfg(
                size=(0.025, 1.2, 0.02),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(1.0, 0.8, 0.0),
                    emissive_color=(0.4, 0.25, 0.0),
                ),
            ),
        },
    )
    initial_position_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/parkour_initial_position",
        markers={
            "initial_position": sim_utils.SphereCfg(
                radius=0.07,
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.05, 1.0, 0.05),
                    emissive_color=(0.0, 0.4, 0.0),
                ),
            ),
        },
    )
    robot_position_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/parkour_robot_position",
        markers={
            "robot_position": sim_utils.SphereCfg(
                radius=0.08,
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.05, 0.35, 1.0),
                    emissive_color=(0.0, 0.1, 0.5),
                    opacity=0.65,
                ),
            ),
        },
    )


def term_for(env):
    term = env.command_manager.get_term("parkour")
    term.update_state()
    return term


def parkour_phase(env):
    return term_for(env).normalized_phase[:, None]


def parkour_critic_commands(env):
    """Seven privileged values in the original critic layout; actor cmd may differ."""
    return env.command_manager.get_term("parkour").critic_command


def parkour_succeeded(env):
    term = term_for(env)
    return term.completion_ready & term.task_success


def parkour_deadline_failed(env):
    term = term_for(env)
    return term.completion_ready & ~term.task_success


def parkour_failure_cost(env):
    term = term_for(env)
    failure = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for name in ("base_contact", "bad_orientation", "missed_target_or_pit", "task_failed", "time_out"):
        event = env.termination_manager.get_term(name)
        failure |= event & (~term.locomotion_only if name == "time_out" else True)
    failure &= env.termination_manager.dones
    return failure.float() * torch.where(term.reset_mode <= 2, 1.0, 1.0 / 6.0)


def parkour_failed(env):
    term = term_for(env)
    local = term.robot.data.root_pos_w - env.scene.env_origins
    approach = ~term.started & ~term.locomotion_only
    late_approach = approach & (env.episode_length_buf * env.step_dt > getattr(term.cfg, "approach_timeout", 3.0))
    if getattr(term.cfg, "body_velocity_mode", False):
        bound = getattr(term.cfg, "locomotion_boundary_xy", 13.0)
        locomotion_oob = term.locomotion_only & ((local[:, 0].abs() > bound) | (local[:, 1].abs() > bound))
        jump_oob = ~term.locomotion_only & (local[:, 1].abs() > 2.0)
        return (local[:, 2] < -0.2) | jump_oob | (approach & (local[:, 0] > 0.12)) | late_approach | locomotion_oob
    return (
        (local[:, 2] < -0.2)
        | (local[:, 1].abs() > 2.0)
        | approach & (local[:, 0] > 0.12)
        | late_approach
        | term.locomotion_only & (local[:, 0].abs() > 11.5)
    )


def parkour_reward(env, kind):
    term = term_for(env)
    robot, ref = (term.robot, term.sample())
    active = term.active | term.finished & ~(term.rolling_exit & (term.exit_time > 0))
    local = robot.data.root_pos_w - env.scene.env_origins
    ascent = active & (term.reference_time <= term.bank.times[term.motion_ids, 1])
    if getattr(term.cfg, "immediate_touchdown_pose_relax", False):
        relaxed = term.touchdown_seen | (term.reference_time > term.bank.times[term.motion_ids, 2])
    else:
        relaxed = term.reference_time > term.bank.times[term.motion_ids, 2] + 0.25
    pose_weight = torch.where(relaxed, 0.25, 1.0)
    imit_scale = float(getattr(term, "imitation_scale", 1.0))
    if kind == "alive":
        return torch.ones(env.num_envs, device=env.device)
    if kind == "success":
        return (term.completion_ready & term.task_success).float() * torch.where(term.reset_mode <= 2, 1.0, 1.0 / 6.0)
    if kind == "joint_position":
        if getattr(term.cfg, "level_four_wheel_landing", False):
            t_apex = term.bank.times[term.motion_ids, 1]
            w_land = torch.where(
                term.touchdown_seen,
                torch.ones_like(t_apex),
                ((term.reference_time - (t_apex + 0.04)) / 0.08).clamp(0.0, 1.0),
            )
            w_land = torch.where(term.rolling_motion, w_land, torch.zeros_like(w_land))[:, None]
            target_q = (1.0 - w_land) * ref["joint_position"] + w_land * robot.data.default_joint_pos[:, term.leg_ids]
            err = (robot.data.joint_pos[:, term.leg_ids] - target_q).square().mean(-1)
        else:
            err = (robot.data.joint_pos[:, term.leg_ids] - ref["joint_position"]).square().mean(-1)
        return imit_scale * active * pose_weight * torch.exp(-err / math.radians(15) ** 2)
    if kind == "joint_velocity":
        if getattr(term.cfg, "level_four_wheel_landing", False):
            post_apex = term.rolling_motion & (term.reference_time > term.bank.times[term.motion_ids, 1] + 0.04)
            jw = torch.where(post_apex, 0.20 * pose_weight, pose_weight)
        else:
            jw = pose_weight
        err = (robot.data.joint_vel[:, term.leg_ids] - ref["joint_velocity"]).square().mean(-1)
        return imit_scale * active * jw * torch.exp(-err / 9.0)
    if kind == "base_position":
        err = ((local - ref["position"]) / local.new_tensor([0.15, 0.12, 0.08])).square().mean(-1)
        return imit_scale * active * torch.exp(-err)
    if kind == "base_velocity":
        target = ref["velocity"].clone()
        gain = getattr(term.cfg, "reference_xy_feedback_gain", 0.0)
        if gain:
            limit = getattr(term.cfg, "reference_xy_feedback_limit", 0.75)
            target[:, :2] += (gain * (ref["position"][:, :2] - local[:, :2])).clamp(-limit, limit)
        return imit_scale * active * torch.exp(-(robot.data.root_lin_vel_w - target).square().sum(-1) / 0.75**2)
    if kind == "landing_lead_error":
        time_left = (term.bank.times[term.motion_ids, 2] - term.reference_time).clamp_min(0)
        position_error = local[:, :2] - ref["position"][:, :2]
        velocity_error = robot.data.root_lin_vel_w[:, :2] - ref["velocity"][:, :2]
        lead_error = position_error + time_left[:, None] * velocity_error
        preparing_or_flying = active & ~term.touchdown_seen & (time_left > 0)
        return preparing_or_flying * lead_error.square().sum(-1)
    if kind == "recovery_position_error":
        recovering = active & (term.touchdown_seen | (term.reference_time >= term.bank.times[term.motion_ids, 2]))
        return recovering * (local[:, :2] - ref["position"][:, :2]).square().sum(-1)
    if kind == "landing_position_error":
        error = torch.where(term.touchdown_event, term.touchdown_error.square(), 0)
        return error * torch.where(term.reset_mode <= 2, 1.0, 1.0 / 6.0)
    if kind == "attitude":
        dot = (robot.data.root_quat_w * ref["quaternion"]).sum(-1)
        ref_att_err = 1 - dot.square().clamp(0, 1)
        if getattr(term.cfg, "level_four_wheel_landing", False):
            pg = robot.data.projected_gravity_b
            t_apex = term.bank.times[term.motion_ids, 1]
            w_level = torch.where(
                term.touchdown_seen,
                torch.ones_like(t_apex),
                ((term.reference_time - t_apex) / 0.08).clamp(0.0, 1.0),
            )
            pitch_err = w_level * pg[:, 0].square() + (1.0 - w_level) * (0.35 * ref_att_err)
            level_err = pitch_err + pg[:, 1].square()
            return active * torch.where(term.rolling_motion, level_err, ref_att_err)
        return active * ref_att_err
    if kind == "angular_velocity":
        if getattr(term.cfg, "level_four_wheel_landing", False):
            ang_b = robot.data.root_ang_vel_b
            landed_or_due = term.touchdown_seen | (term.reference_time >= term.bank.times[term.motion_ids, 2])
            wy_err = torch.where(
                landed_or_due,
                ang_b[:, 1].square(),
                0.15 * (robot.data.root_ang_vel_w[:, 1] - ref["omega"][:, 1]).square(),
            )
            level_omega = ang_b[:, 0].square() + wy_err + ang_b[:, 2].square()
            ref_omega = (robot.data.root_ang_vel_w - ref["omega"]).square().sum(-1)
            return active * torch.where(term.rolling_motion, level_omega, ref_omega)
        return active * (robot.data.root_ang_vel_w - ref["omega"]).square().sum(-1)
    if kind == "upward_velocity":
        return ascent * torch.minimum(robot.data.root_lin_vel_w[:, 2].clamp_min(0), ref["velocity"][:, 2].clamp_min(0))
    if kind == "height_error":
        return imit_scale * active * (local[:, 2] - ref["position"][:, 2]).square()
    if kind == "height_tanh":
        return ascent * (1 - torch.tanh((local[:, 2] - ref["position"][:, 2]).abs() / 0.05))
    if kind == "contacts":
        if getattr(term.cfg, "level_four_wheel_landing", False):
            ref_c = ref["contacts"].bool()
            want_4w = term.rolling_motion & (
                term.touchdown_seen | (term.reference_time >= term.bank.times[term.motion_ids, 2])
            )
            target_c = torch.where(want_4w[:, None], torch.ones_like(ref_c), ref_c)
            return active * (term.contact_state == target_c).float().mean(-1)
        return active * (term.contact_state == ref["contacts"].bool()).float().mean(-1)
    if kind == "airborne":
        return active * term.upward_takeoff * ~ref["contacts"].bool().any(-1) * ~term.contact_state.any(-1)
    if kind == "approach_velocity":
        std = getattr(term.cfg, "approach_velocity_std", 0.5)
        if getattr(term.cfg, "body_velocity_mode", False):
            err = (robot.data.root_lin_vel_b[:, :2] - term.vel_command_b[:, :2]).square().sum(-1)
            return term.locomotion_active * torch.exp(-err / std**2)
        goal = torch.zeros_like(robot.data.root_lin_vel_w)
        goal[:, 0] = term.forward_speed
        return term.locomotion_active * torch.exp(
            -(robot.data.root_lin_vel_w[:, :2] - goal[:, :2]).square().sum(-1) / std**2
        )
    if kind == "approach_yaw":
        if getattr(term.cfg, "body_velocity_mode", False):
            err = (robot.data.root_ang_vel_b[:, 2] - term.vel_command_b[:, 2]).square()
            return term.locomotion_active * torch.exp(-err / 0.25)
        return term.locomotion_active * torch.exp(-robot.data.root_ang_vel_w[:, 2].square() / 0.25)
    if kind == "approach_speed_error":
        floor = getattr(term.cfg, "approach_speed_error_floor", 0.0)
        if getattr(term.cfg, "body_velocity_mode", False):
            err_sq = (robot.data.root_lin_vel_b[:, :2] - term.vel_command_b[:, :2]).square().sum(-1)
            if floor > 0:
                err_sq = err_sq / term.vel_command_b[:, :2].norm(dim=-1).clamp_min(floor).square()
            return term.locomotion_active * err_sq
        error = robot.data.root_lin_vel_w[:, 0] - term.forward_speed
        if floor > 0:
            error = error / term.forward_speed.abs().clamp_min(floor)
        return term.locomotion_active * error.square()
    if kind == "locomotion_ang_vel_error":
        return term.locomotion_active * (robot.data.root_ang_vel_b[:, 2] - term.vel_command_b[:, 2]).square()
    if kind == "locomotion_stand_still":
        standing = (
            term.locomotion_active
            & (term.vel_command_b[:, :2].norm(dim=-1) < 0.06)
            & (term.vel_command_b[:, 2].abs() < 0.06)
        )
        leg_dev = (robot.data.joint_pos[:, term.leg_ids] - robot.data.default_joint_pos[:, term.leg_ids]).abs().sum(-1)
        wheel_spin = robot.data.joint_vel[:, term.wheel_ids].square().sum(-1)
        return standing * (leg_dev + 0.25 * wheel_spin)
    if kind == "inactive_default_joint_pos":
        err = (robot.data.joint_pos[:, term.leg_ids] - robot.data.default_joint_pos[:, term.leg_ids]).square().mean(-1)
        return term.locomotion_active * torch.exp(-err / math.radians(15) ** 2)
    if kind == "inactive_default_thigh_calf":
        error = (robot.data.joint_pos[:, term.leg_ids] - robot.data.default_joint_pos[:, term.leg_ids]).abs()
        return term.locomotion_active * (error[:, 1::3].sum(-1) + error[:, 2::3].sum(-1))
    if kind == "inactive_leg_symmetry":
        q = robot.data.joint_pos[:, term.leg_ids]
        asym = (
            (q[:, 1] - q[:, 4]).abs()
            + (q[:, 7] - q[:, 10]).abs()
            + (q[:, 2] - q[:, 5]).abs()
            + (q[:, 8] - q[:, 11]).abs()
        )
        return term.locomotion_active * asym
    if kind == "active_straight_leg_symmetry":
        straight = active & (term.target_descriptor[:, 2].abs() < 0.02)
        q = robot.data.joint_pos[:, term.leg_ids]
        asym = (
            (q[:, 0] + q[:, 3]).abs()
            + (q[:, 6] + q[:, 9]).abs()
            + (q[:, 1] - q[:, 4]).abs()
            + (q[:, 7] - q[:, 10]).abs()
            + (q[:, 2] - q[:, 5]).abs()
            + (q[:, 8] - q[:, 11]).abs()
        )
        return straight * asym
    if kind == "inactive_wheel_airborne":
        straight_loco = term.locomotion_active & (term.vel_command_b[:, 2].abs() < 0.30)
        return straight_loco * (~term.contact_state).float().sum(-1)
    if kind == "inactive_leg_vel":
        straight_loco = term.locomotion_active & (term.vel_command_b[:, 2].abs() < 0.30)
        return straight_loco * robot.data.joint_vel[:, term.leg_ids].square().sum(-1)
    if kind == "inactive_leg_action_rate":
        straight_loco = term.locomotion_active & (term.vel_command_b[:, 2].abs() < 0.30)
        diff = env.action_manager.action[:, :12] - env.action_manager.prev_action[:, :12]
        return straight_loco * diff.square().sum(-1)
    if kind == "approach_joint_position":
        initial = term.bank.states["joint_position"][term.motion_ids, 0]
        err = (robot.data.joint_pos[:, term.leg_ids] - initial).square().mean(-1)
        return term.locomotion_active * torch.exp(-err / math.radians(15) ** 2)
    if kind == "inactive_orientation":
        return term.locomotion_active * robot.data.projected_gravity_b[:, :2].square().sum(-1)
    if kind == "inactive_angular_velocity":
        return term.locomotion_active * robot.data.root_ang_vel_w[:, :2].square().sum(-1)
    if kind == "inactive_thigh_calf":
        initial = term.bank.states["joint_position"][term.motion_ids, 0]
        error = (robot.data.joint_pos[:, term.leg_ids] - initial).abs()
        return term.locomotion_active * (error[:, 1::3].sum(-1) + error[:, 2::3].sum(-1))
    if kind == "inactive_height":
        return term.locomotion_active * (local[:, 2] - 0.42).square()
    if kind == "inactive_vz":
        return term.locomotion_active * robot.data.root_lin_vel_w[:, 2].square()
    if kind == "inactive_hip":
        return term.locomotion_active * (
            robot.data.joint_pos[:, term.leg_ids[::3]] - robot.data.default_joint_pos[:, term.leg_ids[::3]]
        ).abs().sum(-1)
    if kind == "landing_vz":
        landed = active & (term.reference_time > term.bank.times[term.motion_ids, 1]) & term.contact_state.any(-1)
        return landed * (robot.data.root_lin_vel_w[:, 2].abs() - 0.2).clamp_min(0).square()
    if kind == "contact_impact":
        forces = term.sensor.data.net_forces_w[:, term.foot_ids].norm(dim=-1)
        return (forces - 120.0).clamp_min(0.0).sum(-1)
    if kind == "soft_vel_margin":
        vel = robot.data.joint_vel[:, term.all_joint_ids].abs()
        return (vel - term.soft_vel_limits).clamp_min(0.0).square().sum(-1)
    if kind == "soft_torque_margin":
        torque = robot.data.applied_torque[:, term.all_joint_ids].abs()
        return (torque - term.soft_torque_limits).clamp_min(0.0).square().sum(-1)
    if kind == "ballistic_apex":
        main_air = active & term.upward_takeoff & ~term.touchdown_seen & ~term.contact_state.any(-1)
        vz_pos = robot.data.root_lin_vel_w[:, 2].clamp_min(0.0)
        cur_h = (local[:, 2] - term.launch_height).clamp_min(0.0)
        pred_apex = torch.maximum(term.flight_peak_height, cur_h + vz_pos.square() / (2.0 * 9.81))
        target_h = term.target_descriptor[:, 0]
        return main_air * torch.exp(-((pred_apex - target_h) / 0.045).square())
    if kind == "ballistic_landing":
        main_air = active & term.upward_takeoff & ~term.touchdown_seen & ~term.contact_state.any(-1)
        vz = robot.data.root_lin_vel_w[:, 2]
        dz = (local[:, 2] - term.launch_height).clamp_min(0.0)
        disc = (vz.square() + 2.0 * 9.81 * dz).clamp_min(0.0)
        t_rem = ((vz + torch.sqrt(disc)) / 9.81).clamp(0.0, 1.0)
        pred_xy = local[:, :2] + t_rem[:, None] * robot.data.root_lin_vel_w[:, :2]
        err_xy = (pred_xy - term.target_descriptor[:, 1:]).norm(dim=-1)
        return main_air * torch.exp(-(err_xy / 0.11).square())
    if kind == "phase_wheel_velocity":
        airborne = ~term.contact_state
        descent = active & (term.reference_time > term.bank.times[term.motion_ids, 1])
        omega_match = (robot.data.root_lin_vel_b[:, 0] / 0.086).clamp(-18.0, 20.0)
        omega_target = torch.where(descent, omega_match, torch.zeros_like(omega_match))
        wheel_vel = robot.data.joint_vel[:, term.wheel_ids]
        return ((wheel_vel - omega_target[:, None]).square() * airborne.float()).mean(dim=-1)
    if kind == "wheel_landing_match":
        descent_air = (
            active
            & term.upward_takeoff
            & ~term.touchdown_seen
            & ~term.contact_state.any(-1)
            & (term.reference_time > term.bank.times[term.motion_ids, 1])
        )
        omega_match = (robot.data.root_lin_vel_b[:, 0] / 0.086).clamp(-18.0, 20.0)
        wheel_vel = robot.data.joint_vel[:, term.wheel_ids]
        err_sq = (wheel_vel - omega_match[:, None]).square().mean(dim=-1)
        return descent_air * torch.exp(-err_sq / 16.0)
    if kind == "foot_hurdle_clearance":
        near_apex = (
            active
            & term.upward_takeoff
            & ~term.touchdown_seen
            & ((term.reference_time - term.bank.times[term.motion_ids, 1]).abs() <= 0.08)
        )
        foot_z = robot.data.body_pos_w[:, term.foot_body_ids, 2] - env.scene.env_origins[:, None, 2]
        foot_lift = foot_z - term.launch_foot_z[:, None]
        req_lift = (0.75 * term.target_descriptor[:, 0]).clamp(0.06, 0.18)[:, None]
        deficit = (req_lift - foot_lift).clamp_min(0.0)
        return near_apex * deficit.square().mean(dim=-1)
    if kind == "prelanding_level":
        pre_or_land = (
            active
            & term.rolling_motion
            & (term.reference_time >= term.bank.times[term.motion_ids, 2] - 0.08)
        )
        return pre_or_land * robot.data.projected_gravity_b[:, :2].square().sum(-1)
    if kind == "active_roll_yaw_rate":
        straight_active = active & term.rolling_motion & (term.target_descriptor[:, 2].abs() < 0.03)
        ang_b = robot.data.root_ang_vel_b
        return straight_active * (ang_b[:, 0].square() + ang_b[:, 2].square())
    if kind == "four_wheel_coplanar":
        t_apex = term.bank.times[term.motion_ids, 1]
        w_cop = torch.where(
            term.touchdown_seen,
            torch.ones_like(t_apex),
            ((term.reference_time - (t_apex + 0.04)) / 0.08).clamp(0.0, 1.0),
        )
        gate = active & term.rolling_motion & (term.upward_takeoff | term.touchdown_seen)
        foot_z = robot.data.body_pos_w[:, term.foot_body_ids, 2] - env.scene.env_origins[:, None, 2]
        z_dev = foot_z - foot_z.mean(dim=-1, keepdim=True)
        return gate * w_cop * z_dev.square().sum(dim=-1)
    if kind == "four_wheel_touchdown":
        landing_phase = (
            active
            & term.rolling_motion
            & term.upward_takeoff
            & (
                term.touchdown_seen
                | ((term.reference_time > term.bank.times[term.motion_ids, 1]) & term.contact_state.any(-1))
            )
        )
        return landing_phase * term.contact_state.all(-1).float()
    if kind == "partial_wheel_contact":
        landing_phase = (
            active
            & term.rolling_motion
            & term.upward_takeoff
            & (
                term.touchdown_seen
                | ((term.reference_time > term.bank.times[term.motion_ids, 1]) & term.contact_state.any(-1))
            )
        )
        missing_frac = (4.0 - term.contact_state.float().sum(-1)) / 4.0
        return landing_phase * missing_frac
    raise ValueError(f"Unknown parkour reward: {kind}")
