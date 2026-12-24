"""Frozen Go2W skill execution and handoffs, adapted from OmniBot 3d878f3."""

import torch

from go2w_nav.planner.config import CLIMB_VX_MAX, PREVIOUS_GAIT_VX_LIMIT, SUBSTEPS

from .contracts import SKILL_NAMES, command_tensors, decode_command
from .gait import gait_clocks
from .gait3 import (
    GAIT3_ACTOR_OBS_DIMS,
    bound_clocks,
    decode_gait3_command,
    pack_gait3_actor_observation,
    trot_clocks,
)
from .loader import load_frozen_policy
from .observations import (
    actor_observation,
    common_actor_observation,
    pack_actor_observation,
)


class FrozenSkills:
    def __init__(
        self,
        env,
        rolling_hold=0.4,
        categorical_gait=False,
        *,
        legacy=False,
        # Standalone export uses the published V3 range. NavigationEnv supplies the run setting.
        gait_vx_max=PREVIOUS_GAIT_VX_LIMIT,
        climb_vx_max=CLIMB_VX_MAX,
        archive_jump=False,
        disable_jump=False,
        disable_climb=False,
        skill_set="default",
    ):
        self.climb_vx_max = 1.0 if legacy else climb_vx_max
        self.legacy = legacy
        self.skill_set = skill_set
        self.categorical_gait = categorical_gait
        self.disable_jump = bool(disable_jump)
        self.disable_climb = bool(disable_climb)
        self.env, self.robot = env, env.scene["robot"]
        self.rolling_hold = rolling_hold
        if abs(env.step_dt - 0.02) > 1e-8:
            raise ValueError("Frozen skills require 50 Hz control")
        self.archive_jump = bool(archive_jump) and skill_set != "gait3"
        n_skills = 4 if skill_set == "gait3" else (len(SKILL_NAMES) + int(self.archive_jump))
        self.models = [load_frozen_policy(i, env.device, skill_set=skill_set) for i in range(n_skills)]
        self.legs, _ = self.robot.find_joints([".*_hip_.*", ".*_thigh_.*", ".*_calf_.*"])
        self.joints, _ = self.robot.find_joints([".*_hip_.*", ".*_thigh_.*", ".*_calf_.*", ".*_foot_.*"])
        self.wheels, _ = self.robot.find_joints(".*_foot_.*")
        self.feet, _ = self.robot.find_bodies(".*_foot")
        self.sensor = env.scene["contact_forces"]
        self.contact_ids, _ = self.sensor.find_bodies(".*_foot")
        position = env.action_manager.get_term("joint_pos")
        velocity = env.action_manager.get_term("joint_vel")
        if position.cfg.scale != 0.25 or velocity.cfg.scale != 10 or position.cfg.clip or velocity.cfg.clip:
            raise ValueError("Keep the original .25/10 actions without additional clipping")
        if list(position._joint_names) != [self.robot.joint_names[i] for i in self.legs]:
            raise ValueError("Leg action and observation joint ordering disagree")
        if list(velocity._joint_names) != [self.robot.joint_names[i] for i in self.wheels] or len(self.joints) != 16:
            raise ValueError("Wheel action and observation joint ordering disagree")
        n, device = env.num_envs, env.device
        self.phase = torch.zeros(n, device=device)
        self.gait_remaining = torch.zeros(n, device=device)
        self.skill = torch.zeros(n, dtype=torch.long, device=device)
        self.command = torch.zeros(n, 12, device=device)
        self.previous = torch.zeros(n, 16, device=device)
        self.timer = torch.zeros(n, device=device)
        self.locked = torch.zeros(n, dtype=torch.bool, device=device)
        self.jump_steps = torch.zeros(n, dtype=torch.long, device=device)
        self.jump_duration_steps = 160 if legacy else 75
        self.jump_heading = torch.zeros(n, 4, device=device)
        self.jump_heading[:, 0] = 1
        self.start_z = torch.zeros(n, device=device)
        self.air_time = torch.zeros_like(self.start_z)
        self.stable_time = torch.zeros_like(self.start_z)
        self.peak = torch.zeros_like(self.start_z)
        self.launch_seen = torch.zeros_like(self.locked)
        self.air_seen = torch.zeros_like(self.locked)
        self.touchdown_seen = torch.zeros_like(self.locked)
        self.jump_failed = torch.zeros_like(self.locked)
        self.jump_completed = torch.zeros_like(self.locked)
        self.vx_slew = torch.zeros(n, device=device)
        self._groups = None
        self._allowed = None
        self._gait_scales = self.command.new_tensor([2, 2, 0.25, 2, 1, 1, 1, 1, 1, 1, 1, 1])
        self.set_gait_vx_max(gait_vx_max)

    def set_gait_vx_max(self, limit):
        """Rebuild the decoder when a replay switches between command ranges."""
        self.gait_vx_max = limit
        self._command_tensors = command_tensors(
            self.command, self.legacy, archive_jump=self.archive_jump, gait_vx_max=limit
        )

    def set_archive_jump(self, enabled):
        """Switch replay format only at a full reset. New training never loads Jump."""
        if self.skill_set == "gait3":
            self.set_skill_set("default", archive_jump=enabled)
            return
        if enabled == self.archive_jump:
            return
        if enabled:
            self.models.append(load_frozen_policy(2, self.env.device))
        else:
            self.models.pop()
        self.archive_jump = enabled
        self.set_gait_vx_max(self.gait_vx_max)
        self._allowed = None
        self._groups = None

    def set_skill_set(self, skill_set, *, archive_jump=False):
        """Switch frozen skill set in interactive replay when changing checkpoints."""
        archive_jump = bool(archive_jump) and skill_set != "gait3"
        if skill_set == self.skill_set and archive_jump == self.archive_jump:
            return
        self.skill_set = skill_set
        self.archive_jump = archive_jump
        n_skills = 4 if skill_set == "gait3" else (len(SKILL_NAMES) + int(self.archive_jump))
        self.models = [load_frozen_policy(i, self.env.device, skill_set=skill_set) for i in range(n_skills)]
        self.set_gait_vx_max(self.gait_vx_max)
        self._allowed = None
        self._groups = None

    def reset(self, ids):
        self._groups = None
        self._allowed = None
        for value in (
            self.phase,
            self.gait_remaining,
            self.timer,
            self.skill,
            self.previous,
            self.command,
            self.locked,
            self.jump_steps,
            self.air_time,
            self.stable_time,
            self.peak,
            self.launch_seen,
            self.air_seen,
            self.touchdown_seen,
            self.jump_failed,
            self.jump_completed,
        ):
            value[ids] = 0
        if self.vx_slew is not None:
            self.vx_slew[ids] = 0
        self.command[ids, 3] = 0.34
        if getattr(self, "skill_set", "default") != "gait3":
            self.command[ids, 4] = 2.5
            self.command[ids, 8] = 1

    @property
    def busy(self):
        return self.locked

    def contacts(self):
        return self.sensor.data.net_forces_w[:, self.contact_ids].norm(dim=-1) > 1

    def allowed(self):
        if self._allowed is not None:
            return self._allowed
        if getattr(self, "skill_set", "default") == "gait3":
            result = torch.ones(self.env.num_envs, 4, dtype=torch.bool, device=self.env.device)
            holding = self.gait_remaining > 1e-6
            if holding.any():
                # Lock active skill across its full gait cycle (Trot/Bound: 1.0 cycle) or dwell window (Rolling/Climb).
                keep = torch.nn.functional.one_hot(self.skill, 4).bool()
                result = torch.where(holding[:, None], keep, result)
            if getattr(self, "disable_climb", False):
                result[:, 3] = False
                none_left = ~result.any(-1)
                if none_left.any():
                    result[none_left, 0] = True
            self._allowed = result
            return result
        n_cols = len(self.models) if hasattr(self, "models") else (3 if getattr(self, "archive_jump", True) else 2)
        result = torch.ones(self.env.num_envs, n_cols, dtype=torch.bool, device=self.env.device)
        if self.legacy and getattr(self, "archive_jump", True) and n_cols > 2:
            data = self.robot.data
            height = data.root_pos_w[:, 2] - data.body_pos_w[:, self.feet, 2].mean(-1) + 0.086
            ready = (
                self.contacts().all(-1)
                & (data.root_lin_vel_b[:, 0] > 0.1)
                & (data.root_lin_vel_b[:, 0] < 1.75)
                & (data.root_lin_vel_w[:, 2].abs() < 0.2)
                & (data.projected_gravity_b[:, 2] < -0.87758256)
                & (height > 0.35)
                & (height < 0.50)
            )
            result[:, 2] = ready | self.busy
        result[self.busy, :2] = False
        result[self.gait_remaining > 1e-6, 1:] = False
        if getattr(self, "disable_climb", False) and n_cols > 1:
            result[:, 1] = False
        if getattr(self, "disable_jump", False) and n_cols > 2:
            result[:, 2] = False
        self._allowed = result
        return result

    def select(self, skill, normalized):
        if not self.allowed().gather(1, skill[:, None]).all():
            raise ValueError("Selected skill is not currently executable")
        self._allowed = None
        self.jump_completed.zero_()
        self.jump_failed.zero_()
        if getattr(self, "skill_set", "default") == "gait3":
            prev_skill = self.skill.clone()
            prev_cmd_vx = self.command[:, 0].clone()
            switched = prev_skill != skill
            groups = []
            for index in range(4):
                ids = (skill == index).nonzero().flatten()
                groups.append(ids)
                if not len(ids):
                    continue
                decoded = decode_gait3_command(index, normalized[ids])
                if index in (1, 2):
                    holding = (self.gait_remaining[ids] > 1e-6) & (~switched[ids])
                    decoded[:, 3:6] = torch.where(holding[:, None], self.command[ids, 3:6], decoded[:, 3:6])
                    # Hold full 1.0 gait cycle (~0.35-0.50 s) so both Trot wheel pairs lift & Bound completes full leap.
                    hold_cycles = 1.0 if self.rolling_hold > 0 else 0.0
                    self.gait_remaining[ids] = torch.where(
                        holding, self.gait_remaining[ids], torch.full_like(self.gait_remaining[ids], hold_cycles)
                    )
                    entering = switched[ids]
                    self.phase[ids[entering]] = 0.0
                else:
                    holding = (self.gait_remaining[ids] > 1e-6) & (~switched[ids])
                    hold_sec = float(self.rolling_hold) if self.rolling_hold > 0 else 0.0
                    self.gait_remaining[ids] = torch.where(
                        holding, self.gait_remaining[ids], torch.full_like(self.gait_remaining[ids], hold_sec)
                    )
                self.command[ids] = 0.0
                self.command[ids, : decoded.shape[1]] = decoded
                self.skill[ids] = index
            enter_climb = switched & (self.skill == 3)
            if enter_climb.any():
                sw_ids = enter_climb.nonzero().flatten()
                seed_vx = torch.where(
                    prev_skill[sw_ids] != 3,
                    prev_cmd_vx[sw_ids],
                    self.robot.data.root_lin_vel_b[sw_ids, 0],
                )
                self.vx_slew[sw_ids] = seed_vx.clamp(-1.0, CLIMB_VX_MAX)
            self._groups = groups
            return
        available = ~self.busy
        switched = available & (self.skill != skill)
        if not self.archive_jump:
            # Gait delivers command[:, 0] directly. Read it before replacing the command.
            entering_climb = switched & (skill == 1)
            previous_vx = self.command[:, 0].clamp(-1.0, self.climb_vx_max)
            self.vx_slew.copy_(torch.where(entering_climb, previous_vx, self.vx_slew))
        groups = []
        for index in range(len(self.models)):
            ids = (available & (skill == index)).nonzero().flatten()
            if index < 2:
                groups.append(ids)
            if not len(ids):
                continue
            decoded = decode_command(
                index, normalized[ids], tensors=self._command_tensors, climb_vx_max=self.climb_vx_max
            )
            if index == 2 and not self.legacy:
                # Snapshot the last delivered vx before replacing the command. Climb uses its ramped vx.
                previous_vx = torch.where(self.skill[ids] == 0, self.command[ids, 0], self.vx_slew[ids])
                vx = previous_vx.clamp(0.2, 2.0)
                self.vx_slew[ids] = vx
                decoded = torch.cat((vx[:, None], decoded), -1)
            elif index == 2:
                vx = self.robot.data.root_lin_vel_b[ids, 0]
                decoded[:, 0] = decoded[:, 0].clamp((vx - 0.25).clamp_min(0.2), (vx + 0.25).clamp_max(1.5))
            if index == 0:
                if self.categorical_gait:
                    decoded[:, 5:8] = (decoded[:, 5:8] > 0.25).float() * 0.5
                holding = self.gait_remaining[ids] > 1e-6
                decoded[:, 4:10] = torch.where(holding[:, None], self.command[ids, 4:10], decoded[:, 4:10])
                cycles = torch.where(decoded[:, 8] == 1, self.rolling_hold * 2.5, 1.0)
                self.gait_remaining[ids] = torch.where(holding, self.gait_remaining[ids], cycles)
                entering = switched[ids]
                self.phase[ids[entering]] = 0
            self.command[ids] = 0
            self.command[ids, : decoded.shape[1]] = decoded
            self.skill[ids] = index
            if index == 2:
                self.locked[ids] = True
                self.jump_steps[ids] = 0
                self.timer[ids] = self.jump_duration_steps * self.env.step_dt
                self.jump_heading[ids] = self.robot.data.root_quat_w[ids]
                self.start_z[ids] = self.robot.data.root_pos_w[ids, 2]
                for value in (
                    self.air_time,
                    self.stable_time,
                    self.peak,
                    self.launch_seen,
                    self.air_seen,
                    self.touchdown_seen,
                    self.jump_failed,
                    self.jump_completed,
                ):
                    value[ids] = 0
        if self.archive_jump:
            # Preserve the measured-speed handoff for archived three-skill replays.
            ramp = switched & ((self.skill == 1) | ((self.skill == 2) & self.legacy))
            if ramp.any():
                sw_ids = ramp.nonzero().flatten()
                vx_upper = torch.where(self.skill[sw_ids] == 2, 1.5, self.climb_vx_max)
                measured = self.robot.data.root_lin_vel_b[sw_ids, 0]
                self.vx_slew[sw_ids] = torch.minimum(measured.clamp_min(-1.0), vx_upper)
        self._groups = [*groups, (self.skill == 2).nonzero().flatten()] if self.archive_jump else groups

    def proprio(self):
        data = self.robot.data
        if getattr(self, "skill_set", "default") == "gait3":
            periodic = ((self.skill == 1) | (self.skill == 2))[:, None]
            clocks = torch.stack((torch.sin(2 * torch.pi * self.phase), torch.cos(2 * torch.pi * self.phase)), -1)
            return torch.cat(
                (
                    data.root_ang_vel_b * 0.2,
                    data.projected_gravity_b,
                    data.joint_pos[:, self.legs] - data.default_joint_pos[:, self.legs],
                    (data.joint_vel[:, self.joints] - data.default_joint_vel[:, self.joints]) * 0.05,
                    self.previous,
                    torch.nn.functional.one_hot(self.skill, 4).float(),
                    clocks * periodic,
                    self.gait_remaining[:, None],
                    self.command[:, :6],
                    self.vx_slew[:, None],
                    self.busy.float()[:, None],
                ),
                -1,
            )
        mode = torch.where(self.command[:, 8] == 1, 0, torch.where(self.command[:, 5] >= self.command[:, 7], 1, 2))
        gait_state = (
            torch.nn.functional.one_hot(mode, 3).float() * (self.skill == 0)[:, None],
            torch.stack((torch.sin(2 * torch.pi * self.phase), torch.cos(2 * torch.pi * self.phase)), -1),
            self.gait_remaining[:, None],
            self.command[:, 4:10],
        )
        # Keep the existing 67-D interface. The third skill bit, timer and lock stay zero in dual runs.
        return torch.cat(
            (
                data.root_ang_vel_b * 0.2,
                data.projected_gravity_b,
                data.joint_pos[:, self.legs] - data.default_joint_pos[:, self.legs],
                (data.joint_vel[:, self.joints] - data.default_joint_vel[:, self.joints]) * 0.05,
                self.previous,
                torch.nn.functional.one_hot(self.skill, 3).float(),
                (self.timer / (self.jump_duration_steps * self.env.step_dt))[:, None],
                *gait_state,
                self.busy.float()[:, None],
            ),
            -1,
        )

    def observations(self, index, common=None):
        data = self.robot.data
        if getattr(self, "skill_set", "default") == "gait3":
            if self._groups is None:
                self._groups = [(self.skill == i).nonzero().flatten() for i in range(4)]
            ids = self._groups[index]
            if common is None:
                common = common_actor_observation(
                    data.root_ang_vel_b,
                    data.projected_gravity_b,
                    data.joint_pos[:, self.legs] - data.default_joint_pos[:, self.legs],
                    (data.joint_vel - data.default_joint_vel)[:, self.joints],
                    self.previous,
                )
            cmd = self.command[ids, : 3 if index == 3 else 6]
            clocks = None
            if index == 1:
                clocks = trot_clocks(self.phase[ids], cmd)
            elif index == 2:
                clocks = bound_clocks(self.phase[ids])
            elif index == 3:
                cmd = cmd.clone()
                cmd[:, 0] = self.vx_slew[ids]
            return ids, pack_gait3_actor_observation(index, common[0][ids], common[1][ids], cmd, clocks)
        if self._groups is None:
            self._groups = [(self.skill == i).nonzero().flatten() for i in range(len(self.models))]
        ids = self._groups[index]
        command = self.command[ids, : 12 if index == 0 else 3]
        clocks = None
        if index == 0:
            clocks = gait_clocks(self.phase[ids], command)
        elif index == 1:
            command = command.clone()
            command[:, 0] = self.vx_slew[ids]
        elif index == 2:
            # Parkour r3 uses body-frame SE(2) vel with gentle heading hold + early exit on landing.
            q_ref = self.jump_heading[ids]
            q_cur = data.root_quat_w[ids]
            yaw_ref = torch.atan2(
                2 * (q_ref[:, 0] * q_ref[:, 3] + q_ref[:, 1] * q_ref[:, 2]),
                1 - 2 * (q_ref[:, 2] ** 2 + q_ref[:, 3] ** 2),
            )
            yaw_cur = torch.atan2(
                2 * (q_cur[:, 0] * q_cur[:, 3] + q_cur[:, 1] * q_cur[:, 2]),
                1 - 2 * (q_cur[:, 2] ** 2 + q_cur[:, 3] ** 2),
            )
            yaw_err = torch.atan2(torch.sin(yaw_ref - yaw_cur), torch.cos(yaw_ref - yaw_cur))
            wz = (2.0 * yaw_err).clamp(-1.0, 1.0)
            velocity = torch.stack((self.vx_slew[ids], torch.zeros_like(wz), wz), dim=-1)
            active = torch.ones_like(wz)
            descriptors = self.command[ids, 1:4]
            if self.legacy:
                active = (
                    self.locked[ids]
                    & (self.jump_steps[ids] < 110)
                    & ~(self.touchdown_seen[ids] & (self.stable_time[ids] >= 0.30))
                ).float()
                descriptors = descriptors * active[:, None]
            command = torch.cat((velocity, active[:, None], descriptors), -1)
        if common is not None:
            return ids, pack_actor_observation(
                index, common[0][ids], common[1][ids], command, clocks, self._gait_scales
            )
        return ids, actor_observation(
            index,
            data.root_ang_vel_b[ids],
            data.projected_gravity_b[ids],
            (data.joint_pos - data.default_joint_pos)[ids][:, self.legs],
            (data.joint_vel - data.default_joint_vel)[ids][:, self.joints],
            self.previous[ids],
            command,
            clocks,
        )

    @torch.no_grad()
    def act(self, *, check_finite: bool = True):
        action = torch.empty_like(self.previous)
        data = self.robot.data
        common = common_actor_observation(
            data.root_ang_vel_b,
            data.projected_gravity_b,
            data.joint_pos[:, self.legs] - data.default_joint_pos[:, self.legs],
            (data.joint_vel - data.default_joint_vel)[:, self.joints],
            self.previous,
        )
        # 2.0 m/s^2 slew rate matching highplatform_mixed_reg2x & parkour_locomotion_r3 deploy contracts.
        max_delta = 2.0 * self.env.step_dt
        delta = (self.command[:, 0] - self.vx_slew).clamp(-max_delta, max_delta)
        self.vx_slew.add_(delta)
        expected_dims = GAIT3_ACTOR_OBS_DIMS if getattr(self, "skill_set", "default") == "gait3" else (66, 53, 57)
        for index, model in enumerate(self.models):
            ids, obs = self.observations(index, common)
            if len(ids):
                assert obs.shape[-1] == expected_dims[index]
                action[ids] = model(obs)
        if check_finite and not action.isfinite().all():
            raise FloatingPointError("Nonfinite frozen policy action")
        self.previous.copy_(action)
        return action

    def after_step(self):
        self._allowed = None
        if getattr(self, "skill_set", "default") == "gait3":
            is_periodic = (self.skill == 1) | (self.skill == 2)
            freq = torch.where(
                self.skill == 1,
                self.command[:, 4],
                torch.where(self.skill == 2, self.command[:, 3], torch.zeros_like(self.phase)),
            )
            advance = self.env.step_dt * freq
            self.phase.copy_(torch.remainder(self.phase + advance, 1.0))
            decay = torch.where(is_periodic, advance, torch.full_like(advance, self.env.step_dt))
            self.gait_remaining.sub_(decay).clamp_min_(0.0)
            return
        data = self.robot.data
        advance = self.env.step_dt * self.command[:, 4] * (self.skill == 0)
        self.phase.copy_(torch.remainder(self.phase + advance, 1))
        self.gait_remaining.sub_(advance).clamp_min_(0)
        if not self.archive_jump:
            return
        active = self.locked.clone()
        self.jump_steps[active] += 1
        self.timer.copy_(((self.jump_duration_steps - self.jump_steps) * self.env.step_dt).clamp_min(0) * active)
        contact = self.contacts()
        airborne = active & ~contact.any(-1)
        self.air_time.copy_(torch.where(airborne, self.air_time + self.env.step_dt, 0))
        rise = data.root_pos_w[:, 2] - self.start_z
        self.launch_seen |= airborne & (data.root_lin_vel_w[:, 2] > 0.35) & (rise > 0.025)
        self.peak.copy_(torch.where(airborne & self.launch_seen, torch.maximum(self.peak, rise), self.peak))
        self.air_seen |= self.launch_seen & (self.air_time >= 0.08) & (self.peak >= 0.04)
        self.touchdown_seen |= active & self.air_seen & contact.any(-1)
        stable = active & self.touchdown_seen & contact.all(-1) & (data.root_lin_vel_w[:, 2].abs() < 0.3)
        stable &= data.projected_gravity_b[:, 2] < -0.87758256
        self.stable_time.copy_(torch.where(stable, self.stable_time + self.env.step_dt, 0))
        ending = active & (self.jump_steps >= self.jump_duration_steps)
        if self.legacy:
            early_ready = (
                active & self.air_seen & self.touchdown_seen & (self.stable_time >= 0.30) & (self.jump_steps >= 40)
            )
            success = early_ready | (ending & self.air_seen & self.touchdown_seen & (self.stable_time >= 0.1))
        else:
            # Finish on a 10 Hz boundary so no inactive Jump substeps run before replanning.
            success = active & self.touchdown_seen & (self.stable_time >= 0.30 - 1e-6)
            success &= self.jump_steps.remainder(SUBSTEPS) == 0
        self.jump_completed |= success
        self.jump_failed |= ending & ~success
        self.locked &= ~(success | ending)
        self.timer.masked_fill_(~self.locked, 0)
