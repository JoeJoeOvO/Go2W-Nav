"""Bounded-age SMDP option transitions carried across collection windows.

Adapted from OmniBot OptionStream with PackedOccupancy storage so streaming
rollouts eliminate throwaway lookahead ticks without dropping in-flight Jumps.
"""

import math

import torch

from go2w_nav.planner.skill_interface.contracts import CMD_DIMS


class OptionStream:
    def __init__(self, observation, occ_packed, gamma=0.99, max_ticks=32, *, max_cmd=None, num_skills=None):
        n = len(observation["proprio"])
        device = observation["proprio"].device
        self.gamma = float(gamma)
        self.max_ticks = int(max_ticks)
        max_cmd = int(max(CMD_DIMS) if max_cmd is None else max_cmd)
        n_skills = len(CMD_DIMS) if num_skills is None else int(num_skills)
        self.pending = {
            "proprio": torch.zeros_like(observation["proprio"]),
            "goal": torch.zeros_like(observation["goal"]),
            "scan_delta": torch.zeros_like(observation["scan_delta"]),
            "occ_packed": torch.zeros_like(occ_packed),
            "skill": torch.zeros(n, dtype=torch.long, device=device),
            "raw_command": torch.zeros(n, max_cmd, device=device),
            "command_mask": torch.zeros(n, max_cmd, dtype=torch.bool, device=device),
            "log_prob": torch.zeros(n, device=device),
            "value": torch.zeros(n, device=device),
            "allowed": torch.zeros(n, n_skills, dtype=torch.bool, device=device),
        }
        self.active = torch.zeros(n, dtype=torch.bool, device=device)
        self.total = torch.zeros(n, device=device)
        self.discount = torch.ones_like(self.total)
        self.duration = torch.zeros(n, dtype=torch.long, device=device)
        self.version = torch.zeros_like(self.duration)

    def allocate(self, steps):
        n = len(self.total)
        device = self.total.device
        storage = {
            key: value.new_empty((steps, *value.shape))
            for key, value in self.pending.items()
            if key != "occ_packed"
        }
        storage["occ_id"] = torch.zeros((steps, n), dtype=torch.long, device=device)
        storage["reward"] = torch.empty((steps, n), dtype=self.total.dtype, device=device)
        storage["done"] = torch.empty((steps, n), dtype=torch.bool, device=device)
        storage["valid"] = torch.empty((steps, n), dtype=torch.bool, device=device)
        storage["duration"] = torch.empty((steps, n), dtype=torch.long, device=device)
        storage["policy_age"] = torch.empty((steps, n), dtype=torch.long, device=device)
        return storage

    def begin(self, observation, occ_packed, action, allowed, version):
        decision = observation["proprio"][:, -1] < 0.5
        if (decision != ~self.active).any():
            raise ValueError("Option stream and executor disagree on pending decisions")
        values = {
            "proprio": observation["proprio"],
            "goal": observation["goal"],
            "scan_delta": observation["scan_delta"],
            "occ_packed": occ_packed,
            "skill": action["skill"],
            "raw_command": action["raw_command"],
            "command_mask": action["command_mask"],
            "log_prob": action["log_prob"],
            "value": action["value"],
            "allowed": allowed,
        }
        for key, pending in self.pending.items():
            mask = decision.reshape(-1, *([1] * (pending.ndim - 1)))
            torch.where(mask, values[key], pending, out=pending)
        self.total.masked_fill_(decision, 0.0)
        self.discount.masked_fill_(decision, 1.0)
        self.duration.masked_fill_(decision, 0)
        self.version.masked_fill_(decision, version)
        self.active.fill_(True)

    def finish_tick(self, storage, frames, size, t, reward, done, next_decision, version, horizon):
        self.total += self.discount * reward
        self.discount *= self.gamma
        self.duration += 1
        finished = done | next_decision
        age = version - self.version
        max_age = max(1, math.ceil(max(self.max_ticks - 1, 1) / max(horizon, 1)))
        if ((self.duration > self.max_ticks) | ((age > max_age) & self.active)).any():
            raise ValueError("Option exceeded the duration/behavior-age contract")
        for key, value in self.pending.items():
            if key != "occ_packed":
                storage[key][t].copy_(value)
        if finished.all():
            frames.write_packed(size, self.pending["occ_packed"])
            storage["occ_id"][t] = torch.arange(len(finished), device=finished.device) + size
            size += len(finished)
        elif finished.any():
            fin_ids = finished.nonzero(as_tuple=False).flatten()
            frames.write_packed(size, self.pending["occ_packed"][fin_ids])
            storage["occ_id"][t, fin_ids] = torch.arange(len(fin_ids), device=finished.device) + size
            size += len(fin_ids)
        storage["reward"][t].copy_(self.total)
        storage["done"][t].copy_(done)
        storage["valid"][t].copy_(finished)
        storage["duration"][t].copy_(self.duration)
        storage["policy_age"][t].copy_(age)
        self.active &= ~finished
        return size


def completed_option_advantage(rewards, values, bootstrap, done, valid, duration, policy_age, gamma=0.99, lam=0.95):
    """GAE over each environment's completed options without crossing behavior versions."""
    advantage = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[0])
    following_age = torch.full_like(policy_age[0], -1)
    for t in reversed(range(len(rewards))):
        discount = gamma ** duration[t].to(rewards.dtype)
        delta = rewards[t] + discount * bootstrap[t] - values[t]
        same_behavior = following_age == policy_age[t]
        trace = discount * lam * (~done[t]) * same_behavior * running
        advantage[t] = torch.where(valid[t], delta + trace, 0.0)
        running = torch.where(valid[t], advantage[t], running)
        following_age = torch.where(valid[t], policy_age[t], following_age)
    return advantage, advantage + values
