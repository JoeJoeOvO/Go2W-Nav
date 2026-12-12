"""Combine Isaac Lab skill logs over one rollout and all training ranks."""

import math

import torch


_JUMP = "Metrics/parkour/"
_ATTEMPTS = _JUMP + "ground_attempt_count"
_SUCCESSES = _JUMP + "ground_success_count"
_RATE = _JUMP + "ground_success_rate"
_PEAK = _JUMP + "ground_peak_height"
_MAX_WEIGHT = _JUMP + "adaptive_weight_max"


class SkillMetrics:
    def __init__(self, num_envs: int):
        self.num_envs = num_envs
        self.sums = {}
        self.weights = {}

    def add(self, extras, ended: int):
        log = extras.get("log") if isinstance(extras, dict) else None
        if not log:
            return
        for key, value in log.items():
            # Isaac Lab keeps the previous reset log on steps without resets.
            # These state metrics, unlike episode means, describe the whole rank.
            snapshot = key.startswith(("Curriculum/", "Episode_Termination/", _JUMP + "success_"))
            if not (ended or snapshot or key == _MAX_WEIGHT) or key == _RATE:
                continue
            if torch.is_tensor(value):
                value = value.detach().float().mean()
            elif not isinstance(value, (int, float)) or isinstance(value, bool):
                continue
            if snapshot or key == _MAX_WEIGHT:
                weight = 1 if key == _MAX_WEIGHT else self.num_envs
                self.sums[key] = value * weight
                self.weights[key] = weight
                continue
            if key in (_ATTEMPTS, _SUCCESSES):
                weight = 1
            elif key == _PEAK:
                weight = int(log.get(_ATTEMPTS, 0))
            else:
                weight = ended
            if weight > 0:
                self.sums[key] = self.sums.get(key, 0) + value * weight
                self.weights[key] = self.weights.get(key, 0) + weight

    def reduce(self, world: int) -> dict[str, float]:
        # Ranks may have disjoint keys or no resets. Exchange one small CPU
        # dictionary per update so every rank executes the same collectives.
        local = {key: (float(value), self.weights[key]) for key, value in self.sums.items()}
        ranks = [local]
        if world > 1:
            ranks = [None] * world
            torch.distributed.all_gather_object(ranks, local)
        sums, weights = {}, {}
        for metrics in ranks:
            for key, (total, weight) in metrics.items():
                if not math.isfinite(total):
                    continue
                if key == _MAX_WEIGHT:
                    sums[key] = max(sums.get(key, -math.inf), total)
                else:
                    sums[key] = sums.get(key, 0) + total
                weights[key] = weights.get(key, 0) + weight
        result = {
            key: total if key in (_ATTEMPTS, _SUCCESSES, _MAX_WEIGHT) else total / weights[key]
            for key, total in sums.items()
        }
        if result.get(_ATTEMPTS, 0) > 0 and _SUCCESSES in result:
            result[_RATE] = result[_SUCCESSES] / result[_ATTEMPTS]
        return result
