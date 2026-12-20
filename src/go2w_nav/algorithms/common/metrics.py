"""Aggregate per-rank counters in a common key order."""

import json

import torch

from go2w_nav.planner.config import LEVELS, TERRAINS

from .distributed import summed


def aggregate(stats, level):
    for i in range(6):
        stats[f"level_{i}"] = (level == i).sum()
    combined = summed(torch.stack([v.double() for v in stats.values()])).tolist()
    row = dict(zip(stats, combined))
    return row


def record_mixed(env, rollout, data, total, output, writer):
    """Log unweighted terrain totals and actual sample use after PPO early stopping."""
    stats = rollout.group_stats
    agent = rollout.transitions["env"]
    uses = data["sample_uses"].long()
    per_env = torch.zeros_like(env.ids)
    for key, values in (("ppo_samples_used", uses), ("ppo_distinct_samples", (uses > 0).long())):
        per_env.zero_().scatter_add_(0, agent, values)
        stats[key] = per_env.view(env.family_count, -1).sum(1)
    for k in range(LEVELS):
        stats[f"level_{k}"] = (env.level.view(env.family_count, -1) == k).sum(1)
        stats[f"nav_level_{k}"] = stats[f"level_{k}"]
    combined = summed(torch.stack([v.double() for v in stats.values()], dim=1))
    if env.config.rank != 0:
        return
    rows = [dict(zip(stats, row)) for row in combined.tolist()]
    for key in ("episodes", "wins", "ticks", "decisions", "duration_sum", "gates", "gait_ticks", "climb_ticks",
                *(f"level_{k}" for k in range(LEVELS))):
        if sum(row[key] for row in rows) != total[key]:
            raise RuntimeError(f"Mixed totals disagree: {key}")
    iteration = total["iteration"]
    modes = ("gait", "climb", "rolling", "trot", "bound")
    for name, row in zip(TERRAINS, rows):
        row.update(iteration=iteration, envs=int(sum(row[f"level_{k}"] for k in range(LEVELS))))
        ep = row["episodes"]
        row["return_mean"] = row["return_sum"] / ep if ep else None
        row["success_rate"] = row["wins"] / ep if ep else None
        for mode in modes:
            row[f"{mode}_share"] = row[f"{mode}_ticks"] / max(row["ticks"], 1)
        directory = output / "terrains" / name
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "metrics.jsonl").open("a") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        for key in ("return_mean", "success_rate", "decisions", "ppo_samples_used", "level_5",
                    *(f"{mode}_share" for mode in modes)):
            if writer is not None and row[key] is not None:
                writer.add_scalar(f"terrain/{name}/{key}", row[key], iteration)
