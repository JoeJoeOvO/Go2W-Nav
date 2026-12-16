"""Aggregate per-rank counters in a common key order."""

import torch

from .distributed import summed


def aggregate(stats, level):
    for i in range(6):
        stats[f"level_{i}"] = (level == i).sum()
    combined = summed(torch.stack([v.double() for v in stats.values()])).tolist()
    row = dict(zip(stats, combined))
    return row
