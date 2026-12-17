"""Continuous jump commands and the original goal bank for legacy checkpoints."""

import gzip
import json
from pathlib import Path

import torch


def load_goals():
    path = (
        Path(__file__).parents[2] / "terrain_free_loco/skills/jump/mdp/reference_motions/go2w_parkour_goal_grid.json.gz"
    )
    with gzip.open(path, "rt") as f:
        entries = json.load(f)["entries"]
    metrics = [row["replay"]["metrics"] for row in entries]
    if len(metrics) != 26:
        raise ValueError("Expected the Go2W GoalGrid training bank")
    return tuple((m["height"], *m["landing_xy"]) for m in metrics)


def jump_tensors(reference, legacy=False):
    if not legacy:
        return {
            "jump_low": reference.new_tensor([0.15, 0.40, -0.15]),
            "jump_high": reference.new_tensor([0.25, 0.80, 0.15]),
        }
    goals = reference.new_tensor(load_goals())
    return {
        "jump_goals": goals,
        "jump_scale": reference.new_tensor([0.05, 0.6, 0.45]),
        "jump_low": goals.amin(0),
        "jump_high": goals.amax(0),
    }


def jump_command(u, tensors):
    if tensors is None:
        tensors = jump_tensors(u)
    low, high = tensors["jump_low"], tensors["jump_high"]
    if "jump_goals" not in tensors:
        return low + (u[:, :3] + 1) * (high - low) / 2

    # Historical four-output decoder, only for the original goal bank.
    command = torch.cat((0.85 + 0.65 * u[:, :1], low + (u[:, 1:4] + 1) * (high - low) / 2), -1)
    goals = tensors["jump_goals"]
    distance = ((command[:, None, 1:4] - goals[None]) / tensors["jump_scale"]).square().sum(-1)
    command[:, 1:4] = goals[distance.argmin(-1)]
    return command
