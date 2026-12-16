"""Go2W command contract, adapted from OmniBot 3d878f3."""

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


JUMP_GOALS = load_goals()


def jump_goal_index(command, tensors=None):
    goals = command.new_tensor(JUMP_GOALS) if tensors is None else tensors["jump_goals"]
    scale = command.new_tensor([0.05, 0.6, 0.45]) if tensors is None else tensors["jump_scale"]
    distance = ((command[:, None, 1:4] - goals[None]) / scale).square()
    return distance.sum(-1).argmin(-1)


def jump_command(u, forward_velocity, tensors):
    goals = u.new_tensor(JUMP_GOALS) if tensors is None else tensors["jump_goals"]
    low, high = (goals.amin(0), goals.amax(0)) if tensors is None else (tensors["jump_low"], tensors["jump_high"])
    command = torch.cat((0.85 + 0.65 * u[:, :1], low + (u[:, 1:4] + 1) * (high - low) / 2), -1)
    command[:, 1:4] = goals[jump_goal_index(command, tensors)]
    if forward_velocity is not None:
        lower = (forward_velocity - 0.25).clamp_min(0.2)
        upper = (forward_velocity + 0.25).clamp_max(1.5)
        if (lower > upper).any():
            raise ValueError("Jump speed is outside the pretrained entry range")
        command[:, 0] = command[:, 0].clamp(min=lower, max=upper)
    return command
