"""Policy heads in the original parameter initialization order."""

import torch
from torch import nn

from ..skill_interface.contracts import CMD_DIMS, SKILL_NAMES


def make_heads(categorical_gait):
    skill_head = nn.Linear(128, len(SKILL_NAMES))
    mode_head = nn.Linear(128, 3) if categorical_gait else None
    dims = (8, *CMD_DIMS[1:]) if categorical_gait else CMD_DIMS
    cmd_heads = nn.ModuleList(nn.Linear(128, dim) for dim in dims)
    log_std = nn.ParameterList(nn.Parameter(torch.full((dim,), -1.0)) for dim in dims)
    return skill_head, mode_head, cmd_heads, log_std
