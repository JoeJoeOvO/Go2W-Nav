"""Policy heads in the original parameter initialization order."""

import torch
from torch import nn

from ..skill_interface.contracts import CMD_DIMS


def make_heads(categorical_gait, cmd_dims=CMD_DIMS):
    skill_head = nn.Linear(128, len(cmd_dims))
    mode_head = nn.Linear(128, 3) if categorical_gait else None
    dims = (8, *cmd_dims[1:]) if categorical_gait else cmd_dims
    cmd_heads = nn.ModuleList(nn.Linear(128, dim) for dim in dims)
    log_std = nn.ParameterList(nn.Parameter(torch.full((dim,), -1.0)) for dim in dims)
    return skill_head, mode_head, cmd_heads, log_std
