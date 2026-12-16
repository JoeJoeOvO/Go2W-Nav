"""Keep Sequential key names stable across checkpoint versions."""

from torch import nn


def state_encoder(proprio_dim, scan_delta_dim):
    return nn.Sequential(nn.Linear(proprio_dim + 3 + scan_delta_dim, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU())
