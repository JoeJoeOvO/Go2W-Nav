"""Fused 10 Hz navigation policy and value function."""

import torch
from torch import nn

from go2w_nav.perception.encoder import Mid360BevEncoder

from ..skill_interface.contracts import ARCHIVE_CMD_DIMS, CMD_DIMS, GAIT_PROPRIO_DIM
from .distributions import HybridDistribution
from .skill_head import make_heads
from .state_encoder import state_encoder


class NavigationActorCritic(HybridDistribution, nn.Module):
    def __init__(self, scan_delta_dim=4, categorical_gait=False, *, archive_jump=False):
        super().__init__()
        if scan_delta_dim not in (0, 4):
            raise ValueError("Use 0 or 4 pose compensation inputs")
        self.cmd_dims = ARCHIVE_CMD_DIMS if archive_jump else CMD_DIMS
        self.proprio_dim = proprio_dim = GAIT_PROPRIO_DIM
        self.scan_delta_dim = scan_delta_dim
        self.occ_encoder = Mid360BevEncoder()
        self.state_encoder = state_encoder(proprio_dim, self.scan_delta_dim)
        self.backbone = nn.Sequential(nn.Linear(192, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU())
        self.skill_head, self.mode_head, self.cmd_heads, self.log_std = make_heads(categorical_gait, self.cmd_dims)
        self.value_head = nn.Linear(128, 1)

        for head in (self.skill_head, *self.cmd_heads, self.mode_head):
            if head is None:
                continue
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.zeros_(head.bias)

    def encode_occ(self, occ: torch.Tensor) -> torch.Tensor:
        """10 Hz perception encoder: grid -> 128-dim visual embedding."""
        return self.occ_encoder(occ)

    def forward_from_vis(self, vis: torch.Tensor, observation: dict):
        """10 Hz lightweight MLP decision head using cached visual embedding + fresh state/scan_delta."""
        parts = [observation["proprio"], observation["goal"]]
        if self.scan_delta_dim > 0:
            parts.append(observation["scan_delta"])
        state = self.state_encoder(torch.cat(parts, -1))
        shared = self.backbone(torch.cat((vis, state), -1))
        means = [head(shared) for head in self.cmd_heads]
        if self.mode_head is not None:
            means.append(self.mode_head(shared))
        return self.skill_head(shared), means, self.value_head(shared).squeeze(-1)

    def forward(self, observation):
        vis = self.encode_occ(observation["occ"])
        return self.forward_from_vis(vis, observation)
