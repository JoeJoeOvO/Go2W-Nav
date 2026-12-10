"""BEV backbone adapted from OmniBot bd595d8; continuous latent actor."""
import torch
from torch import nn
from torch.distributions import Normal
from .pointcloud_occupancy import stack_bev_with_coords

class _ResBlock2d(nn.Module):
    def __init__(self, channels: int, groups: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.ELU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
        )
        self.act = nn.ELU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class Mid360BevEncoder(nn.Module):
    """Z-stacked 10 cm local grid + CoordConv [38, 32, 48] -> lightweight 2D ResNet (128-dim)."""

    def __init__(self, in_channels: int = 38, out_dim: int = 128, grid_hw: tuple[int, int] = (32, 48)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 48, 3, stride=1, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.ELU(inplace=True),
            nn.Conv2d(48, 64, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.ELU(inplace=True),
            _ResBlock2d(64),
            nn.Conv2d(64, 96, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 96),
            nn.ELU(inplace=True),
            _ResBlock2d(96),
            nn.Conv2d(96, 128, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.ELU(inplace=True),
            _ResBlock2d(128),
            nn.AdaptiveAvgPool2d((2, 3)),
            nn.Flatten(),
            nn.Linear(128 * 2 * 3, out_dim),
            nn.LayerNorm(out_dim),
            nn.ELU(inplace=True),
        )
        ny, nx = grid_hw
        xs = torch.linspace(-1.0, 1.0, nx, dtype=torch.float32)
        ys = torch.linspace(-1.0, 1.0, ny, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("_coords", torch.stack((xx, yy), dim=0).unsqueeze(0), persistent=False)

    def forward(self, occ: torch.Tensor) -> torch.Tensor:
        n, c, nz, ny, nx = occ.shape
        if self._coords.shape[-2:] == (ny, nx):
            bev = occ.float().reshape(n, c * nz, ny, nx)
            coords = self._coords.expand(n, -1, -1, -1)
            return self.net(torch.cat((bev, coords), dim=1))
        return self.net(stack_bev_with_coords(occ, include_coords=True))


class LatentActorCritic(nn.Module):
    def __init__(self, latent_dim=16, history_dim=0, state_dependent_std=False):
        super().__init__()
        self.visual = Mid360BevEncoder()
        self.state = nn.Sequential(nn.Linear(53 + history_dim, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU())
        self.fusion = nn.Sequential(nn.Linear(192, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU())
        self.actor = nn.Linear(128, latent_dim)
        self.critic = nn.Linear(128, 1)
        self.state_dependent_std = state_dependent_std
        if state_dependent_std:
            self.std_head = nn.Linear(128, latent_dim)
            nn.init.zeros_(self.std_head.weight)
            nn.init.zeros_(self.std_head.bias)
        else:
            self.log_std = nn.Parameter(torch.full((latent_dim,), -1.6094379))
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.zeros_(self.actor.bias)

    def features(self, proprio, goal, visual):
        state = self.state(torch.cat((proprio, goal), -1))
        x = self.fusion(torch.cat((visual, state), -1))
        return x

    def forward_tensors(self, proprio, goal, visual):
        x = self.features(proprio, goal, visual)
        return self.actor(x), self.critic(x).squeeze(-1)

    def distribution_tensors(self, proprio, goal, visual):
        x = self.features(proprio, goal, visual)
        log_std = self.std_head(x) if self.state_dependent_std else self.log_std
        return Normal(self.actor(x).float(), log_std.float().clamp(-5, 1).exp()), self.critic(x).squeeze(-1).float()

    def forward(self, obs, visual=None):
        if visual is None:
            visual = self.visual(obs['occ'])
        return self.distribution_tensors(obs['proprio'], obs['goal'], visual)

    def sample(self, obs, visual=None, deterministic=False):
        distribution, value = self(obs, visual)
        raw = distribution.mean if deterministic else distribution.sample()
        # PPO ratios use pre-tanh density: the identical Jacobian cancels exactly.
        return raw, distribution.log_prob(raw).sum(-1), value
