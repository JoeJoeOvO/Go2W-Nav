"""Bounded skill latent <-> Gaussian coordinates via affine RealNVP."""
import math
import torch
from torch import nn


class Coupling(nn.Module):
    def __init__(self, dim, hidden, mask):
        super().__init__()
        self.register_buffer('mask', mask)
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden),
                                 nn.SiLU(), nn.Linear(hidden, 2 * dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def parameters_for(self, x):
        scale, shift = self.net(x * self.mask).chunk(2, -1)
        return 2 * torch.tanh(scale / 2) * (1 - self.mask), shift * (1 - self.mask)

    def forward(self, x):
        scale, shift = self.parameters_for(x)
        return x * torch.exp(scale) + shift, scale.sum(-1)

    def inverse(self, y):
        scale, shift = self.parameters_for(y)
        return (y - shift) * torch.exp(-scale)


class LatentFlow(nn.Module):
    def __init__(self, mean, std, layers=8, hidden=128):
        super().__init__()
        self.register_buffer('mean', torch.as_tensor(mean, dtype=torch.float32).clone())
        self.register_buffer('std', torch.as_tensor(std, dtype=torch.float32).clone())
        self.latent_dim = len(self.mean)
        self.layers = layers
        self.hidden = hidden
        self.blocks = nn.ModuleList([Coupling(self.latent_dim, hidden,
            ((torch.arange(self.latent_dim) + i) % 2).float()) for i in range(layers)])

    def forward(self, z):
        # Reject invalid endpoints rather than silently clipping and losing invertibility.
        if not torch.isfinite(z).all() or (z.abs() >= 1).any():
            raise ValueError('Flow requires finite latent strictly inside (-1, 1)')
        x = (torch.atanh(z) - self.mean) / self.std
        logdet = (-torch.log1p(-z.square()) - self.std.log()).sum(-1)
        for block in self.blocks:
            x, ld = block(x)
            logdet = logdet + ld
        return x, logdet

    def inverse(self, w):
        x = w
        for block in reversed(self.blocks):
            x = block.inverse(x)
        return torch.tanh(x * self.std + self.mean)

    def log_prob(self, z):
        w, ld = self(z)
        return -.5 * (w.square() + math.log(2 * math.pi)).sum(-1) + ld


def load_flow(path, device='cpu'):
    state = torch.load(path, map_location=device, weights_only=False)
    model = LatentFlow(state['model']['mean'], state['model']['std'],
                       state['layers'], state['hidden']).to(device)
    model.load_state_dict(state['model'])
    return model.eval(), state
