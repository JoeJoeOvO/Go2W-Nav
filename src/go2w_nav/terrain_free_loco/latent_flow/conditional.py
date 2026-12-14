"""Three-frame action history conditional density; does not change Planner mapping."""
import math
import torch
from torch import nn


class ConditionalCoupling(nn.Module):
    def __init__(self, dim, context_dim, hidden, mask):
        super().__init__()
        self.register_buffer('mask', mask)
        self.net = nn.Sequential(nn.Linear(dim + context_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2 * dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def parameters_for(self, x, context):
        scale, shift = self.net(torch.cat((x * self.mask, context), -1)).chunk(2, -1)
        return 2 * torch.tanh(scale / 2) * (1 - self.mask), shift * (1 - self.mask)

    def forward(self, x, context):
        scale, shift = self.parameters_for(x, context)
        return x * scale.exp() + shift, scale.sum(-1)

    def inverse(self, y, context):
        scale, shift = self.parameters_for(y, context)
        return (y - shift) * (-scale).exp()


class ConditionalLatentFlow(nn.Module):
    def __init__(self, mean, std, history_mean, history_std, history_length=3, layers=8, hidden=128, direct_history=False):
        super().__init__()
        for name, value in [('mean', mean), ('std', std), ('history_mean', history_mean), ('history_std', history_std)]:
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32).clone())
        if (self.std <= 0).any() or (self.history_std <= 0).any():
            raise ValueError('Standard deviations must be positive')
        self.latent_dim = len(self.mean)
        self.history_length = history_length
        self.context = nn.Identity() if direct_history else nn.Sequential(nn.Linear(history_length * self.latent_dim, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.blocks = nn.ModuleList([ConditionalCoupling(self.latent_dim, history_length * self.latent_dim if direct_history else 64, hidden,
            ((torch.arange(self.latent_dim) + i) % 2).float()) for i in range(layers)])

    def encode_history(self, history):
        if history.shape[-2:] != (self.history_length, self.latent_dim):
            raise ValueError('History must be [batch, history_length, latent_dim], oldest first')
        if not torch.isfinite(history).all():
            raise ValueError('Nonfinite history')
        return self._context(history)

    def _context(self,history):
        return self.context(((history - self.history_mean) / self.history_std).flatten(-2))

    def forward(self, z, history):
        if not torch.isfinite(z).all() or (z.abs() >= 1).any():
            raise ValueError('Target must be finite and strictly inside (-1, 1); no silent clipping')
        return self._transform(z,self.encode_history(history))

    def _transform(self,z,context):
        x = (torch.atanh(z) - self.mean) / self.std
        logdet = (-torch.log1p(-z.square()) - self.std.log()).sum(-1)
        for block in self.blocks:
            x, ld = block(x, context)
            logdet = logdet + ld
        return x, logdet

    def inverse(self, noise, history):
        context = self.encode_history(history)
        x = noise
        for block in reversed(self.blocks):
            x = block.inverse(x, context)
        return torch.tanh(x * self.std + self.mean)

    def log_prob(self, z, history):
        noise, ld = self(z, history)
        return -.5 * (noise.square() + math.log(2 * math.pi)).sum(-1) + ld

    def training_nll(self, z, history):
        """CUDA graph path for prevalidated finite windows with |z| < 1."""
        noise, ld = self._transform(z, self._context(history))
        return .5 * (noise.square() + math.log(2 * math.pi)).sum(-1) - ld

    def score(self, z, history):
        """NLL per dimension: higher means less compatible with this history."""
        return -self.log_prob(z, history) / self.latent_dim


def load_conditional_flow(path, device='cpu'):
    artifact = torch.load(path, map_location=device, weights_only=False)
    state = artifact['model']
    model = ConditionalLatentFlow(*(state[k] for k in ['mean', 'std', 'history_mean', 'history_std']),
        **artifact['architecture']).to(device)
    model.load_state_dict(state)
    return model.eval(), artifact
