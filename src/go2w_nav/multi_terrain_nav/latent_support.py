"""Frozen empirical latent support, with exact chunked KNN and query gradients."""
import torch
from torch import nn


class LatentSupport(nn.Module):
    def __init__(self, artifact, device='cpu'):
        super().__init__()
        self.k = int(artifact['k'])
        self.mode = artifact.get('mode', 'global')
        if self.mode not in ('global', 'per_skill'):
            raise ValueError('Invalid support mode')
        bank = artifact['bank'].detach().float()
        labels = artifact['labels'].long()
        tau = torch.as_tensor(artifact['tau'], dtype=torch.float32).reshape(-1)
        if bank.ndim != 2 or bank.shape[1] not in (8, 12, 16) or not torch.isfinite(bank).all():
            raise ValueError('Expected finite [N,D] latent bank with D in 8,12,16')
        if labels.shape != (len(bank),) or not torch.isfinite(tau).all() or (tau <= 0).any():
            raise ValueError('Invalid labels or calibrated threshold')
        if self.k < 1 or len(bank) < self.k:
            raise ValueError('Insufficient neighbors')
        if len(tau) != (3 if self.mode == 'per_skill' else 1):
            raise ValueError('Threshold count mismatch')
        if self.mode == 'per_skill' and any((labels == i).sum() < self.k for i in range(3)):
            raise ValueError('Insufficient per-skill references')
        self.register_buffer('bank', bank.to(device))
        self.register_buffer('labels', labels.to(device))
        self.register_buffer('tau', tau.to(device))

    def distance(self, query, bank=None):
        bank = self.bank if bank is None else bank
        chunks = []
        # Search without autograd; recompute only selected distances with gradients.
        for q in query.float().split(256):
            with torch.no_grad():
                best = q.new_full((len(q), self.k), float('inf'))
                indices = torch.zeros_like(best, dtype=torch.long)
                for offset in range(0, len(bank), 4096):
                    b = bank[offset:offset+4096]
                    ds = torch.cdist(q.detach(), b, compute_mode='donot_use_mm_for_euclid_dist')
                    local_d, local_i = ds.topk(min(self.k, len(b)), largest=False)
                    merged = torch.cat((best, local_d), -1)
                    all_i = torch.cat((indices, local_i + offset), -1)
                    best, selected = merged.topk(self.k, largest=False)
                    indices = all_i.gather(1, selected)
            chunks.append(torch.linalg.vector_norm(q[:, None] - bank[indices], dim=-1).mean(-1) / bank.shape[1] ** .5)
        return torch.cat(chunks)

    def ratio(self, query):
        if self.mode == 'global':
            return self.distance(query) / self.tau[0]
        return torch.stack([self.distance(query, self.bank[self.labels == i]) / self.tau[i]
                            for i in range(3)], -1).min(-1).values

    def forward(self, mean, std, noise=None):
        if noise is None:
            noise = torch.randn_like(mean)
        ratio = self.ratio(torch.cat((mean.tanh(), (mean + std * noise).tanh())))
        a, b = ratio.chunk(2)
        loss = torch.relu(ratio - 1).square().mean()
        stats = torch.stack((loss.detach(), (a > 1).float().mean(), (b > 1).float().mean(),
                             a.mean(), b.mean())).detach()
        return loss, stats
