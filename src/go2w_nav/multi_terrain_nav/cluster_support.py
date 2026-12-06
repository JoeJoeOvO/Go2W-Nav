"""Fixed union of calibrated latent balls; no online neighbor search."""
import torch
from .latent_support import LatentSupport


class ClusterSupport(LatentSupport):
    def __init__(self, artifact, device='cpu'):
        torch.nn.Module.__init__(self)
        centers = artifact['bank'].detach().float()
        radii = torch.as_tensor(artifact['tau']).detach().float()
        if centers.ndim != 2 or radii.shape != (len(centers),):
            raise ValueError('Invalid cluster shapes')
        if not torch.isfinite(centers).all() or not torch.isfinite(radii).all() or (radii <= 0).any():
            raise ValueError('Invalid cluster centers or radii')
        self.register_buffer('bank', centers.to(device))
        self.register_buffer('tau', radii.to(device))

    def ratio(self, query):
        # Search a small center matrix, then recompute selected norms for stable gradients at centers.
        q = query.float()
        with torch.no_grad():
            distances = torch.cdist(q, self.bank, compute_mode='use_mm_for_euclid_dist')
            nearest = (distances / self.tau).argmin(-1)
        return torch.linalg.vector_norm(q - self.bank[nearest], dim=-1) / self.tau[nearest]
