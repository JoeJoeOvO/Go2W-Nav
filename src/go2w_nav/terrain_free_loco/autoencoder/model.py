import torch
from torch import nn


class ActionAutoencoder(nn.Module):
    def __init__(self, mean, scale, latent_dim=16):
        super().__init__()
        self.register_buffer('mean', torch.as_tensor(mean, dtype=torch.float32).clone())
        self.register_buffer('scale', torch.as_tensor(scale, dtype=torch.float32).clone())
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(nn.Linear(16,128),nn.ELU(),nn.Linear(128,64),nn.ELU(),nn.Linear(64,latent_dim),nn.Tanh())
        self.decoder = nn.Sequential(nn.Linear(latent_dim,64),nn.ELU(),nn.Linear(64,128),nn.ELU(),nn.Linear(128,16))

    def encode(self, actions):
        return self.encoder((actions-self.mean)/self.scale)

    def decode(self, latent):
        return self.decoder(latent)*self.scale+self.mean

    def forward(self, actions):
        z=self.encode(actions)
        return self.decode(z), z


def load_autoencoder(path, device='cpu'):
    checkpoint=torch.load(path,map_location=device,weights_only=False)
    state=checkpoint['model']
    model=ActionAutoencoder(state['mean'],state['scale'],checkpoint['latent_dim']).to(device)
    model.load_state_dict(state,strict=True)
    return model.eval(), checkpoint


def local_pairs(x, anchors=192, neighbors=4):
    """Within-batch local neighbors, unrestricted by skill. Excludes self."""
    count=min(anchors,len(x))
    indices=torch.randperm(len(x),device=x.device)[:count]
    distances=torch.cdist(x[indices],x)/x.shape[1]**.5
    distances[torch.arange(count,device=x.device),indices]=torch.inf
    j=distances.topk(min(neighbors,len(x)-1),largest=False).indices
    return indices[:,None].expand_as(j).reshape(-1),j.reshape(-1)


def metric_loss(x,z,i,j,kappa):
    da=torch.linalg.vector_norm(x[i]-x[j],dim=-1)/x.shape[1]**.5
    dz=torch.linalg.vector_norm(z[i]-z[j],dim=-1)/z.shape[1]**.5
    return ((dz/kappa-da.detach())**2).mean()
