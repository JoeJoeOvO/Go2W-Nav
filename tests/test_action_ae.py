import pytest
import torch
from go2w_nav.terrain_free_loco.autoencoder.model import ActionAutoencoder, local_pairs, metric_loss, load_autoencoder

@pytest.mark.parametrize("latent_dim", [8, 12, 16])
def test_roundtrip_checkpoint_and_metric_gradients(tmp_path, latent_dim):
    torch.manual_seed(9)
    model=ActionAutoencoder(torch.arange(16).float(),torch.ones(16)*2, latent_dim=latent_dim)
    x=torch.randn(64,16)
    y,z=model(x);i,j=local_pairs(x,32,4)
    assert z.shape == (64, latent_dim) and y.shape == x.shape
    assert (i!=j).all() and z.abs().max()<=1
    loss=(y-x).square().mean()+metric_loss(x,z,i,j,.1)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    path=tmp_path/'ae.pt';torch.save({'model':model.state_dict(),'latent_dim':latent_dim},path)
    copy,_=load_autoencoder(path)
    torch.testing.assert_close(copy(x)[0],y)
