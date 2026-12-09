import torch
from go2w_nav.terrain_free_loco.latent_flow.conditional import ConditionalLatentFlow


def test_inverse_and_conditional_jacobian():
    torch.manual_seed(42)
    m = ConditionalLatentFlow(torch.zeros(4), torch.ones(4), torch.zeros(4), torch.ones(4), layers=2, hidden=16).double()
    for block in m.blocks:
        torch.nn.init.normal_(block.net[-1].weight, std=.05)
    z = torch.randn(2, 4, dtype=torch.double).tanh() * .7
    h = torch.randn(2, 3, 4, dtype=torch.double).tanh()
    w, ld = m(z, h)
    torch.testing.assert_close(m.inverse(w, h), z)
    jac = torch.autograd.functional.jacobian(lambda x: m(x[None], h[:1])[0][0], z[0])
    torch.testing.assert_close(torch.linalg.slogdet(jac)[1], ld[0])
    assert not torch.allclose(m.score(z, h), m.score(z, h.flip(1)))
