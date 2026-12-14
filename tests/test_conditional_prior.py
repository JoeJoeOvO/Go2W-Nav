import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest
import torch
from go2w_nav.terrain_free_loco.autoencoder import ActionAutoencoder
from go2w_nav.terrain_free_loco.latent_flow.conditional import ConditionalLatentFlow, load_conditional_flow


def test_direct_history_inverse_jacobian_and_loading(tmp_path):
    torch.manual_seed(1)
    m = ConditionalLatentFlow(
        torch.zeros(4), torch.ones(4), torch.zeros(4), torch.ones(4), layers=2, hidden=16, direct_history=True
    ).double()
    for b in m.blocks:
        torch.nn.init.normal_(b.net[-1].weight, std=0.05)
    z = torch.randn(3, 4, dtype=torch.double).tanh() * 0.7
    h = torch.randn(3, 3, 4, dtype=torch.double).tanh()
    w, ld = m(z, h)
    torch.testing.assert_close(m.inverse(w, h), z, atol=1e-10, rtol=1e-10)
    jac = torch.autograd.functional.jacobian(lambda v: m(v[None], h[:1])[0][0], z[0])
    torch.testing.assert_close(torch.linalg.slogdet(jac)[1], ld[0])
    assert not torch.allclose(m(z, h)[0], m(z, h.flip(1))[0])
    (-m.log_prob(z, h).mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    path = tmp_path / "model.pt"
    torch.save({"model": m.float().state_dict(), "architecture": dict(layers=2, hidden=16, direct_history=True)}, path)
    loaded, _ = load_conditional_flow(path)
    torch.testing.assert_close(loaded(z.float(), h.float())[0], m(z.float(), h.float())[0])


def test_windows_exclude_reset_gap_split_and_environment_changes():
    path = Path(__file__).resolve().parents[1] / "scripts/train_conditional_flow.py"
    spec = importlib.util.spec_from_file_location("train_prior", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ep = np.array([0] * 5 + [1] * 5)
    env = np.zeros(10)
    step = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
    sp = np.zeros(10)
    assert mod.contiguous_indices(ep, env, step, sp).tolist() == [
        [0, 1, 2, 3],
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [6, 7, 8, 9],
    ]
    step[3] = 9
    sp[8] = 1
    assert len(mod.contiguous_indices(ep, env, step, sp)) == 0


@pytest.mark.parametrize("dim", [16, 12])
def test_conditional_evaluation_uses_checkpoint_dimension(tmp_path, dim):
    pytest.importorskip("matplotlib")
    pytest.importorskip("scipy")
    torch.manual_seed(42)
    ae = ActionAutoencoder(torch.zeros(16), torch.ones(16), latent_dim=dim)
    ae_path = tmp_path / "ae.pt"
    torch.save({"latent_dim": dim, "model": ae.state_dict()}, ae_path)
    config = {"ae_path": str(ae_path), "ae_sha256": hashlib.sha256(ae_path.read_bytes()).hexdigest()}
    params = {"layers": 2, "hidden": 16}
    mean, std = torch.zeros(dim), torch.ones(dim)
    arch = {**params, "direct_history": True}
    model = ConditionalLatentFlow(mean, std, mean, std, **arch)
    torch.save(
        {"config": config, "model": model.state_dict(), "architecture": arch, "latent_dim": dim, "epoch": 1},
        tmp_path / "best.pt",
    )
    (tmp_path / "metrics.jsonl").write_text('{"epoch": 1, "train_nll": 1, "val_nll": 1}\n')

    # One trajectory per split, with exactly one 32-step test rollout.
    split = np.repeat(np.arange(3), 32)
    with torch.no_grad():
        z = ae.encode(torch.randn(3, 35, 16))
        windows = torch.stack([z[:, i : i + 4] for i in range(32)], dim=1).reshape(-1, 4, dim)
    for skill in ("gait", "climb", "jump"):
        np.savez(
            tmp_path / f"{skill}_windows.npz",
            windows=windows.numpy(),
            split=split,
            shard_id=split,
            target_step=np.tile(np.arange(3, 35), 3),
        )
    script = Path(__file__).resolve().parents[1] / "scripts/evaluate_conditional_flow.py"
    subprocess.run([sys.executable, str(script), "--run", str(tmp_path), "--device", "cpu"], check=True)
    output = tmp_path / "evaluation"
    report = json.loads((output / "report.json").read_text())
    assert report["latent_dim"] == dim
    assert np.isfinite(report["overall_test_nll"])
    with np.load(output / "gait_diagnostics.npz") as result:
        assert result["initial_history"].shape == (1, 3, dim)
        assert result["generated"].shape == (1, 32, dim)
