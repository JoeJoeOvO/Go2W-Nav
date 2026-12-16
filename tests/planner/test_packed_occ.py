from types import SimpleNamespace

import pytest
import torch

from go2w_nav.algorithms.common.storage import ObservationStore, PackedOccupancy
from go2w_nav.perception.config import LocalGridSpec


@pytest.mark.parametrize("device,cpu", [("cpu", False), ("cuda", False), ("cuda", True)])
def test_packed_occ_minibatch(device, cpu):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    obs = torch.randint(2, (7, *LocalGridSpec().tensor_shape), dtype=torch.uint8, device=device)
    obs[0].zero_()
    obs[1].fill_(1)
    shifts = torch.arange(8, device=device)
    obs[2].flatten()[:2048] = ((torch.arange(256, device=device)[:, None] >> shifts) & 1).flatten()
    frames = PackedOccupancy(len(obs), obs, cpu=cpu)
    frames.write(0, obs[:3])
    frames.write(3, obs[3:])
    assert frames.buffer.nbytes * 8 == obs.nbytes
    assert frames.buffer.is_cuda == (device == "cuda" and not cpu)
    assert frames.buffer[2].flatten()[:256].tolist() == list(range(256))
    ids = torch.tensor([6, 1, 0, 2, 4, 2, 3, 5], device=device)
    torch.testing.assert_close(frames.read(ids), obs[ids], atol=0, rtol=0)


def test_packed_occ_reuses_delayed_frames_and_excludes_lookahead():
    occ = torch.randint(2, (4, *LocalGridSpec().tensor_shape), dtype=torch.uint8)
    first = occ.clone()
    env = SimpleNamespace(
        ids=torch.arange(4), device="cpu", scan_version=torch.zeros(4, dtype=torch.long),
        config=SimpleNamespace(sensor_batch_size=2), observe=lambda: {"occ": occ},
    )
    model = SimpleNamespace(encode_occ=lambda x: torch.zeros(len(x), 128), forward_from_vis=lambda *_: None)
    store = ObservationStore(env, model, SimpleNamespace(horizon=2, cpu_occ=False))
    store.predict(True)
    old_ids = store.indices.clone()
    env.scan_version[1::2] += 1
    occ[1::2] = 1 - occ[1::2]
    store.predict(True)
    assert store.indices.tolist() == [0, 4, 2, 5]
    assert torch.equal(store.frames.read(old_ids), first)
    assert torch.equal(store.frames.read(store.indices), occ)
    env.scan_version += 1
    store.predict(False)
    assert store.size == 6
