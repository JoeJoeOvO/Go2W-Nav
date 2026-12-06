import hashlib
import torch
from go2w_nav.terrain_free_loco.skills.jump.mdp.parkour_reference import (
    BANK_PATH,
    GOAL_GRID_BANK_PATH,
    ParkourReferenceBank,
    adaptive_flat_weights,
)


def test_goal_grid_identity_and_samples():
    assert (
        hashlib.sha256(BANK_PATH.read_bytes()).hexdigest()
        == "45b202e86d29022f312f8e911f108f11e7a716f7b35decbd5ba553fafd1966a5"
    )
    assert (
        hashlib.sha256(GOAL_GRID_BANK_PATH.read_bytes()).hexdigest()
        == "096cf1a0d110a09d903abcd1247154a95b63171ac510f1c7ff5643ea045c9c7d"
    )
    bank = ParkourReferenceBank(GOAL_GRID_BANK_PATH)
    assert len(bank.names) == 30
    assert bank.states["position"].shape == (30, 361, 3)
    assert torch.isfinite(bank.descriptors).all()


def test_adaptive_flat_weights_prioritise_failures_without_forgetting():
    bank = ParkourReferenceBank(GOAL_GRID_BANK_PATH)
    base = bank.flat_sampling_weights.clone()
    neutral = adaptive_flat_weights(base, torch.full((30,), 0.5), bank.is_flat, mix=0.5)
    assert torch.isclose(neutral.sum(), torch.tensor(1.0))
    assert (neutral[~bank.is_flat] == 0).all()
    ema = torch.ones(30)
    far = bank.is_flat & (bank.descriptors[:, 1] >= 0.7)
    ema[far] = 0.0
    w = adaptive_flat_weights(base, ema, bank.is_flat, mix=0.5, floor=0.05)
    assert torch.isclose(w.sum(), torch.tensor(1.0))
    assert (w[~bank.is_flat] == 0).all()
    # Failing dx=0.8 motions receive most of the replay; mastered ones keep a nonzero share.
    assert w[far].sum() > 0.6
    assert (w[bank.is_flat & ~far] > 0).all()
    assert torch.allclose(adaptive_flat_weights(base, ema, bank.is_flat, mix=0.0), base / base.sum())
