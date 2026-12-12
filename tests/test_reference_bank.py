import hashlib
import torch
from go2w_nav.terrain_free_loco.skills.jump.mdp.parkour_reference import (
    BANK_PATH,
    GOAL_GRID_BANK_PATH,
    ParkourReferenceBank,
    adaptive_flat_weights,
    environment_layout,
    terrain_mesh,
)


def test_goal_grid_identity_and_samples():
    assert (
        hashlib.sha256(BANK_PATH.read_bytes()).hexdigest()
        == "9ef63ba12bb958028aef05fd26bb87e901239ee7ba8d4660ce44d0683c032bc0"
    )
    assert (
        hashlib.sha256(GOAL_GRID_BANK_PATH.read_bytes()).hexdigest()
        == "595d9023d09a9ab00fe9fcfb2e6f1bf1f9a984e2d9a264555a2e43248d30a790"
    )
    bank = ParkourReferenceBank(GOAL_GRID_BANK_PATH)
    baseline = ParkourReferenceBank(BANK_PATH)
    assert len(baseline.names) == 3
    assert baseline.entries == bank.entries[:3]
    assert len(bank.names) == 26
    assert bank.states["position"].shape == (26, 361, 3)
    assert all(entry["replay"]["motion_mode"] == "parkour_leap" for entry in bank.entries)
    assert all(terrain_mesh(entry).bounds[1, 2] == 0 for entry in bank.entries)
    assert torch.isfinite(bank.descriptors).all()


def test_flat_jump_layout_and_resampling():
    bank = ParkourReferenceBank(GOAL_GRID_BANK_PATH)
    env_ids = torch.arange(4096)
    default_ids, _ = environment_layout(env_ids)
    assert set(default_ids.tolist()) == {0, 1, 2}
    ids, rolling = bank.layout(env_ids, locomotion_slots=3)
    assert torch.equal(rolling, env_ids % 10 >= 7)
    assert set(ids[~rolling].tolist()) == set(range(26))
    assert len(bank.motion_schedule) == 216
    counts = torch.bincount(ids[~rolling][:216])
    torch.testing.assert_close(counts / 216, bank.sampling_weights)
    sampled = bank.resample_flat_motions(ids, rolling)
    assert torch.equal(sampled[rolling], ids[rolling])
    assert bank.is_flat[sampled].all()
    times = bank.times[sampled, 1]
    assert torch.isfinite(bank.sample(sampled, times)["position"]).all()


def test_adaptive_flat_weights_prioritise_failures_without_forgetting():
    bank = ParkourReferenceBank(GOAL_GRID_BANK_PATH)
    base = bank.flat_sampling_weights.clone()
    neutral = adaptive_flat_weights(base, torch.full_like(base, 0.5), bank.is_flat, mix=0.5)
    assert torch.isclose(neutral.sum(), torch.tensor(1.0))
    assert (neutral > 0).all()
    ema = torch.ones_like(base)
    far = bank.is_flat & (bank.descriptors[:, 1] >= 0.7)
    ema[far] = 0.0
    w = adaptive_flat_weights(base, ema, bank.is_flat, mix=0.5, floor=0.05)
    assert torch.isclose(w.sum(), torch.tensor(1.0))
    # Failing dx=0.8 motions receive most of the replay; mastered ones keep a nonzero share.
    assert w[far].sum() > 0.6
    assert (w[bank.is_flat & ~far] > 0).all()
    assert torch.allclose(adaptive_flat_weights(base, ema, bank.is_flat, mix=0.0), base / base.sum())
