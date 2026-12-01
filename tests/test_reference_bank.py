import hashlib
import torch
from go2w_nav.terrain_free_loco.skills.jump.mdp.parkour_reference import (
    BANK_PATH,
    GOAL_GRID_BANK_PATH,
    ParkourReferenceBank,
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
