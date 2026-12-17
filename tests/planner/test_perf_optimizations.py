"""Tests for Warp voxelizer parity, Streaming OptionStream SMDP equivalence, and BF16/compile safety."""

from types import SimpleNamespace

import pytest
import torch

from go2w_nav.algorithms.common.smdp import option_advantage
from go2w_nav.algorithms.common.storage import PackedOccupancy
from go2w_nav.algorithms.common.stream import OptionStream, completed_option_advantage
from go2w_nav.algorithms.hybrid_ppo.optimizer import update
from go2w_nav.perception.config import LocalGridSpec
from go2w_nav.perception.occupancy import _points_to_occupied_grid_torch, points_to_occupied_grid
from go2w_nav.perception.sliding_window import SlidingWindowPointCloudGrid
from go2w_nav.planner.networks.actor_critic import NavigationActorCritic
from go2w_nav.planner.skill_interface.contracts import GAIT_PROPRIO_DIM


def test_warp_voxelizer_and_sliding_window_match_torch_reference_on_gpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = torch.device("cuda:0")
    torch.manual_seed(7)
    pts = torch.randn(8, 2048, 3, device=device) * 3.5
    pts[0, :10] = float("nan")
    pts[1, :10] = float("inf")
    valid = torch.rand(8, 2048, device=device) > 0.15
    spec = LocalGridSpec()

    fast = points_to_occupied_grid(pts, valid, spec)
    ref = _points_to_occupied_grid_torch(pts, valid, spec)
    assert torch.equal(fast, ref)

    # Verify fused world->local voxelizer inside SlidingWindowPointCloudGrid matches debug PyTorch path.
    grid_fast = SlidingWindowPointCloudGrid(4, device)
    grid_ref = SlidingWindowPointCloudGrid(4, device)
    pos = torch.randn(4, 3, device=device) * 0.5
    yaw = torch.linspace(-2.0, 2.0, 4, device=device)
    quat = torch.stack((torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)), dim=-1)
    starts, dirs = grid_fast.world_rays(pos, quat)
    dists = torch.empty((4, dirs.shape[1]), device=device).uniform_(0.5, 6.0)
    dists[:, :20] = float("nan")
    dists[:, 20:40] = float("inf")

    for step in range(3):
        pos = pos + torch.tensor([0.25, -0.05, 0.0], device=device)
        occ_fast = grid_fast.update(pos, quat, dists, dt=0.1, origin_w=starts[:, 0, :], dirs_w=dirs, store_debug_clouds=False)
        occ_ref = grid_ref.update(pos, quat, dists, dt=0.1, origin_w=starts[:, 0, :], dirs_w=dirs, store_debug_clouds=True)
        # Allow at most tiny boundary float differences (<0.05% voxels) from fused trig vs quat matmul;
        # typically 100% identical.
        diff = (occ_fast != occ_ref).sum().item()
        assert diff <= 2, f"step {step}: {diff} mismatched voxels"


def test_option_stream_matches_smdp_in_window_and_carries_across_iterations():
    torch.manual_seed(0)
    n, h = 2, 4
    gamma, lam = 0.9, 0.95
    occ_shape = LocalGridSpec().tensor_shape
    raw_occ = torch.randint(2, (n, *occ_shape), dtype=torch.uint8)
    frames0 = PackedOccupancy(h * n, raw_occ)
    packed0 = frames0.pack(raw_occ)

    def make_obs(busy_flags):
        proprio = torch.zeros(n, GAIT_PROPRIO_DIM)
        proprio[:, -1] = busy_flags.float()
        return {"proprio": proprio, "goal": torch.zeros(n, 3), "scan_delta": torch.zeros(n, 4)}

    def make_act(v_val, lp_val):
        return {
            "skill": torch.zeros(n, dtype=torch.long),
            "raw_command": torch.zeros(n, 12),
            "command_mask": torch.ones(n, 12, dtype=torch.bool),
            "log_prob": torch.full((n,), lp_val),
            "value": torch.full((n,), v_val),
        }

    # Iteration 0:
    # Env 0: 3-tick Jump (t=0,1,2) finishing at t=2 (not done), then 1-tick option at t=3 finishing at t=3.
    # Env 1: 1-tick at t=0, 1-tick at t=1 (done!), 2-tick Jump starting at t=2 still busy at end of iter 0!
    stream = OptionStream(make_obs(torch.zeros(n, dtype=torch.bool)), packed0, gamma=gamma, max_ticks=32)
    st0 = stream.allocate(h)
    size0 = 0
    allowed = torch.ones(n, 3, dtype=torch.bool)

    busy_seq = [
        torch.tensor([False, False]),
        torch.tensor([True, False]),
        torch.tensor([True, False]),
        torch.tensor([False, True]),
    ]
    next_dec_seq = [
        torch.tensor([False, True]),
        torch.tensor([False, True]),
        torch.tensor([True, False]),
        torch.tensor([True, False]),  # Env 1 stays busy into iter 1!
    ]
    done_seq = [
        torch.tensor([False, False]),
        torch.tensor([False, True]),
        torch.tensor([False, False]),
        torch.tensor([False, False]),
    ]
    rew_seq = [
        torch.tensor([1.0, 2.0]),
        torch.tensor([3.0, 4.0]),
        torch.tensor([5.0, 6.0]),
        torch.tensor([7.0, 8.0]),
    ]
    val_seq = [
        torch.tensor([0.5, 1.0]),
        torch.tensor([0.6, 1.5]),
        torch.tensor([0.7, 2.0]),
        torch.tensor([0.8, 2.5]),
    ]
    occ_at_t2_env1 = torch.randint(2, (1, *occ_shape), dtype=torch.uint8)

    for t in range(h):
        obs = make_obs(busy_seq[t])
        occ_cur = packed0.clone()
        if t == 2:
            occ_cur[1] = frames0.pack(occ_at_t2_env1)[0]
        stream.begin(obs, occ_cur, make_act(0.0, float(t)) | {"value": val_seq[t]}, allowed, version=0)
        size0 = stream.finish_tick(st0, frames0, size0, t, rew_seq[t], done_seq[t], next_dec_seq[t], version=0, horizon=h)

    last_val0 = torch.tensor([1.2, 3.0])
    next_vals0 = torch.stack(val_seq[1:] + [last_val0]).masked_fill(st0["done"], 0.0)
    adv0, ret0 = completed_option_advantage(
        st0["reward"], st0["value"], next_vals0, st0["done"], st0["valid"], st0["duration"], st0["policy_age"], gamma, lam
    )

    # Compare Env 0 (all options complete inside window) with smdp.option_advantage:
    ref_adv, ref_ret, ref_valid, ref_dur = option_advantage(
        torch.stack(rew_seq)[:, :1],
        torch.stack(val_seq)[:, :1],
        next_vals0[:, :1],
        torch.stack(done_seq)[:, :1],
        torch.stack([~b for b in busy_seq])[:, :1],
        torch.stack(next_dec_seq)[:, :1],
        gamma,
        lam,
    )
    assert ref_valid.flatten().tolist() == [True, False, False, True]
    assert st0["valid"][:, 0].tolist() == [False, False, True, True]
    # Env 0's t=0..2 option is stored at index 2 in streaming and index 0 in smdp; t=3 at index 3 in both.
    torch.testing.assert_close(adv0[2, 0], ref_adv[0, 0])
    torch.testing.assert_close(ret0[2, 0], ref_ret[0, 0])
    torch.testing.assert_close(adv0[3, 0], ref_adv[3, 0])
    torch.testing.assert_close(ret0[3, 0], ref_ret[3, 0])

    # Env 1 must still be active carrying its t=2 Jump (duration=2, total=6 + 0.9*8 = 13.2) into iter 1!
    assert stream.active.tolist() == [False, True]
    assert stream.duration[1].item() == 2

    # Iteration 1 (policy_version=1): Env 1's carried Jump finishes at t=1 (duration=4, age=1), followed by age=0 at t=2.
    frames1 = PackedOccupancy(h * n, raw_occ)
    st1 = stream.allocate(h)
    size1 = 0
    busy1 = [torch.tensor([False, True]), torch.tensor([False, True]), torch.tensor([False, False])]
    nxt1 = [torch.tensor([True, False]), torch.tensor([True, True]), torch.tensor([True, True])]
    done1 = [torch.zeros(n, dtype=torch.bool) for _ in range(3)]
    rew1 = [torch.tensor([1.0, 10.0]), torch.tensor([1.0, 20.0]), torch.tensor([1.0, 30.0])]
    val1 = [torch.tensor([0.0, 9.0]), torch.tensor([0.0, 9.0]), torch.tensor([0.0, 5.0])]
    for t in range(3):
        stream.begin(make_obs(busy1[t]), packed0, make_act(0.0, 10.0 + t) | {"value": val1[t]}, allowed, version=1)
        size1 = stream.finish_tick(st1, frames1, size1, t, rew1[t], done1[t], nxt1[t], version=1, horizon=3)

    # Check carried option landed at t=1 for Env 1 with exact OCC from iter 0 t=2, log_prob=2.0, value=2.0, age=1!
    assert st1["valid"][1, 1].item() is True
    assert st1["duration"][1, 1].item() == 4
    assert st1["policy_age"][1, 1].item() == 1
    assert st1["log_prob"][1, 1].item() == pytest.approx(2.0)
    assert st1["value"][1, 1].item() == pytest.approx(2.0)
    expected_r = 6.0 + gamma * 8.0 + (gamma**2) * 10.0 + (gamma**3) * 20.0
    assert st1["reward"][1, 1].item() == pytest.approx(expected_r)
    assert torch.equal(frames1.read(st1["occ_id"][1, 1:2]), occ_at_t2_env1)

    # Check GAE trace does NOT propagate from age=0 (t=2) into age=1 (t=1):
    next_vals1 = torch.stack([val1[1], val1[2], torch.tensor([0.0, 0.0])])
    adv1, _ = completed_option_advantage(
        st1["reward"][:3], st1["value"][:3], next_vals1, st1["done"][:3], st1["valid"][:3],
        st1["duration"][:3], st1["policy_age"][:3], gamma, lam,
    )
    expected_delta_carried = expected_r + (gamma**4) * val1[2][1].item() - 2.0
    assert adv1[1, 1].item() == pytest.approx(expected_delta_carried)


def test_bf16_compile_preserves_state_dict_and_updates_cleanly_on_gpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = torch.device("cuda:0")
    torch.manual_seed(42)
    model = NavigationActorCritic(4, False).to(device)
    keys_before = list(model.state_dict().keys())
    model.occ_encoder.compile(dynamic=True)
    assert list(model.state_dict().keys()) == keys_before

    n = 16
    raw_occ = torch.randint(2, (n, *LocalGridSpec().tensor_shape), dtype=torch.uint8, device=device)
    frames = PackedOccupancy(n, raw_occ)
    frames.write(0, raw_occ)
    obs = {
        "proprio": torch.zeros(n, GAIT_PROPRIO_DIM, device=device),
        "goal": torch.randn(n, 3, device=device),
        "scan_delta": torch.randn(n, 4, device=device),
        "occ": raw_occ,
    }
    allowed = torch.ones(n, 3, dtype=torch.bool, device=device)
    with torch.no_grad():
        act = model.sample(obs, allowed)
    data = {
        "proprio": obs["proprio"],
        "goal": obs["goal"],
        "scan_delta": obs["scan_delta"],
        "occ_id": torch.arange(n, device=device),
        "allowed": allowed,
        "skill": act["skill"],
        "raw_command": act["raw_command"],
        "command_mask": act["command_mask"],
        "log_prob": act["log_prob"].detach(),
        "value": act["value"].detach(),
        "adv": torch.randn(n, device=device),
        "returns": torch.randn(n, device=device),
    }
    opt = torch.optim.Adam(model.parameters(), lr=3e-4, fused=True)
    args = SimpleNamespace(
        batch_size=8,
        epochs=1,
        target_kl=0.5,
        skill_entropy=0.005,
        command_entropy=0.005,
        mode_entropy=0.005,
        amp_bf16=True,
    )
    out = update(model, frames, args, data, opt)
    assert out["updates"] == 2 and all(torch.isfinite(torch.tensor(v)) for k, v in out.items() if k != "early_stop")
