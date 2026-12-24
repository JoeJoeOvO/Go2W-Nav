from types import SimpleNamespace

import pytest
import torch

from go2w_nav.algorithms.common.smdp import option_advantage
from go2w_nav.perception.latency import VisionLatencyQueue
from go2w_nav.perception.sliding_window import SlidingWindowPointCloudGrid
from go2w_nav.planner.networks.actor_critic import NavigationActorCritic
from go2w_nav.planner.skill_interface.contracts import (
    GAIT_PROPRIO_DIM,
    GAIT_REMAINING_INDEX,
    command_tensors,
    decode_command,
)
from go2w_nav.planner.skill_interface.executor import FrozenSkills
from go2w_nav.planner.skill_interface.gait import gait_clocks
from go2w_nav.planner.skill_interface.jump import load_goals
from go2w_nav.planner.skill_interface.loader import load_frozen_policy
from go2w_nav.planner.skill_interface.observations import actor_observation


def test_pointcloud_reset_clears_selected_environment_history():
    grid = SlidingWindowPointCloudGrid(2, "cpu")
    grid.kf_valid[:] = True
    grid.sim_time[:] = 10
    grid.reset(torch.tensor([1]))
    assert grid.kf_valid[0].all()
    assert not grid.kf_valid[1].any()
    assert grid.sim_time[1] == 0


def test_uneven_partition_and_terrain_balance():
    from go2w_nav.algorithms.common.distributed import partition

    parts = [partition(8096, 3, rank) for rank in range(3)]
    assert parts == [(2699, 0), (2699, 2699), (2698, 5398)]
    ids = torch.cat([torch.arange(offset, offset + n) for n, offset in parts])
    assert torch.equal(ids, torch.arange(8096))
    counts = torch.bincount(ids % 9)
    assert counts.max() - counts.min() == 1


def test_bev_encoder_cached_coords_keep_state_dict_keys_and_match_reference():
    from go2w_nav.perception.encoder import Mid360BevEncoder
    from go2w_nav.perception.occupancy import stack_bev_with_coords

    enc = Mid360BevEncoder().eval()
    assert "_coords" not in enc.state_dict()
    occ = torch.randint(2, (3, 2, 18, 32, 48), dtype=torch.uint8)
    with torch.no_grad():
        fast = enc(occ)
        ref = enc.net(stack_bev_with_coords(occ, include_coords=True))
    assert torch.allclose(fast, ref, atol=1e-6)


def test_warp_carve_matches_torch_reference_on_gpu():
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    try:
        import warp as wp

        wp.init()
    except (ImportError, RuntimeError):
        pytest.skip("Warp unavailable")
    from go2w_nav.perception.mid360 import mid360_rays_in_base
    from go2w_nav.perception.occupancy import (
        _carve_known_from_rays_torch,
        carve_known_from_rays,
    )

    device = "cuda:0"
    pos_b, dirs_b, occ_mask = mid360_rays_in_base(device=device)
    n = 16
    origins = pos_b.unsqueeze(0).expand(n, -1).contiguous()
    dirs = dirs_b.unsqueeze(0).expand(n, -1, -1).contiguous()
    torch.manual_seed(123)
    dists = torch.empty((n, dirs.shape[1]), device=device).uniform_(0.2, 9.0)
    dists[dists > 7.5] = float("inf")
    dists[:, occ_mask] = float("nan")
    dists[0, :10] = 0.0

    fast = carve_known_from_rays(origins, dirs, dists)
    ref = _carve_known_from_rays_torch(origins, dirs, dists)
    assert torch.equal(fast, ref)


def test_busy_jump_return_and_terminal_reset():
    r = torch.tensor([[1.0], [2.0], [3.0], [10.0], [1.0]])
    v = torch.zeros_like(r)
    decision = torch.tensor([[1], [0], [0], [1], [1]], dtype=torch.bool)
    end = torch.tensor([[0], [0], [1], [0], [0]], dtype=torch.bool)
    nxt = torch.tensor([[0], [0], [1], [1], [0]], dtype=torch.bool)
    bootstrap = torch.full_like(r, 2.0)
    adv, _, mask, tau = option_advantage(r, v, bootstrap, end, decision, nxt, 0.5, 0.95)
    assert mask.flatten().tolist() == [True, False, False, True, False]
    assert tau[0] == 3 and adv[0] == pytest.approx(2.75)
    assert adv[3] == 11


def test_planner_proprio_without_base_linear_velocity():
    # The robot provides no root_lin_vel_b field for this observation.
    data = SimpleNamespace(
        root_ang_vel_b=torch.tensor([[1., 2., 3.]]),
        projected_gravity_b=torch.tensor([[0., 0., -1.]]),
        joint_pos=torch.zeros(1, 16),
        default_joint_pos=torch.zeros(1, 16),
        joint_vel=torch.ones(1, 16),
        default_joint_vel=torch.zeros(1, 16),
    )
    skills = SimpleNamespace(
        robot=SimpleNamespace(data=data),
        env=SimpleNamespace(step_dt=0.02),
        legs=list(range(12)),
        joints=list(range(16)),
        command=torch.zeros(1, 12),
        previous=torch.zeros(1, 16),
        skill=torch.zeros(1, dtype=torch.long),
        timer=torch.zeros(1),
        jump_duration_steps=75,
        phase=torch.zeros(1),
        gait_remaining=torch.tensor([0.25]),
        busy=torch.tensor([False]),
    )
    obs = FrozenSkills.proprio(skills)
    assert obs.shape == (1, 67)
    torch.testing.assert_close(obs[:, :3], data.root_ang_vel_b * 0.2)
    torch.testing.assert_close(obs[:, 3:6], data.projected_gravity_b)
    torch.testing.assert_close(obs[:, 18:34], data.joint_vel * 0.05)
    torch.testing.assert_close(obs[:, GAIT_REMAINING_INDEX], skills.gait_remaining)
    torch.testing.assert_close(obs[:, -1], skills.busy.float())


@pytest.mark.parametrize("delta", [0, 4])
def test_hybrid_masks_and_exact_ppo_replay(delta):
    torch.manual_seed(16)
    net = NavigationActorCritic(delta)
    obs = {
        "proprio": torch.zeros(5, GAIT_PROPRIO_DIM),
        "goal": torch.randn(5, 3),
        "scan_delta": torch.randn(5, 4),
        "occ": torch.zeros(5, 2, 18, 32, 48, dtype=torch.uint8),
    }
    obs["proprio"][0, GAIT_REMAINING_INDEX] = 0.2
    obs["proprio"][3, -1] = 1
    assert net.skill_head.out_features == 2
    assert [m.out_features for m in net.cmd_heads] == [12, 3]
    assert [s.numel() for s in net.log_std] == [12, 3]
    allowed = torch.eye(2, dtype=torch.bool)[[0, 1, 1, 1, 0]]
    act = net.sample(obs, allowed)
    mask = act["command_mask"]
    assert mask.sum(-1).tolist()[:4] == [6, 2, 2, 0]
    assert mask[0, 10:].all() and not mask[1, 1]
    raw = act["raw_command"].clone()
    raw[~mask] += 10
    prob, value, entropy = net.evaluate(
        obs, act["skill"], raw, allowed, command_mask=mask, return_entropy_components=True
    )
    torch.testing.assert_close(prob, act["log_prob"])
    assert entropy["skill"].eq(0).all() and entropy["command"][3] == 0
    (prob.mean() + value.mean()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())


@pytest.mark.parametrize("i,n", [(0, 66), (1, 53), (2, 57)])
def test_real_actor_contract(i, n):
    model = load_frozen_policy(i, "cpu")
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    obs = actor_observation(i, *[torch.zeros(3, k) for k in (3, 3, 12, 16, 16, (12, 3, 7)[i], 4)])
    assert obs.shape == (3, n)
    out = model(obs)
    assert out.shape == (3, 16) and torch.isfinite(out).all()


def test_templates_body_commands_and_training_bank():
    u = torch.zeros(3, 12)
    u[0, 8] = 1
    u[1, 5] = 1
    u[2, 7] = 1
    u[:, 10:] = 1
    g = decode_command(0, u)
    assert g.shape == (3, 12) and g[0, 9] == 0 and g[0, 8] == 1
    assert g[1, 5] > 0.49 and g[2, 7] > 0.49
    torch.testing.assert_close(g[:, 10:], torch.full((3, 2), torch.pi / 9))
    assert gait_clocks(torch.ones(3) * 0.25, g)[0].eq(0).all()
    assert decode_command(1, u)[:, 1].eq(0).all()
    u[:, 0] = torch.tensor([-1.0, 0.0, 1.0])
    u[:, 1] = u[:, 0]
    new = command_tensors(u)
    assert "jump_goals" not in new
    gait = decode_command(0, u)
    torch.testing.assert_close(gait[:, :2], u[:, :2] * torch.tensor([1.5, 1.0]))
    torch.testing.assert_close(decode_command(0, u, tensors=new), gait)
    u[:, :3] = torch.tensor([[-1., -1., -1.], [0.2, 0.4, 0.3], [1., 1., 1.]])
    with pytest.raises(ValueError, match="Unknown skill"):
        decode_command(2, u[:, :3], tensors=new)
    archive = command_tensors(u, archive_jump=True)
    j = decode_command(2, u[:, :3], tensors=archive)
    torch.testing.assert_close(j, torch.tensor([[.15, .4, -.15], [.21, .68, .045], [.25, .8, .15]]))
    torch.testing.assert_close(decode_command(2, u, tensors=archive), j)
    old = command_tensors(u, legacy=True)
    torch.testing.assert_close(decode_command(0, u, tensors=old)[:, :2], u[:, :2] * torch.tensor([1., .5]))
    projected = decode_command(2, u, tensors=old)
    assert (torch.cdist(projected[:, 1:], torch.tensor(load_goals())).amin(1) < 1e-3).all()


def test_replay_switch_rebuilds_speed_limits_and_preserves_probe_speed():
    from go2w_nav.tasks.evaluation.probes import probe

    skills = FrozenSkills.__new__(FrozenSkills)
    skills.legacy = skills.archive_jump = False
    skills.command = torch.zeros(1, 12)
    allowed = torch.ones(1, 2, dtype=torch.bool)
    for limit in (1.5, 2.0, 1.5):
        skills.set_gait_vx_max(limit)
        u = torch.zeros(3, 12)
        u[:, 0] = torch.tensor([-1.1, 0.5, 1.1])
        decoded = decode_command(0, u, tensors=skills._command_tensors)
        torch.testing.assert_close(decoded[:, 0], torch.tensor([-limit, limit / 2, limit]))
        _, cmd = probe("rolling", allowed, gait_vx_max=limit)
        assert decode_command(0, cmd, tensors=skills._command_tensors)[0, 0].item() == pytest.approx(0.75)


def test_climb_forward_range_and_unchanged_lateral_and_yaw_commands():
    u = torch.tensor([[-2., .5, -1.], [0., -.2, 0.], [2., .1, 1.]])
    cmd = decode_command(1, u)
    torch.testing.assert_close(cmd[:, 0], torch.tensor([.5, 1., 1.5]))
    torch.testing.assert_close(cmd[:, 1], torch.zeros(3))
    torch.testing.assert_close(cmd[:, 2], torch.tensor([-torch.pi, 0., torch.pi]))
    torch.testing.assert_close(decode_command(1, u, tensors=command_tensors(u)), cmd)
    old = decode_command(1, u, climb_vx_max=1.0)
    torch.testing.assert_close(old[:, 0], torch.tensor([.5, .75, 1.]))


def test_bound_probe_is_gait_and_jump_is_not_a_planner_command():
    from go2w_nav.tasks.evaluation.probes import probe

    allowed = torch.ones(1, 2, dtype=torch.bool)
    with pytest.raises(ValueError):
        probe("jump", allowed)
    skill, u = probe("bound", allowed)
    assert skill.item() == 0
    gait = decode_command(0, u, tensors=command_tensors(u))
    torch.testing.assert_close(gait[:, 0], torch.tensor([0.75]))
    assert gait[0, 7] > gait[0, 5] and gait[0, 8] == 0.5


@pytest.mark.parametrize("archive", [False, True])
def test_climb_handoff_in_batched_selection(archive):
    # Fast Gait, reverse Gait, reset, continuing Climb and Climb -> Gait.
    n = 5
    skills = FrozenSkills.__new__(FrozenSkills)
    skills.archive_jump = archive
    skills.models = [None] * (3 if archive else 2)
    skills.legacy = skills.categorical_gait = False
    skills.climb_vx_max, skills.rolling_hold = 1.5, 0.4
    skills.env = SimpleNamespace(num_envs=n, device="cpu")
    if archive:
        skills.robot = SimpleNamespace(data=SimpleNamespace(root_lin_vel_b=torch.full((n, 3), 0.25)))
    skills._allowed = None
    skills.skill = torch.tensor([0, 0, 0, 1, 1])
    skills.command = torch.zeros(n, 12)
    skills.command[:, 0] = torch.tensor([2., -2., 0., 1.2, 1.])
    skills.vx_slew = torch.tensor([0.1, 0.3, 0., 0.56, 1.4])
    skills._command_tensors = command_tensors(skills.command, archive_jump=archive)
    skills.gait_remaining, skills.phase = torch.zeros(n), torch.zeros(n)
    for key in ("locked", "jump_completed", "jump_failed"):
        setattr(skills, key, torch.zeros(n, dtype=torch.bool))

    skills.select(torch.tensor([1, 1, 1, 1, 0]), torch.zeros(n, 12))
    start = [0.25] * 3 if archive else [1.5, -1., 0.]
    torch.testing.assert_close(skills.vx_slew[:4], torch.tensor([*start, 0.56]))
    torch.testing.assert_close(skills.command[:, 0], torch.tensor([1., 1., 1., 1., 0.]))


def test_jump_inherits_delivered_vx_and_holds_active_command():
    # Previous commands: fast Gait, reverse, reset, ramping Climb, consecutive Jump.
    n = 5
    skills = FrozenSkills.__new__(FrozenSkills)
    skills.archive_jump = True
    skills.models = [None] * 3
    skills.legacy = False
    skills.climb_vx_max = 1.5
    skills.env = SimpleNamespace(num_envs=n, device="cpu", step_dt=0.02)
    skills.robot = SimpleNamespace(data=SimpleNamespace(
        root_pos_w=torch.zeros(n, 3), root_quat_w=torch.tensor([[1., 0., 0., 0.]]).repeat(n, 1)
    ))
    skills._allowed = None
    skills._gait_scales = None
    skills.skill = torch.tensor([0, 0, 0, 1, 2])
    skills.command = torch.zeros(n, 12)
    skills.command[:, 0] = torch.tensor([2., -1., 0., 1., 1.4])
    skills.vx_slew = torch.tensor([0.1, 0.3, 0., 0.56, 1.4])
    skills._command_tensors = command_tensors(skills.command, archive_jump=True)
    skills.jump_steps = torch.zeros(n, dtype=torch.long)
    skills.jump_duration_steps = 75
    skills.jump_heading = torch.zeros(n, 4)
    for key in ("gait_remaining", "timer", "air_time", "start_z", "peak", "stable_time"):
        setattr(skills, key, torch.zeros(n))
    for key in ("locked", "launch_seen", "air_seen", "touchdown_seen", "jump_completed", "jump_failed"):
        setattr(skills, key, torch.zeros(n, dtype=torch.bool))

    jump = torch.full((n,), 2)
    skills.select(jump, torch.zeros(n, 3))
    expected = torch.tensor([[0., 0., 0., 1., 0.2, 0.6, 0.]]).repeat(n, 1)
    expected[:, 0] = torch.tensor([2., 0.2, 0.2, 0.56, 1.4])
    for step in (0, 5, 74):
        skills.jump_steps.fill_(step)
        if step == 5:
            skills.select(jump, torch.ones(n, 3))  # Locked dispatch must ignore new parameters.
        ids, obs = skills.observations(2, (torch.zeros(n, 6), torch.zeros(n, 44)))
        assert obs.shape == (n, 57)
        torch.testing.assert_close(obs[:, 6:13], expected[ids])
        torch.testing.assert_close(skills.command[:, 0], expected[:, 0])


def test_jump_entry_only_respects_ongoing_skill_locks():
    data = SimpleNamespace(
        root_lin_vel_b=torch.zeros(5, 3),
        root_lin_vel_w=torch.zeros(5, 3),
        root_pos_w=torch.zeros(5, 3),
        body_pos_w=torch.zeros(5, 4, 3),
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).expand(5, -1),
    )
    data.root_pos_w[:, 2] = 0.34
    data.root_lin_vel_b[:, 0] = torch.tensor([-0.5, 0.0, 3.0, 0.5, 0.5])
    data.root_lin_vel_w[3, 2] = 0.25
    skills = SimpleNamespace(
        legacy=False,
        archive_jump=True, models=[None] * 3,
        env=SimpleNamespace(num_envs=5, device="cpu"),
        robot=SimpleNamespace(data=data),
        feet=list(range(4)),
        contacts=lambda: torch.ones(5, 4, dtype=torch.bool),
        busy=torch.zeros(5, dtype=torch.bool),
        gait_remaining=torch.tensor([0.0, 0.0, 0.0, 0.0, 0.4]),
        _allowed=None,
    )
    assert FrozenSkills.allowed(skills)[:, 2].tolist() == [True, True, True, True, False]
    skills.legacy = True
    skills._allowed = None
    assert not FrozenSkills.allowed(skills)[:, 2].any()


@pytest.mark.parametrize("takeoff, landing, release", [(10, 25, 40), (23, 40, 55), (32, 48, 65), (40, 61, 75)])
def test_jump_timeout_and_landing_release_at_planner_boundaries(takeoff, landing, release):
    # Three simultaneous commands: no flight, valid landing, no touchdown.
    data = SimpleNamespace(
        root_pos_w=torch.zeros(3, 3),
        root_lin_vel_w=torch.zeros(3, 3),
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).expand(3, -1),
    )
    contacts = torch.ones(3, 4, dtype=torch.bool)
    skills = SimpleNamespace(
        archive_jump=True, legacy=False, robot=SimpleNamespace(data=data), env=SimpleNamespace(step_dt=0.02),
        command=torch.zeros(3, 12), skill=torch.full((3,), 2), contacts=lambda: contacts,
        jump_steps=torch.zeros(3, dtype=torch.long), jump_duration_steps=75,
        locked=torch.ones(3, dtype=torch.bool),
    )
    for key in ("phase", "gait_remaining", "timer", "air_time", "start_z", "peak", "stable_time"):
        setattr(skills, key, torch.zeros(3))
    for key in ("launch_seen", "air_seen", "touchdown_seen", "jump_completed", "jump_failed"):
        setattr(skills, key, torch.zeros(3, dtype=torch.bool))
    for step in range(1, 76):
        if step == takeoff:
            contacts[1:] = False
            data.root_pos_w[1:, 2] = 0.10
            data.root_lin_vel_w[1:, 2] = 0.5
        if step == landing:
            contacts[1] = True
            data.root_lin_vel_w[1, 2] = 0
        FrozenSkills.after_step(skills)
        if step == 25 and takeoff == 23:
            # Already rising at 0.46 s, still short of the 80 ms flight criterion at 0.50 s.
            assert skills.launch_seen[1] and not skills.air_seen[1]
        assert skills.locked.tolist() == [step < 75, step < release, step < 75]
        if step < 75:
            assert not skills.jump_failed.any()
    assert skills.jump_failed.tolist() == [True, False, True]
    assert skills.jump_completed.tolist() == [False, True, False]
    assert skills.timer.eq(0).all()


def test_pose_cannot_arrive_before_its_frame_or_cross_reset():
    q = VisionLatencyQueue(2, (1, 1, 1, 1), "cpu", 2, 2, track_pose=True)
    ids = torch.arange(2)
    stamp = torch.zeros(2, dtype=torch.long)
    quat = torch.tensor([[1.0, 0, 0, 0]]).repeat(2, 1)
    pos = torch.zeros(2, 3)
    grid = torch.zeros(2, 1, 1, 1, 1, dtype=torch.uint8)
    q.push(ids, grid, stamp, pos_w=pos, quat_w=quat, immediate=True)
    q.push(ids, grid + 1, stamp + 5, pos_w=pos + 1, quat_w=quat)
    q.reset(ids[:1])
    assert not q.flush(stamp + 6).any() and q.scan_pos_w.eq(0).all()
    assert q.flush(stamp + 7).tolist() == [False, True]
    assert q.scan_pos_w[1].eq(1).all() and q.occ[1].eq(1).all()


def test_categorical_gait_free_rolling_and_locked_density():
    net = NavigationActorCritic(categorical_gait=True)
    with torch.no_grad():
        net.mode_head.weight.zero_()
        net.mode_head.bias.copy_(torch.tensor([1.0, 0, 0]))
    obs = {
        "proprio": torch.zeros(2, GAIT_PROPRIO_DIM),
        "goal": torch.zeros(2, 3),
        "scan_delta": torch.zeros(2, 4),
        "occ": torch.zeros(2, 2, 18, 32, 48, dtype=torch.uint8),
    }
    obs["proprio"][1, GAIT_REMAINING_INDEX] = 0.5
    allowed = torch.tensor([[True, False]]).expand(2, -1)
    act = net.sample(obs, allowed, deterministic=True)
    assert act["command_mask"].sum(-1).tolist() == [6, 6]
    old = act["log_prob"].detach()
    prob, _ = net.evaluate(obs, act["skill"], act["raw_command"], allowed)
    torch.testing.assert_close(prob, old)
    with torch.no_grad():
        net.mode_head.bias.fill_(0.0)
    new, _, ent = net.evaluate(obs, act["skill"], act["raw_command"], allowed, return_entropy_components=True)
    assert new[0] < old[0] and new[1] == old[1]
    assert ent["mode"][0] > 0 and ent["mode"][1] == 0


def test_smdp_interval_reward_and_bootstrap():
    rewards = torch.tensor([[1.0], [2.0], [3.0]])
    decisions = torch.tensor([[True], [False], [False]])
    nxt = torch.tensor([[False], [False], [True]])
    v = torch.zeros_like(rewards)
    transitions = torch.empty_like(v)
    _, returns, valid, duration = option_advantage(
        rewards, v, v + 4, decisions & False, decisions, nxt, 0.5, 0.9, transitions=transitions
    )
    assert valid.sum() == 1 and duration[0] == 3
    assert transitions[0] == 2.75 and returns[0] == 3.25


def test_gait3_4skill_actor_contract_and_executor_handoffs():
    from go2w_nav.planner.skill_interface.gait3 import (
        GAIT3_ACTOR_OBS_DIMS,
        GAIT3_PROPRIO_DIM,
        GAIT3_REMAINING_INDEX,
        bound_clocks,
        decode_gait3_command,
        pack_gait3_actor_observation,
        trot_clocks,
    )

    # 1. Verify all 4 real frozen checkpoints load with SHA-256 verification and finite outputs
    prefix, suffix = torch.zeros(3, 6), torch.zeros(3, 44)
    for idx, dim in enumerate(GAIT3_ACTOR_OBS_DIMS):
        model = load_frozen_policy(idx, "cpu", skill_set="gait3")
        assert not model.training and not any(p.requires_grad for p in model.parameters())
        cmd = decode_gait3_command(idx, torch.zeros(3, 6))
        clk = trot_clocks(torch.zeros(3), cmd) if idx == 1 else (bound_clocks(torch.zeros(3)) if idx == 2 else None)
        obs = pack_gait3_actor_observation(idx, prefix, suffix, cmd, clk)
        assert obs.shape == (3, dim)
        out = model(obs)
        assert out.shape == (3, 16) and torch.isfinite(out).all()

    # 2. Verify 4-skill HybridDistribution masks, exact PPO replay, and entropy masking
    torch.manual_seed(29)
    net = NavigationActorCritic(4, skill_set="gait3")
    obs_p = {
        "proprio": torch.zeros(4, GAIT3_PROPRIO_DIM),
        "goal": torch.randn(4, 3),
        "scan_delta": torch.randn(4, 4),
        "occ": torch.zeros(4, 2, 18, 32, 48, dtype=torch.uint8),
    }
    obs_p["proprio"][1, GAIT3_REMAINING_INDEX] = 0.25  # Trot holding [3:6]
    obs_p["proprio"][2, GAIT3_REMAINING_INDEX] = 0.25  # Bound holding [3:6]
    allowed = torch.eye(4, dtype=torch.bool)
    act = net.sample(obs_p, allowed)
    mask = act["command_mask"]
    assert mask.sum(-1).tolist() == [6, 3, 3, 2]
    assert not mask[3, 1]  # Climb vy masked out at index 3
    raw = act["raw_command"].clone()
    raw[~mask] += 7.5
    prob, val, ent = net.evaluate(obs_p, act["skill"], raw, allowed, command_mask=mask, return_entropy_components=True)
    torch.testing.assert_close(prob, act["log_prob"])
    (prob.mean() + val.mean() + ent["command"].mean()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())

    # 3. Verify 4-skill FrozenSkills proprio(65D), Trot<->Bound mid-step guard, and Climb speed slew inheritance
    n = 4
    data = SimpleNamespace(
        root_ang_vel_b=torch.zeros(n, 3),
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).expand(n, -1),
        joint_pos=torch.zeros(n, 16),
        default_joint_pos=torch.zeros(n, 16),
        joint_vel=torch.zeros(n, 16),
        default_joint_vel=torch.zeros(n, 16),
        root_lin_vel_b=torch.zeros(n, 3),
    )
    sk_exec = FrozenSkills.__new__(FrozenSkills)
    sk_exec.skill_set = "gait3"
    sk_exec.legacy = False
    sk_exec.disable_climb = False
    sk_exec.rolling_hold = 0.4
    sk_exec.env = SimpleNamespace(num_envs=n, device="cpu", step_dt=0.02)
    sk_exec.robot = SimpleNamespace(data=data)
    sk_exec.legs = list(range(12))
    sk_exec.joints = list(range(16))
    sk_exec.phase = torch.full((n,), 0.37)
    sk_exec.gait_remaining = torch.zeros(n)
    sk_exec.skill = torch.zeros(n, dtype=torch.long)
    sk_exec.command = torch.zeros(n, 12)
    sk_exec.previous = torch.zeros(n, 16)
    sk_exec.locked = torch.zeros(n, dtype=torch.bool)
    sk_exec.jump_completed = torch.zeros(n, dtype=torch.bool)
    sk_exec.jump_failed = torch.zeros(n, dtype=torch.bool)
    sk_exec.vx_slew = torch.zeros(n)
    sk_exec._groups = None
    sk_exec._allowed = None

    # Enter Rolling(0), Trot(1), Bound(2), Climb(3)
    sk_exec.command[:, 0] = 1.4
    sk_exec.select(torch.tensor([0, 1, 2, 3]), torch.zeros(n, 6))
    assert sk_exec.phase[1].item() == 0.0 and sk_exec.phase[2].item() == 0.0
    assert sk_exec.vx_slew[3].item() == pytest.approx(1.4)
    assert sk_exec.gait_remaining.tolist() == pytest.approx([0.4, 1.0, 1.0, 0.4])
    all_mid = sk_exec.allowed()
    # Full-cycle / dwell lock: each active skill locks out all other skills until its cycle/dwell completes!
    assert torch.equal(all_mid, torch.eye(4, dtype=torch.bool))
    prop65 = sk_exec.proprio()
    assert prop65.shape == (n, GAIT3_PROPRIO_DIM)
    torch.testing.assert_close(prop65[:, GAIT3_REMAINING_INDEX], sk_exec.gait_remaining)
