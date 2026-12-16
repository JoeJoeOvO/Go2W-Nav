"""Unit tests for calibrated Mid-360 point-cloud DR, dropout NaN safety, and VisionLatencyQueue."""
from __future__ import annotations

import math

import pytest
import torch

from go2w_nav.perception.latency import VisionLatencyQueue, resolve_vision_delay_steps
from go2w_nav.perception.randomization import PointCloudDRSpec
from go2w_nav.perception.sliding_window import SlidingWindowPointCloudGrid
from go2w_nav.planner.config import PlannerConfig


def test_calibrated_mid360_dr_and_nan_dropout():
    dr_default = PointCloudDRSpec(enabled=True)
    assert abs(dr_default.range_noise_std_m - 0.010) < 1e-8
    assert dr_default.range_noise_std_range == (0.005, 0.015)
    assert abs(dr_default.extrinsic_rot_std_rad - math.radians(2.0)) < 1e-8
    assert abs(dr_default.odom_pos_drift_std_m - 0.010) < 1e-8
    assert abs(dr_default.odom_yaw_drift_std_rad - math.radians(1.8)) < 1e-8
    assert dr_default.vision_delay_steps == (1, 2)

    assert resolve_vision_delay_steps(PointCloudDRSpec(enabled=False)) == (0, 0)
    assert resolve_vision_delay_steps(dr_default) == (1, 2)
    assert resolve_vision_delay_steps(dr_default, 3, 4) == (3, 4)
    with pytest.raises(ValueError):
        resolve_vision_delay_steps(dr_default, 2, 1)

    # 100% dropout must mark rays NaN and never carve free space
    torch.manual_seed(11)
    dr_drop_all = PointCloudDRSpec(
        enabled=True,
        dropout_prob_range=(1.0, 1.0),
        outlier_prob=0.0,
        scan_jitter_rad=0.0,
    )
    grid = SlidingWindowPointCloudGrid(num_envs=1, device="cpu", dr=dr_drop_all)
    pos = torch.tensor([[0.0, 0.0, 0.43]])
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    starts, dirs = grid.world_rays(pos, quat)
    dists = torch.full((1, grid.sensor.num_rays), 1.5)
    occ = grid.update(pos, quat, dists, dt=0.10, origin_w=starts[:, 0, :], dirs_w=dirs)
    assert occ[0, 0].sum().item() == 0
    assert occ[0, 1].sum().item() == 0

    # Per-scan jitter + per-env range_noise_std + correlated AR(1) odom drift
    torch.manual_seed(19)
    grid_dr = SlidingWindowPointCloudGrid(num_envs=2, device="cpu", dr=dr_default)
    assert ((grid_dr.range_noise_std >= 0.005) & (grid_dr.range_noise_std <= 0.015)).all()
    pos2 = torch.tensor([[0.0, 0.0, 0.43], [0.0, 0.0, 0.43]])
    quat2 = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    _, d1 = grid_dr.world_rays(pos2, quat2)
    _, d2 = grid_dr.world_rays(pos2, quat2)
    torch.testing.assert_close(d2.norm(dim=-1), torch.ones_like(d2[..., 0]), atol=1e-5, rtol=0)
    assert (d1 - d2).abs().max().item() > 1e-4

    dists2 = torch.full((2, grid_dr.sensor.num_rays), 2.0)
    grid_dr.update(pos2, quat2, dists2, dt=0.20)
    grid_dr.update(pos2 + torch.tensor([[0.25, 0.0, 0.0]]), quat2, dists2, dt=0.20)
    assert grid_dr.odom_pos_drift.abs().sum().item() > 0.0
    grid_dr.reset(torch.tensor([1]))
    assert grid_dr.odom_pos_drift[1].abs().sum().item() == 0.0
    assert grid_dr.odom_yaw_drift[1].abs().sum().item() == 0.0


def test_vision_latency_queue_and_planner_config_validation():
    q = VisionLatencyQueue(2, (2, 18, 32, 48), "cpu", min_delay_steps=1, max_delay_steps=2)
    ids = torch.tensor([0, 1])
    occ0 = torch.full((2, 2, 18, 32, 48), 1, dtype=torch.uint8)
    occ5 = torch.full((2, 2, 18, 32, 48), 2, dtype=torch.uint8)
    assert q.push(ids, occ0, torch.tensor([0, 0]), immediate=True).all()
    assert (q.occ == 1).all()

    torch.manual_seed(0)
    pub = q.push(ids, occ5, torch.tensor([5, 5]))
    assert not pub.any()
    assert (q.occ == 1).all()
    arr6 = q.flush(torch.tensor([6, 6]))
    arr7 = q.flush(torch.tensor([7, 7]))
    assert (arr6 | arr7).all()
    assert (q.occ == 2).all()

    # PlannerConfig defaults stay clean & backwards-compatible; DR + delay validate cleanly
    cfg_clean = PlannerConfig(num_envs=36)
    cfg_clean.validate()
    assert cfg_clean.pointcloud_dr is False
    assert cfg_clean.vision_delay_min_steps == -1 and cfg_clean.vision_delay_max_steps == -1

    cfg_dr = PlannerConfig(num_envs=36, pointcloud_dr=True)
    cfg_dr.validate()
    cfg_cpu = PlannerConfig(num_envs=36, pointcloud_dr=True, vision_delay_min_steps=3, vision_delay_max_steps=4)
    cfg_cpu.validate()

    with pytest.raises(ValueError):
        PlannerConfig(num_envs=36, vision_delay_min_steps=4, vision_delay_max_steps=2).validate()
    with pytest.raises(ValueError):
        PlannerConfig(num_envs=36, vision_delay_min_steps=0, vision_delay_max_steps=6).validate()
