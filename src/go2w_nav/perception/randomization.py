"""Measurement noise, dropout and per-environment extrinsics."""

import math
from dataclasses import dataclass

import torch

from .mid360 import mid360_rays_in_base


@dataclass(frozen=True)
class PointCloudDRSpec:
    """Calibrated domain randomization mimicking real Livox Mid-360 + FAST-LIO2 + TRT pipeline.

    Defaults are calibrated to 2026-12-14 Jetson Orin NX + Mid-360 measurements:
    - Range robust sigma: 4.9-9.7 mm across ceiling/wall/floor (randomized per env in 5-15 mm)
    - Non-repetitive petal scan phase jitter + 5-20% ray dropout (marked NaN, never carved as free)
    - Temporally correlated AR(1) odometry drift (10 mm / 1.8 deg stationary std, rho=0.7)
    - Post-scan vision latency: 1-2 x 20 ms ticks (20-40 ms, optimized 20 Hz TRT deployment tier)
    """

    enabled: bool = False
    extrinsic_pos_std_m: float = 0.015
    extrinsic_rot_std_rad: float = math.radians(2.0)
    range_noise_std_m: float = 0.010
    range_noise_std_range: tuple[float, float] | None = (0.005, 0.015)
    dropout_prob_range: tuple[float, float] = (0.05, 0.20)
    scan_jitter_rad: float = math.radians(0.8)
    outlier_prob: float = 0.003
    outlier_range: tuple[float, float] = (0.20, 3.0)
    odom_pos_drift_std_m: float = 0.010
    odom_yaw_drift_std_rad: float = math.radians(1.8)
    odom_drift_corr: float = 0.7
    vision_delay_steps: tuple[int, int] = (1, 2)


def refresh_extrinsics(grid, env_ids: torch.Tensor):
    if grid.dr.enabled:
        grid.pos_b[env_ids] = (
            grid._base_pos_b + torch.randn(len(env_ids), 3, device=grid.device) * grid.dr.extrinsic_pos_std_m
        )
        grid.rpy_b[env_ids] = (
            grid._base_rpy_b + torch.randn(len(env_ids), 3, device=grid.device) * grid.dr.extrinsic_rot_std_rad
        )
        lo, hi = grid.dr.dropout_prob_range
        grid.dropout_prob[env_ids] = torch.empty(len(env_ids), device=grid.device).uniform_(lo, hi)
        if grid.dr.range_noise_std_range is not None:
            rlo, rhi = grid.dr.range_noise_std_range
            grid.range_noise_std[env_ids] = torch.empty(len(env_ids), device=grid.device).uniform_(rlo, rhi)
        else:
            grid.range_noise_std[env_ids] = grid.dr.range_noise_std_m
        _, dirs_b, occ = mid360_rays_in_base(
            grid.sensor, pos_b=grid.pos_b[env_ids], rpy_b=grid.rpy_b[env_ids], device=grid.device
        )
        grid.dirs_b[env_ids] = dirs_b
        grid._active_dirs_b[env_ids] = dirs_b
        grid.self_occluded[env_ids] = occ
    else:
        grid.pos_b[env_ids] = grid._base_pos_b
        grid.rpy_b[env_ids] = grid._base_rpy_b
        grid.dropout_prob[env_ids] = 0.0
        grid.range_noise_std[env_ids] = 0.0
        grid.dirs_b[env_ids] = grid._static_dirs_b
        grid._active_dirs_b[env_ids] = grid._static_dirs_b
        grid.self_occluded[env_ids] = grid._static_self_occluded


def noisy_ranges(dist, self_occ, drop_p, range_std, sensor, dr):
    if dr.enabled:
        finite = torch.isfinite(dist) & (dist < sensor.max_range)
        noise = torch.randn_like(dist) * range_std[:, None]
        dist = torch.where(finite, (dist + noise).clamp_min(sensor.min_range), dist)
        drop = torch.rand_like(dist) < drop_p[:, None]
        dist = torch.where(finite & drop, torch.full_like(dist, float("nan")), dist)
        if dr.outlier_prob > 0:
            spurious = (~self_occ) & (torch.rand_like(dist) < dr.outlier_prob)
            lo, hi = dr.outlier_range
            fake_d = torch.empty_like(dist).uniform_(lo, hi)
            dist = torch.where(spurious, fake_d, dist)

    return dist
