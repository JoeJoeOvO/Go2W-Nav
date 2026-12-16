"""Fuse recent hit points and track the current known region."""

import math

import torch

from .config import LocalGridSpec, Mid360SensorSpec
from .geometry import euler_xyz_to_matrix, quat_to_matrix, yaw_from_quat, yaw_rotate
from .mid360 import mid360_rays_in_base
from .occupancy import carve_known_from_rays, points_to_occupied_grid, voxelize_world_points_into
from .randomization import PointCloudDRSpec, noisy_ranges, refresh_extrinsics


class SlidingWindowPointCloudGrid:
    """Keyframe ring buffer fusing the last ~2.0 s of Mid-360 scans into a sharp 10 cm local grid.

    Stores K keyframes of subsampled world-frame hit points (plus simulated odom drift when DR is
    enabled). On every 10 Hz update, transforms all valid buffered points into the current
    yaw-aligned base frame so blind-zone geometry (x < 0.70 m under head-mounted +45 deg Mid-360)
    stays razor-sharp without grid-warping blur.
    """

    def __init__(
        self,
        num_envs: int,
        device: str | torch.device,
        sensor: Mid360SensorSpec = Mid360SensorSpec(),
        grid: LocalGridSpec = LocalGridSpec(),
        dr: PointCloudDRSpec = PointCloudDRSpec(),
        *,
        num_keyframes: int = 10,
        points_per_keyframe: int = 1024,
        keyframe_interval_s: float = 0.20,
        keyframe_dist_m: float = 0.20,
        max_age_s: float = 2.20,
    ):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.sensor = sensor
        self.grid = grid
        self.dr = dr
        self.num_keyframes = num_keyframes
        self.points_per_keyframe = points_per_keyframe
        self.keyframe_interval_s = keyframe_interval_s
        self.keyframe_dist_m = keyframe_dist_m
        self.max_age_s = max_age_s

        # Per-env extrinsics (randomized on reset if DR enabled)
        self._base_pos_b = torch.tensor(sensor.position_b, dtype=torch.float32, device=self.device)
        self._base_rpy_b = torch.tensor(sensor.rpy_b, dtype=torch.float32, device=self.device)
        _, self._static_dirs_b, self._static_self_occluded = mid360_rays_in_base(
            sensor, pos_b=self._base_pos_b, rpy_b=self._base_rpy_b, device=self.device
        )
        self.pos_b = self._base_pos_b.expand(num_envs, 3).clone()
        self.rpy_b = self._base_rpy_b.expand(num_envs, 3).clone()
        self.dirs_b = self._static_dirs_b.expand(num_envs, -1, -1).clone()
        self._active_dirs_b = self.dirs_b.clone()
        self.self_occluded = self._static_self_occluded.expand(num_envs, -1).clone()
        self.dropout_prob = torch.zeros(num_envs, device=self.device)
        self.range_noise_std = torch.zeros(num_envs, device=self.device)
        self.odom_pos_drift = torch.zeros(num_envs, 3, device=self.device)
        self.odom_yaw_drift = torch.zeros(num_envs, 1, device=self.device)

        # Ring buffer of world-frame (or noisy-odom-frame) keyframe hit points
        self.kf_points_w = torch.zeros(num_envs, num_keyframes, points_per_keyframe, 3, device=self.device)
        self.kf_valid = torch.zeros(num_envs, num_keyframes, points_per_keyframe, dtype=torch.bool, device=self.device)
        self.kf_time = torch.full((num_envs, num_keyframes), -1e9, device=self.device)
        self.kf_cursor = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.last_kf_pos_w = torch.zeros(num_envs, 3, device=self.device)
        self.last_kf_time = torch.full((num_envs,), -1e9, device=self.device)
        self.sim_time = torch.zeros(num_envs, device=self.device)

        # Keep latest single-frame & fused point clouds for visualization/diagnostics
        self.last_single_points_local = None
        self.last_single_valid = None
        self.last_fused_points_local = None
        self.last_fused_valid = None
        num_rays = int(self._static_dirs_b.shape[0])
        self._kf_base_idx = (
            torch.linspace(0, num_rays - 1, points_per_keyframe, device=self.device).long()
            if num_rays >= points_per_keyframe
            else None
        )

        self.reset(torch.arange(num_envs, device=self.device))

    def reset(self, env_ids: torch.Tensor | None = None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        if len(env_ids) == 0:
            return
        self.kf_points_w[env_ids] = 0.0
        self.kf_valid[env_ids] = False
        self.kf_time[env_ids] = -1e9
        self.kf_cursor[env_ids] = 0
        self.last_kf_pos_w[env_ids] = 0.0
        self.last_kf_time[env_ids] = -1e9
        self.sim_time[env_ids] = 0.0
        self.odom_pos_drift[env_ids] = 0.0
        self.odom_yaw_drift[env_ids] = 0.0
        refresh_extrinsics(self, env_ids)

    def world_rays(
        self, root_pos_w: torch.Tensor, root_quat_w: torch.Tensor, env_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute raycast starts (M, R, 3) and unit directions (M, R, 3) in world frame."""
        idx_slice = slice(None) if env_ids is None else env_ids
        pos_b = self.pos_b[idx_slice]
        base_dirs = self.dirs_b[idx_slice]
        if self.dr.enabled and self.dr.scan_jitter_rad > 0.0:
            jitter_rpy = torch.randn(len(pos_b), 3, device=self.device) * self.dr.scan_jitter_rad
            jitter_rpy[:, 0] *= 0.25
            dirs_b = torch.einsum("nij,nrj->nri", euler_xyz_to_matrix(jitter_rpy), base_dirs)
        else:
            dirs_b = base_dirs
        self._active_dirs_b[idx_slice] = dirs_b
        rot_wb = quat_to_matrix(root_quat_w)  # (M, 3, 3)
        origin_w = root_pos_w + torch.einsum("nij,nj->ni", rot_wb, pos_b)
        dirs_w = torch.einsum("nij,nrj->nri", rot_wb, dirs_b)
        starts_w = origin_w[:, None, :].expand_as(dirs_w).contiguous()
        return starts_w, dirs_w.contiguous()

    def update(
        self,
        root_pos_w: torch.Tensor,
        root_quat_w: torch.Tensor,
        distances: torch.Tensor,
        dt: float = 0.10,
        *,
        env_ids: torch.Tensor | None = None,
        store_debug_clouds: bool = False,
        origin_w: torch.Tensor | None = None,
        dirs_w: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Ingest one Mid-360 scan (M, R) for all envs or subset env_ids, returning uint8 (M, 2, nz, ny, nx)."""
        n, r = distances.shape
        if env_ids is None:
            idx_slice = slice(None)
            self.sim_time += dt
            sim_t = self.sim_time
            pos_b = self.pos_b
            dirs_b = self._active_dirs_b
            self_occ = self.self_occluded
            drop_p = self.dropout_prob
            range_std = self.range_noise_std
            last_kf_pos = self.last_kf_pos_w
            last_kf_t = self.last_kf_time
        else:
            idx_slice = env_ids
            self.sim_time[env_ids] += dt
            sim_t = self.sim_time[env_ids]
            pos_b = self.pos_b[env_ids]
            dirs_b = self._active_dirs_b[env_ids]
            self_occ = self.self_occluded[env_ids]
            drop_p = self.dropout_prob[env_ids]
            range_std = self.range_noise_std[env_ids]
            last_kf_pos = self.last_kf_pos_w[env_ids]
            last_kf_t = self.last_kf_time[env_ids]

        # 1. Apply self-occlusion, min/max range, and optional point-cloud DR
        dist = distances.clone()
        dist[self_occ] = float("nan")
        dist[dist < self.sensor.min_range] = float("nan")

        dist = noisy_ranges(dist, self_occ, drop_p, range_std, self.sensor, self.dr)

        # 2. Compute current-frame hits in world frame and yaw-aligned base frame
        if origin_w is None or dirs_w is None:
            rot_wb = quat_to_matrix(root_quat_w)
            origin_w = root_pos_w + torch.einsum("nij,nj->ni", rot_wb, pos_b)
            dirs_w = torch.einsum("nij,nrj->nri", rot_wb, dirs_b)
        hit_valid = torch.isfinite(dist) & (dist >= self.sensor.min_range) & (dist < self.sensor.max_range)
        safe_d = torch.where(hit_valid, dist, torch.zeros_like(dist))
        hits_w = origin_w[:, None, :] + dirs_w * safe_d[:, :, None]

        # 3. Push keyframe into ring buffer when elapsed time or travel distance exceeds threshold
        moved = (root_pos_w - last_kf_pos).norm(dim=-1)
        need_kf = (sim_t - last_kf_t >= self.keyframe_interval_s - 1e-6) | (moved >= self.keyframe_dist_m)
        if need_kf.any():
            local_kf = need_kf.nonzero(as_tuple=False).flatten()
            global_kf = local_kf if env_ids is None else env_ids[local_kf]
            m = self.points_per_keyframe
            if r >= m:
                base_idx = (
                    self._kf_base_idx
                    if self._kf_base_idx is not None and r == self._static_dirs_b.shape[0]
                    else torch.linspace(0, r - 1, m, device=self.device).long()
                )
                if self.dr.enabled:
                    idx = (base_idx + torch.randint(0, r, (1,), device=self.device)) % r
                else:
                    idx = base_idx
                sub_pts = hits_w[local_kf][:, idx]
                sub_val = hit_valid[local_kf][:, idx]
            else:
                sub_pts = torch.zeros(len(local_kf), m, 3, device=self.device)
                sub_val = torch.zeros(len(local_kf), m, dtype=torch.bool, device=self.device)
                sub_pts[:, :r] = hits_w[local_kf]
                sub_val[:, :r] = hit_valid[local_kf]

            if self.dr.enabled:
                rho = max(0.0, min(0.99, float(self.dr.odom_drift_corr)))
                step_scale = math.sqrt(max(0.0, 1.0 - rho * rho))
                self.odom_pos_drift[global_kf] = (
                    rho * self.odom_pos_drift[global_kf]
                    + step_scale * torch.randn(len(local_kf), 3, device=self.device) * self.dr.odom_pos_drift_std_m
                )
                self.odom_yaw_drift[global_kf] = (
                    rho * self.odom_yaw_drift[global_kf]
                    + step_scale * torch.randn(len(local_kf), 1, device=self.device) * self.dr.odom_yaw_drift_std_rad
                )
                pos_drift = self.odom_pos_drift[global_kf][:, None, :]
                yaw_drift = self.odom_yaw_drift[global_kf]
                rel = sub_pts - root_pos_w[local_kf, None, :]
                c, s = yaw_drift.cos(), yaw_drift.sin()
                rel_rot = torch.stack(
                    (c * rel[..., 0] - s * rel[..., 1], s * rel[..., 0] + c * rel[..., 1], rel[..., 2]), dim=-1
                )
                sub_pts = root_pos_w[local_kf, None, :] + rel_rot + pos_drift

            slots = self.kf_cursor[global_kf]
            self.kf_points_w[global_kf, slots] = sub_pts
            self.kf_valid[global_kf, slots] = sub_val
            self.kf_time[global_kf, slots] = sim_t[local_kf]
            self.kf_cursor[global_kf] = (slots + 1) % self.num_keyframes
            self.last_kf_pos_w[global_kf] = root_pos_w[local_kf]
            self.last_kf_time[global_kf] = sim_t[local_kf]

        # 4. Transform current-frame hits + non-expired keyframe points to current yaw-aligned base frame
        kf_time_sub = self.kf_time[idx_slice]
        kf_valid_sub = self.kf_valid[idx_slice]
        kf_pts_sub = self.kf_points_w[idx_slice]
        age_ok = (sim_t[:, None] - kf_time_sub) <= self.max_age_s
        kf_valid_all = kf_valid_sub & age_ok[:, :, None]
        kf_pts_flat = kf_pts_sub.reshape(n, -1, 3)
        kf_val_flat = kf_valid_all.reshape(n, -1)

        yaw = yaw_from_quat(root_quat_w)
        cos_y = yaw.cos()
        sin_y = yaw.sin()

        # 5. Voxelize occupied_fused + carve known_now from current frame rays
        nx, ny, nz = self.grid.shape_xyz
        occupied_fused = None
        if not store_debug_clouds and hits_w.is_cuda:
            occ_flat = torch.zeros(n, nx * ny * nz, dtype=torch.uint8, device=self.device)
            if voxelize_world_points_into(occ_flat, hits_w, hit_valid, root_pos_w, cos_y, sin_y, self.grid):
                voxelize_world_points_into(occ_flat, kf_pts_flat, kf_val_flat, root_pos_w, cos_y, sin_y, self.grid)
                occupied_fused = occ_flat.reshape(n, nz, ny, nx)
        if occupied_fused is None:
            cur_local = yaw_rotate(hits_w - root_pos_w[:, None, :], root_quat_w, inverse=True)
            kf_local = yaw_rotate(kf_pts_flat - root_pos_w[:, None, :], root_quat_w, inverse=True)
            all_local = torch.cat((cur_local, kf_local), dim=1)
            all_valid = torch.cat((hit_valid, kf_val_flat), dim=1)
            if store_debug_clouds:
                self.last_single_points_local = cur_local.detach()
                self.last_single_valid = hit_valid.detach()
                self.last_fused_points_local = all_local.detach()
                self.last_fused_valid = all_valid.detach()
            occupied_fused = points_to_occupied_grid(all_local, all_valid, self.grid)

        d_orig = origin_w - root_pos_w
        origin_local = torch.stack(
            (cos_y * d_orig[:, 0] + sin_y * d_orig[:, 1], -sin_y * d_orig[:, 0] + cos_y * d_orig[:, 1], d_orig[:, 2]),
            dim=-1,
        )
        c2, s2 = cos_y[:, None], sin_y[:, None]
        dirs_local = torch.stack(
            (c2 * dirs_w[..., 0] + s2 * dirs_w[..., 1], -s2 * dirs_w[..., 0] + c2 * dirs_w[..., 1], dirs_w[..., 2]),
            dim=-1,
        )
        known_now = carve_known_from_rays(origin_local, dirs_local, dist, self.grid, max_range=self.sensor.max_range)
        known_now = torch.maximum(known_now, occupied_fused)
        return torch.stack((occupied_fused, known_now), dim=1)
