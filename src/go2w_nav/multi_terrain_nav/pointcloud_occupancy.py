"""Mid-360 head-mounted (+45 deg pitch) point-cloud simulator & 10 cm sliding-window LocalGridizer.

Adapted from OmniBot bd595d8746cf8470972ebea399fcc5a031802fd5.
This is a simulated scan approximation; real sensor/odometry parity is not validated.

Coordinate convention:
- Robot body frame (`base`): FLU (+X forward, +Y left, +Z up).
- Local grid frame: yaw-aligned base frame (origin at base position, rotated by base yaw only,
  gravity-aligned Z) so pitch/roll oscillations do not tilt the perceived floor or overhangs.
- Mid-360 head mount: positioned at Go2W head expansion bracket `position_b = (0.29, 0.0, 0.09)` m
  with forward pitch `rpy_b = (0.0, +pi/4, 0.0)` rad (sensor +Z tilted +45 deg toward +X).
  Native Mid-360 vertical FOV `[-7 deg, +52 deg]` maps straight ahead to `[-52 deg, +7 deg]`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .geometry import yaw_rotate


@dataclass(frozen=True)
class Mid360SensorSpec:
    """Extrinsics, FOV, and body self-occlusion box for Go2W head-mounted Mid-360."""

    position_b: tuple[float, float, float] = (0.29, 0.0, 0.09)
    rpy_b: tuple[float, float, float] = (0.0, math.pi / 4.0, 0.0)
    elevation_deg: tuple[float, float] = (-7.0, 52.0)
    num_elevation: int = 32
    num_azimuth: int = 120
    min_range: float = 0.10
    max_range: float = 8.0
    # Go2W torso + hip exclusion box in base frame for self-occlusion culling.
    self_box_min_b: tuple[float, float, float] = (-0.26, -0.17, -0.14)
    self_box_max_b: tuple[float, float, float] = (0.24, 0.17, 0.07)

    @property
    def num_rays(self) -> int:
        return self.num_elevation * self.num_azimuth


@dataclass(frozen=True)
class LocalGridSpec:
    """10 cm local 3D occupancy box centered in yaw-aligned base frame."""

    minimum: tuple[float, float, float] = (-1.2, -1.6, -0.8)
    shape_xyz: tuple[int, int, int] = (48, 32, 18)  # X: [-1.2, 3.6), Y: [-1.6, 1.6), Z: [-0.8, 1.0)
    resolution: float = 0.10

    @property
    def tensor_shape(self) -> tuple[int, int, int, int]:
        # (2, nz, ny, nx): channel 0 = occupied_fused, channel 1 = known_now
        return (2, self.shape_xyz[2], self.shape_xyz[1], self.shape_xyz[0])

    @property
    def bev_channels(self) -> int:
        return 2 * self.shape_xyz[2]

    @property
    def maximum(self) -> tuple[float, float, float]:
        return tuple(lo + n * self.resolution for lo, n in zip(self.minimum, self.shape_xyz))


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


def resolve_vision_delay_steps(
    dr: PointCloudDRSpec,
    min_delay_steps: int | None = None,
    max_delay_steps: int | None = None,
    max_allowed: int = 5,
) -> tuple[int, int]:
    """Resolve effective 50 Hz vision latency step range (min, max)."""
    if min_delay_steps is None and max_delay_steps is None:
        lo, hi = dr.vision_delay_steps if dr.enabled else (0, 0)
    else:
        lo = 0 if min_delay_steps is None else int(min_delay_steps)
        hi = lo if max_delay_steps is None else int(max_delay_steps)
    if lo < 0 or hi < lo or hi > max_allowed:
        raise ValueError(f"Vision delay steps ({lo}, {hi}) must satisfy 0 <= min <= max <= {max_allowed}")
    return lo, hi


class VisionLatencyQueue:
    """Per-environment 1-slot delayed OCC/pose delivery queue (50 Hz physics-step ticks).

    When max_delay_steps == 0, every scan is published immediately with zero extra allocation.
    The first scan after any environment reset is always published immediately so the robot
    is never blind on frame 0.
    """

    def __init__(
        self,
        num_envs: int,
        occ_shape: tuple[int, ...],
        device: str | torch.device,
        min_delay_steps: int = 0,
        max_delay_steps: int = 0,
        *,
        track_pose: bool = False,
    ):
        if min_delay_steps < 0 or max_delay_steps < min_delay_steps:
            raise ValueError(f"Invalid vision delay range: ({min_delay_steps}, {max_delay_steps})")
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.min_delay = int(min_delay_steps)
        self.max_delay = int(max_delay_steps)
        self.track_pose = bool(track_pose)

        self.occ = torch.zeros((self.num_envs, *occ_shape), dtype=torch.uint8, device=self.device)
        self.initialized = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.pending_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.pending_ready_tick = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.pending_occ = (
            torch.zeros((self.num_envs, *occ_shape), dtype=torch.uint8, device=self.device)
            if self.max_delay > 0
            else None
        )
        if self.track_pose:
            self.scan_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
            self.scan_quat_w = torch.zeros(self.num_envs, 4, device=self.device)
            self.scan_quat_w[:, 0] = 1.0
            if self.max_delay > 0:
                self.pending_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
                self.pending_quat_w = torch.zeros(self.num_envs, 4, device=self.device)
                self.pending_quat_w[:, 0] = 1.0
            else:
                self.pending_pos_w = None
                self.pending_quat_w = None

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.initialized.fill_(False)
            self.pending_valid.fill_(False)
            self.pending_ready_tick.zero_()
            return
        if len(env_ids) == 0:
            return
        self.initialized[env_ids] = False
        self.pending_valid[env_ids] = False
        self.pending_ready_tick[env_ids] = 0

    def flush(self, current_tick: torch.Tensor) -> torch.Tensor:
        """Publish any pending scans whose ready tick has arrived; return bool mask [num_envs]."""
        if self.max_delay == 0 or not self.pending_valid.any():
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        arrived = self.pending_valid & (current_tick >= self.pending_ready_tick)
        if arrived.any():
            ids = arrived.nonzero(as_tuple=False).flatten()
            self.occ[ids] = self.pending_occ[ids]
            if self.track_pose:
                self.scan_pos_w[ids] = self.pending_pos_w[ids]
                self.scan_quat_w[ids] = self.pending_quat_w[ids]
            self.pending_valid[ids] = False
        return arrived

    def push(
        self,
        env_ids: torch.Tensor,
        occ: torch.Tensor,
        current_tick: torch.Tensor,
        *,
        pos_w: torch.Tensor | None = None,
        quat_w: torch.Tensor | None = None,
        immediate: bool = False,
    ) -> torch.Tensor:
        """Enqueue or immediately publish scans for env_ids; return bool mask [len(env_ids)] published now."""
        m = len(env_ids)
        if m == 0:
            return torch.zeros(0, dtype=torch.bool, device=self.device)
        if immediate or self.max_delay == 0:
            self.occ[env_ids] = occ
            if self.track_pose and pos_w is not None and quat_w is not None:
                self.scan_pos_w[env_ids] = pos_w
                self.scan_quat_w[env_ids] = quat_w
            self.pending_valid[env_ids] = False
            self.initialized[env_ids] = True
            return torch.ones(m, dtype=torch.bool, device=self.device)

        delays = torch.randint(self.min_delay, self.max_delay + 1, (m,), device=self.device)
        imm_mask = (~self.initialized[env_ids]) | (delays == 0)
        if imm_mask.any():
            imm_local = imm_mask.nonzero(as_tuple=False).flatten()
            imm_ids = env_ids[imm_local]
            self.occ[imm_ids] = occ[imm_local]
            if self.track_pose and pos_w is not None and quat_w is not None:
                self.scan_pos_w[imm_ids] = pos_w[imm_local]
                self.scan_quat_w[imm_ids] = quat_w[imm_local]
            self.pending_valid[imm_ids] = False
        del_mask = ~imm_mask
        if del_mask.any():
            del_local = del_mask.nonzero(as_tuple=False).flatten()
            del_ids = env_ids[del_local]
            self.pending_occ[del_ids] = occ[del_local]
            if self.track_pose and pos_w is not None and quat_w is not None:
                self.pending_pos_w[del_ids] = pos_w[del_local]
                self.pending_quat_w[del_ids] = quat_w[del_local]
            self.pending_ready_tick[del_ids] = current_tick[del_ids] + delays[del_local]
            self.pending_valid[del_ids] = True
        self.initialized[env_ids] = True
        return imm_mask


def euler_xyz_to_matrix(rpy: torch.Tensor) -> torch.Tensor:
    """Convert (..., 3) roll-pitch-yaw angles (intrinsic ZYX / extrinsic XYZ) to (..., 3, 3)."""
    r, p, y = rpy.unbind(-1)
    cr, sr = r.cos(), r.sin()
    cp, sp = p.cos(), p.sin()
    cy, sy = y.cos(), y.sin()
    row0 = torch.stack((cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr), dim=-1)
    row1 = torch.stack((sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr), dim=-1)
    row2 = torch.stack((-sp, cp * sr, cp * cr), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def quat_to_matrix(quat: torch.Tensor) -> torch.Tensor:
    """Convert (..., 4) wxyz quaternions to (..., 3, 3) rotation matrices."""
    w, x, y, z = quat.unbind(-1)
    ww, xx, yy, zz = w * w, x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z
    row0 = torch.stack((ww + xx - yy - zz, 2 * (xy - wz), 2 * (xz + wy)), dim=-1)
    row1 = torch.stack((2 * (xy + wz), ww - xx + yy - zz, 2 * (yz - wx)), dim=-1)
    row2 = torch.stack((2 * (xz - wy), 2 * (yz + wx), ww - xx - yy + zz), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def mid360_sensor_directions(spec: Mid360SensorSpec = Mid360SensorSpec(), device="cpu") -> torch.Tensor:
    """Unit ray directions (R, 3) in the Mid-360 native sensor frame."""
    el = torch.linspace(spec.elevation_deg[0], spec.elevation_deg[1], spec.num_elevation, device=device) * (
        math.pi / 180.0
    )
    az = torch.arange(spec.num_azimuth, device=device, dtype=torch.float32) * (2.0 * math.pi / spec.num_azimuth)
    el_grid, az_grid = torch.meshgrid(el, az, indexing="ij")
    return torch.stack((el_grid.cos() * az_grid.cos(), el_grid.cos() * az_grid.sin(), el_grid.sin()), dim=-1).reshape(
        -1, 3
    )


def ray_hits_aabb(
    origin: torch.Tensor, directions: torch.Tensor, box_min: torch.Tensor, box_max: torch.Tensor
) -> torch.Tensor:
    """Slab intersection test for rays (..., R, 3) from origin (..., 1, 3) against AABB; returns bool (..., R)."""
    safe_dir = torch.where(
        directions.abs() < 1e-8,
        torch.where(directions >= 0, torch.full_like(directions, 1e-8), torch.full_like(directions, -1e-8)),
        directions,
    )
    inv = 1.0 / safe_dir
    t0 = (box_min - origin) * inv
    t1 = (box_max - origin) * inv
    tmin = torch.minimum(t0, t1).amax(dim=-1)
    tmax = torch.maximum(t0, t1).amin(dim=-1)
    return (tmax >= torch.maximum(tmin, torch.zeros_like(tmin))) & (tmax > 0.0)


def mid360_rays_in_base(
    sensor: Mid360SensorSpec = Mid360SensorSpec(),
    *,
    pos_b: torch.Tensor | None = None,
    rpy_b: torch.Tensor | None = None,
    device="cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (origin_b (..., 3), dirs_b (..., R, 3), self_occluded (..., R)) in robot base frame."""
    dirs_s = mid360_sensor_directions(sensor, device=device)
    if pos_b is None:
        pos_b = torch.tensor(sensor.position_b, dtype=torch.float32, device=device)
    if rpy_b is None:
        rpy_b = torch.tensor(sensor.rpy_b, dtype=torch.float32, device=device)
    rot_bs = euler_xyz_to_matrix(rpy_b)  # (..., 3, 3)
    dirs_b = torch.einsum("...ij,rj->...ri", rot_bs, dirs_s)
    box_min = pos_b.new_tensor(sensor.self_box_min_b)
    box_max = pos_b.new_tensor(sensor.self_box_max_b)
    occluded = ray_hits_aabb(pos_b.unsqueeze(-2), dirs_b, box_min, box_max)
    return pos_b, dirs_b, occluded


def points_to_occupied_grid(
    points_local: torch.Tensor,
    valid: torch.Tensor | None = None,
    spec: LocalGridSpec = LocalGridSpec(),
) -> torch.Tensor:
    """Voxelize local-frame point cloud (N, P, 3) into uint8 occupancy (N, nz, ny, nx).

    Exact reference implementation matching the planned C++ ROS2 PointCloud2 voxelizer.
    """
    n, num_pts, _ = points_local.shape
    device = points_local.device
    nx, ny, nz = spec.shape_xyz
    count = nx * ny * nz
    lower = points_local.new_tensor(spec.minimum)
    shape = torch.tensor(spec.shape_xyz, device=device, dtype=torch.long)
    indices = torch.floor((points_local - lower) / spec.resolution).long()
    inside = ((indices >= 0) & (indices < shape)).all(dim=-1)
    if valid is not None:
        inside = inside & valid
    inside = inside & torch.isfinite(points_local).all(dim=-1)
    flat = indices[..., 0] + nx * (indices[..., 1] + ny * indices[..., 2])
    occupied = torch.zeros(n, count, dtype=torch.uint8, device=device)
    occupied.scatter_reduce_(1, flat.clamp(0, count - 1), inside.byte(), reduce="amax")
    return occupied.reshape(n, nz, ny, nx)


_WARP_CARVE_KERNEL = None
_WARP_CARVE_CHECKED = False


def _get_warp_carve_kernel():
    global _WARP_CARVE_KERNEL, _WARP_CARVE_CHECKED
    if _WARP_CARVE_CHECKED:
        return _WARP_CARVE_KERNEL
    _WARP_CARVE_CHECKED = True
    try:
        import warp as wp

        @wp.kernel
        def _carve_known_kernel(
            origins: wp.array(dtype=wp.vec3f),
            directions: wp.array2d(dtype=wp.vec3f),
            distances: wp.array2d(dtype=wp.float32),
            known: wp.array2d(dtype=wp.uint8),
            min_x: float,
            min_y: float,
            min_z: float,
            exit_max_x: float,
            exit_max_y: float,
            exit_max_z: float,
            nx: int,
            ny: int,
            nz: int,
            resolution: float,
            step_size: float,
            num_steps: int,
            max_range: float,
        ):
            env_i, ray_i = wp.tid()
            d = distances[env_i, ray_i]
            if wp.isnan(d) or d <= 0.0:
                return
            if wp.isinf(d) or d > max_range:
                d = max_range

            orig = origins[env_i]
            dir_v = directions[env_i, ray_i]
            ox = orig[0]
            oy = orig[1]
            oz = orig[2]
            dx = dir_v[0]
            dy = dir_v[1]
            dz = dir_v[2]

            for s in range(num_steps):
                t = float(s) * step_size
                if t >= d:
                    break
                px = ox + dx * t
                py = oy + dy * t
                pz = oz + dz * t
                if (dx > 0.0 and px >= exit_max_x) or (dx < 0.0 and px < min_x):
                    break
                if (dy > 0.0 and py >= exit_max_y) or (dy < 0.0 and py < min_y):
                    break
                if (dz > 0.0 and pz >= exit_max_z) or (dz < 0.0 and pz < min_z):
                    break
                ix = int(wp.floor((px - min_x) / resolution))
                iy = int(wp.floor((py - min_y) / resolution))
                iz = int(wp.floor((pz - min_z) / resolution))
                if ix >= 0 and ix < nx and iy >= 0 and iy < ny and iz >= 0 and iz < nz:
                    known[env_i, ix + nx * (iy + ny * iz)] = wp.uint8(1)

        _WARP_CARVE_KERNEL = (wp, _carve_known_kernel)
    except Exception:
        _WARP_CARVE_KERNEL = None
    return _WARP_CARVE_KERNEL


def _carve_known_from_rays_torch(
    origins_local: torch.Tensor,
    directions_local: torch.Tensor,
    distances: torch.Tensor,
    spec: LocalGridSpec = LocalGridSpec(),
    max_range: float = 8.0,
) -> torch.Tensor:
    n, num_rays, _ = directions_local.shape
    device = distances.device
    nx, ny, nz = spec.shape_xyz
    count = nx * ny * nz
    lower = distances.new_tensor(spec.minimum)
    shape = torch.tensor(spec.shape_xyz, device=device, dtype=torch.long)
    known = torch.zeros(n, count, dtype=torch.uint8, device=device)

    valid = ~torch.isnan(distances) & (distances > 0.0)
    length = distances.clamp(max=max_range)
    # Only need to march up to the diagonal of the local box (~5.3 m)
    box_diag = math.sqrt(sum((s * spec.resolution) ** 2 for s in spec.shape_xyz))
    march_max = min(max_range, box_diag + 0.5)
    samples = torch.arange(0.0, march_max, spec.resolution * 0.5, device=device)
    chunk = 128
    for start in range(0, num_rays, chunk):
        d = length[:, start : start + chunk]
        v = valid[:, start : start + chunk]
        dirs = directions_local[:, start : start + chunk]
        # (N, C, S, 3)
        pts = origins_local[:, None, None, :] + dirs[:, :, None, :] * samples[None, None, :, None]
        idx = torch.floor((pts - lower) / spec.resolution).long()
        in_box = ((idx >= 0) & (idx < shape)).all(dim=-1)
        free = in_box & v[:, :, None] & (samples[None, None, :] < d[:, :, None])
        flat = (idx[..., 0] + nx * (idx[..., 1] + ny * idx[..., 2])).reshape(n, -1)
        known.scatter_reduce_(1, flat.clamp(0, count - 1), free.reshape(n, -1).byte(), reduce="amax")
    return known.reshape(n, nz, ny, nx)


def carve_known_from_rays(
    origins_local: torch.Tensor,
    directions_local: torch.Tensor,
    distances: torch.Tensor,
    spec: LocalGridSpec = LocalGridSpec(),
    max_range: float = 8.0,
) -> torch.Tensor:
    """Compute current-frame known mask (N, nz, ny, nx) via half-voxel ray marching in local frame.

    origins_local: (N, 3) sensor origin in yaw-aligned base frame.
    directions_local: (N, R, 3) unit ray directions in yaw-aligned base frame.
    distances: (N, R) hit distances (finite hit, +inf no return, NaN invalid/occluded).
    """
    if distances.is_cuda:
        pair = _get_warp_carve_kernel()
        if pair is not None:
            wp, kernel = pair
            n, num_rays, _ = directions_local.shape
            nx, ny, nz = spec.shape_xyz
            known = torch.zeros(n, nx * ny * nz, dtype=torch.uint8, device=distances.device)
            if n == 0 or num_rays == 0:
                return known.reshape(n, nz, ny, nx)
            box_diag = math.sqrt(sum((s * spec.resolution) ** 2 for s in spec.shape_xyz))
            march_max = min(max_range, box_diag + 0.5)
            step_size = spec.resolution * 0.5
            num_steps = int(math.ceil(march_max / step_size))
            min_x, min_y, min_z = spec.minimum
            max_x, max_y, max_z = spec.maximum
            stream = wp.stream_from_torch(torch.cuda.current_stream(distances.device))
            wp_dev = wp.device_from_torch(distances.device)
            wp.launch(
                kernel,
                dim=(n, num_rays),
                inputs=[
                    wp.from_torch(origins_local.contiguous().float(), dtype=wp.vec3f),
                    wp.from_torch(directions_local.contiguous().float(), dtype=wp.vec3f),
                    wp.from_torch(distances.contiguous().float(), dtype=wp.float32),
                    wp.from_torch(known, dtype=wp.uint8),
                    float(min_x),
                    float(min_y),
                    float(min_z),
                    float(max_x + spec.resolution),
                    float(max_y + spec.resolution),
                    float(max_z + spec.resolution),
                    int(nx),
                    int(ny),
                    int(nz),
                    float(spec.resolution),
                    float(step_size),
                    int(num_steps),
                    float(max_range),
                ],
                device=wp_dev,
                stream=stream,
            )
            return known.reshape(n, nz, ny, nx)
    return _carve_known_from_rays_torch(origins_local, directions_local, distances, spec=spec, max_range=max_range)


def stack_bev_with_coords(grid: torch.Tensor, include_coords: bool = True) -> torch.Tensor:
    """Convert (N, 2, nz, ny, nx) uint8/float grid into (N, 2*nz [+2], ny, nx) float32 tensor."""
    n, c, nz, ny, nx = grid.shape
    bev = grid.float().reshape(n, c * nz, ny, nx)
    if not include_coords:
        return bev
    xs = torch.linspace(-1.0, 1.0, nx, device=grid.device, dtype=torch.float32)
    ys = torch.linspace(-1.0, 1.0, ny, device=grid.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack((xx, yy), dim=0).unsqueeze(0).expand(n, -1, -1, -1)
    return torch.cat((bev, coords), dim=1)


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

        self.reset(torch.arange(num_envs, device=self.device))

    def _refresh_extrinsics(self, env_ids: torch.Tensor):
        if self.dr.enabled:
            self.pos_b[env_ids] = (
                self._base_pos_b + torch.randn(len(env_ids), 3, device=self.device) * self.dr.extrinsic_pos_std_m
            )
            self.rpy_b[env_ids] = (
                self._base_rpy_b + torch.randn(len(env_ids), 3, device=self.device) * self.dr.extrinsic_rot_std_rad
            )
            lo, hi = self.dr.dropout_prob_range
            self.dropout_prob[env_ids] = torch.empty(len(env_ids), device=self.device).uniform_(lo, hi)
            if self.dr.range_noise_std_range is not None:
                rlo, rhi = self.dr.range_noise_std_range
                self.range_noise_std[env_ids] = torch.empty(len(env_ids), device=self.device).uniform_(rlo, rhi)
            else:
                self.range_noise_std[env_ids] = self.dr.range_noise_std_m
            _, dirs_b, occ = mid360_rays_in_base(
                self.sensor, pos_b=self.pos_b[env_ids], rpy_b=self.rpy_b[env_ids], device=self.device
            )
            self.dirs_b[env_ids] = dirs_b
            self._active_dirs_b[env_ids] = dirs_b
            self.self_occluded[env_ids] = occ
        else:
            self.pos_b[env_ids] = self._base_pos_b
            self.rpy_b[env_ids] = self._base_rpy_b
            self.dropout_prob[env_ids] = 0.0
            self.range_noise_std[env_ids] = 0.0
            self.dirs_b[env_ids] = self._static_dirs_b
            self._active_dirs_b[env_ids] = self._static_dirs_b
            self.self_occluded[env_ids] = self._static_self_occluded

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
        self._refresh_extrinsics(env_ids)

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

        if self.dr.enabled:
            finite = torch.isfinite(dist) & (dist < self.sensor.max_range)
            noise = torch.randn_like(dist) * range_std[:, None]
            dist = torch.where(finite, (dist + noise).clamp_min(self.sensor.min_range), dist)
            drop = torch.rand_like(dist) < drop_p[:, None]
            dist = torch.where(finite & drop, torch.full_like(dist, float("nan")), dist)
            if self.dr.outlier_prob > 0:
                spurious = (~self_occ) & (torch.rand_like(dist) < self.dr.outlier_prob)
                lo, hi = self.dr.outlier_range
                fake_d = torch.empty_like(dist).uniform_(lo, hi)
                dist = torch.where(spurious, fake_d, dist)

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
                offset = int(torch.randint(0, r, (1,), device=self.device).item()) if self.dr.enabled else 0
                idx = (torch.linspace(0, r - 1, m, device=self.device).long() + offset) % r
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
                    + step_scale
                    * torch.randn(len(local_kf), 3, device=self.device)
                    * self.dr.odom_pos_drift_std_m
                )
                self.odom_yaw_drift[global_kf] = (
                    rho * self.odom_yaw_drift[global_kf]
                    + step_scale
                    * torch.randn(len(local_kf), 1, device=self.device)
                    * self.dr.odom_yaw_drift_std_rad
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
        cur_local = yaw_rotate(hits_w - root_pos_w[:, None, :], root_quat_w, inverse=True)
        kf_time_sub = self.kf_time[idx_slice]
        kf_valid_sub = self.kf_valid[idx_slice]
        kf_pts_sub = self.kf_points_w[idx_slice]
        age_ok = (sim_t[:, None] - kf_time_sub) <= self.max_age_s
        kf_valid_all = kf_valid_sub & age_ok[:, :, None]
        kf_pts_flat = kf_pts_sub.reshape(n, -1, 3)
        kf_val_flat = kf_valid_all.reshape(n, -1)
        kf_local = yaw_rotate(kf_pts_flat - root_pos_w[:, None, :], root_quat_w, inverse=True)

        all_local = torch.cat((cur_local, kf_local), dim=1)
        all_valid = torch.cat((hit_valid, kf_val_flat), dim=1)
        if store_debug_clouds:
            self.last_single_points_local = cur_local.detach()
            self.last_single_valid = hit_valid.detach()
            self.last_fused_points_local = all_local.detach()
            self.last_fused_valid = all_valid.detach()

        # 5. Voxelize occupied_fused + carve known_now from current frame rays
        occupied_fused = points_to_occupied_grid(all_local, all_valid, self.grid)
        origin_local = yaw_rotate(origin_w - root_pos_w, root_quat_w, inverse=True)
        dirs_local = yaw_rotate(dirs_w, root_quat_w, inverse=True)
        known_now = carve_known_from_rays(origin_local, dirs_local, dist, self.grid, max_range=self.sensor.max_range)
        known_now = torch.maximum(known_now, occupied_fused)
        return torch.stack((occupied_fused, known_now), dim=1)
