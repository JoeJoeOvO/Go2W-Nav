"""Point cloud voxelization and known-space carving."""

import math

import torch

from .config import LocalGridSpec


def _points_to_occupied_grid_torch(
    points_local: torch.Tensor,
    valid: torch.Tensor | None = None,
    spec: LocalGridSpec = LocalGridSpec(),
) -> torch.Tensor:
    """Reference PyTorch voxelizer matching the planned C++ ROS2 PointCloud2 voxelizer."""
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


_WARP_VOXEL_KERNELS = None
_WARP_VOXEL_CHECKED = False


def _get_warp_voxel_kernels():
    global _WARP_VOXEL_KERNELS, _WARP_VOXEL_CHECKED
    if _WARP_VOXEL_CHECKED:
        return _WARP_VOXEL_KERNELS
    _WARP_VOXEL_CHECKED = True
    try:
        import warp as wp

        wp.init()

        @wp.kernel
        def _voxelize_points_kernel(
            pts: wp.array2d(dtype=wp.vec3f),
            valid: wp.array2d(dtype=wp.uint8),
            use_valid: int,
            occupied: wp.array2d(dtype=wp.uint8),
            min_x: float,
            min_y: float,
            min_z: float,
            resolution: float,
            nx: int,
            ny: int,
            nz: int,
        ):
            env_i, pt_i = wp.tid()
            if use_valid != 0 and valid[env_i, pt_i] == wp.uint8(0):
                return
            p = pts[env_i, pt_i]
            px = p[0]
            py = p[1]
            pz = p[2]
            if wp.isnan(px) or wp.isnan(py) or wp.isnan(pz) or wp.isinf(px) or wp.isinf(py) or wp.isinf(pz):
                return
            ix = int(wp.floor((px - min_x) / resolution))
            iy = int(wp.floor((py - min_y) / resolution))
            iz = int(wp.floor((pz - min_z) / resolution))
            if ix >= 0 and ix < nx and iy >= 0 and iy < ny and iz >= 0 and iz < nz:
                occupied[env_i, ix + nx * (iy + ny * iz)] = wp.uint8(1)

        @wp.kernel
        def _voxelize_world_points_kernel(
            pts_w: wp.array2d(dtype=wp.vec3f),
            valid: wp.array2d(dtype=wp.uint8),
            root_pos_w: wp.array(dtype=wp.vec3f),
            cos_yaw: wp.array(dtype=wp.float32),
            sin_yaw: wp.array(dtype=wp.float32),
            occupied: wp.array2d(dtype=wp.uint8),
            min_x: float,
            min_y: float,
            min_z: float,
            resolution: float,
            nx: int,
            ny: int,
            nz: int,
        ):
            env_i, pt_i = wp.tid()
            if valid[env_i, pt_i] == wp.uint8(0):
                return
            p = pts_w[env_i, pt_i]
            px = p[0]
            py = p[1]
            pz = p[2]
            if wp.isnan(px) or wp.isnan(py) or wp.isnan(pz) or wp.isinf(px) or wp.isinf(py) or wp.isinf(pz):
                return
            r = root_pos_w[env_i]
            dx = px - r[0]
            dy = py - r[1]
            dz = pz - r[2]
            c = cos_yaw[env_i]
            s = sin_yaw[env_i]
            lx = c * dx + s * dy
            ly = -s * dx + c * dy
            ix = int(wp.floor((lx - min_x) / resolution))
            iy = int(wp.floor((ly - min_y) / resolution))
            iz = int(wp.floor((dz - min_z) / resolution))
            if ix >= 0 and ix < nx and iy >= 0 and iy < ny and iz >= 0 and iz < nz:
                occupied[env_i, ix + nx * (iy + ny * iz)] = wp.uint8(1)

        _WARP_VOXEL_KERNELS = (wp, _voxelize_points_kernel, _voxelize_world_points_kernel)
    except Exception:
        _WARP_VOXEL_KERNELS = None
    return _WARP_VOXEL_KERNELS


def points_to_occupied_grid(
    points_local: torch.Tensor,
    valid: torch.Tensor | None = None,
    spec: LocalGridSpec = LocalGridSpec(),
) -> torch.Tensor:
    """Voxelize local-frame point cloud (N, P, 3) into uint8 occupancy (N, nz, ny, nx).

    Exact reference implementation matching the planned C++ ROS2 PointCloud2 voxelizer.
    """
    if points_local.is_cuda:
        bundle = _get_warp_voxel_kernels()
        if bundle is not None:
            wp, vox_kernel, _ = bundle
            n, num_pts, _ = points_local.shape
            nx, ny, nz = spec.shape_xyz
            occupied = torch.zeros(n, nx * ny * nz, dtype=torch.uint8, device=points_local.device)
            if n == 0 or num_pts == 0:
                return occupied.reshape(n, nz, ny, nx)
            use_valid = 1 if valid is not None else 0
            val_u8 = (
                valid.contiguous().to(torch.uint8)
                if valid is not None
                else torch.empty((1, 1), dtype=torch.uint8, device=points_local.device)
            )
            stream = wp.stream_from_torch(torch.cuda.current_stream(points_local.device))
            wp_dev = wp.device_from_torch(points_local.device)
            wp.launch(
                vox_kernel,
                dim=(n, num_pts),
                inputs=[
                    wp.from_torch(points_local.contiguous().float(), dtype=wp.vec3f),
                    wp.from_torch(val_u8, dtype=wp.uint8),
                    int(use_valid),
                    wp.from_torch(occupied, dtype=wp.uint8),
                    float(spec.minimum[0]),
                    float(spec.minimum[1]),
                    float(spec.minimum[2]),
                    float(spec.resolution),
                    int(nx),
                    int(ny),
                    int(nz),
                ],
                device=wp_dev,
                stream=stream,
            )
            return occupied.reshape(n, nz, ny, nx)
    return _points_to_occupied_grid_torch(points_local, valid, spec)


def voxelize_world_points_into(
    occupied_flat: torch.Tensor,
    points_w: torch.Tensor,
    valid: torch.Tensor,
    root_pos_w: torch.Tensor,
    cos_yaw: torch.Tensor,
    sin_yaw: torch.Tensor,
    spec: LocalGridSpec = LocalGridSpec(),
) -> bool:
    """Fused world->yaw-local transform and occupancy write into occupied_flat (N, nx*ny*nz) on CUDA."""
    if not points_w.is_cuda:
        return False
    bundle = _get_warp_voxel_kernels()
    if bundle is None:
        return False
    wp, _, world_kernel = bundle
    n, num_pts, _ = points_w.shape
    if n == 0 or num_pts == 0:
        return True
    nx, ny, nz = spec.shape_xyz
    stream = wp.stream_from_torch(torch.cuda.current_stream(points_w.device))
    wp_dev = wp.device_from_torch(points_w.device)
    wp.launch(
        world_kernel,
        dim=(n, num_pts),
        inputs=[
            wp.from_torch(points_w.contiguous().float(), dtype=wp.vec3f),
            wp.from_torch(valid.contiguous().to(torch.uint8), dtype=wp.uint8),
            wp.from_torch(root_pos_w.contiguous().float(), dtype=wp.vec3f),
            wp.from_torch(cos_yaw.contiguous().float(), dtype=wp.float32),
            wp.from_torch(sin_yaw.contiguous().float(), dtype=wp.float32),
            wp.from_torch(occupied_flat, dtype=wp.uint8),
            float(spec.minimum[0]),
            float(spec.minimum[1]),
            float(spec.minimum[2]),
            float(spec.resolution),
            int(nx),
            int(ny),
            int(nz),
        ],
        device=wp_dev,
        stream=stream,
    )
    return True


_WARP_CARVE_KERNEL = None
_WARP_CARVE_CHECKED = False


def _get_warp_carve_kernel():
    global _WARP_CARVE_KERNEL, _WARP_CARVE_CHECKED
    if _WARP_CARVE_CHECKED:
        return _WARP_CARVE_KERNEL
    _WARP_CARVE_CHECKED = True
    try:
        import warp as wp

        wp.init()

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
