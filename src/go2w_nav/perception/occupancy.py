"""Point cloud voxelization and known-space carving."""

import math

import torch

from .config import LocalGridSpec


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
