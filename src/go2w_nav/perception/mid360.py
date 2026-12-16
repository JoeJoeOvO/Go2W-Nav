"""Sensor rays and body self-occlusion."""

import math

import torch

from .config import Mid360SensorSpec
from .geometry import euler_xyz_to_matrix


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
