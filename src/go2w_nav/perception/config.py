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
