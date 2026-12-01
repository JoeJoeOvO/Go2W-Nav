from __future__ import annotations

from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.utils import configclass
from go2w_nav.terrain_free_loco.skills.climb.terrains.high_platform import high_platform_sequence_terrain
from go2w_nav.terrain_free_loco.skills.climb.terrains.high_platform import high_platform_terrain


@configclass
class MeshHighPlatformTerrainCfg(SubTerrainBaseCfg):
    """Flat approach followed by a centered raised platform."""

    function = high_platform_terrain
    platform_height_range: tuple[float, float] = (0.1, 0.8)
    num_height_levels: int = 36
    platform_start_x: float = 2.5
    platform_length: float = 1.5
    platform_width: float = 2.0
    spawn_x: float = 1.0
    ground_thickness: float = 1.0


@configclass
class MeshHighPlatformSequenceTerrainCfg(SubTerrainBaseCfg):
    """Flat approach followed by separate ascending platforms."""

    function = high_platform_sequence_terrain
    platform_heights: tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
    platform_start_x: float = 2.5
    platform_length: float = 1.5
    platform_gap: float = 1.5
    platform_width: float = 2.0
    spawn_x: float = 1.0
    ground_thickness: float = 1.0
