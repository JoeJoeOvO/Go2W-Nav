"""One source of truth for mesh generation, spawn and ordered wheel-support regions.
High platform and gap use the route structure of OmniBot 3d878f3 with configurable dimensions.
"""

import numpy as np

from go2w_nav.planner.config import LEVELS, SPLITS, default_geometry

from . import bar, boulder, boxes, flat, gap, high_platform, low_pass, obstacle_field, random_rough
from . import double_bridge, slanted_landing, slope, stairs, stepping_stones
from .base import SIZE, SPAWN, Lane

BUILDERS = {
    "bar": bar.build,
    "boulder": boulder.build,
    "obstacle_field": obstacle_field.build,
    "double_bridge": double_bridge.build,
    "slanted_landing": slanted_landing.build,
    "stepping_stones": stepping_stones.build,
    "gap": gap.build,
    "high_platform": high_platform.build,
    "low_pass": low_pass.build,
    "flat": flat.build,
    "random_rough": random_rough.build,
    "boxes": boxes.build,
    "pyramid_stairs": stairs.build,
    "pyramid_stairs_inv": stairs.build,
    "hf_pyramid_slope": slope.build,
    "hf_pyramid_slope_inv": slope.build,
}


def make_lane(terrain, level, variant, seed, split, geometry=None):
    rng = np.random.default_rng([seed, SPLITS[split], level, variant])
    # Keep the canonical training layout. Held-out courses translate the whole obstacle.
    shift = 0.0 if split == "train" and variant == 0 else rng.uniform(-0.35, 0.35)
    lane = Lane(obstacle_start=(6.0 if terrain in ("gap", "slanted_landing") else 4.0) + shift)
    params = default_geometry(terrain) if geometry is None else geometry
    BUILDERS[terrain](lane, terrain, level, shift, rng, params)
    return lane


def generate(difficulty, cfg):
    lane = make_lane(
        cfg.family, min(int(difficulty * LEVELS), LEVELS - 1), cfg.variant, cfg.layout_seed, cfg.split, cfg.geometry
    )
    return lane.meshes, np.array([SPAWN, 3.0, 0.0])


def terrain_config(c):
    import isaaclab.terrains as tg
    from isaaclab.utils import configclass

    @configclass
    class LaneCfg(tg.SubTerrainBaseCfg):
        function = generate
        family: str = "flat"
        variant: int = 0
        layout_seed: int = 0
        geometry: dict = {}
        split: str = "train"

    return tg.TerrainGeneratorCfg(
        seed=c.map_seed,
        curriculum=True,
        size=SIZE,
        num_rows=LEVELS,
        num_cols=c.variants,
        border_width=2.0,
        difficulty_range=(0.0, 1.0),
        use_cache=False,
        color_scheme="none",
        sub_terrains={
            str(i): LaneCfg(
                family=c.terrain,
                geometry=c.geometry,
                variant=i,
                layout_seed=c.map_seed,
                split=c.split,
                proportion=1 / c.variants,
            )
            for i in range(c.variants)
        },
    )


def world_config(configs):
    """Translate intact 6 x 4 grids. Keep neighbouring families outside the 8 m scan."""
    import trimesh

    class World:
        def __init__(self, cfg, device):
            meshes, origins = [], []
            for i, config in enumerate(configs.values()):
                sub = terrain_config(config)
                grid = sub.class_type(cfg=sub, device=device)
                offset = np.array([128 * (i // 4 - 1.5), 64 * (i % 4 - 1.5), 0.0])
                meshes.append(grid.terrain_mesh.apply_translation(offset))
                origins.append(grid.terrain_origins + offset)
            self.terrain_mesh = trimesh.util.concatenate(meshes)
            self.terrain_origins = np.concatenate(origins, axis=1)
            self.flat_patches = {}

    cfg = terrain_config(next(iter(configs.values())))
    cfg.class_type = World
    cfg.num_cols *= len(configs)
    return cfg
