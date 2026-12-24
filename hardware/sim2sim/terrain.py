"""Adapt one Isaac Lab training lane to MuJoCo without importing Isaac Sim."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import TYPE_CHECKING

import numpy as np

# Also support standalone imports with just hardware/ on sys.path.
_src = str(Path(__file__).resolve().parents[2] / "src")
if _src not in sys.path:
    sys.path.insert(0, _src)

from go2w_nav.common.skill_components.envs import TERRAIN_FRICTION
from go2w_nav.planner.config import LEVELS, PROFILE_NAMES, SPLITS, TERRAINS, PlannerConfig, resolve_run

if TYPE_CHECKING:
    from go2w_nav.tasks.terrains import Lane
    from go2w_nav.tasks.navigation.gates import Course

ALIASES = {short: family for family, short in PROFILE_NAMES.items()}
SUPPORTED_SIM2SIM_TERRAINS = TERRAINS


def add_terrain_args(parser):
    parser.add_argument("--terrain", choices=(*SUPPORTED_SIM2SIM_TERRAINS, *ALIASES), default="flat")
    parser.add_argument("--level", type=int, choices=range(LEVELS), default=3)
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument("--variant", type=int, default=0, help="训练地形布局编号，从 0 开始")
    parser.add_argument("--map-seed", type=int, help="地图种子，默认使用训练配置")
    parser.add_argument("--navigation-seed", type=int, help="使用训练采样器生成起点、朝向和目标，省略时用标准路线")


@dataclass
class Route:
    config: PlannerConfig
    level: int
    variant: int
    navigation_seed: int | None
    lane: Lane
    spawn: tuple[float, float, float]
    waypoints: np.ndarray
    course: Course | None = None

    @property
    def fall_height(self):
        # A descending lane ends below the spawn. Match physical_failures' Z datum.
        return min(0., self.lane.gates[-1][1]) - 0.35

    def training_course(self):
        """Use the training sampler and gate state machine on CPU, one environment."""
        if self.course is None:
            import torch
            from go2w_nav.tasks.navigation.gates import Course

            ids = torch.zeros(1, dtype=torch.long, device="cpu")
            course = Course(self.config, ids)
            with torch.random.fork_rng(devices=[]):
                if self.navigation_seed is not None:
                    torch.random.default_generator.manual_seed(self.navigation_seed)
                course.reset(ids, ids + self.level, ids + self.variant)
            self.course = course
        return self.course


def make_route(terrain, level, *, variant=0, split="train", map_seed=None, navigation_seed=None,
               flat_distance=None, goal_y=0., spawn_yaw=0.):
    from go2w_nav.tasks.terrains import SIZE, SPAWN, make_lane
    from go2w_nav.tasks.terrains.double_bridge import APPROACH

    family = ALIASES.get(terrain, terrain)
    if family not in TERRAINS or split not in SPLITS:
        raise ValueError(f"Unknown terrain or split: {terrain}/{split}")
    cfg = PlannerConfig.from_mapping(resolve_run(family, None, None)[0])
    if (type(level) is not int or level not in range(LEVELS)
            or type(variant) is not int or variant not in range(cfg.variants)):
        raise ValueError(f"Invalid level {level} or variant {variant}")
    if not np.isfinite([goal_y, spawn_yaw]).all() or abs(goal_y) >= SIZE[1]/2:
        raise ValueError("Invalid goal or initial heading")
    if map_seed is not None:
        cfg.map_seed = map_seed
    cfg.split = split
    cfg.randomize_navigation = navigation_seed is not None
    if cfg.randomize_navigation and (flat_distance is not None or goal_y or spawn_yaw):
        raise ValueError("Sampled navigation cannot be combined with manual route overrides")
    lane = make_lane(family, level, variant, cfg.map_seed, split, cfg.geometry)
    # Training's lane origin is the left edge in X and the centreline in Y.
    x = lane.obstacle_start - APPROACH if family == "double_bridge" else SPAWN
    goals = np.array([[g[0], s[0], g[1]] for g, s in zip(lane.gates, lane.surfaces)], dtype=np.float32)
    if flat_distance is not None:
        if family != "flat" or not 0 < flat_distance < SIZE[0] - x:
            raise ValueError("flat_distance must lead to a point inside the flat lane")
        goals[-1, 0] = x + flat_distance
    goals[-1, 1] = goal_y
    route = Route(cfg, level, variant, navigation_seed, lane, (x, 0., spawn_yaw), goals)
    if cfg.randomize_navigation:
        course = route.training_course()
        route.spawn = tuple(course.spawn[0].tolist())
        route.waypoints = course.targets[0, :len(goals)].numpy().copy()
    return route


def _numbers(values):
    return " ".join(f"{v:.12g}" for v in np.ravel(values))


def _heightfield(name, vertices, faces):
    """Encode open regular grids, including the two-triangle slope, with the source diagonal."""
    x, y, z = vertices.T
    xs, ix = np.unique(x, return_inverse=True)
    ys, iy = np.unique(y, return_inverse=True)
    rows, cols = len(ys), len(xs)
    indices = iy * cols + ix
    if (min(rows, cols) < 2 or len(np.unique(indices)) != len(vertices) or rows * cols != len(vertices)
            or any(not np.allclose(np.diff(a), a[1] - a[0]) for a in (xs, ys))):
        raise ValueError("Unsupported non-regular terrain grid")
    # A changed triangulation cannot be represented by this hfield.
    i = np.arange(rows * cols).reshape(rows, cols)[:-1, :-1].ravel()
    expected = np.vstack((np.stack((i, i+1, i+cols+1), 1), np.stack((i, i+cols, i+cols+1), 1)))
    if sorted(map(tuple, np.sort(indices[faces], axis=1))) != sorted(map(tuple, expected)):
        raise ValueError("Heightfield topology differs from the training mesh")
    h = np.empty((rows, cols))
    h[iy, ix] = z
    centre = [(xs[0]+xs[-1])/2, (ys[0]+ys[-1])/2, z.min()]
    size = [np.ptp(xs)/2, np.ptp(ys)/2, np.ptp(z), 0.1]
    # MuJoCo normalizes the elevation and reads XML rows from +Y to -Y.
    asset = (f'<hfield name="{name}" nrow="{rows}" ncol="{cols}" size="{_numbers(size)}" '
             f'elevation="{_numbers(h[::-1])}"/>')
    return asset, f'type="hfield" hfield="{name}" pos="{_numbers(centre)}"'


def collision_xml(lane):
    from go2w_nav.tasks.terrains import SIZE

    assets, geoms = [], []
    for index, mesh in enumerate(lane.meshes):
        name = "floor" if not index else f"terrain_{index}"
        v = mesh.vertices - [0, SIZE[1] / 2, 0]
        lo, hi = v.min(0), v.max(0)
        if not mesh.is_watertight:
            asset, shape = _heightfield(name, v, mesh.faces)
            assets.append(asset)
        elif len(v) == 8 and np.all((v == lo) | (v == hi)) and mesh.is_convex:
            shape = (f'type="box" pos="{_numbers((hi+lo)/2)}" size="{_numbers((hi-lo)/2)}" '
                     'material="mat_grid"')
        else:
            if not mesh.is_convex:
                raise ValueError("Refusing to replace non-convex terrain with its convex hull")
            # Keep the thin bar ridge, rock facets, banked deck and polygonal posts.
            centre = (lo + hi) / 2
            assets.append(f'<mesh name="{name}" vertex="{_numbers(v-centre)}" face="{_numbers(mesh.faces)}"/>')
            shape = f'type="mesh" mesh="{name}" pos="{_numbers(centre)}"'
        geoms.append(f'    <geom name="{name}" {shape} group="0" rgba="0.32 0.44 0.56 1"/>')
    return "\n".join(assets), geoms
