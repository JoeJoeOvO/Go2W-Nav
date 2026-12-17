"""Thin full-width barrier with a ridge instead of a horizontal contact patch."""

import numpy as np
import trimesh


def build(lane, terrain, level, shift, rng, params):
    x = lane.obstacle_start
    end = x + params["thickness"]
    h = params["heights"][level]
    lane.slab(0, 16, 0)
    profile = [(x, 0), (end, 0), ((x + end) / 2, h)]
    points = [(u, y, z) for y in (0.0, 6.0) for u, z in profile]
    lane.meshes.append(trimesh.convex.convex_hull(np.asarray(points)))
    lane.gate(end + 1, 0, end + 0.1, end + 3)
