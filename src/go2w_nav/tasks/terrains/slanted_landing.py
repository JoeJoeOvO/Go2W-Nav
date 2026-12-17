"""An isolated banked deck between two equal gaps, left high in the travel frame."""

import math

import numpy as np
import trimesh


def build(lane, terrain, level, shift, rng, params):
    width = params["widths"][level]
    a = lane.obstacle_start
    b = a + width
    deck_end = b + params["deck"]
    end = deck_end + width
    grade = math.tan(math.radians(params["angles_deg"][level]))
    depth = params["depth"]
    if end > 12 or depth >= 1.3 or 3 * grade >= depth:
        raise ValueError("Invalid bank or pit geometry")
    lane.pit = (a, b)
    lane.exit_pit = (deck_end, end)
    lane.slab(0, a, 0)
    lane.slab(a, end, -depth)
    # A single planar top, vertical faces at both takeoff and landing edges.
    points = [(x, y + 3, z) for x in (b, deck_end) for y in (-3, 3) for z in (-depth, y * grade)]
    lane.meshes.append(trimesh.convex.convex_hull(np.asarray(points)))
    lane.slab(end, 16, 0)
    lane.gate((b + deck_end) / 2, 0, b, deck_end, True, grade=grade)
    lane.gate(end + 1, 0, end + 0.05, end + 3)
