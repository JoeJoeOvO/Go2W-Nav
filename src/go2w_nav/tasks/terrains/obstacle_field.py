"""Seeded mixed columns with a continuous reserved route and a single exit goal."""

import numpy as np
import trimesh


def layout(level, shift, rng, params):
    """Keep each post's enclosing circle clear of a hidden polyline and other posts."""
    count = params["counts"][level]
    width = params["widths"][level]
    if count < 3 or not 1.0 <= width <= 1.5:
        raise ValueError("Invalid field density or corridor width")
    sign = rng.choice([-1, 1])
    swing = min(0.90, 1.5 - width / 2)
    bends = np.array([4.25, 8.0, 11.75]) + rng.uniform(-0.28, 0.28, 3)
    ys = sign * np.array([swing, -swing, swing])
    path = np.column_stack((np.r_[1.8, bends, 14.2] + shift, np.r_[0, ys, 0]))
    # Place a column opposite each bend to break up the straight centreline.
    anchors = np.column_stack((bends + shift, -np.sign(ys) * (1.07 - swing), np.full(3, 0.18)))
    candidates = rng.uniform([2.85, -2.7, 0.14], [13.15, 2.7, 0.25], size=(1200, 3))
    candidates[:, 0] += shift
    candidates = np.vstack((anchors, candidates))
    vec = np.diff(path, axis=0)
    rel = candidates[:, None, :2] - path[None, :-1]
    t = ((rel * vec).sum(-1) / (vec * vec).sum(-1)).clip(0, 1)
    distance = np.linalg.norm(rel - t[:, :, None] * vec, axis=2).min(1)
    keep = distance >= width / 2 + candidates[:, 2]
    if not keep[:3].all():
        raise ValueError("Reserved passage intersects central posts")
    # Distribute columns across the lane and its shoulders, with no merged colliders.
    points = np.empty((count, 3))
    k = 0
    interior = 0
    for x, y, r in candidates[keep]:
        inside = abs(y) <= 1.5
        if not inside and k - interior >= count // 2:
            continue
        if np.any(((points[:k, :2] - (x, y)) ** 2).sum(1) < (points[:k, 2] + r + 0.10) ** 2):
            continue
        points[k] = (x, y, r)
        k += 1
        interior += int(inside)
        if k == count:
            return points, path
    raise ValueError("Unable to place non-overlapping columns at the requested density")


def build(lane, terrain, level, shift, rng, params):
    lane.slab(0, 16, 0)
    points, _ = layout(level, shift, rng, params)
    for k, (x, y, r) in enumerate(points):
        height = rng.uniform(0.8, 1.2) * params["height"]
        sections = (32, 32, 6, 32, 4)[k % 5]
        post = trimesh.creation.cylinder(radius=r, height=height, sections=sections)
        post.apply_translation([x, 3 + y, height / 2])
        lane.meshes.append(post)
    lane.obstacle_start = float((points[:, 0] - points[:, 2]).min())
    lane.gate(14.2 + shift, 0, 13.55 + shift, 15.6)
