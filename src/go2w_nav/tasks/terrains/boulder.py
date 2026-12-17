"""An irregular faceted rock with a progressively smaller upper surface."""

import math

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

# The nominal wheel centres are about 0.28 m from the body centre in plan.
WHEEL_MARGIN = 0.30


def summit(lane, rock, ring, cx, rx):
    """Inscribe the wheel support box in the actual top ring, in lane coordinates."""
    ring = np.asarray(ring)[:, :2] - [cx, 3]
    edges = ConvexHull(ring).equations
    half = np.array([0.80 * rx, 0.56])
    scale = np.min(-edges[:, 2] / (np.abs(edges[:, :2]) @ half))
    hx, hy = half * min(1.0, 0.98 * scale)
    if min(hx, hy) <= WHEEL_MARGIN:
        raise ValueError("Boulder summit too small for a safe wheel footprint")

    # A convex hull's upper surface is the minimum of its upward-facing planes.
    # Keep only facets whose XY bounds intersect the support box.
    triangles = rock.triangles - [0, 3, 0]
    keep = (
        (rock.face_normals[:, 2] > 1e-6)
        & (triangles[:, :, 0].max(1) >= cx - hx)
        & (triangles[:, :, 0].min(1) <= cx + hx)
        & (triangles[:, :, 1].max(1) >= -hy)
        & (triangles[:, :, 1].min(1) <= hy)
    )
    normals = rock.face_normals[keep]
    slopes = -normals[:, :2] / normals[:, 2:]
    p = triangles[keep, 0]
    intercept = p[:, 2] - (slopes * p[:, :2]).sum(1)
    lane.summit_planes = np.column_stack((slopes, intercept)).tolist()
    z = float((slopes[:, 0] * cx + intercept).min())
    lane.gate(cx, z, cx - hx, cx + hx, True, half_width=float(hy))


def build(lane, terrain, level, shift, rng, params):
    lane.slab(0, 16, 0)
    h = params["heights"][level]
    rx = params["top_spans"][level] / 2
    center = lane.obstacle_start + 1.4
    # Keep the canonical shape comparable across levels, vary held-out layouts.
    if shift == 0:
        rng = np.random.default_rng(42)
    vertices = []
    count = 11
    for ax, ay, z in ((1.26, 1.96, 0), (1.07, 1.7, 0.62), (rx, 1.05, 0.96)):
        for a in np.linspace(0, 2 * math.pi, count, endpoint=False):
            k = rng.uniform(0.93, 1.06)
            vertices.append(
                (center + ax * k * math.cos(a) - 0.18 * z, 3 + ay * k * math.sin(a), h * z * rng.uniform(0.91, 1.04))
            )
    vertices.append((center - 0.15, 3.12, h))
    rock = trimesh.convex.convex_hull(np.asarray(vertices))
    lane.meshes.append(rock)
    lane.obstacle_start = float(rock.bounds[0, 0])
    end = float(rock.bounds[1, 0])
    summit(lane, rock, vertices[-count - 1 : -1], center - 0.18 * 0.96, rx)
    lane.gate(end + 1, 0, end + 0.1, end + 3)
