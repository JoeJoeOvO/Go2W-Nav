"""Slope collision geometry and ordered gates."""

import trimesh


def build(lane, terrain, level, shift, rng, params):
    x = 4 + shift
    sign = 1 if terrain.endswith("_inv") else -1
    lane.slab(0, x, 0)
    end, z = x + 2, sign * (params["rise"] + params["increment"] * level)
    vertices = [[x, 0, 0], [end, 0, z], [end, 6, z], [x, 6, 0]]
    lane.meshes.append(trimesh.Trimesh(vertices, [[0, 1, 2], [0, 2, 3]], process=False))
    lane.slab(end, 16, z)
    lane.gate(end + 1, z, end + 0.05, end + 3)
