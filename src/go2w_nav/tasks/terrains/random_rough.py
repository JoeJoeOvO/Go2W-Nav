"""Random rough collision geometry and ordered gates."""

import numpy as np
import trimesh


def build(lane, terrain, level, shift, rng, params):
    x = 4 + shift
    end = x + 3
    lane.slab(0, x, 0)
    lane.slab(end, 16, 0)
    X, Y = np.meshgrid(np.linspace(x, end, 31), np.linspace(0, 6, 61))
    Z = rng.uniform(-1, 1, X.shape) * (params["amplitude"] + params["increment"] * level)
    Z[:, [0, -1]] = 0
    i = np.arange(X.size).reshape(X.shape)[:-1, :-1].flatten()
    faces = np.vstack((np.stack((i, i + 1, i + 32), 1), np.stack((i, i + 32, i + 31), 1)))
    lane.meshes.append(trimesh.Trimesh(np.stack((X, Y, Z), -1).reshape(-1, 3), faces, process=False))
    lane.gate(end + 1, 0, end + 0.05, end + 3)
