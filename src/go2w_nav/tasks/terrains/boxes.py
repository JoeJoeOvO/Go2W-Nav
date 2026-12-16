"""Boxes collision geometry and ordered gates."""

import numpy as np


def build(lane, terrain, level, shift, rng, params):
    x = 4 + shift
    end = x + 3
    lane.slab(0, 16, 0)
    for a in np.arange(6):
        for b in np.arange(8):
            lane.slab(
                x + a * 0.5,
                x + a * 0.5 + 0.45,
                rng.uniform(0.1, 1) * (params["height"] + params["increment"] * level),
                0.0,
                b * 0.5 - 1.75,
                0.45,
            )
    lane.gate(end + 1, 0, end + 0.05, end + 3)
