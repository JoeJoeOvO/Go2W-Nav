"""Stairs collision geometry and ordered gates."""


def build(lane, terrain, level, shift, rng, params):
    x = 4 + shift
    sign = 1 if terrain.endswith("_inv") else -1
    lane.slab(0, x, 0)
    rise = sign * (params["height"] + params["increment"] * level)
    for i in range(5):
        lane.slab(x + 0.3 * i, x + 0.3 * (i + 1), rise * (i + 1))
    end, z = x + 1.5, 5 * rise
    lane.slab(end, 16, z)
    lane.gate(end + 1, z, end + 0.05, end + 3)
