"""Flat collision geometry and ordered gates."""


def build(lane, terrain, level, shift, rng, params):
    x = 4 + shift
    lane.slab(0, 16, 0)
    lane.gate(x + 2, 0, x + 1, x + 4)
