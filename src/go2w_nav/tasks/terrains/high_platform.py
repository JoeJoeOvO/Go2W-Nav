"""High platform collision geometry and ordered gates."""


def build(lane, terrain, level, shift, rng, params):
    x = 4 + shift
    h = params["heights"][level]
    lane.slab(0, 16, 0)
    lane.slab(x, x + 2, h, 0.0)
    lane.gate(x + 1, h, x + 0.1, x + 1.9, True)
    lane.gate(x + 4, 0, x + 3.2, x + 5.2, True)
