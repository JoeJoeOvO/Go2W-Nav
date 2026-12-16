"""Low pass collision geometry and ordered gates."""


def build(lane, terrain, level, shift, rng, params):
    x = 4 + shift
    h = params["clearance"] - params["decrement"] * level
    lane.slab(0, 16, 0)
    lane.slab(x, x + 2.4, h + 0.1, h)
    for side in (-1.6, 1.6):
        lane.slab(x, x + 2.4, h, 0.0, side, 0.2)
    lane.gate(x + 1.2, 0, x + 0.05, x + 2.35, ceiling=h)
    lane.gate(x + 3.6, 0, x + 2.5, x + 5.0)
