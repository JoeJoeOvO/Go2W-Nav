"""Gap collision geometry and ordered gates."""


def build(lane, terrain, level, shift, rng, params):
    a = 6 + shift
    b = a + params["widths"][level]
    lane.slab(0, a, 0)
    lane.slab(a, b, -params["depth"])
    lane.slab(b, 16, 0)
    lane.pit = (a, b)
    lane.gate(b + 1, 0, b + 0.1, b + 3, True)
