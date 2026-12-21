"""Two parallel beams spanning a full-width pit between flat banks."""

from .base import SPAWN

APPROACH = 0.65


def build(lane, terrain, level, shift, rng, params):
    width = params["widths"][level]
    spacing, depth = params["spacing"], params["depth"]
    a = SPAWN + shift + APPROACH
    b = a + params["distances"][level]
    if width >= spacing or spacing + width > 3 or not 0.18 < depth < 1.3 or b > 14:
        raise ValueError("Invalid double bridge dimensions")
    lane.obstacle_start = a
    lane.pit = (a, b)
    lane.slab(0, a, 0)
    lane.slab(a, b, -depth)
    lane.slab(b, 16, 0)
    for sign in (-1, 1):
        yc = sign * spacing / 2
        lane.slab(a, b, 0, -0.18, yc, width)
        lane.decks.append([a, b, yc - width / 2, yc + width / 2, 0.0])
    lane.gate(b + 0.8, 0, b + 0.02, b + 2.0, True)
