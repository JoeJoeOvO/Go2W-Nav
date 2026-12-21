"""Staggered square pads. The configured gap is the longitudinal edge spacing."""


def build(lane, terrain, level, shift, rng, params):
    n = params["counts"][level]
    side = params["sides"][level]
    gap, depth = params["gaps"][level], params["depth"]
    offset = params["offsets"][level] * (-1 if shift < 0 else 1)
    a = lane.obstacle_start
    b = a + n * side + (n + 1) * gap
    if b > 12.0 or abs(offset) + side / 2 > 1.5 or depth >= 1.3:
        raise ValueError("Invalid stone course extents")
    lane.slab(0, a, 0)
    lane.slab(a, b, -depth)
    lane.slab(b, 16, 0)
    lane.pit = (a, b)
    for k in range(n):
        left = a + gap + k * (side + gap)
        y = offset * (-1) ** k
        lane.slab(left, left + side, 0, -depth, y, side)
        lane.decks.append([left, left + side, y - side / 2, y + side / 2, 0.0])
        lane.gate(left + side / 2, 0, left, left + side, True, y=y, half_width=side / 2)
    lane.gate(b + 1, 0, b + 0.1, b + 3, True)
