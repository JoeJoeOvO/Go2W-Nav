import torch

from ..terrains import SPAWN


# Rows N0..N5. Metres and degrees. The last two columns bound the gap approach.
#   start dx, |y|, yaw, |goal y|, exit dx min/max, bearing, inner dx, approach min, crossing
NAVIGATION = (
    (0.12, 0.15,  6, 0.15, 0.9, 1.2, 12, 0.12, 3.9,  6),
    (0.30, 0.45, 14, 0.45, 0.8, 1.5, 24, 0.20, 3.3, 12),
    (0.55, 0.85, 24, 0.85, 0.8, 1.9, 36, 0.28, 2.8, 18),
    (0.80, 1.25, 38, 1.25, 0.8, 2.4, 52, 0.34, 2.2, 25),
    (1.10, 1.70, 55, 1.70, 0.8, 2.9, 70, 0.40, 1.7, 32),
    (1.40, 2.10, 75, 2.10, 0.8, 3.5, 85, 0.45, 1.3, 38),
)


# Keep the narrower route where extra space would bypass an obstacle or miss a constrained approach.
NARROW_ROUTES = frozenset({"low_pass", "boxes", "double_bridge", "obstacle_field"})
NARROW_Y = ((0.12, 0.12), (0.30, 0.30), (0.55, 0.50), (0.80, 0.75), (1.00, 0.95), (1.20, 1.10))


def navigation_bounds(terrain):
    if terrain not in NARROW_ROUTES:
        return NAVIGATION
    return tuple((r[0], dy, r[2], gy, *r[4:]) for r, (dy, gy) in zip(NAVIGATION, NARROW_Y))


def sample_route(terrain, bounds, edge, gates, *, summit_half_width=None):
    """Sample the spawn and all targets together, in the same lane frame as support."""
    dx, dy, yaw, gy, near, far, bearing, inner, approach, crossing = bounds.unbind(-1)
    u = torch.rand((len(edge), 7), device=edge.device)
    if terrain in ("gap", "slanted_landing"):
        left = (edge - 4.9).clamp_min(0.85)
        right = edge - approach
    else:
        left = (SPAWN - dx).clamp_min(0.85)
        right = torch.minimum(SPAWN + dx, edge - 1.25)
    x = torch.lerp(left, right, u[:, 0])
    y = (2 * u[:, 1] - 1) * dy

    # The nominal exit target is 1 m past most obstacles, 2 m past the platform
    # and 1.2 m past the tunnel. Keep wheel clearance at the near support boundary.
    exit_offset = {"high_platform": 2.0, "low_pass": 1.2}.get(terrain, 1.0)
    end = gates[:, -1, 0] - exit_offset
    xmin = torch.maximum(end + near, gates[:, -1, 2] + 0.45)
    xmax = torch.maximum(end + far, gates[:, -1, 0] + 0.12)
    exit_x = torch.lerp(xmin, xmax, u[:, 2])
    goals = torch.zeros_like(gates[:, :, :3])
    goals[:, :, 2] = gates[:, :, 1]
    goals[:, -1, 0] = exit_x
    ymin, ymax = -gy, gy
    if terrain in ("gap", "slanted_landing"):
        lateral = (exit_x - x) * torch.deg2rad(crossing).tan()
        ymin, ymax = torch.maximum(ymin, y - lateral), torch.minimum(ymax, y + lateral)
    elif terrain == "boulder":
        from ..terrains.boulder import WHEEL_MARGIN

        room = (gates[:, 0, 3] - gates[:, 0, 2]) / 2 - WHEEL_MARGIN
        goals[:, 0, 0] = gates[:, 0, 0] + (2 * u[:, 3] - 1) * torch.minimum(inner, room)
        goals[:, 0, 1] = (2 * u[:, 4] - 1) * torch.minimum(gy, summit_half_width - WHEEL_MARGIN)
    elif terrain in ("high_platform", "low_pass"):
        goals[:, 0, 0] = gates[:, 0, 0] + (2 * u[:, 3] - 1) * inner
        inner_y = gy if terrain == "high_platform" else gy * 0.75
        first_y = (2 * u[:, 4] - 1) * inner_y
        goals[:, 0, 1] = first_y
        lateral = gy * 1.45
        ymin, ymax = torch.maximum(ymin, first_y - lateral), torch.minimum(ymax, first_y + lateral)
    goals[:, -1, 1] = torch.lerp(ymin, ymax, u[:, 5])

    # Intersect yaw limits with the forward cone about the first target.
    direction = torch.atan2(goals[:, 0, 1] - y, goals[:, 0, 0] - x)
    yaw, bearing = torch.deg2rad(yaw), torch.deg2rad(bearing)
    lo, hi = torch.maximum(-yaw, direction - bearing), torch.minimum(yaw, direction + bearing)
    heading = torch.lerp(lo, hi, u[:, 6])
    return torch.stack((x, y, heading), -1), goals


def current_goal(gate):
    x, z = gate[:, :2].unbind(-1)
    return torch.stack((x, torch.zeros_like(x), z), -1)
