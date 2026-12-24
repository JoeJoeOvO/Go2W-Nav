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
LEGACY_NARROW_Y = ((0.12, 0.12), (0.30, 0.30), (0.55, 0.50), (0.80, 0.75), (1.00, 0.95), (1.20, 1.10))
NARROW_Y = ((0.15, 0.15), (0.40, 0.40), (0.70, 0.70), (0.90, 0.90), (1.05, 1.05), (1.20, 1.15))


def navigation_bounds(terrain, version=3):
    if terrain == "flat":
        from ..terrains.flat import LATERAL

        return tuple((*row[:3], gy, *row[4:]) for row, gy in zip(NAVIGATION, LATERAL))
    if terrain not in NARROW_ROUTES:
        return NAVIGATION
    limits = LEGACY_NARROW_Y if version == 1 else NARROW_Y
    return tuple((r[0], dy, r[2], gy, *r[4:]) for r, (dy, gy) in zip(NAVIGATION, limits))


def sample_endpoints(terrain, bounds, edge, gates):
    """Sample on the clear approach and exit pads of single-goal routes."""
    from ..terrains.double_bridge import APPROACH

    dx, dy, yaw, gy, _, _, bearing, *_ = bounds.unbind(-1)
    u = torch.rand((len(edge), 5), device=edge.device) * 2 - 1
    goals = current_goal(gates[:, 0])[:, None]
    goals[:, 0, 1] = u[:, 1] * gy
    y = u[:, 0] * dy
    if terrain == "flat":
        # Translate both ends together so the level still defines the exact run length.
        delta = u[:, 2] * (dx * 0.4).clamp_max(0.30)
        x = edge - 2.5 + delta
        goals[:, 0, 0] += delta
    elif terrain == "double_bridge":
        # Always face +X and keep the entire robot on the bank, even at N5.
        x = (edge - APPROACH - u[:, 2].abs() * dx * 0.30).clamp_min(0.85)
        y *= 0.25
        goals[:, 0, 0] += u[:, 3] * (dx * 0.15)
        return torch.stack((x, y, torch.zeros_like(x)), -1), goals
    elif terrain == "obstacle_field":
        # Posts end at least 0.8 m from both nominal endpoints.
        delta = dx * 0.14
        x = goals[:, 0, 0] - 12.4 + u[:, 2] * delta
        goals[:, 0, 0] += u[:, 3] * delta
    else:
        raise ValueError(f"No endpoint sampler for {terrain}")
    heading = sample_heading(x, y, goals, yaw, bearing, (u[:, 4] + 1) / 2)
    return torch.stack((x, y, heading), -1), goals


def sample_route(terrain, bounds, edge, gates, *, final_goal_only, summit_half_width=None):
    """Sample the spawn and exit. Only historical routes need intermediate waypoints."""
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
    goals[:, :, 0] = gates[:, :, 0]
    goals[:, :, 2] = gates[:, :, 1]
    goals[:, -1, 0] = exit_x
    ymin, ymax = -gy, gy
    if terrain in ("gap", "slanted_landing"):
        lateral = (exit_x - x) * torch.deg2rad(crossing).tan()
        ymin, ymax = torch.maximum(ymin, y - lateral), torch.minimum(ymax, y + lateral)
    elif not final_goal_only and terrain == "boulder":
        from ..terrains.boulder import WHEEL_MARGIN

        room = (gates[:, 0, 3] - gates[:, 0, 2]) / 2 - WHEEL_MARGIN
        goals[:, 0, 0] = gates[:, 0, 0] + (2 * u[:, 3] - 1) * torch.minimum(inner, room)
        goals[:, 0, 1] = (2 * u[:, 4] - 1) * torch.minimum(gy, summit_half_width - WHEEL_MARGIN)
    elif not final_goal_only and terrain in ("high_platform", "low_pass"):
        goals[:, 0, 0] = gates[:, 0, 0] + (2 * u[:, 3] - 1) * inner
        inner_y = gy if terrain == "high_platform" else gy * 0.75
        first_y = (2 * u[:, 4] - 1) * inner_y
        goals[:, 0, 1] = first_y
        lateral = gy * 1.45
        ymin, ymax = torch.maximum(ymin, first_y - lateral), torch.minimum(ymax, first_y + lateral)
    goals[:, -1, 1] = torch.lerp(ymin, ymax, u[:, 5])

    visible = goals[:, -1:] if final_goal_only else goals
    heading = sample_heading(x, y, visible, yaw, bearing, u[:, 6])
    return torch.stack((x, y, heading), -1), goals


def sample_heading(x, y, goals, yaw, bearing, uniform):
    # Intersect yaw limits with the forward cone about the first target.
    direction = torch.atan2(goals[:, 0, 1] - y, goals[:, 0, 0] - x)
    yaw, bearing = torch.deg2rad(yaw), torch.deg2rad(bearing)
    lo, hi = torch.maximum(-yaw, direction - bearing), torch.minimum(yaw, direction + bearing)
    return torch.lerp(lo, hi, uniform)


def current_goal(gate):
    x, z = gate[:, :2].unbind(-1)
    return torch.stack((x, torch.zeros_like(x), z), -1)
