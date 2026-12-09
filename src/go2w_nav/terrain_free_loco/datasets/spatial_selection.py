"""Position-only collection masks; these do not certify successful behavior."""


def climb_window(platform_start_x, platform_length, spawn_x, margin=0.6):
    """Bounds relative to the terrain environment origin, located at spawn_x."""
    return platform_start_x - spawn_x - margin, platform_start_x - spawn_x + platform_length + margin


def inside_window(root_x, bounds):
    """Works with scalar, NumPy or Torch coordinates; includes both endpoints."""
    return (root_x >= bounds[0]) & (root_x <= bounds[1])


def jump_window(takeoff_line_x, target_x, margin=0.2):
    """Root-x spatial window around the commanded line and target, not success."""
    return takeoff_line_x - margin, target_x + margin
