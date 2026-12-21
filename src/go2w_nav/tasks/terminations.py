import torch

WHEEL_HALF_WIDTH = 0.0225


def wheel_center_offsets(foot_names) -> tuple[float, ...]:
    """USD collision cylinder axial offset (+0.048 m left, -0.048 m right along local wheel Y axle)."""
    offsets = []
    for name in foot_names:
        if "L_foot" in name:
            offsets.append(0.048)
        elif "R_foot" in name:
            offsets.append(-0.048)
        else:
            raise ValueError(f"Cannot resolve left/right USD wheel offset for body '{name}'")
    return tuple(offsets)


def wheel_cylinder_centers(body_pos_w: torch.Tensor, body_quat_w: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """Shift wheel link origins along each wheel's world-frame Y axle to the true USD collision cylinder centers."""
    w, x, y, z = body_quat_w.unbind(dim=-1)
    axle = torch.stack((2 * (x * y - w * z), 1 - 2 * (x.square() + z.square()), 2 * (y * z + w * x)), dim=-1)
    return body_pos_w + axle * offsets[None, :, None]


def _in_true_void(
    px: torch.Tensor,
    py: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    exit_near: torch.Tensor | None,
    exit_far: torch.Tensor | None,
    decks: torch.Tensor | None,
    *,
    deck_margin: float = WHEEL_HALF_WIDTH,
    wall_expand: float = 0.0,
) -> torch.Tensor:
    has_pit = (b > a)[:, None]
    in_span = has_pit & (px > (a[:, None] - wall_expand)) & (px < (b[:, None] + wall_expand))
    if exit_near is not None and exit_far is not None:
        has_exit = (exit_far > exit_near)[:, None]
        in_span |= has_exit & (px > (exit_near[:, None] - wall_expand)) & (px < (exit_far[:, None] + wall_expand))
    if decks is None:
        return in_span
    valid_deck = (decks[..., 1] > decks[..., 0])[:, None, :]
    on_deck = (
        valid_deck
        & (px[..., None] >= decks[:, None, :, 0] - deck_margin)
        & (px[..., None] <= decks[:, None, :, 1] + deck_margin)
        & (py[..., None] >= decks[:, None, :, 2] - deck_margin)
        & (py[..., None] <= decks[:, None, :, 3] + deck_margin)
    ).any(dim=-1)
    return in_span & ~on_deck


def physical_failures(
    course,
    root,
    feet,
    contacts,
    gz,
    vz,
    base_load,
    *,
    prev_feet=None,
    foot_forces_hist=None,
    leg_forces_hist=None,
):
    a, b = course.pits[course.tile].unbind(-1)
    x, y, z = root.unbind(-1)
    over_pit = (b > a) & (x > a) & (x < b)
    exit_near = exit_far = None
    if course.exit_pits is not None:
        exit_near, exit_far = course.exit_pits[course.tile].unbind(-1)
        over_pit |= (exit_far > exit_near) & (x > exit_near) & (x < exit_far)

    decks = None if getattr(course, "decks", None) is None else course.decks[course.tile]
    grade = (
        course.surfaces[course.tile, 0, 2][:, None]
        if getattr(course, "surfaces", None) is not None
        else None
    )

    # Check 5 ms sub-tick swept wheel cylinder trajectory across [prev_feet, feet] to prevent 20 ms aliasing.
    samples = (
        [prev_feet + s * (feet - prev_feet) for s in (0.25, 0.50, 0.75, 1.0)]
        if prev_feet is not None
        else [feet]
    )
    wheel_in_pit = torch.zeros_like(over_pit)
    sub_lip_void = torch.zeros_like(feet[:, :, 0], dtype=torch.bool)
    for sample_pts in samples:
        sx, sy, sz = sample_pts.unbind(-1)
        lip_z = torch.zeros_like(sy) if grade is None else torch.minimum(torch.zeros_like(sy), grade * sy)
        void_mask = _in_true_void(
            sx, sy, a, b, exit_near, exit_far, decks, deck_margin=WHEEL_HALF_WIDTH, wall_expand=0.0
        )
        # True-void wheel drop: axle below local_lip - 0.01 m (>9.6 cm below normal +0.086 m rolling center).
        wheel_in_pit |= (void_mask & (sz < lip_z - 0.01)).any(dim=-1)
        near_wall_void = _in_true_void(
            sx, sy, a, b, exit_near, exit_far, decks, deck_margin=0.005, wall_expand=0.03
        )
        sub_lip_void |= near_wall_void & (sz < lip_z + 0.045)

    # Inner pit-wall climbing: wheel dropped >4.1 cm into pit void and pushes/hooks inner vertical trench wall.
    pit_wall_climb = torch.zeros_like(over_pit)
    if foot_forces_hist is not None:
        f_xy = foot_forces_hist[..., :2].norm(dim=-1)
        f_z = foot_forces_hist[..., 2].relu()
        wall_push = ((f_xy > 1.5 * f_z) & (f_xy > 0.30)).any(dim=1)
        pit_wall_climb |= (sub_lip_void & wall_push).any(dim=-1)
    if leg_forces_hist is not None:
        leg_hook = (leg_forces_hist > 0.25).any(dim=1).any(dim=-1)
        pit_wall_climb |= sub_lip_void.any(dim=-1) & leg_hook

    course.inverted = (course.inverted + 1) * (gz > 0)
    course.body_load = (course.body_load + 1) * (base_load > 0.35)
    recovering = (vz > 0.02) & ((contacts & (feet[:, :, 2] > z[:, None] - 0.22)).any(-1))
    course.unstable = (course.unstable + 1) * ((gz > -0.30) & ~recovering)
    hw = getattr(course, "env_half_width", None)
    if hw is None:
        hw = course.half_width
    flags = {
        "outside": (y.abs() > hw) | (x < 0.3) | (x > 15.7),
        "pit": (
            (over_pit & (z < 0.05))
            | wheel_in_pit
            | pit_wall_climb
            | (z < torch.minimum(course.gate[:, 1], torch.zeros_like(z)) - 0.35)
        ),
        "fall": (course.inverted >= 10) | (course.unstable >= 25) | (course.body_load >= 25),
    }
    return flags
