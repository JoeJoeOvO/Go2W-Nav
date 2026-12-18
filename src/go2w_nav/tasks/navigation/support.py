import torch

from go2w_nav.planner.config import CourseConfig


def summit_height(planes, xy):
    """Exact convex rock surface for each point inside the summit support box."""
    a, b, c = planes.unbind(-1)
    return (a[:, None] * xy[:, :, 0:1] + b[:, None] * xy[:, :, 1:2] + c[:, None]).amin(-1)


class Support:
    def __init__(self, ids, limits=None, *, half_width=1.5):
        self.half_width = half_width
        self.limits = limits or CourseConfig()
        self.window = torch.zeros(len(ids), self.limits.hold_steps, device=ids.device, dtype=torch.bool)
        self.age = torch.zeros_like(ids)

    def check(self, gate, root, feet, contacts, gravity_z, vz, surface=None, planes=None, *, touch_only=None):
        _, z, left, right, strict, ceiling = gate.unbind(-1)
        strict = strict.bool()
        x, y, h = feet.unbind(-1)
        inside = (x >= left[:, None]) & (x <= right[:, None]) & (y.abs() < self.half_width)
        bottom = z[:, None]
        if surface is not None:
            center_y, half_width, grade = surface.unbind(-1)
            on_pad = (y - center_y[:, None]).abs() <= half_width[:, None]
            inside &= (half_width[:, None] == 0) | on_pad
            bottom = bottom + grade[:, None] * y
            z = z + grade * root[:, 1]
            if planes is not None:
                heights = summit_height(planes, torch.cat((root[:, None, :2], feet[:, :, :2]), dim=1))
                # The exit shares the same batch but has no summit width.
                bottom = torch.where(half_width[:, None] > 0, heights[:, 1:], bottom)
                z = torch.where(half_width > 0, heights[:, 0], z)
        grounded = (h - bottom - 0.086).abs() < 0.06
        support = (contacts & grounded).sum(-1) >= torch.where(strict, 4, 2)
        height = root[:, 2] - z
        pose = (height > 0.18) & (height < 0.60) & (height < ceiling - 0.06) & (gravity_z < -0.87758256)
        stable = inside.all(-1) & pose & (vz.abs() < torch.where(strict, 0.3, 0.8))
        self.age = torch.where(stable, self.age + 1, 0)
        self.window = self.window.roll(1, 1)
        self.window[:, 0] = stable & support
        held = (
            (self.age >= self.limits.hold_steps)
            & support
            & (self.window.sum(-1) >= torch.where(strict, self.limits.hold_steps, self.limits.support_steps))
        )
        if touch_only is None:
            return held
        # The same wheel must be in bounds, at surface height and in contact.
        # Keep the low-pass clearance check even when passing at speed.
        touched = (inside & grounded & contacts).any(-1) & (height < ceiling - 0.06)
        return torch.where(touch_only, touched, held)
