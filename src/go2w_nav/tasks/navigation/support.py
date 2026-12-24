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

    def _geometry(self, gates, root, feet, surfaces, planes, plane_mask=None, half_width=None):
        """Wheel geometry for [environment, region, wheel], including graded and convex surfaces."""
        _, z, left, right, _, _ = gates.unbind(-1)
        x, y, h = feet[:, None].unbind(-1)
        hw = self.half_width if half_width is None else half_width[:, None]
        if torch.is_tensor(hw):
            hw = hw.reshape(-1, 1, 1)
        inside = (x >= left[..., None]) & (x <= right[..., None]) & (y.abs() < hw)
        bottom = z[..., None]
        if surfaces is not None:
            center_y, pad_half_width, grade = surfaces.unbind(-1)
            on_pad = (y - center_y[..., None]).abs() <= pad_half_width[..., None]
            inside &= (pad_half_width[..., None] == 0) | on_pad
            bottom = bottom + grade[..., None] * y
            z = z + grade * root[:, 1:2]
            if planes is not None:
                heights = summit_height(planes, torch.cat((root[:, None, :2], feet[:, :, :2]), dim=1))
                use_planes = pad_half_width > 0
                if plane_mask is not None:
                    use_planes = use_planes & plane_mask[:, None]
                bottom = torch.where(use_planes[..., None], heights[:, None, 1:], bottom)
                z = torch.where(use_planes, heights[:, :1], z)
        grounded = (h - bottom - 0.086).abs() < 0.06
        return inside, grounded, root[:, 2:3] - z

    def _held(self, gate, inside, grounded, height, contacts, gravity_z, vz):
        strict, ceiling = gate[:, 4].bool(), gate[:, 5]
        support = (contacts & grounded).sum(-1) >= torch.where(strict, 4, 2)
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
        return held, pose

    def check_route(self, gates, root, feet, contacts, gravity_z, vz, surfaces, planes, ids, stage):
        # Evaluate all pads together so trailing wheels can still score on earlier ones.
        inside, grounded, height = self._geometry(gates, root, feet, surfaces, planes)
        held, _ = self._held(
            gates[ids, stage], inside[ids, stage], grounded[ids, stage], height[ids, stage],
            contacts, gravity_z, vz,
        )
        clearance = height < gates[..., 5] - 0.06
        touched = inside & grounded & contacts[:, None] & clearance[..., None]
        return held, touched

    def check(
        self,
        gate,
        root,
        feet,
        contacts,
        gravity_z,
        vz,
        surface=None,
        planes=None,
        *,
        touch_only=None,
        single_wheel_touch=None,
        plane_mask=None,
        half_width=None,
    ):
        # Single-goal terrain or historical waypoint scoring.
        surfaces = None if surface is None else surface[:, None]
        inside, grounded, height = self._geometry(gate[:, None], root, feet, surfaces, planes, plane_mask, half_width)
        inside, grounded, height = inside[:, 0], grounded[:, 0], height[:, 0]
        held, pose = self._held(gate, inside, grounded, height, contacts, gravity_z, vz)
        strict, ceiling = gate[:, 4].bool(), gate[:, 5]
        if touch_only is None:
            return held
        # Historical waypoints required all wheels on the high platform.
        one_wheel = (inside & grounded & contacts).any(-1) & (height < ceiling - 0.06)
        all_wheels = (inside & grounded & contacts).all(-1) & pose
        has_pad = torch.zeros_like(strict) if surface is None else (surface[:, 1] > 0)
        allow_single = (~strict | has_pad) if single_wheel_touch is None else (~strict | has_pad | single_wheel_touch)
        touched = torch.where(allow_single, one_wheel, all_wheels)
        return torch.where(touch_only, touched, held)
