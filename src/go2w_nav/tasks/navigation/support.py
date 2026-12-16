import torch

from go2w_nav.planner.config import CourseConfig


class Support:
    def __init__(self, ids, limits=None):
        self.limits = limits or CourseConfig()
        self.window = torch.zeros(len(ids), self.limits.hold_steps, device=ids.device, dtype=torch.bool)
        self.age = torch.zeros_like(ids)

    def check(self, gate, root, feet, contacts, gravity_z, vz):
        _, z, left, right, strict, ceiling = gate.unbind(-1)
        strict = strict.bool()
        x, y, h = feet.unbind(-1)
        region = ((x >= left[:, None]) & (x <= right[:, None]) & (y.abs() < 1.5)).all(-1)
        grounded = (h - z[:, None] - 0.086).abs() < 0.06
        support = (contacts & grounded).sum(-1) >= torch.where(strict, 4, 2)
        height = root[:, 2] - z
        pose = (height > 0.18) & (height < 0.60) & (height < ceiling - 0.06) & (gravity_z < -0.87758256)
        stable = region & pose & (vz.abs() < torch.where(strict, 0.3, 0.8))
        self.age = torch.where(stable, self.age + 1, 0)
        self.window = self.window.roll(1, 1)
        self.window[:, 0] = stable & support
        return (
            (self.age >= self.limits.hold_steps)
            & support
            & (self.window.sum(-1) >= torch.where(strict, self.limits.hold_steps, self.limits.support_steps))
        )
