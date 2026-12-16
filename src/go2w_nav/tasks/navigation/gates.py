import torch

from go2w_nav.planner.config import DT, LEVELS

from ..terminations import physical_failures
from ..terrains import make_lane
from .goals import current_goal
from .support import Support


class Course:
    def __init__(self, c, ids):
        self.c = c
        lanes = [
            make_lane(c.terrain, l, v, c.map_seed, c.split, c.geometry)
            for l in range(LEVELS)
            for v in range(c.variants)
        ]
        self.table = torch.tensor([a.gates for a in lanes], device=ids.device)
        self.pits = torch.tensor([a.pit for a in lanes], device=ids.device)
        self.tile = torch.zeros_like(ids)
        self.stage = torch.zeros_like(ids)
        self.support = Support(ids, c.course)
        self.unstable = torch.zeros_like(ids)
        self.inverted = torch.zeros_like(ids)
        self.body_load = torch.zeros_like(ids)

    def reset(self, ids, level, variant):
        self.tile[ids] = level * self.c.variants + variant
        for value in (self.stage, self.unstable, self.inverted, self.body_load, self.support.age, self.support.window):
            value[ids] = 0

    @property
    def gate(self):
        return self.table[self.tile, self.stage]

    def goal(self):
        return current_goal(self.gate)

    def advance(self, root, feet, contacts, gz, vz, base_load, steps, alive):
        gate = self.support.check(self.gate, root, feet, contacts, gz, vz)
        flags = physical_failures(self, root, feet, contacts, gz, vz, base_load)
        unsafe = torch.stack(list(flags.values())).any(0)
        gate &= alive & ~unsafe
        win = gate & (self.stage + 1 == self.table.shape[1])
        flags["timeout"] = (steps >= round(self.c.timeout / DT)) & ~win
        failed = alive & (unsafe | flags["timeout"])
        gate &= ~failed
        self.stage += (gate & ~win).long()
        self.support.age[gate] = 0
        self.support.window[gate] = False
        return gate, win, failed, {k: v & alive for k, v in flags.items()}
