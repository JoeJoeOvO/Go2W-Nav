import torch

from go2w_nav.planner.config import DT, LEVELS

from ..terminations import physical_failures
from ..terrains import make_lane
from .goals import NAVIGATION, current_goal, sample_route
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
        self.ids = ids
        self.randomized = c.randomize_navigation and c.terrain != "flat"
        if self.randomized:
            self.edges = self.table.new_tensor([lane.obstacle_start for lane in lanes])
            self.bounds = self.table.new_tensor(NAVIGATION)
            self.targets = self.table.new_zeros(len(ids), self.table.shape[1], 3)
            self.route_gates = self.table.new_zeros(len(ids), *self.table.shape[1:])
            self.spawn = self.table.new_zeros(len(ids), 3)
        self.radii = None
        if c.course.goal_radii is not None:
            self.radii = torch.tensor(c.course.goal_radii, device=ids.device, dtype=torch.float32)
            self.goal_radius = torch.zeros_like(ids, dtype=torch.float32)
        self.support = Support(ids, c.course)
        self.unstable = torch.zeros_like(ids)
        self.inverted = torch.zeros_like(ids)
        self.body_load = torch.zeros_like(ids)

    def reset(self, ids, level, variant):
        tile = level * self.c.variants + variant
        self.tile[ids] = tile
        nav = level if self.c.nav_level is None else torch.full_like(level, self.c.nav_level)
        if self.radii is not None:
            self.goal_radius[ids] = self.radii[nav]
        if self.randomized:
            gates = self.table[tile]
            spawn, goals = sample_route(self.c.terrain, self.bounds[nav], self.edges[tile], gates)
            gates[:, :, 0] = goals[:, :, 0]
            # Extend only the far end of the exit pad for the longest routes.
            gates[:, -1, 3] = torch.maximum(gates[:, -1, 3], goals[:, -1, 0] + 0.45)
            self.spawn[ids], self.targets[ids], self.route_gates[ids] = spawn, goals, gates
        for value in (self.stage, self.unstable, self.inverted, self.body_load, self.support.age, self.support.window):
            value[ids] = 0

    @property
    def gate(self):
        if self.randomized:
            return self.route_gates[self.ids, self.stage]
        return self.table[self.tile, self.stage]

    def goal(self):
        if self.randomized:
            return self.targets[self.ids, self.stage]
        return current_goal(self.gate)

    def advance(self, root, feet, contacts, gz, vz, base_load, steps, alive, *, goal_distance=None):
        target = self.gate
        gate = self.support.check(target, root, feet, contacts, gz, vz)
        # Keep the support history independent of the current distance to the waypoint.
        if self.radii is not None:
            if goal_distance is None:
                goal_distance = (self.goal() - root)[:, :2].norm(dim=-1)
            gate &= goal_distance <= self.goal_radius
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
