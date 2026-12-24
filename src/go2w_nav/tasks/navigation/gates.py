import torch

from go2w_nav.planner.config import DT, LEVELS

from ..terminations import physical_failures
from ..terrains import make_lane
from .goals import NARROW_ROUTES, current_goal, navigation_bounds, sample_endpoints, sample_route
from .support import Support, summit_height


class Course:
    def __init__(self, c, ids):
        self.c = c
        self._init_finish(ids)
        lanes = [
            make_lane(c.terrain, l, v, c.map_seed, c.split, c.geometry)
            for l in range(LEVELS)
            for v in range(c.variants)
        ]
        if c.course.strict_finish:
            # Mark each real exit before padding variable-length routes. Keep intermediate rules intact.
            for lane in lanes:
                lane.gates[-1][4] = 1.0
        # Stone counts vary across levels. Right-align
        # the exit at the last slot for sampling, but never require padded gates.
        counts = [len(a.gates) for a in lanes]
        self.counts = torch.tensor(counts, device=ids.device)
        width = max(counts)
        self._init_regions(ids, width)
        self.table = torch.tensor(
            [a.gates + [a.gates[-1]] * (width - len(a.gates)) for a in lanes], device=ids.device, dtype=torch.float32
        )
        self.surfaces = None
        self.legacy_navigation = c.course.navigation_version == 1
        self.touch_intermediates = c.terrain in ("stepping_stones", "slanted_landing")
        self.instant_intermediates = width > 1 and (self.touch_intermediates or not self.legacy_navigation)
        if self.touch_intermediates or c.terrain == "boulder":
            self.surfaces = self.table.new_tensor(
                [a.surfaces + [a.surfaces[-1]] * (width - len(a.gates)) for a in lanes]
            )
        self.summit_planes = None
        if c.terrain == "boulder":
            size = max(len(a.summit_planes) for a in lanes)
            self.summit_planes = self.table.new_tensor(
                [a.summit_planes + [a.summit_planes[-1]] * (size - len(a.summit_planes)) for a in lanes]
            )
        self.pits = torch.tensor([a.pit for a in lanes], device=ids.device)
        self.exit_pits = None
        if c.terrain == "slanted_landing":
            self.exit_pits = self.table.new_tensor([a.exit_pit for a in lanes])
        max_decks = max((len(a.decks) for a in lanes), default=0)
        if max_decks > 0:
            dummy_deck = [-10.0, -10.0, -10.0, -10.0, 0.0]
            self.decks = self.table.new_tensor(
                [a.decks + [dummy_deck] * (max_decks - len(a.decks)) for a in lanes]
            )
        else:
            self.decks = None
        self.tile = torch.zeros_like(ids)
        self.stage = torch.zeros_like(ids)
        self.ids = ids
        self.randomized = c.randomize_navigation or c.terrain == "double_bridge"
        if self.randomized:
            self.edges = self.table.new_tensor([lane.obstacle_start for lane in lanes])
            self.bounds = self.table.new_tensor(navigation_bounds(c.terrain, c.course.navigation_version))
            self.targets = self.table.new_zeros(len(ids), self.table.shape[1], 3)
            self.route_gates = self.table.new_zeros(len(ids), *self.table.shape[1:])
            self.spawn = self.table.new_zeros(len(ids), 3)
        self.radii = None
        if c.course.goal_radii is not None:
            self.radii = torch.tensor(c.course.goal_radii, device=ids.device, dtype=torch.float32)
            self.goal_radius = torch.zeros_like(ids, dtype=torch.float32)
        self.half_width = 1.5 if c.terrain in NARROW_ROUTES else 2.5
        self.support = Support(ids, c.course, half_width=self.half_width)
        self.unstable = torch.zeros_like(ids)
        self.inverted = torch.zeros_like(ids)
        self.body_load = torch.zeros_like(ids)

    def _init_finish(self, ids):
        self.final_goal_only = self.c.course.navigation_version >= 3
        self.stop_speed = self.c.course.final_stop_speed
        if self.stop_speed is not None:
            self.stop_ticks = torch.zeros_like(ids)
            self.reached_finish = torch.zeros_like(ids, dtype=torch.bool)

    def _init_regions(self, ids, width):
        self.new_wheels = None
        self.wheel_history = None
        if self.final_goal_only and width > 1:
            # Never include the exit or any padding in the wheel credits.
            self.region_index = torch.arange(width - 1, device=ids.device)
            self.wheel_history = torch.zeros(len(ids), width - 1, 4, dtype=torch.bool, device=ids.device)
            self.new_wheels = torch.zeros_like(ids)

    def _reset_progress(self, ids):
        if self.wheel_history is not None:
            self.wheel_history[ids] = False
            self.new_wheels[ids] = 0
        if self.stop_speed is not None:
            self.stop_ticks[ids] = 0
            self.reached_finish[ids] = False
        for value in (self.stage, self.unstable, self.inverted, self.body_load, self.support.age, self.support.window):
            value[ids] = 0

    def reset(self, ids, level, variant):
        tile = level * self.c.variants + variant
        self.tile[ids] = tile
        nav = level if self.c.nav_level is None else torch.full_like(level, self.c.nav_level)
        if self.radii is not None:
            self.goal_radius[ids] = self.radii[nav]
        if self.randomized:
            gates = self.table[tile]
            if (
                not self.legacy_navigation
                and self.c.randomize_navigation
                and self.c.terrain in ("flat", "double_bridge", "obstacle_field")
            ):
                spawn, goals = sample_endpoints(self.c.terrain, self.bounds[nav], self.edges[tile], gates)
            elif self.c.terrain == "flat":
                from ..terrains.flat import LATERAL

                spawn = gates.new_zeros((len(ids), 3))
                spawn[:, 0] = self.edges[tile] - 2.5
                goals = current_goal(gates[:, 0])[:, None]
                goals[:, 0, 1] = (torch.rand_like(level, dtype=torch.float32) * 2 - 1) * gates.new_tensor(LATERAL)[nav]
            elif self.c.terrain in ("double_bridge", "obstacle_field"):
                spawn = gates.new_zeros((len(ids), 3))
                goals = current_goal(gates[:, 0])[:, None]
                if self.c.terrain == "double_bridge":
                    from ..terrains.double_bridge import APPROACH

                    spawn[:, 0] = self.edges[tile] - APPROACH
                    if self.legacy_navigation:
                        spawn[:, 2] = torch.pi / 2
                        if self.c.randomize_navigation:
                            spawn[torch.rand_like(spawn[:, 0]) < 0.5, 2] *= -1
                else:
                    spawn[:, 0] = gates[:, 0, 0] - 12.4
            else:
                half_width = None if self.summit_planes is None else self.surfaces[tile, 0, 1]
                spawn, goals = sample_route(
                    self.c.terrain, self.bounds[nav], self.edges[tile], gates,
                    final_goal_only=self.final_goal_only, summit_half_width=half_width,
                )
                if self.summit_planes is not None:
                    goals[:, 0, 2] = summit_height(self.summit_planes[tile], goals[:, :1, :2])[:, 0]
                    gates[:, 0, 1] = goals[:, 0, 2]
                elif self.touch_intermediates:
                    # Preserve the physical gate centres, including the offset
                    # of each stone. Only the exit is randomly sampled.
                    end = torch.arange(gates.size(1), device=ids.device)[None] >= self.counts[tile, None] - 1
                    goals[:, :, 0] = torch.where(end, goals[:, -1:, 0], gates[:, :, 0])
                    goals[:, :, 1] = torch.where(end, goals[:, -1:, 1], self.surfaces[tile, :, 0])
                    if not self.final_goal_only:
                        direction = torch.atan2(goals[:, 0, 1] - spawn[:, 1], goals[:, 0, 0] - spawn[:, 0])
                        cone = self.bounds[nav, 6].deg2rad()
                        spawn[:, 2] = spawn[:, 2].clamp(direction - cone, direction + cone)
            gates[:, :, 0] = goals[:, :, 0]
            # Extend only the far end of the exit pad for the longest routes.
            if self.surfaces is None:
                gates[:, :, 3] = torch.maximum(gates[:, :, 3], goals[:, :, 0] + 0.45)
            else:
                # Keep each intermediate surface at its actual physical extent.
                exit_idx = self.counts[tile] - 1
                rows = torch.arange(len(ids), device=ids.device)
                gates[rows, exit_idx, 3] = torch.maximum(gates[rows, exit_idx, 3], goals[rows, exit_idx, 0] + 0.45)
            self.spawn[ids], self.targets[ids], self.route_gates[ids] = spawn, goals, gates
        self._reset_progress(ids)

    @property
    def gate(self):
        if self.randomized:
            return self.route_gates[self.ids, self.stage]
        return self.table[self.tile, self.stage]

    def goal(self):
        """Shared target for observations, progress and replay. Mixed routes have padded columns."""
        index = self.counts[self.tile] - 1 if self.final_goal_only else self.stage
        if self.randomized:
            return self.targets[self.ids, index]
        goal = current_goal(self.table[self.tile, index])
        if self.surfaces is not None:
            goal[:, 1] = self.surfaces[self.tile, index, 0]
        return goal

    def advance(
        self,
        root,
        feet,
        contacts,
        gz,
        vz,
        base_load,
        steps,
        alive,
        *,
        goal_distance=None,
        prev_feet=None,
        foot_forces_hist=None,
        leg_forces_hist=None,
        speed_xy=None,
    ):
        planes = None if self.summit_planes is None else self.summit_planes[self.tile]
        exit_index = self.counts[self.tile] - 1
        last = self.stage == exit_index
        if self.wheel_history is not None:
            gates = self.route_gates if self.randomized else self.table[self.tile]
            surfaces = None if self.surfaces is None else self.surfaces[self.tile]
            held, touched = self.support.check_route(
                gates, root, feet, contacts, gz, vz, surfaces, planes, self.ids, self.stage
            )
            gate = torch.where(last, held, touched[self.ids, self.stage].any(-1))
        else:
            surface = None if self.surfaces is None else self.surfaces[self.tile, self.stage]
            if torch.is_tensor(self.instant_intermediates):
                immediate = ~last & self.instant_intermediates
            else:
                immediate = ~last if self.instant_intermediates else None
            gate = self.support.check(
                self.gate, root, feet, contacts, gz, vz, surface, planes,
                touch_only=immediate, single_wheel_touch=self.touch_intermediates,
            )
        # Keep the support history independent of the current distance to the waypoint.
        if self.radii is not None:
            if goal_distance is None:
                goal_distance = (self.goal() - root)[:, :2].norm(dim=-1)
            near = goal_distance <= self.goal_radius
            # Hidden gates are physical surfaces, never a radius around an invisible waypoint.
            gate &= near | (~last if self.final_goal_only else ~last & self.touch_intermediates)
        flags = physical_failures(
            self,
            root,
            feet,
            contacts,
            gz,
            vz,
            base_load,
            prev_feet=prev_feet,
            foot_forces_hist=foot_forces_hist,
            leg_forces_hist=leg_forces_hist,
        )
        unsafe = torch.stack(list(flags.values())).any(0)
        gate &= alive & ~unsafe
        if self.stop_speed is not None:
            if speed_xy is None:
                raise ValueError("Final stop requires the measured horizontal speed")
            # Track arrival with valid support separately from the speed requirement.
            self.reached_finish |= gate & last
            # The stop and support windows run concurrently. No credit before entering the final radius.
            stopped = last & near & alive & ~unsafe & (speed_xy < self.stop_speed)
            self.stop_ticks = (self.stop_ticks + 1) * stopped
            gate &= ~last | (self.stop_ticks >= self.c.course.hold_steps)
        win = gate & last
        flags["timeout"] = (steps >= round(self.c.timeout / DT)) & ~win
        failed = alive & (unsafe | flags["timeout"])
        gate &= ~failed
        self.stage += (gate & ~win).long()
        if self.wheel_history is not None:
            # After advancing, every passed region remains eligible, including the one just touched.
            passed = self.region_index < self.stage[:, None]
            valid = passed & (alive & ~failed & ~win)[:, None]
            first = touched[:, :-1] & valid[..., None] & ~self.wheel_history
            self.wheel_history |= first
            self.new_wheels = first.sum(dim=(1, 2))
        self.support.age[gate] = 0
        self.support.window[gate] = False
        return gate, win, failed, {k: v & alive for k, v in flags.items()}
