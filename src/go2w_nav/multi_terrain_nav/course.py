"""Isolated, continuous navigation on one shuffled tile at a time. No Isaac dependency."""
from dataclasses import asdict
import math

import torch

from .config import NINE_FAMILIES
from .terrains.layout import course_layout, INSTANCES, LEVELS, SIZE

DISTANCE_LIMITS = (1.5, 3., 5., 8., math.inf)
GOAL_HALF_ANGLES = (45., 60., 90., 135., 180.)


def assign_families(ids, config):
    if config.terrain is None:
        return (ids + config.env_offset) % len(NINE_FAMILIES)
    return torch.full_like(ids, NINE_FAMILIES.index(config.terrain))


def _uniform(key, stream):
    """Stateless random draws keyed by global env, physical reset, segment and purpose."""
    x = (key + stream * 104729) % 2147483647
    x = (x * 48271 + 1) % 2147483647
    return ((x.square() % 2147483647) % (1 << 24)).float() / (1 << 24)


class ObstacleCourse:
    def __init__(self, config, ids):
        self.cfg, self.terrain = config, config.terrain
        self.tiles = course_layout(config.terrain, config.map_seed)
        self.geometry = torch.tensor([[t.x, t.y, t.width_x/2, t.width_y/2, t.height]
                                      for t in self.tiles], device=ids.device)
        self.slots = ids.new_tensor([t.slot for t in self.tiles])
        self.cap = self.geometry.new_tensor(DISTANCE_LIMITS)
        self.min_cosine = self.geometry.new_tensor([math.cos(math.radians(a)) for a in GOAL_HALF_ANGLES])
        self.global_ids = ids + config.env_offset
        self.level_counts = ids.new_zeros(LEVELS)
        self.stage = torch.full_like(ids, config.initial_course)
        self.stage_counts = ids.new_zeros(len(DISTANCE_LIMITS))
        self.stage_trials = torch.zeros_like(ids)
        self.stage_wins = torch.zeros_like(ids)
        self.attempt = torch.zeros_like(ids)
        self.segment = torch.zeros_like(ids)
        self.tile = torch.zeros_like(ids)
        self.yaw = self.geometry.new_zeros(len(ids))
        self.segment_yaw = torch.zeros_like(self.yaw)
        self.start = self.geometry.new_zeros((len(ids), 3))
        self.goal = torch.zeros_like(self.start)
        self.kind = torch.zeros_like(ids)
        self.air_steps = torch.zeros_like(ids)
        self.peak_z = torch.zeros_like(self.yaw)
        self.pass_hold = torch.zeros_like(ids)
        self.entry_side = torch.zeros_like(ids)
        self.exit_side = torch.zeros_like(ids)
        self.approach = self.geometry.new_zeros((len(ids), 2))
        self.was_under = torch.zeros_like(ids, dtype=torch.bool)
        self.previous_portal = torch.zeros_like(ids)
        self.arrived = torch.zeros_like(ids, dtype=torch.bool)
        self.extended = torch.zeros_like(self.arrived)
        self.entered = torch.zeros_like(self.arrived)
        self.crossed = torch.zeros_like(self.arrived)
        self.initial_distance = torch.zeros_like(self.yaw)
        self.best_distance = torch.zeros_like(self.yaw)
        self.reference_distance = torch.zeros_like(self.yaw)
        self.stagnation_steps = torch.zeros_like(ids)
        self.stagnated = torch.zeros_like(self.arrived)
        self.goal_timed_out = torch.zeros_like(self.arrived)

    def build(self, origins, surface):
        """Raycast the actual support mesh once, then sample only on the assigned tile."""
        self.centers = origins.reshape(LEVELS*INSTANCES, 3).clone()
        n = len(self.tiles)
        xy = {'gap': (-4.7, -4.6), 'low_pass': (-6.5, 0.), 'high_platform': (-6.5, 0.)}
        start = self.centers.clone()
        start[:, :2] += start.new_tensor(xy.get(self.terrain, (0., 0.)))
        if self.cfg.forward_goal_curriculum:
            if self.terrain == 'gap':
                start[:, :2] = self.centers[:, :2] + self._gap_center(self.geometry, -1.)
            elif self.terrain == 'high_platform':
                start[:, 1] = self.centers[:, 1] + self.geometry[:, 1]
        probes = start.new_tensor([[x, y, 0.] for x in (-.5, 0., .5) for y in (-.5, 0., .5)])
        heights = surface(start[:, None] + probes)
        if not heights.isfinite().all() or (heights.amax(1)-heights.amin(1) > .003).any():
            raise RuntimeError('Isolated spawn is not on a flat supported patch')
        start[:, 2] = heights[:, 4]
        self.spawn = start

        # 20 cm grid at cell centers. The outer metre is never a candidate.
        axis = (torch.arange(70, device=start.device) - 34.5) / 5
        y, x = torch.meshgrid(axis, axis, indexing='ij')
        self.xy = torch.stack((x.flatten(), y.flatten()), -1)
        positions = self.centers[:, None].expand(n, len(self.xy), 3).clone()
        positions[:, :, :2] += self.xy
        floor = surface(positions)
        self.valid = torch.isfinite(floor)
        self.inner = torch.zeros_like(self.valid)
        dx, dy = ((self.xy - self.geometry[:, None, :2]).abs() - self.geometry[:, None, 2:4]).unbind(-1)
        if self.terrain == 'gap':
            self.valid &= (dx >= .8) & (dy >= .8) & (floor.abs() < .01)
            if self.cfg.forward_goal_curriculum:
                side = (self.xy - self.geometry[:, None, :2]).sign()
                centers = self._gap_center(self.geometry[:, None], side)
                self.center_offset = (self.xy - centers).abs().amax(-1)
                self.gap_radius = self.xy.new_tensor([.10001, .10001, .8, 1.6, math.inf])
        elif self.terrain in ('low_pass', 'high_platform'):
            low = self.terrain == 'low_pass'
            self.inner = (dx <= -.2) & (dy <= (-.36 if low else -.2))
            self.valid &= self.inner | (dx >= .2) | (dy >= .2)
            if low:
                # The top-down ray hits the roof. Start a second ray below its underside.
                positions[:, :, 2] = self.geometry[:, None, 4] - .02
                below = surface(positions, from_above=False)
                floor = torch.where(self.inner, below, floor)
            expected = torch.zeros_like(floor) if low else self.inner * self.geometry[:, None, 4]
            self.valid &= (floor - expected).abs() < .01
            if not (self.valid & self.inner).any(1).all() or not (self.valid & ~self.inner).any(1).all():
                raise RuntimeError('Both alternating regions need supported goals')
        self.z = floor + .43
        if self.terrain == 'low_pass':
            self.z = torch.where(self.inner, floor + (self.geometry[:, None, 4]-.16).clamp_max(.43), self.z)
        if not self.valid.any(1).all():
            raise RuntimeError('Empty tile goal bank')

    def manifest(self):
        return [dict(asdict(t), center=center, spawn_surface=spawn)
                for t, center, spawn in zip(self.tiles, self.centers.tolist(), self.spawn.tolist())]

    @staticmethod
    def _gap_center(geom, side):
        # Midpoint between each trench lip and the corresponding outer tile edge.
        return .5 * (geom[..., :2] + side * (geom[..., 2:4] + SIZE / 2))

    def _key(self, ids):
        return (self.global_ids[ids] * 1000003 + self.attempt[ids] * 9176
                + self.segment[ids] * 31337 + self.cfg.map_seed)

    def reset(self, ids, levels, base_height):
        self.attempt[ids] += 1
        self.segment[ids] = 0
        key = self._key(ids)
        instance = (_uniform(key, 0) * INSTANCES).long()
        tile = levels[ids] * INSTANCES + instance
        self.tile[ids] = tile
        if self.cfg.forward_goal_curriculum:
            # Gap starts in the southwest quadrant. Both adjacent crossings are ahead.
            self.yaw[ids] = math.pi / 4 if self.terrain == 'gap' else 0.
        else:
            self.yaw[ids] = (_uniform(key, 1)*2-1)*math.pi
        self.entry_side[ids] = 0
        self.exit_side[ids] = 0
        self.was_under[ids] = False
        self.previous_portal[ids] = 0
        spawn = self.spawn[tile]
        spawn[:, 2] += base_height
        self.new_goal(ids, spawn, self.yaw[ids])
        return spawn

    def new_goal(self, ids, position, yaw):
        """Use the measured position and heading at handoff, keeping spawn yaw intact."""
        self.start[ids] = position
        self.segment_yaw[ids] = yaw
        self.segment[ids] += 1
        self.pass_hold[ids] = 0
        self.arrived[ids] = False
        self.air_steps[ids] = 0
        self.peak_z[ids] = position[:, 2]
        self.entered[ids] = False
        self.crossed[ids] = False
        for batch in ids.split(256):
            if len(batch):
                self._sample(batch)
        self.best_distance[ids] = self.initial_distance[ids]
        self.reference_distance[ids] = self.initial_distance[ids]
        self.stagnation_steps[ids] = 0
        self.stagnated[ids] = False
        self.goal_timed_out[ids] = False

    def _obstacle_targets(self, ids, local, inside):
        """Constrain both legs of the same obstacle before distance/heading filters."""
        geom = self.geometry[self.tile[ids]]
        start = local[:, :2] - geom[:, :2]
        x, y = (self.xy - geom[:, None, :2]).unbind(-1)
        hx, hy = geom[:, 2:3], geom[:, 3:4]
        stage = self.stage[ids, None]
        if self.terrain == 'low_pass':
            # At handoff freeze the actual entry, so a later U-turn cannot move the exit.
            planned = torch.where(inside, -start[:, 0].sign().long(), self.exit_side[ids])
            self.exit_side[ids] = torch.where(~inside & (self.entry_side[ids] != 0),
                                              -self.entry_side[ids], planned)
            corridor = y.abs() <= hy - .45
            middle = x.abs() <= hx * .35
            beyond = x * self.exit_side[ids, None] >= hx + .8
            return corridor & torch.where(inside[:, None], middle, beyond)

        # Carry the ground-to-platform approach through the top waypoint.
        approach = torch.where(inside[:, None], -start, self.approach[ids])
        self.approach[ids] = approach
        lateral = y.abs() <= .10001
        top = (x.abs() <= .25) & lateral
        direction = torch.where(approach[:, 0:1] < 0, -1., 1.)
        ground = (x * direction >= hx + .8) & lateral
        straight = torch.where(inside[:, None], top, ground)
        # Broaden the top region, then allow landing on different far-side edges.
        top = (x.abs() <= hx - .45) & (y.abs() <= hy - .45)
        far_side = x * approach[:, 0:1] + y * approach[:, 1:2] > 0
        ground = far_side & ((x.abs() >= hx + .8) | (y.abs() >= hy + .8))
        angled = torch.where(inside[:, None], top, ground)
        return torch.where(stage <= 1, straight, angled)

    def _sample(self, ids):
        tile = self.tile[ids]
        local = self.start[ids] - self.centers[tile]
        eligible = self.valid[tile]
        if self.terrain == 'gap':
            center = self.geometry[tile, :2]
            changed = (self.xy - center[:, None]) * (local[:, None, :2] - center[:, None]) < 0
            if self.cfg.forward_goal_curriculum:
                eligible &= changed[..., 0] ^ changed[..., 1]
                eligible &= self.center_offset[tile] <= self.gap_radius[self.stage[ids], None]
            else:
                eligible &= changed.any(-1)
        elif self.terrain in ('low_pass', 'high_platform'):
            inside = self.segment[ids] % 2 == 1
            eligible &= self.inner[tile] == inside[:, None]
            self.kind[ids] = (2 - inside.long() if self.terrain == 'high_platform'
                              else 5 - 2 * inside.long())
            self.entry_side[ids[inside]] = 0
            if self.cfg.forward_goal_curriculum:
                eligible &= self._obstacle_targets(ids, local, inside)
        z = self.z[tile]
        delta = self.xy - local[:, None, :2]
        if self.cfg.forward_goal_curriculum and self.terrain == 'high_platform':
            # Evaluate the exact centerline before distance and heading tests.
            axis_y = self.centers[tile, 1] + self.geometry[tile, 1]
            delta[..., 1] = torch.where(self.stage[ids, None] <= 1,
                                        (axis_y - self.start[ids, 1])[:, None], delta[..., 1])
        horizontal2 = delta.square().sum(-1)
        d2 = horizontal2 + (z-local[:, 2:3]).square()
        eligible &= d2 >= .25
        nearest = d2.masked_fill(~eligible, math.inf).amin(1).sqrt()
        cap = self.cap[self.stage[ids]]
        extend = nearest > cap
        self.extended[ids] = extend
        limit = torch.where(extend, nearest+.5, cap)
        candidates = eligible & (d2 <= limit[:, None].square())
        if self.cfg.forward_goal_curriculum:
            # Relax angle only. Keep distance, support, tile and obstacle constraints.
            yaw = self.segment_yaw[ids, None]
            along = delta[..., 0] * yaw.cos() + delta[..., 1] * yaw.sin()
            cosine = along / horizontal2.sqrt().clamp_min(1e-6)
            preferred = candidates & (cosine >= self.min_cosine[self.stage[ids], None] - 1e-6)
            ahead = candidates & (cosine >= -1e-6)
            fallback = torch.where(ahead.any(1, keepdim=True), ahead, candidates)
            candidates = torch.where(preferred.any(1, keepdim=True), preferred, fallback)
        cumulative = candidates.cumsum(1, dtype=torch.int32)
        count = cumulative[:, -1]
        if (count == 0).any():
            raise RuntimeError('No eligible local waypoint')
        rank = (_uniform(self._key(ids), 2) * count).int().minimum(count-1)
        col = torch.searchsorted(cumulative, rank[:, None], right=True).flatten()
        goal = self.centers[tile]
        goal[:, :2] += self.xy[col]
        goal[:, 2] = self.z[tile, col]
        if self.cfg.forward_goal_curriculum and self.terrain == 'gap':
            # The grid selects a supported cell. Use its exact center for C0 and C1.
            side = (self.xy[col] - center).sign()
            exact = self.centers[tile, :2] + self._gap_center(self.geometry[tile], side)
            goal[:, :2] = torch.where(self.stage[ids, None] <= 1, exact, goal[:, :2])
        elif self.cfg.forward_goal_curriculum and self.terrain == 'high_platform':
            # The platform is flat along its centerline, including the landing strip.
            goal[:, 1] = torch.where(self.stage[ids] <= 1, axis_y, goal[:, 1])
        self.goal[ids] = goal
        self.initial_distance[ids] = (goal-self.start[ids]).norm(dim=1)

    def finish_step(self, distance, success, physical_failure, segment_steps, steps, dt):
        """Resolve one outcome per environment. The best distance never shapes reward."""
        cfg = self.cfg
        self.best_distance = torch.minimum(self.best_distance, distance)
        progressed = self.best_distance <= self.reference_distance - cfg.stagnation_progress
        self.reference_distance = torch.where(progressed, self.best_distance, self.reference_distance)
        self.stagnation_steps = torch.where(progressed, 0, self.stagnation_steps + 1)

        pending = ~physical_failure & ~success
        self.goal_timed_out = pending & (segment_steps >= round(cfg.goal_timeout_seconds / dt))
        if cfg.stagnation_seconds:
            stalled = self.stagnation_steps >= round(cfg.stagnation_seconds / dt)
            self.stagnated = pending & ~self.goal_timed_out & stalled
        terminated = physical_failure | self.stagnated
        penalty = cfg.failure_penalty * physical_failure + cfg.stagnation_penalty * self.stagnated
        time_limit = steps >= round(cfg.continuous_episode_seconds / dt)
        if cfg.goal_timeout_penalty is None:
            time_limit |= self.goal_timed_out
        else:
            terminated |= self.goal_timed_out
            penalty += cfg.goal_timeout_penalty * self.goal_timed_out
        return terminated, time_limit & ~terminated, penalty

    def record(self, ids, success):
        """Distance can change at a handoff. Geometry only changes on a physical reset."""
        if not self.cfg.curriculum or not self.cfg.distance_curriculum:
            return
        self.stage_trials[ids] += 1
        self.stage_wins[ids] += success[ids].long()
        update = ids[self.stage_trials[ids] >= 8]
        wins = self.stage_wins[update]
        delta = (wins >= 6).long() - (wins <= 2).long()
        self.stage[update] = (self.stage[update]+delta).clamp(0, 4)
        self.stage_trials[update] = 0
        self.stage_wins[update] = 0

    def observe(self, local, feet, contacts, levels):
        """Check actual support and layer in the selected local frame, independent of yaw."""
        self.level_counts.scatter_add_(0, levels, torch.ones_like(levels))
        self.stage_counts.scatter_add_(0, self.stage, torch.ones_like(levels))
        self.air_steps += ~contacts.any(-1)
        self.peak_z = torch.maximum(self.peak_z, local[:, 2])
        outside = local[:, :2].abs().amax(1) >= 7.95
        outside |= (contacts & (feet[:, :, :2].abs().amax(-1) >= 7.95)).any(1)
        pit = torch.zeros_like(outside)
        supported = contacts.any(1)
        if self.terrain == 'gap':
            center = self.geometry[self.tile, :2]
            half = self.geometry[self.tile, 2:4]
            offset = local[:, :2] - center
            self.entered |= (offset.abs() <= half).any(1)
            target = self.goal[:, :2] - self.centers[self.tile, :2] - center
            landed = (offset * target.sign() > half).all(1)
            on_target = ((feet[:, :, :2]-center[:, None]) * target.sign()[:, None] > half[:, None]).all(-1)
            pit = (local[:, 2] < -.15) | (contacts & (feet[:, :, 2] < -.2)).any(1)
            supported = self.entered & landed & (contacts & on_target).any(1)
            self.crossed |= supported & ~pit
        elif self.terrain in ('low_pass', 'high_platform'):
            geom = self.geometry[self.tile]
            offset = local[:, :2]-geom[:, :2]
            delta = offset.abs()-geom[:, 2:4]
            inside = (delta < 0).all(1)
            if self.terrain == 'high_platform':
                on_top = ((feet[:, :, :2]-geom[:, None, :2]).abs() < geom[:, None, 2:4]).all(-1)
                top = on_top & (feet[:, :, 2] > geom[:, 4:5]) & contacts
                ground = ~on_top & (feet[:, :, 2] < .18) & contacts
                self.entered |= inside & top.any(1)
                supported = torch.where(self.kind == 1, inside & (top.sum(1) >= 2),
                                        ~inside & (ground.sum(1) >= 2))
                self.crossed |= (self.kind == 2) & supported
            else:
                under = inside & (delta[:, 1] < -.16) & (local[:, 2] < geom[:, 4])
                side = offset[:, 0].sign().long()
                # Track uninterrupted movement under the roof across goal handoffs.
                portal = torch.where((delta[:, 0] >= 0) & (delta[:, 1] < -.16)
                                     & (local[:, 2] < geom[:, 4]), side, 0)
                entering = under & ~self.was_under
                self.entry_side = torch.where(entering, self.previous_portal, self.entry_side)
                self.entered |= under
                crossed = (self.kind == 5) & self.was_under & (portal * self.entry_side == -1)
                if self.cfg.forward_goal_curriculum:
                    crossed &= portal == self.exit_side
                self.crossed |= crossed
                self.was_under = under
                self.previous_portal = portal
                if self.cfg.forward_goal_curriculum:
                    at_exit = (delta[:, 0] >= 0) & (side == self.exit_side) & ~inside
                    supported &= torch.where(self.kind == 3, under & (self.entry_side != 0),
                                             self.crossed & at_exit)
                else:
                    supported &= torch.where(self.kind == 3, under, ~inside)
        return outside, pit, supported

    def score(self, stable, reached, supported, failure, hold_steps):
        self.arrived |= reached & ~failure
        self.pass_hold = torch.where(stable & supported, self.pass_hold+1, 0)
        return (self.pass_hold >= hold_steps) & ~failure
