"""Layer-aware goal bank and adjacent-tile navigation. No simulator dependency."""
import torch

GOAL_TYPES = ('surface', 'platform_top', 'platform_ground', 'pass_inside', 'pass_roof', 'pass_outside')


def navigation_distance(goal, position):
    return (goal - position).norm(dim=-1)


class SurfaceGoalSampler:
    """Ray-validated support patches; connectivity is geometric, not a policy guarantee.

    Tile indices are level * 9 + family. Spawn origins are never modified.
    ``cast`` returns hit positions for arbitrary ray origins/directions.
    """
    def __init__(self, origins, cast, config):
        self.cfg, self.cast = config, cast
        self.device = origins.device
        self.centers = origins.reshape(-1, 3).clone()
        self.family = torch.arange(len(self.centers), device=self.device) % 9
        self.centers[self.family >= 6, 0] += 6.5
        # Map origin Z may be a summit or pit. Mesh construction uses a shared Z=0 datum.
        self.centers[:, 2] = 0
        self.bounds_lo = self.centers[:, :2].amin(0) - 7.8
        self.bounds_hi = self.centers[:, :2].amax(0) + 7.8
        self._build_bank()
        self._build_connections()

    def _down(self, points, start_height=20.):
        starts = points.clone()
        starts[..., 2] = start_height
        directions = torch.zeros_like(starts); directions[..., 2] = -1
        return self.cast(starts, directions)[..., 2]

    def _build_bank(self):
        n, count = len(self.centers), 384
        xy = (torch.rand(n, count, 2, device=self.device) * 2 - 1) * 7.3
        kind = torch.zeros(n, count, dtype=torch.long, device=self.device)
        # Explicitly balance top/bottom and inside/roof/outside, not their surface areas.
        for tile in range(n):
            family = tile % 9
            if family == 8:
                xy[tile, :192, 0] = -2.7 + torch.rand(192, device=self.device) * 1.4
                xy[tile, :192, 1] = (torch.rand(192, device=self.device) * 2 - 1) * .65
                kind[tile, :192] = 1; kind[tile, 192:] = 2
            elif family == 7:
                for lo, hi, label in ((0, 128, 3), (128, 256, 4)):
                    xy[tile, lo:hi, 0] = -1.65 + torch.rand(hi-lo, device=self.device) * 1.7
                    xy[tile, lo:hi, 1] = (torch.rand(hi-lo, device=self.device) * 2-1) * 1.25
                    kind[tile, lo:hi] = label
                kind[tile, 256:] = 5
        # Reserve supported far-side landing patches for sequenced obstacle tasks.
        for tile in range(n):
            family = tile % 9
            if getattr(self.cfg, "goal_curriculum", False) and family in (6, 7, 8):
                lo, hi = (1., 3.) if family == 7 else ((-.3, 2.5) if family == 8 else (-.8, 2.))
                xy[tile, 320:352, 0] = lo + torch.rand(32, device=self.device)*(hi-lo)
                xy[tile, 320:352, 1] = (torch.rand(32, device=self.device)*2-1)*.6
                xy[tile, 352:384, 0] = -5.+torch.rand(32, device=self.device)*2.2
                xy[tile, 352:384, 1] = (torch.rand(32, device=self.device)*2-1)*.6
        pos = self.centers[:, None, :].expand(-1, count, -1).clone()
        pos[..., :2] += xy
        offsets = pos.new_tensor([[0, 0], [.20, .12], [.20, -.12], [-.20, .12], [-.20, -.12]])
        patch = pos[:, :, None, :].expand(-1, -1, 5, -1).clone()
        patch[..., :2] += offsets
        roof_height = self._down(pos)
        starts = torch.full_like(roof_height, 20.)
        # Roof thickness is .15 m. Start BELOW it to see the tunnel floor.
        starts = torch.where(kind == 3, roof_height - .18, starts)
        heights = self._down(patch, starts[..., None])
        support = heights[..., 0]
        valid = torch.isfinite(heights).all(-1) & ((heights.amax(-1)-heights.amin(-1)) < .25)
        valid &= ~((self.family[:, None] == 6) & (support < -.5))  # pit is not a target
        # Ground classes exclude obstacle surfaces; top classes require elevated support.
        valid &= ~(((kind == 2) | (kind == 5)) & (support.abs() > .05))
        valid &= ~(((kind == 1) | (kind == 4)) & (support < .1))
        upward = patch.clone(); upward[..., 2] = heights + .025
        direction = torch.zeros_like(upward); direction[..., 2] = 1
        ceiling = self.cast(upward, direction)[..., 2].amin(-1)
        clearance = ceiling - support
        body_height = torch.minimum(torch.full_like(support, .43), clearance - .16)
        valid &= body_height >= .22
        pos[..., 2] = support + body_height
        self.positions, self.support, self.kind, self.valid = pos, support, kind, valid
        if not valid.any(-1).all():
            raise RuntimeError('Terrain has no supported goal candidates')
        for label in range(1, 6):
            relevant = (kind == label).any(-1)
            if not ((valid & (kind == label)).any(-1)[relevant]).all():
                raise RuntimeError(f'No valid candidates for {GOAL_TYPES[label]}')

    def _build_connections(self):
        delta = self.centers[:, None, :2] - self.centers[None, :, :2]
        adjacent = ((delta.abs().amax(-1)-16).abs() < .01) & (delta.abs().amin(-1) < .01)
        self.connections = torch.zeros_like(adjacent)
        # Validate a robot-width strip across a seam at several possible crossings.
        for a, b in adjacent.nonzero().tolist():
            midpoint = (self.centers[a] + self.centers[b]) / 2
            axis = (self.centers[b] - self.centers[a]) / 16
            tangent = axis.new_tensor([-axis[1], axis[0], 0.])
            crossings = []
            for along in (-5., -2.5, 0., 2.5, 5.):
                points = torch.stack([midpoint + tangent*(along+w) + axis*t
                                      for t in (-.5, 0., .5) for w in (-.25, 0., .25)])
                heights = self._down(points)
                crossings.append(bool(torch.isfinite(heights).all() and heights.max()-heights.min() < .25
                                      and heights.min() > -.5))
            self.connections[a, b] = any(crossings)

    def locate(self, positions):
        return (positions[:, None, :2]-self.centers[None, :, :2]).square().sum(-1).argmin(-1)

    def sample(self, positions, max_levels):
        current = self.locate(positions)
        # Group by physical tile; no N-env x all-map-candidates allocation.
        result = torch.empty_like(positions)
        target = current.clone(); labels = current.clone(); support = positions[:, 2].clone()
        cross = torch.rand(len(positions), device=self.device) < self.cfg.cross_terrain_probability
        eligible = self.connections[current] & ((torch.arange(len(self.centers), device=self.device)//9)[None] <= max_levels[:, None])
        eligible &= (self.family[None] != self.family[current, None])
        choose = cross & eligible.any(-1)
        if choose.any():
            target[choose] = torch.multinomial(eligible[choose].float(), 1).squeeze(-1)
        for tile in target.unique().tolist():
            ids = (target == tile).nonzero().flatten()
            distance = navigation_distance(self.positions[tile][None], positions[ids, None])
            allowed = self.valid[tile][None] & (distance >= self.cfg.goal_min_distance) & (distance <= self.cfg.goal_max_distance)
            if not allowed.any(-1).all():
                raise RuntimeError('No target within configured distance range; enlarge goal_max_distance')
            idx = torch.multinomial(allowed.float(), 1).squeeze(-1)
            result[ids] = self.positions[tile, idx]
            labels[ids] = self.kind[tile, idx]; support[ids] = self.support[tile, idx]
        return result, target, labels, support, current
