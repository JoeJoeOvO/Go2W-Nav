"""Equal-sized terrain groups in one shared PPO rollout."""

from dataclasses import fields, replace
from types import SimpleNamespace

import torch

from go2w_nav.planner.config import LEVELS, TERRAINS, PlannerConfig, Rewards, resolve_run

from .navigation.gates import Course
from .navigation.support import Support

N = len(TERRAINS)


def profiles(config, saved=None):
    """Use each single-terrain profile, applying only shared CLI overrides."""
    if config.num_envs < N or config.num_envs % N:
        raise ValueError(f"Mixed requires --num-envs divisible by {N}")
    if saved and (not saved.get("mixed16") or set(saved["terrain_configs"]) != set(TERRAINS)):
        raise ValueError("Incomplete Mixed checkpoint")
    config.validate_training()
    size = config.num_envs // N
    result = {}
    shared = replace(config, num_envs=size)
    for name in TERRAINS:
        if saved:
            checkpoint = {"config": saved["terrain_configs"][name], "ppo": saved.get("ppo", {})}
            settings, _ = resolve_run(None, None, checkpoint)
            profile = PlannerConfig.from_mapping(settings)
        else:
            settings, _ = resolve_run(name, None, None)
            profile = replace(
                PlannerConfig.from_mapping(settings),
                num_envs=size,
                seed=config.seed,
                rank=config.rank,
                initial_level=config.initial_level,
                categorical_gait=config.categorical_gait,
                gait_vx_max=config.gait_vx_max,
                climb_vx_max=config.climb_vx_max,
                scan_delta=config.scan_delta,
                pointcloud_dr=config.pointcloud_dr,
                vision_delay_min_steps=config.vision_delay_min_steps,
                vision_delay_max_steps=config.vision_delay_max_steps,
            )
        profile.validate()
        if profile != replace(shared, terrain=name, geometry=profile.geometry, reward=profile.reward):
            raise ValueError(f"Mixed common settings differ for {name}")
        if not profile.randomize_navigation or profile.course.goal_radii is None:
            raise ValueError("Mixed requires randomized navigation with per-level radii")
        result[name] = profile
    return result


def reward_weights(configs, family):
    """Expand only differing coefficients once, using the same terrain IDs as the scene."""
    weights = {}
    for field in fields(Rewards):
        values = [getattr(configs[name].reward, field.name) for name in TERRAINS]
        if all(value == values[0] for value in values):
            weights[field.name] = values[0]
        else:
            dtype = torch.bool if field.name == "legacy_speed_terms" else torch.float32
            weights[field.name] = torch.tensor(values, device=family.device, dtype=dtype)[family]
    return SimpleNamespace(**weights)


class MixedCourse(Course):
    """Use original route samplers, then batch the common support and termination kernels."""
    def __init__(self, configs, ids):
        self.ids = ids
        self.c = next(iter(configs.values()))
        self._init_finish(ids)
        self.size = self.c.num_envs
        assert len(ids) == N * self.size and tuple(configs) == TERRAINS
        self.cuts = ids[::self.size].contiguous()
        self.family = ids // self.size
        self.col_offset = self.family * self.c.variants
        self.tile_offset = self.col_offset * LEVELS
        self.parts = [Course(c, ids[:self.size]) for c in configs.values()]
        self.counts = torch.cat([p.counts for p in self.parts])
        self.pits = torch.cat([p.pits for p in self.parts])
        self.exit_pits = torch.cat([p.exit_pits if p.exit_pits is not None else torch.full_like(p.pits, -10)
                                    for p in self.parts])
        self.half_width = self.pits.new_tensor([p.half_width for p in self.parts])[self.family]
        self.touch_intermediates = ids.new_tensor([p.touch_intermediates for p in self.parts], dtype=torch.bool)[self.family]
        self.instant_intermediates = ids.new_tensor(
            [p.instant_intermediates for p in self.parts], dtype=torch.bool
        )[self.family]
        self.randomized = True
        assert all(p.randomized and p.radii is not None for p in self.parts)
        self.radii = self.parts[0].radii
        self.goal_radius = self.pits.new_zeros(len(ids))
        self.support = Support(ids, self.c.course, half_width=self.half_width[:, None])
        self.stage = torch.zeros_like(ids)
        self.tile = torch.zeros_like(ids)
        self.inverted = torch.zeros_like(ids)
        self.body_load = torch.zeros_like(ids)
        self.unstable = torch.zeros_like(ids)
        width = max(p.table.size(1) for p in self.parts)
        self._init_regions(ids, width)
        self.spawn = self.pits.new_zeros(len(ids), 3)
        self.targets = self.pits.new_zeros(len(ids), width, 3)
        self.route_gates = self.pits.new_zeros(len(ids), width, 6)
        self.surfaces = self.pits.new_zeros(len(self.counts), width, 3)
        planes = max(p.summit_planes.size(1) for p in self.parts if p.summit_planes is not None)
        self.summit_planes = self.pits.new_zeros(len(self.counts), planes, 3)
        max_decks = max((p.decks.size(1) for p in self.parts if p.decks is not None), default=1)
        self.decks = self.pits.new_full((len(self.counts), max_decks, 5), -10.0)
        self.decks[..., 4] = 0.0
        for i,p in enumerate(self.parts):
            sel = slice(i * len(p.counts), (i+1) * len(p.counts))
            if p.surfaces is not None:
                self.surfaces[sel, :p.table.size(1)] = p.surfaces
            if p.decks is not None:
                self.decks[sel, :p.decks.size(1)] = p.decks
            if p.summit_planes is not None:
                self.summit_planes[sel] = p.summit_planes
            elif p.surfaces is not None:
                # The only other finite-width supports are horizontal stones at z=0.
                assert (p.table[:,:,1][p.surfaces[:,:,1]>0] == 0).all()

    def reset(self, ids, level, variant):
        self.tile[ids] = self.tile_offset[ids] + level * self.c.variants + variant
        self.goal_radius[ids] = self.radii[level]
        # Full and partial environment resets both pass ascending IDs.
        cuts = torch.searchsorted(ids.contiguous(), self.cuts).tolist() + [len(ids)]
        for i,p in enumerate(self.parts):
            lo,hi = cuts[i:i+2]
            if lo == hi:
                continue
            env = ids[lo:hi]
            local = env - i * self.size
            p.reset(local, level[lo:hi], variant[lo:hi])
            width = p.table.size(1)
            self.spawn[env] = p.spawn[local]
            self.targets[env,:width] = p.targets[local]
            self.route_gates[env,:width] = p.route_gates[local]
        self._reset_progress(ids)
