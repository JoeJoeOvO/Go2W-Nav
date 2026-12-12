"""Per-environment terrain progress for Rough and mixed Climb training."""

from itertools import accumulate
import warnings

import torch


def _column_names(cfg):
    """Match Isaac Lab's curriculum column boundaries, including the 0.001 offset."""
    total = sum(sub.proportion for sub in cfg.sub_terrains.values())
    bounds = list(accumulate(sub.proportion / total for sub in cfg.sub_terrains.values()))
    return [
        next(name for name, bound in zip(cfg.sub_terrains, bounds) if col / cfg.num_cols + 0.001 < bound)
        for col in range(cfg.num_cols)
    ]


def climb_curriculum_state(env, world: int) -> dict:
    terrain = env.unwrapped.scene.terrain
    cfg = terrain.cfg.terrain_generator
    local = torch.stack((terrain.terrain_levels, terrain.terrain_types))
    if world > 1:
        workers = [torch.empty_like(local) for _ in range(world)]
        torch.distributed.all_gather(workers, local)
        data = torch.stack(workers)
    else:
        data = local.unsqueeze(0)
    return {
        "num_rows": cfg.num_rows,
        "column_names": _column_names(cfg),
        "terrain_levels": data[:, 0].contiguous().cpu(),
        "terrain_types": data[:, 1].contiguous().cpu(),
    }


def _resize_levels(levels, types, columns, terrain, rank, world):
    # Keep Isaac Lab's new columns: mixed commands cache the platform mask at construction.
    current = terrain.terrain_types.cpu()
    result = terrain.terrain_levels.cpu().clone()
    rng = torch.Generator().manual_seed(rank)
    for name in dict.fromkeys(columns):
        matches = torch.tensor([column == name for column in columns])
        ids = matches[current].nonzero(as_tuple=True)[0]
        if not len(ids):
            continue
        samples = levels[matches[types]].sort().values
        if not len(samples):
            if rank == 0:
                warnings.warn(f"No saved Climb levels for {name}, keeping initial levels.", stacklevel=2)
            continue
        # Interleave workers across the pooled distribution. Shuffle locally so
        # neighboring columns do not systematically get easier or harder levels.
        positions = torch.arange(len(ids)) * world + rank
        indices = (2 * positions + 1) * len(samples) // (2 * len(ids) * world)
        result[ids[torch.randperm(len(ids), generator=rng)]] = samples[indices]
    return result


def restore_climb_curriculum(env, checkpoint: dict, rank: int, world: int) -> None:
    saved = checkpoint.get("climb_curriculum")
    if saved is None:
        if rank == 0:
            warnings.warn("Legacy Climb checkpoint has no terrain levels, keeping initial levels.", stacklevel=2)
        return

    base = env.unwrapped
    terrain = base.scene.terrain
    cfg = terrain.cfg.terrain_generator
    columns = _column_names(cfg)
    if saved["num_rows"] != cfg.num_rows or saved["column_names"] != columns:
        raise ValueError("Climb checkpoint terrain layout differs from the active curriculum")
    levels = saved["terrain_levels"].cpu()
    types = saved["terrain_types"].cpu()
    if (
        levels.ndim != 2 or levels.shape != types.shape or levels.shape[0] != checkpoint["world_size"]
        or levels.dtype != torch.long or types.dtype != torch.long or not levels.numel()
        or levels.min() < 0 or levels.max() >= cfg.num_rows or types.min() < 0 or types.max() >= cfg.num_cols
    ):
        raise ValueError("Invalid Climb terrain levels or column indices")

    if levels.shape == (world, terrain.terrain_levels.numel()):
        if not torch.equal(types[rank], terrain.terrain_types.cpu()):
            raise ValueError("Climb checkpoint columns do not match the current environment assignment")
        restored = levels[rank]
    else:
        restored = _resize_levels(levels, types, columns, terrain, rank, world)

    terrain.terrain_levels.copy_(restored)
    terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types])
    # The wrapper already spawned robots at the initial levels. A fresh reset at
    # step zero moves them to the restored tiles without grading an empty episode.
    base.common_step_counter = 0
    env.reset()
