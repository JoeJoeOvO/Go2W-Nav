"""Jump training progress shared by the command and the skill checkpoint loader."""

import warnings

import torch


def imitation_scale_at(cfg, step: int) -> float:
    start = int(getattr(cfg, "imitation_anneal_start_steps", 0))
    end = int(getattr(cfg, "imitation_anneal_end_steps", 0))
    minimum = float(getattr(cfg, "imitation_min_scale", 1.0))
    if end <= start or minimum >= 1.0:
        return 1.0
    progress = min(max((step - start) / (end - start), 0.0), 1.0)
    return 1.0 - progress * (1.0 - minimum)


def jump_curriculum_state(env, world: int) -> dict:
    base = env.unwrapped
    term = base.command_manager.get_term("parkour")
    local = torch.stack((term.motion_success_ema, term.bank.flat_sampling_weights))
    if world > 1:
        by_rank = [torch.empty_like(local) for _ in range(world)]
        torch.distributed.all_gather(by_rank, local)
    else:
        by_rank = [local]
    return {
        "common_step_counter": int(base.common_step_counter),
        "motion_names": list(term.bank.names),
        "motion_success_ema": torch.stack([item[0] for item in by_rank]).cpu(),
        "flat_sampling_weights": torch.stack([item[1] for item in by_rank]).cpu(),
    }


def restore_jump_curriculum(env, checkpoint: dict, rank: int, world: int) -> None:
    base = env.unwrapped
    term = base.command_manager.get_term("parkour")
    saved = checkpoint.get("jump_curriculum")
    if saved is None:
        # Legacy checkpoints store PPO updates and the original rollout length.
        step = int(checkpoint["updates"]) * int(checkpoint["cfg"]["num_steps_per_env"])
        if rank == 0:
            warnings.warn(
                f"Legacy Jump checkpoint: inferred {step} control steps. "
                "Adaptive sampling history is unavailable, using initial statistics.",
                stacklevel=2,
            )
    else:
        step = int(saved["common_step_counter"])
        if saved["motion_names"] != list(term.bank.names):
            raise ValueError("Jump checkpoint motion order differs from the active reference bank")
        ema = saved["motion_success_ema"]
        weights = saved["flat_sampling_weights"]
        expected = (checkpoint["world_size"], len(term.bank.names))
        if ema.shape != expected or weights.shape != expected:
            raise ValueError("Invalid Jump curriculum tensor shape")
        if world == checkpoint["world_size"]:
            ema, weights = ema[rank], weights[rank]
        else:
            # Ranks no longer correspond. Start each worker with the mean saved distribution.
            ema, weights = ema.mean(dim=0), weights.mean(dim=0)
        term.motion_success_ema.copy_(ema)
        term.bank.flat_sampling_weights.copy_(weights)

    base.common_step_counter = step
    term.imitation_scale = imitation_scale_at(term.cfg, step)
    # The wrapper already sampled initial motions before loading the checkpoint.
    # Draw the first resumed episodes with the restored weights and sync the step cache.
    env.reset()
