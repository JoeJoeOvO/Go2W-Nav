"""Collect, update, log and checkpoint a single terrain policy."""

import json
import time


def train(env, model, args, metadata, saved):
    import torch
    from torch.utils.tensorboard import SummaryWriter

    from ..common.checkpoint import restore, save
    from ..common.metrics import aggregate
    from ..common.rollout import Rollout
    from .optimizer import update

    is_cuda = env.ids.is_cuda
    model.skill_explore_eps = float(getattr(args, "skill_explore_eps", 0.0))
    if is_cuda:
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        if getattr(args, "compile", False):
            model.occ_encoder.compile(dynamic=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, fused=is_cuda)
    start = ticks = 0
    if saved:
        start, ticks = restore(env, optimizer, args, saved)
    stream = None
    writer = SummaryWriter(args.output / "tb") if env.config.rank == 0 else None
    try:
        for iteration in range(start + 1, start + 1 + args.iterations):
            begin = time.monotonic()
            rollout = Rollout(env, model, args, iteration - 1)
            data = rollout.collect(stream=stream)
            stream = rollout.stream
            if is_cuda:
                torch.cuda.synchronize(env.ids.device)
            collected = time.monotonic()
            losses = update(model, rollout.frames, args, data, optimizer)
            if is_cuda:
                torch.cuda.synchronize(env.ids.device)
            updated = time.monotonic()
            row = aggregate(rollout.stats, env.level)
            row.update(
                collect_seconds=collected - begin,
                update_seconds=updated - collected,
                occ_cache_bytes=rollout.frames.buffer.nbytes,
                occ_cache_cuda=int(rollout.frames.buffer.is_cuda),
            )
            ticks += int(row["ticks"])
            row.update(losses, iteration=iteration, total_ticks=ticks, wall_seconds=time.monotonic() - begin)
            if getattr(env, "mixed", False):
                from ..common.metrics import record_mixed

                record_mixed(env, rollout, data, row, args.output, writer)
            del data, rollout
            if writer:
                with (args.output / "metrics.jsonl").open("a") as f:
                    print(json.dumps(row), file=f)
                for k, v in row.items():
                    writer.add_scalar(k, v, iteration)
                print(json.dumps(row), flush=True)
            if iteration % args.save_interval == 0 or iteration == start + args.iterations:
                save(env, model, optimizer, metadata, iteration, ticks, args.output)
    finally:
        if writer:
            writer.close()
