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

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    start = ticks = 0
    if saved:
        start, ticks = restore(env, optimizer, args, saved)
    writer = SummaryWriter(args.output / "tb") if env.config.rank == 0 else None
    try:
        for iteration in range(start + 1, start + 1 + args.iterations):
            begin = time.monotonic()
            rollout = Rollout(env, model, args, iteration - 1)
            data = rollout.collect()
            losses = update(model, rollout.frames, args, data, optimizer)
            row = aggregate(rollout.stats, env.level)
            ticks += int(row["ticks"])
            row.update(losses, iteration=iteration, total_ticks=ticks, wall_seconds=time.monotonic() - begin)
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
