"""Single-server NCCL helpers; supports unequal environment counts without padding samples."""

import torch
import torch.distributed as dist


def partition(total, world, rank):
    base, extra = divmod(total, world)
    return base + (rank < extra), rank * base + min(rank, extra)


def active():
    return dist.is_initialized()


def summed(tensor):
    if active():
        dist.all_reduce(tensor)
    return tensor


def min_int(value, device):
    if not active():
        return int(value)
    t = torch.tensor(int(value), dtype=torch.long, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return int(t.item())


def sync_gradients(parameters):
    params = list(parameters)
    flat = torch.cat([p.grad.reshape(-1) for p in params])
    summed(flat)
    start = 0
    for p in params:
        p.grad.copy_(flat[start : start + p.numel()].view_as(p))
        start += p.numel()
