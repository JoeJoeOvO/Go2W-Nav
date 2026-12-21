"""Hybrid PPO with sample-weighted distributed updates."""

import torch

from ..common import distributed as dd
from .loss import ppo_loss_terms


def _forward(model, frames, args, data, ids, use_bf16, skill_ent_scale=1.0):
    b = {k: v[ids] for k, v in data.items()}
    b["occ"] = frames.read(b["occ_id"])
    if use_bf16:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            prob, value, entropy = model.evaluate(
                b,
                b["skill"],
                b["raw_command"],
                b["allowed"],
                return_entropy_components=True,
                command_mask=b["command_mask"],
                validate=False,
            )
        prob = prob.float()
        value = value.float()
        entropy = {k: (v.float() if v.is_floating_point() else v) for k, v in entropy.items()}
    else:
        prob, value, entropy = model.evaluate(
            b,
            b["skill"],
            b["raw_command"],
            b["allowed"],
            return_entropy_components=True,
            command_mask=b["command_mask"],
            validate=False,
        )
    scaled_skill_ent = entropy["skill"] * skill_ent_scale
    bonus = (
        args.skill_entropy * scaled_skill_ent
        + args.command_entropy * entropy["command"]
        + args.mode_entropy * entropy["mode"]
    )
    losses = ppo_loss_terms(prob, value, b["log_prob"], b["value"], b["returns"], b["adv"], bonus)
    totals = torch.stack(
        (
            *losses,
            scaled_skill_ent.mean(),
            entropy["command"].mean(),
            entropy["mode"].mean(),
            data["adv"].new_ones(()),
        )
    ).detach() * len(ids)
    return losses[0], totals


def update(model, frames, args, data, optimizer):
    adv = data["adv"]
    device = adv.device
    allowed = data.get("allowed")
    proprio = data.get("proprio")
    if allowed is not None and allowed.ndim == 2 and allowed.dtype == torch.bool:
        free_mask = allowed.sum(-1) > 1
        if proprio is not None and proprio.ndim == 2 and proprio.shape[-1] > 0:
            free_mask = free_mask & (proprio[:, -1] < 0.5)
        free_local = adv.new_tensor(float(free_mask.sum().item()))
    else:
        free_local = adv.new_tensor(float(len(adv)))
    moments = dd.summed(torch.stack((adv.sum(), adv.square().sum(), adv.new_tensor(len(adv)), free_local)))
    if not moments[2]:
        return {"updates": 0}
    mean = moments[0] / moments[2]
    data["adv"] = (adv - mean) / ((moments[1] / moments[2] - mean.square()).clamp_min(0) + 1e-8).sqrt()
    skill_ent_scale = float((moments[2] / moments[3]).item()) if moments[3] > 0 else 0.0
    # Identical number of collectives even when some ranks have only locked jumps.
    batches = torch.tensor((len(adv) + args.batch_size - 1) // args.batch_size, device=device)
    if dd.active():
        torch.distributed.all_reduce(batches, op=torch.distributed.ReduceOp.MAX)
    sums = adv.new_zeros(9)
    updates = 0
    stop = False
    use_bf16 = bool(getattr(args, "amp_bf16", False)) and device.type == "cuda" and torch.cuda.is_bf16_supported()
    batches = int(batches)
    micro = getattr(args, "microbatch_size", None)
    accumulate = micro is not None and micro < args.batch_size
    if accumulate:
        # tensor_split yields the same chunk lengths after every shuffle, even
        # when ranks have different counts of valid decisions.
        sizes = dd.summed(adv.new_tensor([len(part) for part in adv.tensor_split(batches)]))
    for _ in range(args.epochs):
        for index, ids in enumerate(torch.randperm(len(adv), device=device).tensor_split(batches)):
            optimizer.zero_grad(set_to_none=True)
            if len(ids):
                if accumulate:
                    # Sum gradients in-place, but defer synchronization, clipping, Adam
                    # and sample-use accounting until the entire minibatch passes KL.
                    totals = torch.zeros_like(sums)
                    for chunk in ids.split(micro):
                        loss, part = _forward(model, frames, args, data, chunk, use_bf16, skill_ent_scale)
                        totals += part
                        (loss * (len(chunk) / sizes[index])).backward()
                else:
                    loss, totals = _forward(model, frames, args, data, ids, use_bf16, skill_ent_scale)
            else:
                totals = torch.zeros_like(sums)
            dd.summed(totals)
            is_finite, kl_exceeded = torch.stack(
                (totals.isfinite().all(), totals[3] > args.target_kl * totals[-1])
            ).tolist()
            if not is_finite:
                raise FloatingPointError("Invalid PPO loss")
            sums += totals
            if kl_exceeded:
                optimizer.zero_grad(set_to_none=True)
                stop = True
                break
            if len(ids):
                if not accumulate:
                    (loss * (len(ids) / totals[-1])).backward()
            else:
                for param in model.parameters():
                    param.grad = torch.zeros_like(param)
            if dd.active():
                dd.sync_gradients(model.parameters())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if "sample_uses" in data:
                data["sample_uses"][ids] += 1
            updates += 1
        if stop:
            break
    names = (
        "loss",
        "policy_loss",
        "value_loss",
        "kl",
        "clip_fraction",
        "skill_entropy",
        "command_entropy",
        "mode_entropy",
    )
    return dict(zip(names, (sums[:-1] / sums[-1]).tolist()), updates=updates, early_stop=stop)
