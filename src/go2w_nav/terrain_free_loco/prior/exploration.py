"""Open-loop Gaussian exploration on fixed held-out histories."""

import numpy as np
import torch


@torch.no_grad()
def exploration(data, z, run, model, ae, draws):
    device = z.device
    dim = z.shape[1]

    def gpu(x):
        return torch.as_tensor(x, device=device)

    a, s, ids = data.actions, data.split, data.targets
    r = np.load(run / "regions.npz")
    sizes = r["count"]
    rad = float(r["radius"])
    centres = z[np.load(run / "centres.npy")]
    num_cells = len(sizes)
    iv = ids[s[ids] == 1]
    vo = r["vo"]
    v = np.argsort(vo, kind="stable")
    vb = np.r_[0, np.bincount(vo, minlength=num_cells).cumsum()]
    sb = np.r_[0, sizes.cumsum()]
    m = (sizes > 1) & (np.diff(vb) > 0)

    if not m.any():
        return dict(n_parents=0, draws=draws)
    # Match the original fixed-history experiment: skip its first stream of draws.
    rng = np.random.default_rng(342)
    rng.random((num_cells, draws))
    ix = vb[:-1, None] + (np.diff(vb)[:, None] * rng.random((num_cells, draws))).astype("i")
    fixed = iv[v[ix[:, 0].clip(max=len(iv) - 1)]]
    ref = gpu(a[rng.choice(np.flatnonzero(s == 0), min(65536, int((s == 0).sum())), replace=False)])
    hist_idx = fixed[:, None] + np.arange(-3, 0)
    real = gpu(z[hist_idx])

    def q(x):
        return np.percentile(x.cpu().numpy(), [50, 95, 99]).tolist()

    def distances(actions):
        return torch.cat([torch.cdist(b, ref).amin(1) / 4 for b in actions.split(512)])

    def cosine(d):
        return float(torch.nn.functional.cosine_similarity(d[1:], d[:-1], dim=-1).mean())

    # Batched nearest child, with padding only within buckets of similar size.
    buckets = []
    for i in range(1, int(np.ceil(np.log2(sizes.max()))) + 1):
        idx = np.flatnonzero(m & (sizes > 2 ** (i - 1)) & (sizes <= 2**i))
        if not len(idx):
            continue
        offset = np.arange(sizes[idx].max())[None, :]
        ci = sb[idx, None] + np.minimum(offset, sizes[idx, None] - 1)
        buckets.append((gpu(idx), centres[gpu(ci)], gpu(sizes[idx]), gpu(offset >= sizes[idx, None])))

    def metrics(samples):
        res = []
        for idx, b, sz, invalid in buckets:
            d = torch.cdist(samples[idx], b, compute_mode="donot_use_mm_for_euclid_dist")
            dist, nn = d.masked_fill_(invalid[:, None, :], torch.inf).min(-1)
            ok = (dist <= dim**0.5 * rad).float()
            p = torch.zeros(b.shape[:2], device=device).scatter_add_(1, nn, torch.ones_like(ok)) / draws
            hits = torch.zeros_like(p).scatter_add_(1, nn, ok)
            eff = (-(p * p.clamp_min(1e-10).log()).sum(1)).exp()
            res.append(
                torch.stack([eff / sz, eff, p.amax(1), ok.mean(1), (hits > 0).sum(1) / sz, (hits >= 3).sum(1) / sz], 1)
            )
        arr = torch.cat(res).cpu().numpy()
        assert len(arr) == m.sum()
        return dict(
            effective_ratio=float(arr[:, 0].mean()),
            effective_median=float(np.median(arr[:, 1])),
            peak=float(arr[:, 2].mean()),
            supported=float(arr[:, 3].mean()),
            hit=float(arr[:, 4].mean()),
            hit3=float(arr[:, 5].mean()),
        )

    def rollout(model, dec, initial):
        torch.manual_seed(186)
        h = initial[gpu(m)]
        stats = {}
        start = dec.decode(h[:, -1])
        seq = [start]
        for t in range(1, 101):
            w = torch.randn(len(h), dim, device=device)
            y = model.inverse(w, h)
            actions = dec.decode(y)
            seq.append(actions)
            if t in [1, 10, 50, 100]:
                delta = (actions - seq[-2]).norm(dim=1) / 4
                stats[t] = dict(
                    distance=q(distances(actions)), delta=q(delta), saturation=float((y.abs() > 0.98).float().mean())
                )
            h = torch.cat((h[:, 1:], y[:, None]), 1)
        d = torch.stack(seq).diff(dim=0)
        assert torch.isfinite(d).all()
        return stats, cosine(d), q(d.norm(dim=-1) / 4)

    torch.manual_seed(143)
    generated = []
    steps = []
    for x in real.split(32):
        h = x.repeat_interleave(draws, 0)
        y = model.inverse(torch.randn(len(h), dim, device=device), h)
        generated.append(y)
        steps.append((ae.decode(y) - ae.decode(h[:, 2])).norm(dim=1) / 4)
    samples = torch.cat(generated).reshape(num_cells, draws, dim)
    if not torch.isfinite(samples).all():
        raise ValueError("Nonfinite exploration samples")
    result = metrics(samples)
    stats, cos, step = rollout(model, ae, real)
    result.update(
        n_parents=int(m.sum()),
        draws=draws,
        step=q(torch.cat(steps).reshape(num_cells, draws)[gpu(m)]),
        rollout=stats,
        cosine=cos,
        roll_step=step,
    )

    def reference():
        expert = gpu(a[iv[:, None] + np.arange(-3, 1)]).transpose(0, 1)
        d = expert.diff(dim=0)
        return dict(
            cosine=cosine(d),
            step=q(d.norm(dim=-1) / 4),
            n=len(iv),
            distance=q(distances(gpu(a[fixed[m]]))),
            median_children=float(np.median(sizes[m])),
            radius=rad,
            matched=int(m.sum()),
            draws=draws,
            bank_size=len(ref),
        )

    result["expert"] = reference()
    return result


@torch.no_grad()
def action_probe(data, flow, ae, draws, output):
    """Best raw-action RMS error attained within each Gaussian sampling budget.

    Each stratum gives one vote per test episode. Switch strata can overlap
    with the general sample, but repeated frames never overweight an episode.
    """
    device = flow.mean.device
    rng = np.random.default_rng(308)
    test = data.targets[data.split[data.targets] == 2]

    def choose(ix):
        order = rng.permutation(ix)
        return order[np.unique(data.episode[order], return_index=True)[1]]

    natural = choose(test)
    switch = choose(test[data.event[test] == 1])
    transfer = choose(test[data.event[test] == 2])
    ids = np.r_[natural, switch, transfer]
    mask = dict(
        all=np.arange(len(natural)),
        gait_switch=len(natural) + np.arange(len(switch)),
        transfer=len(natural) + len(switch) + np.arange(len(transfer)),
    )
    for i, name in enumerate(data.audit["groups"]):
        mask[name] = np.flatnonzero(data.group[natural] == i)
        specific = mask["transfer"][data.group[transfer] == i]
        if len(specific):
            mask[name + "_event"] = specific
    raw = torch.as_tensor(data.actions[ids[:, None] + np.arange(-3, 0)], device=device)
    goal = torch.as_tensor(data.actions[ids], device=device)
    hist = ae.encode(raw.reshape(-1, 16)).reshape(-1, 3, ae.latent_dim)
    budgets = [b for b in [1, 4, 16, 64, 256, 1024] if b < draws] + [draws]
    torch.manual_seed(542)
    rows = []
    for h, y in zip(hist.split(32), goal.split(32)):
        h = h.repeat_interleave(draws, 0)
        noise = torch.randn(len(h), ae.latent_dim, device=device)
        samples = ae.decode(flow.inverse(noise, h)).view(-1, draws, 16)
        dist = (samples - y[:, None, :]).square().mean(2).sqrt()
        rows.append(dist.cummin(1).values[:, np.asarray(budgets) - 1])
    errors = torch.cat(rows).cpu().numpy()
    np.savez(output / "action_probe.npz", ids=ids, errors=errors, budgets=budgets)
    return dict(
        budgets=budgets,
        groups={name: dict(n=len(ix), rmse=errors[ix].mean(0).tolist()) for name, ix in mask.items() if len(ix)},
    )
