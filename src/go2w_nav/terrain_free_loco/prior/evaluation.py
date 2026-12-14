"""Reconstruction, held-out conditional scores and Gaussian open-loop diagnostics."""

from pathlib import Path
import numpy as np
import torch
from ..latent_flow import load_conditional_flow
from .data import load_data, encode, sha, save_json
from .geometry import equal_weights
from .curves import plot_run
from .sampling import make_pairs
from .exploration import exploration, action_probe


@torch.no_grad()
def evaluate_ae(args):
    data = load_data(args.data)
    ae, obj, z = encode(data, args.ae, args.device)
    a, s, g, report = data.actions, data.split, data.group, data.audit
    raw = torch.as_tensor(a, device=args.device)
    device = args.device
    test = torch.tensor(s == 2, device=device)
    error = torch.cat([ae.decode(b) for b in z[test].split(65536)]) - raw[test]
    test_g = torch.tensor(g[s == 2], device=device)

    def metrics(mask):
        e = error[mask]
        return dict(
            rmse=float(e.square().mean().sqrt()),
            p95=float(torch.quantile(e.square().mean(-1).sqrt(), 0.95)),
            leg_rad=float(e[:, :12].square().mean().sqrt() * 0.25),
            wheel_rad_s=float(e[:, 12:].square().mean().sqrt() * 10),
        )

    metrics_report = {name: metrics(test_g == i) for i, name in enumerate(report["groups"]) if (test_g == i).any()}
    metrics_report["all"] = metrics(test_g >= 0)
    stats = dict(
        seed=obj["config"]["seed"],
        best_epoch=obj["epoch"],
        balanced_val=obj["validation_mse"],
        test=metrics_report,
        sha256=sha(args.ae),
        max_abs_z=float(z.abs().max()),
        latent_std=z.std(0).tolist(),
        saturation_fraction=float((z.abs() > 0.98).float().mean()),
    )

    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output / "test_report.json", stats)
    if args.curves:
        plot_run(args.run or args.ae.parent, args.output, obj)
    print("AE_TEST", stats, flush=True)


def independent_test(flow, latent, targets, s, test, run):
    device = latent.device
    # Reuse the exact train-only partition. Never adjust a radius or a checkpoint on test.
    tr = targets[s[targets] == 0]
    cent = tr[np.load(run / "histories.npz")["centres"]]

    def histories(indices):
        return latent[torch.as_tensor(indices, device=device)[:, None] + torch.arange(-3, 0, device=device)]

    h = histories(test)
    z = latent[test]
    centres = histories(cent).flatten(1)
    parent = (
        torch.cat(
            [
                torch.cdist(x, centres, compute_mode="donot_use_mm_for_euclid_dist").argmin(1)
                for x in h.flatten(1).split(4096)
            ]
        )
        .cpu()
        .numpy()
    )
    next_centres = latent[np.load(run / "centres.npy")]
    count = np.load(run / "regions.npz")["count"]
    base = count.cumsum() - count
    children = []
    for i, y in enumerate(z.split(4096)):
        ix = parent[i * 4096 : i * 4096 + len(y)]
        ind = base[ix, None] + np.minimum(np.arange(count[ix].max()), count[ix, None] - 1)
        nearest = (next_centres[ind] - y[:, None]).square().sum(2).argmin(1)
        children.append(base[ix] + nearest.cpu().numpy())
    ch = np.concatenate(children)
    pairs, meta = make_pairs(parent, ch, seed=3214)
    w = torch.as_tensor(equal_weights(parent, ch), device=device, dtype=torch.float32)
    idx = pairs.reshape(-1, 2)
    hp, zp = h[idx[:, 0]], z[idx[:, 1]]

    def nll(h, z):
        return torch.cat([-flow.log_prob(y, x) for x, y in zip(h.split(16384), z.split(16384))])

    pn = nll(hp, zp).view(len(pairs), -1)
    intact = nll(h, z)
    return dict(
        design=meta,
        windows=len(test),
        free=float(pn.mean()),
        panel=pn.mean(1).tolist(),
        balanced=float(intact @ w),
        empirical=float(intact.mean()),
    )


@torch.no_grad()
def evaluate_flow(args):
    torch.manual_seed(2026)
    run, device, out = args.run, args.device, args.output
    path = args.checkpoint or run / "best.pt"
    flow, meta = load_conditional_flow(path, device)
    cfg = meta["config"]
    if "validation_design" not in cfg and (run / "gait_windows.npz").exists():
        from .window_diagnostics import evaluate_cached

        return evaluate_cached(args, flow, meta)
    ae_path = args.ae or Path(cfg["ae_path"])
    if sha(ae_path) != cfg["ae_sha256"]:
        raise ValueError("AE SHA256 mismatch for conditional flow")
    data = load_data(args.data or Path(cfg["data"]))
    data.check(cfg)
    ae, _, latent = encode(data, ae_path, device)
    dim = ae.latent_dim
    if dim != flow.latent_dim or flow.history_length != 3:
        raise ValueError("Incompatible AE and conditional flow dimensions")
    design = cfg["validation_design"]
    for name, key in [("regions.npz", "regions_sha256"), ("val_pairs.npy", "sha256")]:
        if sha(run / name) != design[key]:
            raise ValueError(f"Partition mismatch: {name}")
    a, s, g, event, targets, audit = data.actions, data.split, data.group, data.event, data.targets, data.audit
    if not np.array_equal(targets, np.load(run / "targets.npy")):
        raise ValueError("Inconsistent window indices")
    for filename, key in [("histories.npz", "histories_sha256"), ("centres.npy", "centres_sha256")]:
        if key in design and sha(run / filename) != design[key]:
            raise ValueError(f"Partition mismatch: {filename}")
    z0 = ae.encode(torch.zeros(1, 16, device=device)).repeat(3, 1)
    if "planner_initial_history" in meta:
        torch.testing.assert_close(z0, meta["planner_initial_history"], atol=1e-6, rtol=1e-5)
    out.mkdir(parents=True, exist_ok=False)
    raw = torch.stack([torch.zeros(dim, device=device), torch.linspace(-2.0, 2.0, dim, device=device)])
    h = z0.expand(2, -1, -1)
    w = raw
    mapped = flow.inverse(w, h)
    decoded = ae.decode(mapped)
    nxt = torch.cat((h[:, 1:], mapped[:, None]), 1)
    nxt[0] = z0
    assert torch.equal(nxt[0], z0) and torch.equal(nxt[1, -1], mapped[1])
    np.savez(
        out / "interface.npz",
        raw=raw.cpu().numpy(),
        history=h.cpu().numpy(),
        w=w.cpu().numpy(),
        z=mapped.cpu().numpy(),
        actions=decoded.cpu().numpy(),
        next_reset0=nxt.cpu().numpy(),
    )

    test = targets[s[targets] == 2]
    report = dict(
        seed=cfg["seed"],
        epoch=meta["epoch"],
        latent_dim=dim,
        val_free_nll=meta["val_nll"],
        ae_sha256=sha(ae_path),
        flow_sha256=sha(path),
        initial="E(zeros(16)) repeated three times",
        example_sha256=sha(out / "interface.npz"),
        groups={},
    )
    report["holdout"] = independent_test(flow, latent, targets, s, test, run)
    print("HOLDOUT", report["holdout"], flush=True)
    for k, name in enumerate(audit["groups"]):
        ix = test[g[test] == k]
        if not len(ix):
            continue
        batch = latent[torch.tensor(ix, device=device)[:, None] + torch.arange(-3, 1, device=device)]
        h, z = batch[:, :3], batch[:, 3]
        other = h[torch.randperm(len(ix), device=device)]
        rows = []
        for x, c, b in zip(z.split(8192), h.split(8192), other.split(8192)):
            noise, ld = flow(x, c)
            rt = flow.inverse(noise, c)
            ll = -flow.log_prob(x, c)
            wrong = -flow.log_prob(x, b)
            rev = -flow.log_prob(x, c.flip(1))
            rows.append(
                torch.stack(
                    [
                        ll,
                        wrong,
                        rev,
                        (rt - x).abs().amax(-1),
                        (ae.decode(rt) - ae.decode(x)).abs().amax(-1),
                        noise.abs().amax(-1),
                        noise.square().mean(-1),
                        noise.mean(-1),
                    ],
                    -1,
                )
            )
        r = torch.cat(rows)
        assert torch.isfinite(r).all()
        ev = event[ix] > 0
        q = dict(
            n=len(ix),
            nll=float(r[:, 0].mean()),
            shuffled_nll=float(r[:, 1].mean()),
            reverse_nll=float(r[:, 2].mean()),
            correct_better_fraction=float((r[:, 0] < r[:, 1]).float().mean()),
            latent_roundtrip=float(r[:, 3].max()),
            action_roundtrip=float(r[:, 4].max()),
            noise_rms=float(r[:, 6].mean().sqrt()),
            noise_mean=float(r[:, 7].mean()),
            outside_old_bound=float((r[:, 5] >= 3).float().mean()),
            switch_windows=int(ev.sum()),
        )
        if ev.any():
            q.update(switch_nll=float(r[ev, 0].mean()), switch_outside_old_bound=float((r[ev, 5] >= 3).float().mean()))
        report["groups"][name] = q
        print("TEST", name, q, flush=True)
    # Simulated independent Gaussian coordinates; no state feedback, no task success inference.
    test_h = latent[
        torch.tensor(test[:: max(1, len(test) // 768)][:768], device=device)[:, None]
        + torch.arange(-3, 0, device=device)
    ]
    val_ids = np.flatnonzero(s == 1)
    train_ids = np.flatnonzero(s == 0)
    rng = np.random.default_rng(831)
    ref = torch.tensor(a[rng.choice(train_ids, min(65536, len(train_ids)), replace=False)], device=device)

    def distance(x):
        y = torch.cat([torch.cdist(b, ref).amin(1) * 0.25 for b in x.split(512)])
        assert torch.isfinite(y).all()
        return np.percentile(y.cpu().numpy(), [50, 95, 99]).tolist()

    report["reference_val_distance"] = distance(
        torch.tensor(a[rng.choice(val_ids, min(4096, len(val_ids)), replace=False)], device=device)
    )
    report["open_loop"] = {}
    for name, h in [("recorded", test_h), ("initial", z0[None].expand(len(test_h), -1, -1))]:
        stat = {}
        for t in range(1, 101):
            x = torch.randn(len(h), dim, device=device)
            y = flow.inverse(x, h)
            if t in [1, 10, 25, 50, 100]:
                act = ae.decode(y)
                stat[t] = dict(
                    distance=distance(act),
                    max_action=float(act.abs().max()),
                    saturation=float((y.abs() > 0.98).float().mean()),
                    delta=float((act - ae.decode(h[:, -1])).square().mean().sqrt()),
                )
            h = torch.cat([h[:, 1:], y[:, None]], 1)
        report["open_loop"][name] = stat
        print("ROLLOUT", name, stat, flush=True)
    report["empirical_nll"] = sum(d["nll"] * d["n"] for d in report["groups"].values()) / len(test)

    if args.draws:
        report["exploration"] = exploration(data, latent, run, flow, ae, args.draws)
        report["action_probe"] = action_probe(data, flow, ae, args.draws, out)
    save_json(out / "test_report.json", report)
    if args.curves:
        plot_run(args.run, out, meta, data=data, latent=latent, ae=ae, draws=args.draws)
    print("CONDITIONAL_EVAL", report["holdout"]["free"], report["empirical_nll"], flush=True)
