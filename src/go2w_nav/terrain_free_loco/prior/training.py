"""Train the action AE or independently paired conditional density."""

import math
import json
import time
import shutil
import numpy as np
import torch
from .data import load_data, sha, save_json, encode
from .geometry import equal_weights, raw_regions, flow_regions
from ..autoencoder import ActionAutoencoder, load_autoencoder
from ..latent_flow import ConditionalLatentFlow


def fit(args, data, seed, initial=None):
    torch.manual_seed(seed)
    device = args.device
    cuda = device.type == "cuda"
    num_cells = args.batch_size
    dim = args.latent_dim
    ae = initial is None
    folder = args.output
    out = folder / (f"seed{seed}" if ae else f"free_seed{seed}")
    out.mkdir()
    a, s, g, report = data.actions, data.split, data.group, data.audit

    def tensor(x):
        return torch.as_tensor(x, device=device)

    def draw(count):
        return (torch.rand(num_cells, device=device) * count).long().minimum(count - 1)

    def buckets(labels):
        sizes = np.bincount(labels)
        if not sizes.min():
            raise ValueError("Empty training cell")
        return tensor(np.argsort(labels, kind="stable")), tensor(sizes.cumsum() - sizes), tensor(sizes)

    regions = np.load(folder / "regions.npz")
    tr = s == 0
    va = s == 1
    if not ae:
        # Each stored row indexes the target of one four-frame window.
        targets = np.load(folder / "targets.npy")
        z = tensor(np.load(folder / "latent.npy"))
        idx = tensor(targets)[:, None] + torch.arange(-3, 1, device=device)
        tr = tr[targets]
        va = va[targets]
        g = g[targets]
        train = z[idx[tensor(tr)]]
        val = z[idx[tensor(va)]]
    else:
        train = tensor(a[tr])
        val = tensor(a[va])
    valgroup = tensor(g[va])
    present = np.unique(g[va]).tolist()
    groups = [report["groups"][i] for i in present]
    steps = math.ceil(len(train) / num_cells)
    cfg = dict(
        data=str(args.data),
        data_sha256=report["data_sha256"],
        step_dt=report["step_dt"],
        batch_size=num_cells,
        latent_dim=dim,
        seed=seed,
        epochs=args.epochs,
        patience=args.patience,
        lr=args.lr,
        steps=steps,
        selection_metric="balanced" if ae else "free_nll",
        checkpoint_hashes=report["checkpoint_hashes"],
        action_interface=report["action_interface"],
        sampling=(
            "train-only FPS Voronoi one uniform frame per cell"
            if ae
            else "one per primary region; independent real three-frame history and uniform child, uniform target within child"
        ),
    )
    if ae:
        valweight = tensor(equal_weights(regions["vo"])).float()
        order, first, size = buckets(regions["owner"])
        near = tensor(np.load(folder / "knn.npy"))
        model = ActionAutoencoder(regions["mean"], regions["std"], dim).to(device)

        def sample():
            return order[first + draw(size)]

        def distances(ids):
            ids = ids[torch.randperm(num_cells, device=device)[:192]]
            x = train[ids]
            y = train[near[ids].long()]
            da = (x[:, None] - y).norm(dim=-1) * 0.25
            dz = (model.encode(x)[:, None] - model.encode(y)).norm(dim=-1) / math.sqrt(dim)
            return da, dz

        with torch.no_grad():
            da, dz = distances(sample())
            kappa = float((dz / (da + 1e-8)).median().clamp(0.02, 0.5))
        if args.resume:
            previous, meta = load_autoencoder(args.resume, device)
            data.check(meta["config"])
            if meta["config"]["batch_size"] != num_cells:
                raise ValueError("Warm start requires matching AE partition size")
            model.load_state_dict(previous.state_dict())
            kappa = meta["config"]["kappa"]
            cfg["resume_sha256"] = sha(args.resume)
        cfg.update(
            kappa=kappa,
            metric_weight=args.metric_weight,
            anchors=192,
            neighbors=4,
            architecture=[16, 128, 64, dim, 64, 128, 16],
            objective="raw action MSE + weighted local metric raw RMS, exact full-train neighbors",
        )

        def score(x):
            return (model(x)[0] - x).square().mean(-1)

        def loss():
            ix = sample()
            rec = score(train[ix]).mean()
            da, dz = distances(ix)
            metric = (dz / kappa - da).square().mean()
            return rec + args.metric_weight * metric

    else:
        valweight = tensor(equal_weights(regions["vo"], regions["vchild"])).float()
        order, first, size = buckets(regions["child"])
        count = tensor(regions["count"].astype(np.int64))
        base = count.cumsum(0) - count
        arch = dict(history_length=3, layers=8, hidden=128, direct_history=True)
        target = torch.atanh(train[:, 3]).double()
        hist = train[:, :3].reshape(-1, dim).double()
        model = ConditionalLatentFlow(
            target.mean(0), target.std(0).clamp_min(1e-5), hist.mean(0), hist.std(0).clamp_min(1e-5), **arch
        ).to(device)
        cfg.update(
            architecture=arch,
            ae_sha256=sha(args.ae),
            ae_path=str(args.ae),
            objective=f"conditional NLL, summed over {dim} coordinates",
            history_preprocessing="raw z, oldest first, standardized inside network",
            target_preprocessing="atanh then train target mean/std",
            initial_history="repeat AE.encode(zeros(16)) three times",
            radius=float(regions["radius"]),
        )

        def score(w):
            return model.training_nll(w[:, 3], w[:, :3])

        primary = np.load(folder / "histories.npz")["owner"]
        assert np.array_equal(primary, np.repeat(np.arange(num_cells), regions["count"])[regions["child"]])
        horder, hfirst, hsize = buckets(primary)
        design = json.loads((folder / "val_design.json").read_text())
        if not (
            sha(folder / "val_pairs.npy") == design["sha256"]
            and sha(folder / "regions.npz") == design["regions_sha256"]
        ):
            raise ValueError("Fixed validation files changed after partitioning")
        pairs = tensor(np.load(folder / "val_pairs.npy")).long().view(-1, 2)
        validation_pairs = torch.cat((val[pairs[:, 0], :3], val[pairs[:, 1], 3:]), dim=1)
        cfg.update(
            validation="fixed independently paired validation; natural and balanced intact windows auxiliary",
            validation_design=design,
        )
        if not torch.isfinite(validation_pairs).all() or (validation_pairs.abs() >= 1).any():
            raise ValueError("Invalid validation latent")

        def loss():
            # One independent history draw and one uniformly chosen child per parent.
            sub = base + draw(count)
            b = train[order[first[sub] + draw(size[sub])]]
            b[:, :3] = train[horder[hfirst + draw(hsize)], :3]
            return score(b).mean()

        with torch.no_grad():
            sample_val = val[:4096]
            torch.testing.assert_close(score(sample_val), -model.log_prob(sample_val[:, 3], sample_val[:, :3]))
    save_json(out / "config.json", cfg)
    lr = torch.tensor(cfg["lr"], device=device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, capturable=cuda, fused=cuda)
    total = torch.zeros((), device=device)

    def step():
        opt.zero_grad(set_to_none=True)
        obj = loss()
        obj.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10 if ae else 5, foreach=True)
        opt.step()
        total.add_(obj.detach())

    @torch.no_grad()
    def evaluate():
        v = torch.cat([score(x) for x in val.split(16384)])
        stats = torch.stack([v @ valweight, v.mean()] + [v[valgroup == i].mean() for i in present]).tolist()
        if not ae:
            pv = torch.cat([score(x) for x in validation_pairs.split(16384)]).view(design["panels"], -1)
            stats.extend(pv.mean(1).tolist())
        return stats

    print("TRAIN", out.name, seed, steps, len(train), len(val), flush=True)
    start = time.time()

    # Warmup performs real updates. Graph capture records operations without running them.
    warmup = 0
    update = step
    if cuda and steps >= 5:
        warmup = 5
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                step()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        update = graph.replay

    def checkpoint(name, epoch, selection, **extra):
        obj = dict(model=model.state_dict(), epoch=epoch, latent_dim=dim, config=cfg, **extra)
        if ae:
            obj.update(validation_mse=selection)
        else:
            obj.update(architecture=arch, val_nll=selection, planner_initial_history=initial)
        torch.save(obj, out / "new.pt")
        (out / "new.pt").replace(out / name)

    best = paired_best = math.inf
    stale = plateau = 0
    for epoch in range(1, cfg["epochs"] + 1):
        for _ in range(steps - (warmup if epoch == 1 else 0)):
            update()
        stats = evaluate()
        objective = float(total) / steps
        total.zero_()
        val_score = stats[0] if ae else float(np.mean(stats[2 + len(groups) :]))
        if not np.isfinite([objective] + stats).all():
            raise ValueError("Nonfinite training or validation")
        record = dict(
            epoch=epoch,
            train=objective,
            balanced=stats[0],
            empirical=stats[1],
            per_group=dict(zip(groups, stats[2:])),
            lr=float(lr),
            seconds=time.time() - start,
        )
        record["selection"] = val_score
        if not ae:
            record.update(free_nll=val_score, free_panels=stats[2 + len(groups) :])
        with open(out / "metrics.jsonl", "a") as f:
            print(json.dumps(record), file=f)
        if not ae and stats[0] < paired_best:
            paired_best = stats[0]

            checkpoint(
                "paired_best.pt",
                epoch,
                val_score,
                balanced=paired_best,
                diagnostic="minimum intact balanced validation",
            )
        if val_score < best:
            best = val_score
            stale = plateau = 0
            checkpoint("best.pt", epoch, val_score)
        else:
            stale += 1
            plateau += 1
        if plateau > (8 if ae else 5):
            lr.mul_(0.5).clamp_min_(1e-5)
            plateau = 0
        if epoch <= 3 or epoch % 5 == 0:
            print(
                "EPOCH",
                epoch,
                "train/val/empirical/best",
                *(round(v, 7) for v in [objective, val_score, stats[1], best]),
                "s",
                round(time.time() - start, 1),
                flush=True,
            )
        if (
            epoch == 1
            or (not ae and epoch in (3, 5, 7, 8, 11, 15))
            or epoch % 10 == 0
            or epoch == cfg["epochs"]
            or stale >= cfg["patience"]
        ):

            checkpoint(f"epoch_{epoch:03d}.pt", epoch, val_score)
        if stale >= cfg["patience"]:
            break
    return dict(seed=seed, score=best, epochs=epoch, folder=out.name)


def train(args):
    data = load_data(args.data)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    initial = None
    if args.ae is None:
        raw_regions(data, out, args.device, args.batch_size, args.workers)
    else:
        initial = flow_regions(data, out, args.ae, args.device, args.batch_size)
        args.latent_dim = initial.shape[1]
    runs = [fit(args, data, seed, initial) for seed in args.seeds]
    for run in sorted(runs, key=lambda r: (r["score"], r["seed"])):
        path = out / run["folder"] / "best.pt"
        if initial is None:
            try:
                _, meta, _z = encode(data, path, args.device)
            except ValueError as error:
                run["rejected"] = str(error)
                continue
        else:
            meta = torch.load(path, map_location="cpu", weights_only=False)
        break
    else:
        raise ValueError("No eligible AE checkpoint")
    shutil.copyfile(path, out / "best.pt")
    save_json(out / "config.json", meta["config"])
    report = dict(
        runs=runs,
        selection_metric=meta["config"]["selection_metric"],
        seed=run["seed"],
        best_epoch=meta["epoch"],
        score=run["score"],
        sha256=sha(out / "best.pt"),
    )
    save_json(out / "training_report.json", report)
    print("SELECTED", report, flush=True)
