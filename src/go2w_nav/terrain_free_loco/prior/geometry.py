"""Fit action and conditional Voronoi partitions using training data only."""

import math
import time
import numpy as np
import torch
from .data import encode, save_json, sha
from .sampling import make_pairs


@torch.no_grad()
def fps(train, val, num_cells):
    if num_cells > len(train):
        raise ValueError("Too few training examples for requested batch size")
    fast = train.is_cuda and train.shape[1] % 16 == 0
    if fast:
        import triton
        from ._fps import assign
    train = train.contiguous()
    d = train.shape[1]
    device = train.device
    owner = torch.empty(len(train), dtype=torch.int32, device=device)
    dist = torch.full((len(train),), torch.inf, device=device)
    centres = torch.empty(num_cells, dtype=torch.long, device=device)
    centres[0] = np.random.default_rng(42).integers(len(train))
    t = time.time()
    for j in range(num_cells):
        if fast:
            assign[(triton.cdiv(len(train), 128),)](train, centres, dist, owner, j, len(train), D=d)
        else:
            q = (train - train[centres[j]]).square().sum(1)
            owner[q < dist] = j
            torch.minimum(q, dist, out=dist)
        if j + 1 < num_cells:
            if not fast and dist.max() == 0:
                raise ValueError("Fewer unique points than cells")
            centres[j + 1] = dist.argmax()
        if (j + 1) % 512 == 0:
            print("FPS", j + 1, float(dist.max().sqrt()) / math.sqrt(d), round(time.time() - t, 2), flush=True)
    c = train[centres].contiguous()
    vo = torch.cat([torch.cdist(x, c, compute_mode="donot_use_mm_for_euclid_dist").argmin(1) for x in val.split(4096)])
    if not torch.equal(owner[centres].long(), torch.arange(num_cells, device=device)):
        raise ValueError("Fewer distinct training points than cells; reduce --batch-size")
    return centres.cpu().numpy(), owner.cpu().numpy(), vo.cpu().numpy()


def equal_weights(parent, child=None):
    if child is None:
        child = parent
    occupied, count = np.unique(child, return_counts=True)
    ix = np.searchsorted(occupied, child)
    parents = parent[np.unique(child, return_index=True)[1]]
    multiplicity = np.bincount(parents)
    weights = 1.0 / (count[ix] * multiplicity[parent] * np.count_nonzero(multiplicity))
    assert np.isclose(weights.sum(), 1.0)
    return weights


def neighbors(x, run, workers):
    from scipy.spatial import cKDTree

    t = time.time()
    if len(x) < 5:
        raise ValueError("Need at least 5 training frames")
    tree = cKDTree(x, leafsize=24)
    near = np.empty((len(x), 4), np.int32)
    for i in range(0, len(x), 100000):
        q = x[i : i + 100000]
        _, ids = tree.query(q, k=5, workers=workers)
        valid = ids != np.arange(i, i + len(q))[:, None]
        mask = valid & (valid.cumsum(1) <= 4)
        near[i : i + len(q)] = ids[mask].reshape(-1, 4)
        print("KNN", i + len(q), len(x), round(time.time() - t, 2), flush=True)
    np.save(run / "knn.npy", near)
    print("KNN_DONE", near.shape)


def raw_regions(data, run, device, num_cells, workers):
    a, s, g, event, audit = data.actions, data.split, data.group, data.event, data.audit
    x = torch.tensor(a[s == 0], device=device)
    v = torch.tensor(a[s == 1], device=device)
    centres, owner, vo = fps(x, v, num_cells)
    weights = equal_weights(owner)
    mean = weights @ a[s == 0]
    std = np.sqrt(weights @ ((a[s == 0] - mean) ** 2))
    std = np.maximum(std, 1.0e-6)
    np.savez(run / "regions.npz", centres=centres, owner=owner, vo=vo, mean=mean, std=std)
    out = dict(
        size=np.percentile(np.bincount(owner), [0, 10, 50, 90, 100]).tolist(),
        val_cells=len(np.unique(vo)),
        groups=audit["groups"],
        sampling=np.bincount(g[s == 0], weights=weights).tolist(),
        mean=mean.tolist(),
        std=std.tolist(),
        events=float(weights @ (event[s == 0] > 0)),
    )
    save_json(run / "geometry.json", out)
    neighbors(a[s == 0], run, workers)
    print("RAW", out)


@torch.no_grad()
def flow_regions(data, run, ae_path, device, num_cells):
    from ._secondary import partition

    ae, _, latent = encode(data, ae_path, device)
    ids, s = data.targets, data.split
    if not np.array_equal(np.unique(s[ids]), [0, 1, 2]):
        raise ValueError("Each split needs contiguous four-frame windows")
    train, val = (ids[s[ids] == k] for k in (0, 1))

    def histories(ix):
        idx = torch.as_tensor(ix, device=device)[:, None] + torch.arange(-3, 0, device=device)
        return latent[idx].flatten(1)

    centres, own, vo = fps(histories(train), histories(val), num_cells)
    np.savez(run / "histories.npz", centres=centres, owner=own, vo=vo)
    z = latent.cpu().numpy()
    np.save(run / "latent.npy", z)
    np.save(run / "targets.npy", ids)
    # Retain the calibrated ratio of target RMS radius to P90 adjacent train delta.
    p90 = float(np.percentile(np.linalg.norm(z[train] - z[train - 1], axis=1) / math.sqrt(z.shape[1]), 90))
    ratio = 0.06 / 0.04260061
    radius = round(ratio * p90, 3)
    if radius <= 0:
        raise ValueError("Insufficient train variation for target partition")
    save_json(run / "radius.json", dict(train_delta_p90=p90, baseline_ratio=ratio, chosen=radius))
    order, vorder = [np.argsort(v, kind="stable") for v in (own, vo)]
    beg, vbeg = [np.r_[0, np.bincount(v, minlength=num_cells).cumsum()] for v in (own, vo)]
    ix = train[order]
    init = np.random.default_rng(83).integers(np.diff(beg))
    c, vc, count, d = partition(z[ix], z[val[vorder]], beg, vbeg, radius, init)
    keys, inverse, sz = np.unique(c, return_inverse=True, return_counts=True)
    child = np.empty_like(c)
    child[order] = inverse.ravel()
    vchild = np.empty_like(vc)
    vchild[vorder] = np.searchsorted(keys, vc)
    parent = own[order[keys]]
    if not np.array_equal(parent[vchild], vo) or not np.array_equal(parent[child], own):
        raise ValueError("Target outside history region")
    np.save(run / "centres.npy", ix[keys])
    np.savez(run / "regions.npz", child=child, vchild=vchild, count=count, vo=vo, radius=radius)
    mass = 1.0 / count[parent] / num_cells
    save_json(
        run / "calibration.json",
        dict(
            radius=radius,
            child_cells=len(keys),
            single_mass=float(mass[sz == 1].sum()),
            recall=float(np.mean(d <= radius)),
            val_cells=len(np.unique(vo)),
        ),
    )
    pairs, summary = make_pairs(vo, vchild)
    np.save(run / "val_pairs.npy", pairs)
    summary.update(
        sha256=sha(run / "val_pairs.npy"),
        regions_sha256=sha(run / "regions.npz"),
        histories_sha256=sha(run / "histories.npz"),
        centres_sha256=sha(run / "centres.npy"),
        ae_data_sha256=data.audit["data_sha256"],
        val_windows=len(val),
    )
    save_json(run / "val_design.json", summary)
    return ae.encode(torch.zeros(1, 16, device=device)).repeat(3, 1).cpu()
