"""Fixed, independently drawn validation history/target pairs, using only held-out IDs.
Each panel draws an equal number per occupied parent. Child choices are uniform
among occupied children in that parent, and examples within a child are uniform.
"""

import numpy as np


PANELS = 4
PER_PARENT = 32


def make_pairs(parent, child, seed=1214):
    # Both arrays index windows local to the same split, in their original order.
    parents, counts = np.unique(parent, return_counts=True)
    keys, inverse, frequency = np.unique(child, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    po = np.argsort(parent, kind="stable")
    co = np.argsort(child, kind="stable")
    parent_start = counts.cumsum() - counts
    child_start = frequency.cumsum() - frequency
    owner = parent[co[child_start]]
    assert np.array_equal(owner[inverse], parent)
    assert (np.diff(owner) >= 0).all()
    children = np.bincount(owner)[parents]
    offset = children.cumsum() - children
    pairs = []
    for i in range(PANELS):
        rng = np.random.default_rng(seed + i)
        pg = np.repeat(np.arange(len(parents)), PER_PARENT)
        hist = po[parent_start[pg] + rng.integers(counts[pg])]
        cg = offset[pg] + rng.integers(children[pg])
        target = co[child_start[cg] + rng.integers(frequency[cg])]
        assert np.array_equal(parent[hist], parents[pg])
        assert np.array_equal(parent[hist], parent[target])
        assert np.array_equal(child[target], keys[cg])
        pairs.append(np.stack((hist, target), axis=-1))
    pairs = np.asarray(pairs, dtype=np.int32)
    summary = dict(
        seed=seed,
        panels=PANELS,
        per_parent_per_panel=PER_PARENT,
        total_pairs=int(np.prod(pairs.shape[:-1])),
        parents=len(parents),
        children=len(keys),
        parents_with_2plus_children=int((children > 1).sum()),
        singleton_parents=int((counts == 1).sum()),
        same_window_fraction=float(np.mean(pairs[..., 0] == pairs[..., 1])),
        same_child_fraction=float(np.mean(child[pairs[..., 0]] == child[pairs[..., 1]])),
    )
    return pairs, summary
