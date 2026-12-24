"""Pairwise control. Compare the same-start 12D action and five actions over 0.4 s.
Use other maps only as neighbours. No training or changes to the environment.
"""
import json
from itertools import combinations
from pathlib import Path
import numpy as np
from sklearn.neighbors import NearestNeighbors


def sample(seed):
    with np.load(f'go2_{seed}.npz') as d:
        grid, size = d['grid'], d['size']
        xy, done = d['xy'], d['done']
        cmd, act = d['cmd'], d['action']
    cell = np.floor(xy / size + np.array(grid.shape) / 2).astype(int)
    radius = abs(xy - (cell + .5 - np.array(grid.shape) / 2) * size).max(-1)
    in_grid = ((cell >= 0) & (cell < grid.shape)).all(-1)
    moving = np.linalg.norm(cmd[:, :, :2], axis=-1) >= .2
    start = in_grid & moving & (radius >= 1.6) & (radius <= 2.8)
    t, e = np.where(start[100:-20:5])
    t = 100 + 5 * t
    times = t[:, None] + np.arange(21)
    world = e[:, None]
    valid = ((cell[times, world] == cell[t, e][:, None]).all((1, 2))
             & ~done[times, world].any(1))
    a = act[times[valid, ::5], world[valid]]
    label = grid[tuple(cell[t[valid], e[valid]].T)]
    return [a[label == i] for i in range(6)]


if __name__ == '__main__':
    data = [sample(seed) for seed in (42, 43, 44)]
    n = min(len(x) for group in data for x in group)
    assert n >= 20
    rng = np.random.default_rng(123)
    data = np.array([[x[rng.choice(len(x), n, replace=False)] for x in group]
                     for group in data], dtype=float)
    output = {'n': n}
    for frames in [1, 5]:
        rates = np.zeros((3, 6, 6))
        for i, j in combinations(range(6), 2):
            pair = data[:, [i, j], :, :frames].reshape(3, 2, n, -1)
            for fold in range(3):
                x = np.delete(pair, fold, axis=0).transpose(1, 0, 2, 3).reshape(4*n, -1)
                q = pair[fold].reshape(2*n, -1)
                sigma = np.maximum(x.std(0), 1e-3)
                idx = NearestNeighbors(n_neighbors=20, algorithm='brute').fit(x / sigma).kneighbors(
                    q / sigma, return_distance=False)
                score = ((idx >= 2*n) != (np.arange(2*n)[:, None] >= n)).mean()
                rates[fold, i, j] = rates[fold, j, i] = score
        print(n, frames, rates.mean(0).round(4))
        output[str(frames)] = rates.tolist()
    Path('pairs.json').write_text(json.dumps(output, indent=2) + '\n')
