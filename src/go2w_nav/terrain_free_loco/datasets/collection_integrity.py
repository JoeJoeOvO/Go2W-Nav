"""Pure helpers for continuous, whole-trajectory frame quotas."""
import numpy as np


def pair_quotas(target, cells, worker_index=0, worker_count=1):
    per_cell = np.full(cells, target//cells, dtype=np.int64)
    per_cell[:target%cells] += 1
    result = np.zeros((cells,3,3), dtype=np.int64)
    for c, frames in enumerate(per_cell):
        if c % worker_count != worker_index: continue
        result[c] = frames//9
        result[c].flat[:frames%9] += 1
    return result


def continuous_steps(steps):
    steps = np.asarray(steps)
    return bool(len(steps) and np.all(np.diff(steps) == 1))


def recording_latch(recording, entered, reset=None):
    recording |= entered
    if reset is not None: recording[reset] = False
    return recording
