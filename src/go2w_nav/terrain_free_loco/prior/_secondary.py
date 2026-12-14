import numpy as np
from numba import njit, prange


@njit(parallel=True, fastmath=True)
def partition(y, v, starts, vs, r, init):
    dist = np.full(len(y), np.inf)
    vd = np.full(len(v), np.inf)
    child = np.full(len(y), -1, np.int32)
    vc = np.full(len(v), -1, np.int32)
    numbers = np.zeros(len(init), np.int32)
    for g in prange(len(init)):
        left = starts[g]
        right = starts[g + 1]
        c = left + init[g]
        while True:
            best = -1.0
            far = -1
            for j in range(left, right):
                d = 0.0
                for k in range(y.shape[1]):
                    d += (np.float64(y[j, k]) - y[c, k]) ** 2
                if d < dist[j]:
                    dist[j] = d
                    child[j] = c
                if dist[j] > best:
                    best = dist[j]
                    far = j
            for j in range(vs[g], vs[g + 1]):
                d = 0.0
                for k in range(y.shape[1]):
                    d += (np.float64(v[j, k]) - y[c, k]) ** 2
                if d < vd[j]:
                    vd[j] = d
                    vc[j] = c
            numbers[g] += 1
            if best <= y.shape[1] * r * r:
                break
            c = far
    return child, vc, numbers, np.sqrt(vd / y.shape[1])
