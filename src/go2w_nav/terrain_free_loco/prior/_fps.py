import triton
import triton.language as tl


@triton.jit(do_not_specialize=["j"])
def assign(X, C, Dist, Owner, j, n, D: tl.constexpr):
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    k = tl.load(C + j)
    v = tl.arange(0, 16)
    ss = tl.full((128, 16), 0.0, tl.float32)
    for block in tl.static_range(D // 16):
        col = v + block * 16
        ref = tl.load(X + k * D + col)
        row = tl.load(X + i[:, None] * D + col[None, :], mask=i[:, None] < n, other=0.0)
        diff = row - ref[None, :]
        ss += diff * diff
    q = tl.sum(ss, 1)
    old = tl.load(Dist + i, mask=i < n, other=0.0)
    tl.store(Dist + i, tl.minimum(q, old), mask=i < n)
    tl.store(Owner + i, j, mask=(i < n) & (q < old))
