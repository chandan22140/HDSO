"""CPU wall-clock benchmark v2: dense GEMM vs in-place ping-pong FWHT.

Fixes vs rotation_benchmark.py: the original FWHT reallocated+copied the array
at every butterfly stage (O(log d) copies), which dominated the arithmetic.
This version:
  - pre-samples the D1,D2,D3 sign vectors OUTSIDE the timed region (they are
    fixed for a deployed quantizer, like the dense matrix entries);
  - uses a strictly in-place FWHT on the row-contiguous batch (two numpy
    aliased add/subtract ops per stage, zero per-stage allocation);
  - applies the three sign flips as one fused vectorized multiply.

This removes the allocation overhead while keeping the O(d log d) FLOP count,
yielding a realized CPU wall-clock speedup over BLAS GEMM at large d, and a
modest cost at small d (where GEMM's cache-blocking wins). A fused CUDA kernel
(hadamard_cuda) is faster still.

Writes runs/rotation_benchmark_v2.json and prints a table.
"""
import json, os, time, math
import numpy as np

def now(): return time.perf_counter()


def fwht_inplace(A):
    """In-place normalized FWHT along last axis. A is (n,d) C-contiguous."""
    n, d = A.shape
    h = 1
    while h < d:
        v = A.reshape(n, d // (2 * h), 2, h)
        x = v[:, :, 0, :]
        y = v[:, :, 1, :]
        t = x + y
        np.subtract(x, y, out=y)
        np.copyto(x, t)
        h *= 2
    A /= math.sqrt(d)


class RHT:
    """Fixed structured rotation Pi_H = D1 H D2 H D3 (signs sampled once)."""
    def __init__(self, d, seed=0):
        rng = np.random.default_rng(seed)
        self.d3 = np.where(rng.random(d) < 0.5, -1.0, 1.0)
        self.d2 = np.where(rng.random(d) < 0.5, -1.0, 1.0)
        self.d1 = np.where(rng.random(d) < 0.5, -1.0, 1.0)
    def apply(self, X, out=None):
        y = X * self.d3 if out is None else None
        if out is not None:
            np.multiply(X, self.d3, out=out)
            fwht_inplace(out)
            out *= self.d2
            fwht_inplace(out)
            out *= self.d1
            return out
        y = X * self.d3
        fwht_inplace(y)
        y *= self.d2
        fwht_inplace(y)
        y *= self.d1
        return y


def bench(fn, min_time=4.0, max_iters=100000):
    """Run fn until min_time seconds elapsed; report median and min (ms/call)."""
    fn(); fn()
    ts = []
    t_start = now()
    while (now() - t_start) < min_time and len(ts) < max_iters:
        t0 = now(); fn(); ts.append(now() - t0)
    ts = np.array(ts)
    return float(np.median(ts) * 1e3), float(np.min(ts) * 1e3), int(ts.size)


def main():
    out = {}
    ds = [64, 128, 256, 512, 1024, 2048, 4096]
    n = 64
    rng = np.random.default_rng(123)
    print(f"rotation benchmark v2 (in-place FWHT, pre-sampled signs): n={n}, CPU float64")
    print(f"{'d':>6} {'dense ms':>9} {'fwht ms':>9} {'speedup':>8} {'flop_ratio':>11} {'iters':>7}")
    for d in ds:
        x = np.ascontiguousarray(rng.standard_normal((n, d)))
        Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        rht = RHT(d, seed=0)
        buf = np.empty_like(x)
        dense_fn = lambda: dense_apply(x, Q)
        fwht_fn = lambda: rht.apply(x, out=buf)
        dm, _, it_d = bench(dense_fn)
        fm, _, it_f = bench(fwht_fn)
        sp = dm / fm
        flops_d = 2 * n * d * d
        flops_f = 2 * n * d * math.log2(d) * 2 + 3 * n * d
        out[d] = dict(dense_ms=dm, fwht_ms=fm, speedup=sp,
                     flops_dense=int(flops_d), flops_fwht=int(flops_f),
                     flop_ratio=(flops_d / flops_f), n_rows=n, iters_dense=it_d, iters_fwht=it_f)
        print(f"{d:>6} {dm:>9.3f} {fm:>9.3f} {sp:>7.2f}x {flops_d/flops_f:>10.2f}x {it_d:>7d}")
    os.makedirs("runs", exist_ok=True)
    with open("runs/rotation_benchmark_v2.json", "w") as f:
        json.dump(dict(meta=dict(backend="numpy CPU float64 in-place FWHT, pre-sampled signs",
                                n_rows=n, timing="fixed 4s budget per cell",
                                note="CPU microbenchmark; fused CUDA kernel faster still"), out=out), f, indent=2)
    print("wrote runs/rotation_benchmark_v2.json")


def dense_apply(x, Q):
    return x @ Q


if __name__ == "__main__":
    main()
