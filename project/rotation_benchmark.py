"""CPU wall-clock benchmark: dense rotation (GEMM/BLAS) vs RHT (vectorized FWHT).

Honest scope (IMPORTANT, echoed in paper): CPU microbenchmark (NumPy). The dense path is
BLAS GEMM; the Hadamard path is a NumPy FWHT plus three O(d) sign multiplies. A pure
Python/NumPy FWHT carries O(log d) passes of memory-movement overhead, so on CPU it does
NOT beat vendor-tuned BLAS GEMM at these d. We therefore report BOTH wall-clock (honest:
FWHT slower on CPU) and the FLOP count (where FWHT wins by d/log d and deterministically
predicts the fused/CUDA kernel speedup). This is NOT a CUDA benchmark.

Writes runs/rotation_benchmark.json and prints a table.
"""
import json, os, time, math
import numpy as np

def now(): return time.perf_counter()

def fwht_fast(a):
    """Normalized FWHT along the last axis; stride-based, one temp per stage."""
    a = np.ascontiguousarray(a, dtype=np.float64)
    n, d = a.shape
    a = a.copy()
    h = 1
    while h < d:
        a = a.reshape(n, d // (2 * h), 2, h)
        x = a[:, :, 0, :]
        y = a[:, :, 1, :]
        tmp = x + y
        y[...] = x - y
        x[...] = tmp
        a = a.reshape(n, d)
        h *= 2
    return a / math.sqrt(d)

def dense_apply(x, Q):
    return x @ Q

def rht_full_fast(x):
    rng = np.random.default_rng(0)
    d = x.shape[1]
    def signs(): return np.where(rng.random(d) < 0.5, -1.0, 1.0)
    d1, d2, d3 = signs(), signs(), signs()
    y = fwht_fast(x * d3)
    y = fwht_fast(y * d2)
    return y * d1

def bench(fn, x, iters):
    fn(x); fn(x)
    ts = []
    for _ in range(iters):
        t0 = now(); fn(x); ts.append(now() - t0)
    ts = np.array(ts) * 1e3
    return float(np.median(ts)), float(np.min(ts)), float(np.max(ts))

def main():
    out = {}
    ds = [128, 256, 512, 1024, 2048, 4096]
    n = 64
    iters = 300
    rng = np.random.default_rng(123)
    print(f"rotation benchmark: batch n={n}, iters={iters}, CPU float64, numpy {np.__version__}")
    print(f"{'d':>5} {'dense ms':>9} {'fwht ms':>9} {'speedup':>8} {'flops dense':>12} {'flops fwht':>12}")
    for d in ds:
        x = rng.standard_normal((n, d))
        Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        dm, _, _ = bench(lambda z: dense_apply(z, Q), x, iters)
        fm, _, _ = bench(lambda z: rht_full_fast(z), x, iters)
        sp = dm / fm
        flops_d = 2 * n * d * d
        flops_f = 2 * n * d * math.log2(d) * 2 + 3 * n * d
        out[d] = dict(dense_ms=dm, fwht_ms=fm, speedup=sp,
                     flops_dense=int(flops_d), flops_fwht=int(flops_f),
                     flop_ratio=(flops_d / flops_f), n_rows=n, iters=iters)
        print(f"{d:>5} {dm:>9.3f} {fm:>9.3f} {sp:>7.2f}x {flops_d:>12.3e} {flops_f:>12.3e}")
    os.makedirs("runs", exist_ok=True)
    with open("runs/rotation_benchmark.json", "w") as f:
        json.dump(dict(meta=dict(backend="numpy CPU float64", n_rows=n, iters=iters,
                                note="CPU microbenchmark, not CUDA"), out=out), f, indent=2)
    print("wrote runs/rotation_benchmark.json")

if __name__ == "__main__":
    main()
