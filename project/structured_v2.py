"""Scaled structured-input D3-ablation (Revision 1), wider grid than structured_inputs_study.py.

Answers W1: extend the informative worst-case-style test from d in {64,256}, b in {2,3},
k in {4,16}, 5 seeds  ->  d in {64,128,256,512,1024}, b in {2,3,4},
k in {4,16,64,256} (clamped to <=d), 8 seeds. Vectorized over n_rot rotations per call.

We report the worst-case MSE inflation from dropping D3:
    worst_gap(d,b) = max over k of [ mse(noD3) - mse(fullRHT) ] / mse(fullRHT)
and confirm the full RHT stays near dense Haar across families.

Writes runs/structured_v2.json and prints a compact report.
"""
import json, os, math, platform, time
import numpy as np
from experiment import (lloyd_max_codebook, quantize_with_levels,
                        sample_unit_sphere, hadamard_apply)


def beta_codebook(d, b, n_calib=20000, seed=0):
    xs = sample_unit_sphere(np.random.default_rng(seed), max(n_calib, 5000), d)
    return lloyd_max_codebook(xs[:, 0], 2 ** b)


def rht_batch(x, n_rot, variant, rng):
    """Vectorized Pi x for (1,d) row x, n_rot independent draws -> (n_rot, d)."""
    d = x.size
    A = np.tile(x, (n_rot, 1))
    def signs():
        return np.where(rng.random((n_rot, d)) < 0.5, -1.0, 1.0)
    d2 = signs(); d1 = signs()
    d3 = signs() if variant == "full" else None
    if d3 is not None:
        A = A * d3
    A = hadamard_apply(A)
    A = A * d2
    A = hadamard_apply(A)
    return A * d1


def mse_coord(Y, levels):
    Q = quantize_with_levels(Y, levels)
    return float(np.mean((Y - Q) ** 2))


def run():
    d_list = [64, 128, 256, 512, 1024]
    b_list = [2, 3, 4]
    k_all = [4, 16, 64, 256]
    n_rot = 400
    n_seeds = 8
    seed_base = 0

    recs = []
    t0 = time.time()
    for d in d_list:
        for b in b_list:
            levels = beta_codebook(d, b, seed=seed_base)
            for k in [kk for kk in k_all if kk <= d]:
                for si in range(n_seeds):
                    seed = seed_base + 1009 * si
                    rng = np.random.default_rng(seed + 17)
                    x = np.zeros(d); x[:k] = 1.0; x /= np.linalg.norm(x)
                    # dense (exact via sphere sampling)
                    yd = sample_unit_sphere(np.random.default_rng(seed), n_rot, d)
                    mse_dense = mse_coord(yd, levels)
                    mse_full = mse_coord(rht_batch(x, n_rot, "full", rng), levels)
                    mse_noD3 = mse_coord(rht_batch(x, n_rot, "noD3", rng), levels)
                    for variant, val in [("dense", mse_dense), ("full", mse_full), ("noD3", mse_noD3)]:
                        recs.append(dict(d=d, b=b, k=k, seed=si, variant=variant, mse=val))
            print(f"d={d:4d} b={b} done ({time.time()-t0:.0f}s)", flush=True)

    # aggregate mean over seeds
    import collections
    agg = collections.defaultdict(list)
    for r in recs:
        agg[(r["d"], r["b"], r["k"], r["variant"])].append(r["mse"])
    S = {}
    for key, v in agg.items():
        S[key] = float(np.mean(v))

    print("\nWorst-case noD3 inflation vs full RHT, per (d,b) [max over k]:")
    print(f"{'d':>6} {'b':>3} {'worst_gap%':>11} {'full/dense':>11}")
    sums = []
    for d in d_list:
        for b in b_list:
            ks = [kk for kk in k_all if kk <= d]
            gap = max((S[(d,b,k,"noD3")] - S[(d,b,k,"full")]) / S[(d,b,k,"full")] for k in ks)
            fd = np.mean([S[(d,b,k,"full")] / S[(d,b,k,"dense")] for k in ks])
            sums.append(dict(d=d, b=b, worst_gap_pct=100*gap, full_over_dense=float(fd)))
            print(f"{d:>6} {b:>3} {100*gap:>10.2f}% {fd:>11.4f}")

    os.makedirs("runs", exist_ok=True)
    with open("runs/structured_v2.json", "w") as f:
        json.dump(dict(meta=dict(python=platform.python_version(), numpy=np.__version__,
                                 d_list=d_list, b_list=b_list, k_all=k_all,
                                 n_rot=n_rot, n_seeds=n_seeds,
                                 note="worst-case sparse D3 ablation, wider grid"),
                       summary=sums, records=recs), f, indent=2)
    print("wrote runs/structured_v2.json")


if __name__ == "__main__":
    run()
