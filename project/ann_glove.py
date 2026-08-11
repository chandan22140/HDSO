#!/usr/bin/env python
"""Tier-1 #2b: real-embedding ANN proxy for HadamardQuant on GloVe 100d.

Protocol per (seed, b, rotation):
  base/query split of L2-normalized GloVe -> rotate base -> scalar-quantize rotated
  coords (Lloyd-Max on empirical rotated-coordinate law) -> dequantize + inverse-rotate
  back to original space -> brute-force inner products vs full-precision queries.
  Metric: recall@10 vs full-precision top-10, and MSE/coord cross-check.

d=100 is not a power of two: Hadamard path pads once to 128, applies orthonormal
DT H D2 H D3 in 128d, and inverts D3 H D2 H D1, truncating to 100 (pad overhead noted).
Dense path uses a Haar Q (QR of Gaussian); inverse = Q.T.

Helpers imported from experiment.py (main-guard protected).
"""
from __future__ import annotations
import argparse, json, math, os
from typing import List
import numpy as np
from experiment import lloyd_max_codebook, quantize_with_levels, _make_dense_rotation_matrix

TOP_K = 10


def load_glove(path, n):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.rstrip().split(" ")
            if len(p) < 2:
                continue
            try:
                v = [float(x) for x in p[1:]]
            except ValueError:
                continue
            if len(v) != 100:
                continue
            rows.append(v)
            if len(rows) >= n:
                break
    return np.asarray(rows, dtype=np.float64)


def normalize(X):
    nrm = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(nrm, 1e-30)


def fwht(a):
    a = np.ascontiguousarray(a, dtype=np.float64)
    n, d = a.shape
    h = 1
    while h < d:
        v = a.reshape(-1, d // (2 * h), 2, h)
        x = v[:, :, 0, :]; y = v[:, :, 1, :]
        t = x + y; y[...] = x - y; x[...] = t
        h *= 2
    return a / math.sqrt(d)


def sample_signs(rng, d):
    return np.where(rng.random(d) < 0.5, -1.0, 1.0)


def had_fwd(X, rng):
    n, d = X.shape
    Xp = np.zeros((n, 128)); Xp[:, :d] = X
    d1, d2, d3 = sample_signs(rng, 128), sample_signs(rng, 128), sample_signs(rng, 128)
    Y = fwht(fwht(Xp * d3) * d2) * d1     # full RHT in 128
    return Y, (d1, d2, d3)


def had_inv(Y, signs, d):
    d1, d2, d3 = signs
    n = Y.shape[0]
    # inverse of (x d3 -> H -> d2 -> H -> d1): apply d1, H, d2, H, d3 then truncate
    Xp = fwht(fwht(Y * d1) * d2) * d3
    return Xp[:, :d]


def topk(sims, k):
    return set(np.argpartition(-sims, k)[:k].tolist())


def recall_at_k(sims_quant, true_top, k):
    """Vectorized recall@k: fraction of true top-k in quantized top-k, mean over queries."""
    qtop = np.argpartition(-sims_quant, k, axis=1)[:, :k]  # (nq, k) indices
    nq = sims_quant.shape[0]
    hits = 0
    for i in range(nq):
        hits += len(np.intersect1d(qtop[i], true_top[i]))
    return hits / (nq * k)


def run(args):
    rng = np.random.default_rng(12345)
    X = normalize(load_glove(args.glove, args.n_base + args.n_query))
    perm = rng.permutation(X.shape[0])
    base = X[perm[:args.n_base]]
    query = X[perm[args.n_base:args.n_base + args.n_query]]
    d = base.shape[1]
    print(f"loaded base={base.shape} query={query.shape}", flush=True)
    sims_true = query @ base.T
    true_top = np.argpartition(-sims_true, TOP_K, axis=1)[:, :TOP_K]
    out = {}
    for b in args.b_list:
        for rot in ["dense", "hadamard"]:
            recalls, mses = [], []
            for seed in range(args.n_seeds):
                r = np.random.default_rng(1000 + seed)
                if rot == "dense":
                    Q = _make_dense_rotation_matrix(r, d)
                    Zend = base @ Q
                    lev = lloyd_max_codebook(Zend.reshape(-1), 2**b)
                    Zq = quantize_with_levels(Zend, lev)
                    recon = Zq @ Q.T
                else:
                    Zend, signs = had_fwd(base, r)
                    lev = lloyd_max_codebook(Zend.reshape(-1), 2**b)
                    Zq = quantize_with_levels(Zend, lev)
                    recon = had_inv(Zq, signs, d)
                mses.append(float(np.mean((base - recon) ** 2)))
                recalls.append(recall_at_k(query @ recon.T, true_top, TOP_K))
            out[f"{rot}_b{b}"] = dict(recall10_mean=float(np.mean(recalls)),
                                      recall10_std=float(np.std(recalls)),
                                      mse_per_coord=float(np.mean(mses)),
                                      bits_per_orig_coord=(b if rot == "dense" else b * 128.0 / d))
            print(f"{rot:>9} b={b}: recall@10={np.mean(recalls):.4f}±{np.std(recalls):.4f}  mse/coord={np.mean(mses):.3e}  bits/origcoord={(b if rot=='dense' else b*128.0/d):.2f}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(dict(config=vars(args), results=out, d=d, n_base=int(base.shape[0]), n_query=int(query.shape[0])), f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--glove", default="data/glove.6B.100d.txt")
    ap.add_argument("--n_base", type=int, default=29500)
    ap.add_argument("--n_query", type=int, default=500)
    ap.add_argument("--b_list", type=str, default="2 3 4")
    ap.add_argument("--n_seeds", type=int, default=3)
    ap.add_argument("--out", default="runs/ann_glove.json")
    a = ap.parse_args()
    a.b_list = [int(x) for x in a.b_list.split()]
    run(a)
