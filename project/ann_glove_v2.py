"""Revision-1 GloVe ANN with fair comparisons (addresses W4 + reviewer Q1).

Rotations compared:
  dense_at_b   : Haar rotation at bit-width b            (bits/orig-coord = b)
  dense_iso    : Haar rotation at bit-width b*128/100     (ISO-BIT control; the fair
                 bit-matched comparator for the padded RHT)  [b*1.28 hits integers:
                 b=2->2.56 not integer; we use round and report exact bits]
  rht_pad      : RHT pad 100->128 D1 H D2 H D3, quantize in 128d (bits/orig = b*1.28)
  rht_block    : block-diagonal RHT in d=100, block_size=4 (4|100), no padding
                 (bits/orig = b)

This separates the padding effect (rht_pad vs dense_iso) from the rotation effect
(rht_block vs dense_at_b), answering "is the recall gain just the extra 28% bits?".

Protocol: base/query split of L2-normalized GloVe -> rotate base -> scalar-quantize
rotated coords (Lloyd-Max on empirical rotated-coordinate law) -> inverse-rotate ->
brute-force inner products vs full-precision queries -> recall@10, MSE/coord.

Writes runs/ann_glove_v2.json.
"""
import argparse, json, math, os
import numpy as np
from experiment import (lloyd_max_codebook, quantize_with_levels,
                        _make_dense_rotation_matrix, hadamard_apply, hadamard_apply_blocks)

TOP_K = 10


def load_glove(path, n):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.rstrip().split(" ")
            if len(p) != 101:
                continue
            rows.append([float(t) for t in p[1:]])
            if len(rows) >= n:
                break
    return np.asarray(rows, dtype=np.float64)


def normalize(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-30)


def recall_at_k(sims_quant, true_top, k):
    qtop = np.argpartition(-sims_quant, k, axis=1)[:, :k]
    return float(np.mean([len(np.intersect1d(qtop[i], true_top[i])) for i in range(sims_quant.shape[0])]) / k)


def rht_pad_fwd(X, rng):
    n, d = X.shape
    d2 = 1
    while d2 < d:
        d2 *= 2
    Xp = np.zeros((n, d2)); Xp[:, :d] = X
    s = lambda: np.where(rng.random(d2) < 0.5, -1.0, 1.0)
    d3, d2s, d1 = s(), s(), s()
    Y = hadamard_apply(hadamard_apply(Xp * d3) * d2s) * d1
    return Y, (d1, d2s, d3), d2


def rht_pad_inv(Y, signs, d):
    d1, d2s, d3 = signs
    Xp = hadamard_apply(hadamard_apply(Y * d1) * d2s) * d3
    return Xp[:, :d]


def rht_block_fwd(X, rng, block=4):
    n, d = X.shape
    assert d % block == 0
    s = lambda: np.where(rng.random(d) < 0.5, -1.0, 1.0)
    d3, d2, d1 = s(), s(), s()
    Y = hadamard_apply_blocks(hadamard_apply_blocks(X * d3, block) * d2, block) * d1
    return Y, (d1, d2, d3)


def rht_block_inv(Y, signs, block=4):
    d1, d2, d3 = signs
    return hadamard_apply_blocks(hadamard_apply_blocks(Y * d1, block) * d2, block) * d3


def run(args):
    rng = np.random.default_rng(12345)
    X = normalize(load_glove(args.glove, args.n_base + args.n_query))
    perm = rng.permutation(X.shape[0])
    base = X[perm[:args.n_base]]
    query = X[perm[args.n_base:args.n_base + args.n_query]]
    d = base.shape[1]
    print(f"base={base.shape} query={query.shape}")
    sims_true = query @ base.T
    true_top = np.argpartition(-sims_true, TOP_K, axis=1)[:, :TOP_K]
    out = {}
    for b in args.b_list:
        b_iso = int(round(b * 128.0 / d))  # integer bit budget matching rht_pad bits
        for rot in ["dense_at_b", "dense_iso", "rht_pad", "rht_block"]:
            recalls, mses = [], []
            bb = b if rot in ("dense_at_b", "rht_block", "rht_pad") else b_iso
            for seed in range(args.n_seeds):
                r = np.random.default_rng(1000 + seed)
                if rot == "dense_at_b" or rot == "dense_iso":
                    Q = _make_dense_rotation_matrix(r, d)
                    Z = base @ Q
                    lev = lloyd_max_codebook(Z.reshape(-1), 2 ** bb)
                    recon = quantize_with_levels(Z, lev) @ Q.T
                elif rot == "rht_pad":
                    Z, signs, d2 = rht_pad_fwd(base, r)
                    lev = lloyd_max_codebook(Z.reshape(-1), 2 ** bb)
                    recon = rht_pad_inv(quantize_with_levels(Z, lev), signs, d)
                else:  # rht_block
                    Z, signs = rht_block_fwd(base, r, block=args.block)
                    lev = lloyd_max_codebook(Z.reshape(-1), 2 ** bb)
                    recon = rht_block_inv(quantize_with_levels(Z, lev), signs, block=args.block)
                mses.append(float(np.mean((base - recon) ** 2)))
                recalls.append(recall_at_k(query @ recon.T, true_top, TOP_K))
            bits = dict(dense_at_b=b, dense_iso=b_iso,
                        rht_pad=b * 128.0 / d, rht_block=b)[rot]
            out[f"{rot}_b{b}"] = dict(recall10_mean=float(np.mean(recalls)),
                                      recall10_std=float(np.std(recalls)),
                                      mse_per_coord=float(np.mean(mses)),
                                      bits_per_orig_coord=bits)
            print(f"{rot:>11} b={b} (bits/orig={bits:.2f}): recall@10={np.mean(recalls):.4f}+/-{np.std(recalls):.4f}  mse/coord={np.mean(mses):.3e}", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(dict(config=vars(args), results=out), f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--glove", default="data/glove.6B.100d.txt")
    ap.add_argument("--n_base", type=int, default=10000)
    ap.add_argument("--n_query", type=int, default=500)
    ap.add_argument("--b_list", type=str, default="2 3 4")
    ap.add_argument("--block", type=int, default=4)
    ap.add_argument("--n_seeds", type=int, default=3)
    ap.add_argument("--out", default="runs/ann_glove_v2.json")
    a = ap.parse_args()
    a.b_list = [int(x) for x in a.b_list.split()]
    run(a)
