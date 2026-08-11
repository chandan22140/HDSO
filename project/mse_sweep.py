#!/usr/bin/env python
"""Multi-seed random-sphere MSE sweep with confidence intervals (Tier-2 #4).

Compares per-coordinate MSE of dense (Haar/QR) rotation vs
hadamard_d1hd2hd3, using a Beta-coordinate Lloyd-Max codebook built from
unit-sphere samples at each (d, b).

Theory notes:
- On random-sphere inputs, dense-rotated coordinates are exchangeable
  (a random rotation applied to a uniform sphere point is uniform on the
  sphere). We may reuse a single dense draw per (seed, d) and still use
  n_seeds distinct (input, rotation) pairs for the across-seed CI.
- For hadamard_d1hd2hd3 we use per-sample random signs so the coordinate
  law is the RHT law, matching the paper's theory.

Outputs:
  * printed summary table (mean MSE / std / relative gap % with 95% CI %)
  * JSON at --out
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import platform
import sys
from typing import Any, Dict, List

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS_DIR)

from experiment import (  # noqa: E402
    _apply_hadamard_variant,
    _make_dense_rotation_matrix,
    lloyd_max_codebook,
    quantize_with_levels,
    sample_unit_sphere,
)

ROTATIONS = ["dense", "hadamard_d1hd2hd3"]


def parse_args():
    p = argparse.ArgumentParser(description="Multi-seed random-sphere MSE sweep with CIs")
    p.add_argument("--d_list", type=str, default="64,128,256,1024", help="Comma-separated d values")
    p.add_argument("--b_list", type=str, default="2,3,4", help="Comma-separated bits per coordinate")
    p.add_argument("--rotations", type=str, default="dense,hadamard_d1hd2hd3", help="Comma-separated rotation names")
    p.add_argument("--n_test", type=int, default=5000, help="Test vectors per seed")
    p.add_argument("--n_seeds", type=int, default=20, help="Number of independent seeds")
    p.add_argument("--n_calib", type=int, default=200000, help="Unit-sphere samples for the beta codebook")
    p.add_argument("--codebook_seed", type=int, default=2024000, help="RNG seed offset for codebook construction")
    p.add_argument("--batch_size", type=int, default=1024, help="Batch size for rotation application")
    p.add_argument("--out", type=str, default="", help="Output JSON path (empty = no save)")
    return p.parse_args()


def _rotate_batch(
    x: np.ndarray,
    rotation: str,
    rng: np.random.Generator,
    dense_q: np.ndarray | None,
) -> np.ndarray:
    if rotation == "dense":
        assert dense_q is not None
        return x @ dense_q
    # Fresh per-sample signs -> RHT coordinate law, matching theory.
    return _apply_hadamard_variant(
        x,
        variant=rotation,
        rng=rng,
        per_sample_random_rotation=True,
        nonpower2_mode="block",
        block_size=256,
    )


def main() -> None:
    args = parse_args()
    d_list = [int(s) for s in args.d_list.split(",") if s.strip()]
    b_list = [int(s) for s in args.b_list.split(",") if s.strip()]
    rotations = [s.strip() for s in args.rotations.split(",") if s.strip()]
    n_test = int(args.n_test)
    n_seeds = int(args.n_seeds)

    print(f"d_list={d_list}  b_list={b_list}  n_test={n_test}  n_seeds={n_seeds}  rotations={rotations}")

    # Per-(d,b) beta-coordinate Lloyd-Max codebooks (fixed across seeds/analyses).
    codebooks: Dict[tuple, np.ndarray] = {}
    for d in d_list:
        rng_cb = np.random.default_rng(args.codebook_seed + d)
        xs = sample_unit_sphere(rng_cb, args.n_calib, d)
        for b in b_list:
            codebooks[(d, b)] = lloyd_max_codebook(xs[:, 0].astype(np.float64), n_levels=2**b)
    print(f"Built {len(codebooks)} beta codebooks (n_calib={args.n_calib} per d)")

    # mse_seed[seed][rotation][d][b] = per-coordinate MSE
    mse_seed: List[Dict[str, List[float]]] = []

    for seed in range(n_seeds):
        seed_rec: Dict[str, List[float]] = {}
        for rotation in rotations:
            seed_rec[rotation] = []
        print(f"\n[seed {seed + 1}/{n_seeds}]")
        for k, d in enumerate(d_list):
            rng = np.random.default_rng(2024 + 1234 * seed + 7 * k)
            x = sample_unit_sphere(rng, n_test, d)
            dense_q = _make_dense_rotation_matrix(rng, d) if "dense" in rotations else None

            for rotation in rotations:
                rng_rot = np.random.default_rng(777 + seed)  # fresh per-sample signs, reproducible per (seed,d)
                y = np.empty_like(x)
                for start in range(0, n_test, args.batch_size):
                    end = min(n_test, start + args.batch_size)
                    y[start:end] = _rotate_batch(x[start:end], rotation, rng_rot, dense_q)
                for b in b_list:
                    qy = quantize_with_levels(y, codebooks[(d, b)])
                    err = y - qy
                    mse = float(np.mean(err * err))
                    seed_rec[rotation].append(mse)
            print(f"  d={d}: " + "  ".join(f"{rot} done" for rot in rotations))
        mse_seed.append(seed_rec)

    # Aggregate across seeds. cell[level] = list over (rotation, d, b) in the
    # order d fastest within rotation.
    cells: List[tuple] = [(r, d, b) for r in rotations for d in d_list for b in b_list]
    mean_mat = np.zeros((len(rotations), len(d_list), len(b_list)))
    std_mat = np.zeros((len(rotations), len(d_list), len(b_list)))
    per_seed_mat = np.zeros((n_seeds, len(rotations), len(d_list), len(b_list)))
    for s, rec in enumerate(mse_seed):
        for i, r in enumerate(rotations):
            v = np.asarray(rec[r], dtype=np.float64).reshape(len(d_list), len(b_list))
            per_seed_mat[s, i] = v
    for i in range(len(rotations)):
        mean_mat[i] = per_seed_mat[:, i].mean(axis=0)
        std_mat[i] = per_seed_mat[:, i].std(axis=0, ddof=1 if n_seeds > 1 else 0)

    # Relative gap (hadamard - dense)/dense per seed, if both present.
    gap_available = "dense" in rotations and "hadamard_d1hd2hd3" in rotations
    i_dense = rotations.index("dense") if "dense" in rotations else None
    i_had = rotations.index("hadamard_d1hd2hd3") if "hadamard_d1hd2hd3" in rotations else None
    gap_mean = np.zeros((len(d_list), len(b_list))) if gap_available else None
    gap_ci95 = np.zeros((len(d_list), len(b_list))) if gap_available else None
    gap_all: List[float] = []
    if gap_available:
        den = per_seed_mat[:, i_dense]
        num = per_seed_mat[:, i_had] - per_seed_mat[:, i_dense]
        gap_seed = num / np.maximum(den, 1e-300)  # (n_seeds, d, b)
        gap_mean = gap_seed.mean(axis=0)
        gap_std = gap_seed.std(axis=0, ddof=1 if n_seeds > 1 else 0)
        gap_ci95 = (1.959963984540054 * gap_std / math.sqrt(n_seeds)) if n_seeds > 1 else np.zeros_like(gap_std)
        gap_all = gap_seed.reshape(-1).tolist()

    # ---- Print table ----
    header = f"{'d':>5} {'b':>3} | " + " | ".join(f"{r:>23}" for r in rotations)
    if gap_available:
        header += f" | {'rel gap mean%':>14} {'95% CI%':>18}"
    print("\n" + "=" * len(header))
    print("Per-coordinate MSE (mean +/- std across seeds" + (", rel gap (hadamard-dense)/dense)" if gap_available else ")"))
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for di, d in enumerate(d_list):
        for bi, b in enumerate(b_list):
            cols = []
            for i, r in enumerate(rotations):
                cols.append(f"{mean_mat[i, di, bi]:1.4e} +/- {std_mat[i, di, bi]:1.1e}")
            line = f"{d:>5} {b:>3} | " + " | ".join(cols)
            if gap_available:
                line += f" | {100.0 * gap_mean[di, bi]:>13.3f}% | +/- {100.0 * gap_ci95[di, bi]:>5.2f}%"
            print(line)
        print("-" * len(header))

    if gap_available:
        overall_mean = float(np.mean(gap_all))
        overall_std = float(np.std(gap_all, ddof=1)) if len(gap_all) > 1 else 0.0
        overall_ci = 1.959963984540054 * overall_std / math.sqrt(len(gap_all)) if len(gap_all) > 1 else 0.0
        worst = max((float(v), d_list[k // len(b_list)], b_list[k % len(b_list)]) for k, v in enumerate(gap_mean.reshape(-1)))
        print(f"\nOverall relative gap (hadamard vs dense): mean = {100.0 * overall_mean:.3f}% +/- {100.0 * overall_ci:.3f}% (95% CI), n={len(gap_all)} seed-cells")
        print(f"Worst-case mean relative gap: {100.0 * worst[0]:.3f}% at (d={worst[1]}, b={worst[2]})")

    # ---- JSON ----
    out: Dict[str, Any] = {
        "timestamp": _dt.datetime.now(tz=_dt.timezone.utc).isoformat(),
        "config": {
            "d_list": d_list,
            "b_list": b_list,
            "rotations": rotations,
            "n_test": n_test,
            "n_seeds": n_seeds,
            "n_calib": args.n_calib,
            "codebook_seed": args.codebook_seed,
            "batch_size": args.batch_size,
        },
        "snapshot": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "codebooks": {f"d{d}_b{b}": codebooks[(d, b)].tolist() for (d, b) in sorted(codebooks)},
        "cells": [
            {
                "rotation": r,
                "d": d,
                "b": b,
                "mse_mean": float(mean_mat[rotations.index(r), d_list.index(d), b_list.index(b)]),
                "mse_std": float(std_mat[rotations.index(r), d_list.index(d), b_list.index(b)]),
                "mse_per_seed": [float(per_seed_mat[s, rotations.index(r), d_list.index(d), b_list.index(b)]) for s in range(n_seeds)],
            }
            for (r, d, b) in cells
        ],
    }
    if gap_available:
        out["relative_gap"] = {
            "definition": "(mse_hadamard_d1hd2hd3 - mse_dense) / mse_dense, per seed",
            "cells": [
                {
                    "d": d,
                    "b": b,
                    "mean": float(gap_mean[d_list.index(d), b_list.index(b)]),
                    "ci95": float(gap_ci95[d_list.index(d), b_list.index(b)]),
                }
                for d in d_list
                for b in b_list
            ],
            "overall": {
                "mean": overall_mean,
                "ci95": overall_ci,
                "n": len(gap_all),
                "worst_mean": worst[0],
                "worst_d": worst[1],
                "worst_b": worst[2],
            },
        }

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved JSON -> {os.path.abspath(args.out)}")
    else:
        print("\n(--out empty; JSON not saved)")


if __name__ == "__main__":
    main()
