#!/usr/bin/env python
"""Q_prod (TurboQuant inner-product) estimator experiment.

Implements Tier-3 #6: the ACTUAL TurboQuant_prod / QJL inner-product estimator,
rather than the two-sided sum(q1*q2) proxy.

Estimator (per input x on the unit sphere, query y):
  1) MSE stage: rotate x by Pi, scalar-quantize each rotated coordinate to the
     nearest centroid of the Beta-coordinate Lloyd-Max codebook at (b-1) bits,
     dequantize and un-rotate -> x_hat (biased MSE reconstruction).
  2) QJL stage: residual r = x - x_hat. Sample an independent Gaussian matrix
     S (d x d). Store sign(S r) (1 bit/coord) and ||r||.
     Estimate:  <y,x> ~= <y, x_hat> + sqrt(pi/2)/d * ||r|| * <y, S^T sign(S r)>.
  Total bits ~= (b-1) + 1 = b per coordinate.

For both rotations (dense Haar, Hadamard RHT Pi = D1 H D2 H D3), over n_seeds
seeds, reports bias / MSE / RMSE of the inner-product estimate, plus mean+-std
of ip_mse and ip_bias across seeds. Writes JSON with config + summary stats.

Helpers are imported from experiment.py (safe: it has a __main__ guard).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
from typing import Any, Dict, List, Tuple

import numpy as np

import experiment as E


# ---------------------------------------------------------------------------
# Rotations: forward + inverse (needed to un-rotate the dequantized vector).
# ---------------------------------------------------------------------------

class Rotation:
    """A sampled rotation with forward (rotate) and inverse (un-rotate)."""

    def __init__(self, kind: str, rng: np.random.Generator, d: int):
        self.kind = kind
        self.d = d
        if kind == "dense":
            # Haar via QR of Gaussian; forward is x @ Q, inverse is x @ Q.T.
            self.Q = E._make_dense_rotation_matrix(rng, d)
            self.signs = None
        elif kind == "hadamard":
            # Pi = D1 H D2 H D3, applied right-to-left (experiment.py convention):
            #   forward: x -> x*D3 -> H -> *D2 -> H -> *D1
            #   inverse: y -> y*D1 -> H -> *D2 -> H -> *D3
            # (H normalized is symmetric/orthonormal; D layers are +-1 diagonal.)
            self.Q = None
            self.signs = (
                E._sample_signs(rng, (d,), dtype=np.float64),  # d1
                E._sample_signs(rng, (d,), dtype=np.float64),  # d2
                E._sample_signs(rng, (d,), dtype=np.float64),  # d3
            )
        else:
            raise ValueError(f"Unknown rotation kind: {kind}")

    def forward(self, x: np.ndarray) -> np.ndarray:
        if self.kind == "dense":
            return x @ self.Q
        d1, d2, d3 = self.signs
        y = np.array(x, copy=True)
        y *= d3
        y = E.hadamard_apply(y)
        y *= d2
        y = E.hadamard_apply(y)
        y *= d1
        return y

    def inverse(self, y: np.ndarray) -> np.ndarray:
        if self.kind == "dense":
            return y @ self.Q.T
        d1, d2, d3 = self.signs
        x = np.array(y, copy=True)
        x *= d1
        x = E.hadamard_apply(x)
        x *= d2
        x = E.hadamard_apply(x)
        x *= d3
        return x


# ---------------------------------------------------------------------------
# Q_prod estimator.
# ---------------------------------------------------------------------------

def qprod_estimates(
    X: np.ndarray,
    Y: np.ndarray,
    rot: Rotation,
    levels: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Returns (q, n) matrix of Q_prod inner-product estimates <y, x>.

    X: (n, d) unit-sphere inputs. Y: (q, d) unit-sphere queries.
    levels: Lloyd-Max codebook centroids at (b-1) bits (2^(b-1) levels).
    """
    n, d = X.shape

    # --- MSE stage: rotate, scalar-quantize each coordinate, un-rotate. ---
    Z = rot.forward(X)                        # (n, d) rotated coords
    Zq = E.quantize_with_levels(Z, levels)    # dequantized rotated coords
    x_hat = rot.inverse(Zq)                   # (n, d) biased MSE reconstruction

    # --- QJL stage: 1-bit sketch of the residual. ---
    r = X - x_hat                             # (n, d)
    r_norm = np.linalg.norm(r, axis=1)        # (n,)
    S = rng.standard_normal(size=(d, d))      # independent Gaussian sketch
    signs = np.sign(r @ S.T)                  # (n, d) = sign(S r)^T per row
    signs[signs == 0.0] = 1.0

    # <y, S^T sign(S r)> = (S y)^T sign(S r) = (Y S^T) . signs
    Sy = Y @ S.T                              # (q, d)
    qjl = (Sy @ signs.T) * (math.sqrt(math.pi / 2.0) / d) * r_norm[None, :]

    return (Y @ x_hat.T) + qjl


# ---------------------------------------------------------------------------
# Experiment driver.
# ---------------------------------------------------------------------------

def run_seed(
    seed: int,
    d: int,
    b_list: List[int],
    n: int,
    q: int,
    rotations: List[str],
) -> Dict[Tuple[str, int], Dict[str, float]]:
    rng = np.random.default_rng(seed)

    # Shared data / codebook source across rotations (paired comparison).
    X = E.sample_unit_sphere(rng, n, d)
    Y = E.sample_unit_sphere(rng, q, d)
    true_ip = Y @ X.T                                        # (q, n)

    # Beta-coordinate Lloyd-Max samples (unit-sphere coordinate law).
    beta_samples = E.sample_unit_sphere(rng, 50000, d)[:, 0]

    out: Dict[Tuple[str, int], Dict[str, float]] = {}
    for b in b_list:
        levels = E.lloyd_max_codebook(beta_samples, n_levels=2 ** (b - 1))
        for rot_kind in rotations:
            rot = Rotation(rot_kind, rng, d)
            est = qprod_estimates(X, Y, rot, levels, rng)
            diff = est - true_ip
            mse = float(np.mean(diff * diff))
            out[(rot_kind, b)] = {
                "ip_bias": float(np.mean(diff)),
                "ip_mse": mse,
                "ip_rmse": float(math.sqrt(mse)),
            }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Q_prod (TurboQuant_prod/QJL) inner-product experiment")
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--b_list", type=str, default="2,3,4", help="Comma-separated bits per coordinate")
    p.add_argument("--n", type=int, default=2000, help="Number of input vectors x")
    p.add_argument("--q", type=int, default=500, help="Number of query vectors y")
    p.add_argument("--n_seeds", type=int, default=10)
    p.add_argument("--master_seed", type=int, default=0)
    p.add_argument("--out", type=str, default="runs/qprod_d256.json")
    args = p.parse_args()

    b_list = [int(s) for s in args.b_list.split(",") if s.strip()]
    rotations = ["dense", "hadamard"]

    # Per-seed results: {(rot, b): [per-seed metric dicts]}
    per_seed: Dict[Tuple[str, int], List[Dict[str, float]]] = {
        (rot, b): [] for rot in rotations for b in b_list
    }
    for i in range(args.n_seeds):
        res = run_seed(args.master_seed + i, args.d, b_list, args.n, args.q, rotations)
        for k, v in res.items():
            per_seed[k].append(v)
        print(f"seed {args.master_seed + i} done")

    summary: Dict[str, Any] = {}
    for (rot, b), runs in per_seed.items():
        biases = np.array([r["ip_bias"] for r in runs])
        mses = np.array([r["ip_mse"] for r in runs])
        summary[f"{rot}/b{b}"] = {
            "ip_bias_mean": float(biases.mean()),
            "ip_bias_std": float(biases.std(ddof=1)) if len(runs) > 1 else 0.0,
            "ip_mse_mean": float(mses.mean()),
            "ip_mse_std": float(mses.std(ddof=1)) if len(runs) > 1 else 0.0,
            "ip_rmse_mean": float(np.sqrt(mses).mean()),
            "per_seed": runs,
        }

    # ---- Table ----
    print("\n" + "=" * 78)
    print(f"Q_prod inner-product estimator | d={args.d} n={args.n} q={args.q} seeds={args.n_seeds}")
    print("=" * 78)
    header = f"{'rotation':<10} {'b':>3} {'bias (mean)':>14} {'bias (std)':>12} {'ip_mse mean':>14} {'ip_mse std':>13} {'rmse mean':>12}"
    print(header)
    print("-" * len(header))
    for rot in rotations:
        for b in b_list:
            s = summary[f"{rot}/b{b}"]
            print(
                f"{rot:<10} {b:>3d} {s['ip_bias_mean']:>14.3e} {s['ip_bias_std']:>12.3e} "
                f"{s['ip_mse_mean']:>14.3e} {s['ip_mse_std']:>13.3e} {s['ip_rmse_mean']:>12.3e}"
            )
    print("=" * 78)

    payload = {
        "timestamp": _dt.datetime.now(tz=_dt.timezone.utc).isoformat(),
        "config": {
            "d": args.d,
            "b_list": b_list,
            "n": args.n,
            "q": args.q,
            "n_seeds": args.n_seeds,
            "master_seed": args.master_seed,
            "rotations": rotations,
            "mse_stage_bits": "b-1",
            "qjl_bits": 1,
            "total_bits": "b",
        },
        "summary": summary,
    }
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved JSON -> {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
