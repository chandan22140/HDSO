#!/usr/bin/env python
"""Structured-input ablation and adversarial input-family study.

Implements Tier-2 #3 and #5: a proper science study of how the D3 sign-flip
layer affects quantization MSE on structured (fixed) inputs, compared to a
beta (Lloyd-Max on unit-sphere coordinate law) codebook.

We compare three rotations:
  - dense                     (Haar QR baseline)
  - hadamard_d1hd2hd3         (D1 H D2 H D3, ours)
  - hadamard_d1hd2h           (D1 H D2 H, no D3)

Input families (each a fixed unit vector, or per-seed fixed draw):
  - k_sparse        : first k coords = 1, normalized (k in grid)
  - power_law       : x_i ∝ i^{-alpha}, normalized (alpha knob)
  - hadamard_basis  : x = H e_j for a chosen column j (Walsh/±1 pattern)
  - block           : contiguous block of k ones, rest 0, normalized

For each (variant, family, d, b, knob) we average the per-coordinate MSE over
n_rot independent rotation draws, and repeat across n_seeds seeds; we report
mean±std of the per-seed mean MSE.

Run:
  python structured_inputs_study.py --d_list "64 256" --b_list "2 3" \
      --n_rot 200 --n_seeds 5 --out runs/structured_study.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import platform
import time
from typing import Any, Dict, List, Optional

import numpy as np

from experiment import (
    lloyd_max_codebook,
    quantize_with_levels,
    sample_unit_sphere,
    _apply_hadamard_variant,
    _make_dense_rotation_matrix,
    _make_fixed_input_vector,
)

ROTATION_VARIANTS = ["dense", "hadamard_d1hd2hd3", "hadamard_d1hd2h"]

# Short labels for compact tables.
VARIANT_LABEL = {
    "dense": "dense",
    "hadamard_d1hd2hd3": "D1HD2HD3",
    "hadamard_d1hd2h": "D1HD2H(noD3)",
}


# ---------------------------------------------------------------------------
# Input families
# ---------------------------------------------------------------------------


def default_knobs(d: int) -> Dict[str, List[Any]]:
    """Per-family knob values that depend on d."""
    k_grid = sorted({max(1, d // 16), max(1, d // 4)})  # e.g. d=64 -> {4,16}, d=256 -> {16,64}
    return {
        "k_sparse": [None],  # populated from CLI
        "power_law": [0.0, 0.5, 1.0, 2.0],
        "hadamard_basis": [2],  # a non-sparse Walsh column (j=2 -> ±1/√d pattern)
        "block": k_grid,
    }


def make_input_vector(
    family: str,
    d: int,
    knob: Any,
    seed: int,
    block_start: int = 0,
) -> np.ndarray:
    """Return a fixed unit vector for the given family/knob."""
    rng = np.random.default_rng(seed)
    if family == "k_sparse":
        x = _make_fixed_input_vector("k_sparse", d, int(knob), rng)
    elif family == "power_law":
        alpha = float(knob)
        i = np.arange(1, d + 1, dtype=np.float64)
        x = np.power(i, -alpha)
        x /= np.linalg.norm(x)
    elif family == "hadamard_basis":
        j = int(knob) % d
        e = np.zeros(d, dtype=np.float64)
        e[j] = 1.0
        # Orthonormal (normalized) Hadamard column.
        from experiment import hadamard_apply

        x = hadamard_apply(e.reshape(1, -1)).reshape(-1)
    elif family == "block":
        k = max(1, min(d, int(knob)))
        x = np.zeros(d, dtype=np.float64)
        start = block_start % max(1, d - k + 1)
        x[start : start + k] = 1.0
        x /= np.linalg.norm(x)
    else:
        raise ValueError(f"Unknown family: {family}")
    norm = float(np.linalg.norm(x))
    if norm <= 0:
        raise ValueError(f"Degenerate zero input for family={family}, knob={knob}")
    return (x / norm).astype(np.float64)


# ---------------------------------------------------------------------------
# Core estimator
# ---------------------------------------------------------------------------


def beta_codebook_levels(d: int, b: int, n_calib: int = 20000, seed: int = 0) -> np.ndarray:
    """Beta coordinate Lloyd-Max codebook built once from unit-sphere samples."""
    xs = sample_unit_sphere(np.random.default_rng(seed), max(n_calib, 5000), d)
    beta_samples = xs[:, 0].astype(np.float64, copy=False)
    return lloyd_max_codebook(beta_samples, n_levels=2 ** b)


def rotation_mse(
    variant: str,
    x: np.ndarray,
    levels: np.ndarray,
    n_rot: int,
    seed: int,
) -> float:
    """Average per-coordinate quantization MSE over n_rot independent rotations of x."""
    d = int(x.size)
    rng = np.random.default_rng(seed)
    errs = np.empty(n_rot, dtype=np.float64)
    x_row = x.reshape(1, -1)
    if variant == "dense":
        # The per-coordinate law of x@Q for fixed unit x and Haar Q is identical to
        # that of a fresh uniform unit-sphere draw (orthogonal invariance). Sampling
        # sphere draws directly is exact and avoids the O(d^3) QR per rotation.
        y_all = sample_unit_sphere(rng, n_rot, d)
        q_all = quantize_with_levels(y_all, levels)
        errs = np.mean((y_all - q_all) ** 2, axis=1)
        return float(np.mean(errs))
    for r in range(n_rot):
        if variant == "dense":  # unreachable, kept for clarity
            q = _make_dense_rotation_matrix(rng, d)
            y = x_row @ q
        else:
            # per-sample fresh signs per draw.
            y = _apply_hadamard_variant(
                x_row,
                variant=variant,
                rng=rng,
                per_sample_random_rotation=True,
                nonpower2_mode="block",
                block_size=256,
            )
        q = quantize_with_levels(y, levels)
        errs[r] = float(np.mean((y - q) ** 2))
    return float(np.mean(errs))


def run_study(config: "StudyConfig") -> Dict[str, Any]:
    t_start = time.perf_counter()
    records: List[Dict[str, Any]] = []

    for d in config.d_list:
        for b in config.b_list:
            levels = beta_codebook_levels(d, b, n_calib=config.n_calib_beta, seed=config.seed_base)
            knobs_by_family = default_knobs(d)
            knobs_by_family["k_sparse"] = list(config.k_list)

            for family, knobs in knobs_by_family.items():
                for knob in knobs:
                    for seed_i in range(config.n_seeds):
                        seed = config.seed_base + 1009 * seed_i
                        # Per-seed fixed draw of the input vector. For block, shift
                        # the block start per seed so it's not anchored at index 0.
                        x = make_input_vector(
                            family,
                            d,
                            knob,
                            seed=seed,
                            block_start=(seed_i * 7) % max(1, d),
                        )
                        for variant in ROTATION_VARIANTS:
                            mse = rotation_mse(variant, x, levels, config.n_rot, seed=seed + 17)
                            records.append(
                                {
                                    "variant": variant,
                                    "family": family,
                                    "d": d,
                                    "b": b,
                                    "knob": knob,
                                    "seed": seed,
                                    "mse_per_coord": mse,
                                }
                            )
                            print(
                                f"family={family:15s} knob={knob!s:6s} d={d:4d} b={b} "
                                f"seed={seed_i} {VARIANT_LABEL[variant]:12s} mse={mse:.6e}",
                                flush=True,
                            )

    summary = summarize(records)
    elapsed = time.perf_counter() - t_start

    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": dataclasses.asdict(config),
        "snapshot": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "elapsed_sec": elapsed,
        "records": records,
        "summary": summary,
    }


def summarize(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate records across seeds -> mean±std per (variant,family,d,b,knob)."""
    groups: Dict[tuple, List[float]] = {}
    for r in records:
        key = (r["variant"], r["family"], r["d"], r["b"], str(r["knob"]))
        groups.setdefault(key, []).append(float(r["mse_per_coord"]))

    out: List[Dict[str, Any]] = []
    for (variant, family, d, b, knob), vals in sorted(
        groups.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][3], _knob_sort(kv[0][4]), kv[0][0])
    ):
        arr = np.asarray(vals, dtype=np.float64)
        out.append(
            {
                "variant": variant,
                "family": family,
                "d": d,
                "b": b,
                "knob": knob,
                "n_seeds": int(arr.size),
                "mse_mean": float(np.mean(arr)),
                "mse_std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
                "mse_min": float(np.min(arr)),
                "mse_max": float(np.max(arr)),
            }
        )
    return out


def _knob_sort(knob: str) -> float:
    try:
        return float(knob)
    except (TypeError, ValueError):
        return float("inf")


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _get(summary: List[Dict[str, Any]], variant: str, family: str, d: int, b: int, knob: Any) -> Optional[Dict[str, Any]]:
    k = str(knob)
    for row in summary:
        if (
            row["variant"] == variant
            and row["family"] == family
            and row["d"] == d
            and row["b"] == b
            and row["knob"] == k
        ):
            return row
    return None


def print_family_table(
    summary: List[Dict[str, Any]],
    family: str,
    d: int,
    b: int,
    knobs: List[Any],
) -> None:
    print(f"\n--- family={family} | d={d} | b={b} ---")
    header = "knob".ljust(8) + "".join(VARIANT_LABEL[v].rjust(20) for v in ROTATION_VARIANTS) + "  (ours - noD3)".rjust(18)
    print(header)
    print("-" * len(header))
    for knob in knobs:
        cells = []
        ours = None
        nod3 = None
        for v in ROTATION_VARIANTS:
            row = _get(summary, v, family, d, b, knob)
            if row is None:
                cells.append("n/a".rjust(20))
                continue
            cells.append(f"{row['mse_mean']:.4e}±{row['mse_std']:.1e}".rjust(20))
            if v == "hadamard_d1hd2hd3":
                ours = row["mse_mean"]
            if v == "hadamard_d1hd2h":
                nod3 = row["mse_mean"]
        gap = "" if (ours is None or nod3 is None) else f"{nod3 - ours:+.3e}"
        print(str(knob).ljust(8) + "".join(cells) + gap.rjust(18))


def print_report(summary: List[Dict[str, Any]], config: "StudyConfig") -> None:
    for d in config.d_list:
        for b in config.b_list:
            # (1) k-sparse table
            print_family_table(summary, "k_sparse", d, b, [str(k) for k in config.k_list])

    # (2) power_law sweep detailed at first (d=64, b=2) if present
    d0 = 64 if 64 in config.d_list else config.d_list[0]
    b0 = 2 if 2 in config.b_list else config.b_list[0]
    print_family_table(summary, "power_law", d0, b0, ["0.0", "0.5", "1.0", "2.0"])

    # (3) hadamard_basis and block at (d0, b0)
    print_family_table(summary, "hadamard_basis", d0, b0, ["2"])
    k_block = default_knobs(d0)["block"]
    print_family_table(summary, "block", d0, b0, [str(k) for k in k_block])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class StudyConfig:
    out: str
    d_list: List[int]
    b_list: List[int]
    k_list: List[int]
    n_rot: int
    n_seeds: int
    n_calib_beta: int
    seed_base: int


def parse_args() -> StudyConfig:
    p = argparse.ArgumentParser(description="Structured-input ablation / adversarial input-family study")
    p.add_argument("--d_list", type=str, default="64 256", help="Space-separated dimensions")
    p.add_argument("--b_list", type=str, default="2 3", help="Space-separated bit budgets")
    p.add_argument("--k_list", type=str, default="4 16", help="Space-separated k values for k_sparse")
    p.add_argument("--n_rot", type=int, default=200, help="Independent rotation draws per cell")
    p.add_argument("--n_seeds", type=int, default=5, help="Number of seeds")
    p.add_argument("--n_calib_beta", type=int, default=20000, help="Samples to build beta codebook")
    p.add_argument("--seed_base", type=int, default=0, help="Base seed")
    p.add_argument("--out", type=str, required=True, help="Output JSON path")
    args = p.parse_args()

    return StudyConfig(
        out=args.out,
        d_list=[int(v) for v in args.d_list.split()],
        b_list=[int(v) for v in args.b_list.split()],
        k_list=[int(v) for v in args.k_list.split()],
        n_rot=int(args.n_rot),
        n_seeds=int(args.n_seeds),
        n_calib_beta=int(args.n_calib_beta),
        seed_base=int(args.seed_base),
    )


def main() -> None:
    config = parse_args()
    print("=" * 70)
    print("Structured-input / adversarial-family study: D3 ablation")
    print(f"d={config.d_list} b={config.b_list} k={config.k_list} n_rot={config.n_rot} n_seeds={config.n_seeds}")
    print("=" * 70)

    results = run_study(config)

    os.makedirs(os.path.dirname(os.path.abspath(config.out)) or ".", exist_ok=True)
    with open(config.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print_report(results["summary"], config)
    print(f"\nSaved JSON -> {os.path.abspath(config.out)}")
    print(f"Elapsed: {results['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
