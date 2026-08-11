#!/usr/bin/env python
"""HadamardQuant experiment runner.

This script is designed to produce reproducible, paper-ready quantitative results
for structured random rotations + scalar quantization.

Run structure (per the experiment-code skill):
  python experiment.py --out_dir=run_1 ...
  python experiment.py --out_dir=run_2 ...

Each run writes:
  <out_dir>/final_info.json
and appends a short summary line to notes.txt (next to this file).

Recommended run plan (minimal but meaningful):
  1) Random inputs (baseline): sweep d in {64,128,256,512,1024}, b in {2,3,4}
     Compare: dense vs hadamard_d1hd2hd3 vs hadamard_d1hd2h (no D3)

  2) Worst-case input stress test (motivates D3): input_mode=e1
     Same sweep; rotation randomness is sampled per sample.

  3) Transfer-stability test: codebook_mode=both on input_mode=e1 and random_sphere
     Compare distortion using (a) beta codebook vs (b) empirical Lloyd-Max codebook.

Notes:
- Dense (Haar/QR) rotations can be expensive for large d; you can pass --skip_dense.
- For non-power-of-2 d, use --nonpower2_mode=block with a power-of-2 block_size.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import hashlib
import json
import math
import os
import platform
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _sha256_of_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _next_power_of_two(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _sample_signs(rng: np.random.Generator, shape: Tuple[int, ...], dtype=np.float64) -> np.ndarray:
    # Generates ±1 with equal probability.
    # int8 is useful for memory, but we usually multiply float arrays, so float64 by default.
    signs = rng.integers(0, 2, size=shape, endpoint=False, dtype=np.int8)
    signs = signs * 2 - 1
    return signs.astype(dtype, copy=False)


def sample_unit_sphere(rng: np.random.Generator, n: int, d: int, dtype=np.float64) -> np.ndarray:
    g = rng.standard_normal(size=(n, d)).astype(dtype, copy=False)
    norms = np.linalg.norm(g, axis=1, keepdims=True)
    norms = np.maximum(norms, np.finfo(dtype).tiny)
    return g / norms


def fwht_inplace(x: np.ndarray) -> np.ndarray:
    """In-place unnormalized Walsh–Hadamard transform along last dimension.

    Supports 2D arrays of shape (n, d) and requires d be power-of-two.
    Returns the same array reference for convenience.
    """
    if x.ndim != 2:
        raise ValueError(f"fwht_inplace expects 2D array, got shape={x.shape}")
    n, d = x.shape
    if not _is_power_of_two(d):
        raise ValueError(f"Hadamard size must be power-of-two, got d={d}")

    h = 1
    while h < d:
        step = h * 2
        x_view = x.reshape(-1, step)
        a = x_view[:, :h]
        b = x_view[:, h:step]
        tmp = a.copy()
        a[:] = tmp + b
        b[:] = tmp - b
        h = step
    return x


def hadamard_apply(x: np.ndarray) -> np.ndarray:
    """Applies normalized Hadamard transform H_d (orthonormal) to each row."""
    y = np.array(x, copy=True)
    fwht_inplace(y)
    y /= math.sqrt(y.shape[1])
    return y


def hadamard_apply_blocks(x: np.ndarray, block_size: int) -> np.ndarray:
    """Applies block-diagonal normalized Hadamard with given block size."""
    if block_size <= 0 or not _is_power_of_two(block_size):
        raise ValueError(f"block_size must be power-of-two, got {block_size}")
    n, d = x.shape
    if d % block_size != 0:
        raise ValueError(f"d={d} must be divisible by block_size={block_size} for block mode")

    y = np.array(x, copy=True)
    for start in range(0, d, block_size):
        block = y[:, start : start + block_size]
        fwht_inplace(block)
        block /= math.sqrt(block_size)
    return y


def hadamard_apply_pad_truncate(x: np.ndarray, target_size: int) -> np.ndarray:
    """Pads x with zeros to target_size, applies full Hadamard, then truncates back."""
    n, d = x.shape
    if target_size < d:
        raise ValueError("target_size must be >= d")
    if not _is_power_of_two(target_size):
        raise ValueError("target_size must be power-of-two")

    y = np.zeros((n, target_size), dtype=x.dtype)
    y[:, :d] = x
    fwht_inplace(y)
    y /= math.sqrt(target_size)
    return y[:, :d]


def normal_cdf_approx(z: np.ndarray) -> np.ndarray:
    """Fast vectorized approximation to Phi(z) (standard normal CDF).

    Uses a classic rational approximation (Abramowitz & Stegun style) that is
    accurate to ~1e-7 in the tails for typical ranges.
    """
    z = np.asarray(z, dtype=np.float64)
    x = np.abs(z)
    t = 1.0 / (1.0 + 0.2316419 * x)
    poly = t * (
        0.319381530
        + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))
    )
    pdf = np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    cdf_pos = 1.0 - pdf * poly
    return np.where(z < 0.0, 1.0 - cdf_pos, cdf_pos)


def ks_stat_1samp_vs_normal(z: np.ndarray) -> float:
    z = np.asarray(z, dtype=np.float64)
    if z.size == 0:
        return float("nan")
    z_sorted = np.sort(z)
    n = z_sorted.size
    emp_cdf = (np.arange(1, n + 1, dtype=np.float64)) / float(n)
    phi = normal_cdf_approx(z_sorted)
    return float(np.max(np.abs(emp_cdf - phi)))


def ks_stat_2samp(x: np.ndarray, y: np.ndarray) -> float:
    """Two-sample KS statistic (no p-value)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size == 0 or y.size == 0:
        return float("nan")

    x_sorted = np.sort(x)
    y_sorted = np.sort(y)
    n = x_sorted.size
    m = y_sorted.size

    i = 0
    j = 0
    cdf_x = 0.0
    cdf_y = 0.0
    d_max = 0.0

    while i < n and j < m:
        if x_sorted[i] <= y_sorted[j]:
            i += 1
            cdf_x = i / n
        else:
            j += 1
            cdf_y = j / m
        d_max = max(d_max, abs(cdf_x - cdf_y))

    # remaining tail
    while i < n:
        i += 1
        cdf_x = i / n
        d_max = max(d_max, abs(cdf_x - cdf_y))

    while j < m:
        j += 1
        cdf_y = j / m
        d_max = max(d_max, abs(cdf_x - cdf_y))

    return float(d_max)


def lloyd_max_codebook(samples: np.ndarray, n_levels: int, n_iters: int = 60, tol: float = 1e-10) -> np.ndarray:
    """1D Lloyd–Max quantizer levels optimized for MSE.

    Uses samples only (distribution-free), and returns sorted levels.
    """
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1:
        x = x.reshape(-1)
    if x.size < max(1000, 50 * n_levels):
        raise ValueError(f"Not enough samples for Lloyd-Max: got {x.size}, need at least ~{50*n_levels}")

    # Initialize levels from quantiles (robust to tails).
    qs = (np.arange(n_levels, dtype=np.float64) + 0.5) / float(n_levels)
    levels = np.quantile(x, qs)
    levels = np.sort(levels)

    for _ in range(n_iters):
        boundaries = 0.5 * (levels[:-1] + levels[1:])
        idx = np.searchsorted(boundaries, x, side="right")
        new_levels = levels.copy()

        for k in range(n_levels):
            mask = idx == k
            if np.any(mask):
                new_levels[k] = float(np.mean(x[mask]))

        new_levels = np.sort(new_levels)
        delta = float(np.max(np.abs(new_levels - levels)))
        levels = new_levels
        if delta < tol:
            break

    return levels


def quantize_with_levels(y: np.ndarray, levels: np.ndarray) -> np.ndarray:
    levels = np.asarray(levels, dtype=np.float64)
    boundaries = 0.5 * (levels[:-1] + levels[1:])
    idx = np.searchsorted(boundaries, y, side="right")
    return levels[idx]


@dataclasses.dataclass
class RunConfig:
    out_dir: str
    d: int
    b: int
    n_calib: int
    n_test: int
    seed: int
    rotation_variants: List[str]
    input_mode: str
    k_sparse: int
    codebook_mode: str
    nonpower2_mode: str
    block_size: int
    batch_size: int
    n_coords_ks: int
    max_cov_d: int
    n_cov_pairs: int
    compute_dependence_metrics: bool
    compute_ip_metrics: bool
    ip_pairs: int


def _make_fixed_input_vector(mode: str, d: int, k_sparse: int, rng: np.random.Generator) -> np.ndarray:
    if mode == "e1":
        x = np.zeros(d, dtype=np.float64)
        x[0] = 1.0
        return x

    if mode == "k_sparse":
        k = int(k_sparse)
        k = max(1, min(d, k))
        x = np.zeros(d, dtype=np.float64)
        idx = np.arange(k)
        x[idx] = 1.0
        x /= np.linalg.norm(x)
        return x

    if mode == "sign_spikes":
        # Few large coordinates, rest small (then normalize).
        x = rng.standard_normal(size=d).astype(np.float64)
        x *= 0.05
        k = max(1, min(d, k_sparse))
        spike_idx = rng.choice(d, size=k, replace=False)
        x[spike_idx] = rng.choice([-1.0, 1.0], size=k) * 1.0
        x /= np.linalg.norm(x)
        return x

    raise ValueError(f"Unknown fixed input_mode: {mode}")


def _apply_hadamard_variant(
    x: np.ndarray,
    variant: str,
    rng: np.random.Generator,
    per_sample_random_rotation: bool,
    nonpower2_mode: str,
    block_size: int,
) -> np.ndarray:
    """Apply a Hadamard-based rotation variant to x (shape (n,d)).

    per_sample_random_rotation controls whether diagonal signs are re-sampled per row.
    """
    n, d = x.shape

    def apply_H(z: np.ndarray) -> np.ndarray:
        if _is_power_of_two(d):
            return hadamard_apply(z)
        if nonpower2_mode == "block":
            return hadamard_apply_blocks(z, block_size=block_size)
        if nonpower2_mode == "pad":
            return hadamard_apply_pad_truncate(z, target_size=_next_power_of_two(d))
        raise ValueError(
            f"Hadamard requires power-of-two d or --nonpower2_mode in {{block,pad}} (got d={d}, mode={nonpower2_mode})"
        )

    # Decide which sign layers appear.
    needs_d1 = variant in {"hadamard_d1hd2h", "hadamard_d1hd2hd3", "hadamard_d1hd2hd3h"}
    needs_d2 = variant in {"hadamard_d1hd2h", "hadamard_d1hd2hd3", "hadamard_d1hd2hd3h"}
    needs_d3 = variant in {"hadamard_d1hd2hd3", "hadamard_d1hd2hd3h"}
    n_hadamards = {
        "hadamard_dh": 1,
        "hadamard_d1hd2h": 2,
        "hadamard_d1hd2hd3": 2,
        "hadamard_d1hd2hd3h": 3,
    }.get(variant)

    if n_hadamards is None:
        raise ValueError(f"Unknown hadamard variant: {variant}")

    # Sample signs either per run or per sample.
    if per_sample_random_rotation:
        d1 = _sample_signs(rng, (n, d), dtype=np.float64) if needs_d1 else None
        d2 = _sample_signs(rng, (n, d), dtype=np.float64) if needs_d2 else None
        d3 = _sample_signs(rng, (n, d), dtype=np.float64) if needs_d3 else None
    else:
        d1 = _sample_signs(rng, (d,), dtype=np.float64) if needs_d1 else None
        d2 = _sample_signs(rng, (d,), dtype=np.float64) if needs_d2 else None
        d3 = _sample_signs(rng, (d,), dtype=np.float64) if needs_d3 else None

    y = np.array(x, copy=True)

    # Convention:
    #   Π = D1 H D2 H D3  (when present)
    # apply right-to-left on vectors (rows): x -> xD3 -> H -> ... -> D1.
    if n_hadamards == 1:
        # "DH": apply D then H
        d0 = d3 if d3 is not None else _sample_signs(rng, (n, d), dtype=np.float64) if per_sample_random_rotation else _sample_signs(rng, (d,), dtype=np.float64)
        y *= d0
        y = apply_H(y)
        return y

    # Two or three Hadamards.
    if needs_d3:
        y *= d3

    y = apply_H(y)

    if needs_d2:
        y *= d2

    y = apply_H(y)

    if n_hadamards == 3:
        # The third sign layer is d3 in our naming; add another fresh diagonal between H and H.
        d_mid = _sample_signs(rng, (n, d), dtype=np.float64) if per_sample_random_rotation else _sample_signs(rng, (d,), dtype=np.float64)
        y *= d_mid
        y = apply_H(y)

    if needs_d1:
        y *= d1

    return y


def _make_dense_rotation_matrix(rng: np.random.Generator, d: int) -> np.ndarray:
    a = rng.standard_normal(size=(d, d)).astype(np.float64)
    q, r = np.linalg.qr(a)
    # Fix sign ambiguity to make it deterministic for a fixed seed.
    diag = np.sign(np.diag(r))
    diag[diag == 0.0] = 1.0
    q = q * diag
    return q


def _rotation_apply(
    x: np.ndarray,
    variant: str,
    rng: np.random.Generator,
    per_sample_random_rotation: bool,
    nonpower2_mode: str,
    block_size: int,
    dense_q: Optional[np.ndarray],
) -> np.ndarray:
    if variant == "dense":
        if dense_q is None:
            raise ValueError("dense_q must be provided for dense variant")
        return x @ dense_q
    if variant.startswith("hadamard_"):
        return _apply_hadamard_variant(
            x,
            variant=variant,
            rng=rng,
            per_sample_random_rotation=per_sample_random_rotation,
            nonpower2_mode=nonpower2_mode,
            block_size=block_size,
        )
    raise ValueError(f"Unknown rotation variant: {variant}")


def _gather_coordinate_samples(rng: np.random.Generator, y: np.ndarray, n_coords: int) -> np.ndarray:
    flat = y.reshape(-1)
    if flat.size <= n_coords:
        return flat.astype(np.float64, copy=False)
    idx = rng.choice(flat.size, size=n_coords, replace=False)
    return flat[idx].astype(np.float64, copy=False)


def _max_offdiag_cov_corr(y: np.ndarray, max_cov_d: int, n_cov_pairs: int, rng: np.random.Generator) -> Tuple[float, float]:
    """Returns (max_abs_cov_offdiag, max_abs_corr_offdiag)."""
    n, d = y.shape
    yc = y - np.mean(y, axis=0, keepdims=True)

    if d <= max_cov_d:
        cov = (yc.T @ yc) / float(n)
        var = np.diag(cov).copy()
        cov_off = cov.copy()
        np.fill_diagonal(cov_off, 0.0)
        max_abs_cov = float(np.max(np.abs(cov_off)))
        denom = np.sqrt(np.outer(var, var))
        denom = np.maximum(denom, 1e-30)
        corr = cov / denom
        np.fill_diagonal(corr, 0.0)
        max_abs_corr = float(np.max(np.abs(corr)))
        return max_abs_cov, max_abs_corr

    # Approximate by random pairs.
    max_abs_cov = 0.0
    max_abs_corr = 0.0

    var = np.var(yc, axis=0)
    var = np.maximum(var, 1e-30)

    for _ in range(n_cov_pairs):
        i = int(rng.integers(0, d))
        j = int(rng.integers(0, d - 1))
        if j >= i:
            j += 1
        cov_ij = float(np.mean(yc[:, i] * yc[:, j]))
        max_abs_cov = max(max_abs_cov, abs(cov_ij))
        corr_ij = cov_ij / math.sqrt(float(var[i] * var[j]))
        max_abs_corr = max(max_abs_corr, abs(corr_ij))

    return float(max_abs_cov), float(max_abs_corr)


def _compute_ip_metrics(rng: np.random.Generator, y: np.ndarray, qy: np.ndarray, n_pairs: int) -> Dict[str, float]:
    n, d = y.shape
    if n_pairs <= 0:
        return {}

    idx1 = rng.integers(0, n, size=n_pairs)
    idx2 = rng.integers(0, n, size=n_pairs)

    y1 = y[idx1]
    y2 = y[idx2]
    q1 = qy[idx1]
    q2 = qy[idx2]

    ip_true = np.sum(y1 * y2, axis=1)
    ip_quant = np.sum(q1 * q2, axis=1)
    diff = ip_quant - ip_true

    return {
        "ip_bias": float(np.mean(diff)),
        "ip_mse": float(np.mean(diff * diff)),
        "ip_rmse": float(math.sqrt(float(np.mean(diff * diff)))),
    }


def run_one(config: RunConfig) -> Dict[str, Any]:
    os.makedirs(config.out_dir, exist_ok=True)

    rng = np.random.default_rng(config.seed)

    # Determine whether rotation randomness is sampled per sample.
    per_sample_rotation = config.input_mode != "random_sphere"

    # Prepare input vectors.
    if config.input_mode == "random_sphere":
        x_calib = sample_unit_sphere(rng, config.n_calib, config.d)
        x_test = sample_unit_sphere(rng, config.n_test, config.d)
        x_ip = sample_unit_sphere(rng, max(2, min(config.n_test, config.ip_pairs * 2)), config.d) if config.compute_ip_metrics else None
        x_fixed = None
    else:
        x0 = _make_fixed_input_vector(config.input_mode, config.d, config.k_sparse, rng)
        x_fixed = x0
        x_calib = np.tile(x0.reshape(1, -1), (config.n_calib, 1))
        x_test = np.tile(x0.reshape(1, -1), (config.n_test, 1))
        x_ip = np.tile(x0.reshape(1, -1), (max(2, min(config.n_test, config.ip_pairs * 2)), 1)) if config.compute_ip_metrics else None

    # Dense rotation matrix used only for fixed-rotation mode.
    dense_q = None
    if ("dense" in config.rotation_variants) and (not per_sample_rotation):
        dense_q = _make_dense_rotation_matrix(rng, config.d)

    # "Beta" codebook samples: coordinate samples from Unif(S^{d-1}).
    if config.codebook_mode in {"beta", "both"}:
        beta_ref_x = sample_unit_sphere(rng, max(20000, config.n_calib), config.d)
        beta_samples = beta_ref_x[:, 0].astype(np.float64, copy=False)
        beta_levels = lloyd_max_codebook(beta_samples, n_levels=2 ** config.b)
    else:
        beta_levels = None

    results: Dict[str, Any] = {}

    # For relative gap computation.
    dense_beta_mse_per_coord: Optional[float] = None

    for variant in config.rotation_variants:
        print("\n" + "=" * 80)
        print(
            f"Running variant={variant} | input_mode={config.input_mode} | d={config.d} | b={config.b} | "
            f"per_sample_rotation={per_sample_rotation} | codebook_mode={config.codebook_mode}"
        )
        if config.input_mode != "random_sphere":
            print(
                "This stress-test uses a fixed structured x and samples rotation randomness; "
                "it is meant to expose whether input-side randomization (D3) is necessary."
            )
        else:
            print(
                "This baseline uses random unit vectors; it is meant to benchmark average-case distortion and runtime."
            )

        variant_rng = np.random.default_rng(rng.integers(0, 2**63 - 1))

        # Rotation: for dense + per-sample mode, we can directly sample y ~ Unif(S^{d-1}).
        def rotate_batch(xb: np.ndarray) -> np.ndarray:
            if variant == "dense" and per_sample_rotation:
                return sample_unit_sphere(variant_rng, xb.shape[0], config.d)
            return _rotation_apply(
                xb,
                variant=variant,
                rng=variant_rng,
                per_sample_random_rotation=per_sample_rotation,
                nonpower2_mode=config.nonpower2_mode,
                block_size=config.block_size,
                dense_q=dense_q,
            )

        # Calibration rotate.
        t0 = time.perf_counter()
        y_calib = np.empty_like(x_calib)
        for start in range(0, config.n_calib, config.batch_size):
            end = min(config.n_calib, start + config.batch_size)
            y_calib[start:end] = rotate_batch(x_calib[start:end])
        t1 = time.perf_counter()
        rot_calib_ms = 1000.0 * (t1 - t0)

        # Choose codebooks.
        empirical_levels = None
        if config.codebook_mode in {"empirical", "both"}:
            calib_coords = _gather_coordinate_samples(variant_rng, y_calib[:, :], n_coords=min(config.n_coords_ks, y_calib.size))
            empirical_levels = lloyd_max_codebook(calib_coords, n_levels=2 ** config.b)

        levels_to_eval: Dict[str, np.ndarray] = {}
        if config.codebook_mode == "beta":
            assert beta_levels is not None
            levels_to_eval["beta"] = beta_levels
        elif config.codebook_mode == "empirical":
            assert empirical_levels is not None
            levels_to_eval["empirical"] = empirical_levels
        elif config.codebook_mode == "both":
            assert beta_levels is not None and empirical_levels is not None
            levels_to_eval["beta"] = beta_levels
            levels_to_eval["empirical"] = empirical_levels
        else:
            raise ValueError(f"Unknown codebook_mode: {config.codebook_mode}")

        # Test rotate.
        t2 = time.perf_counter()
        y_test = np.empty_like(x_test)
        for start in range(0, config.n_test, config.batch_size):
            end = min(config.n_test, start + config.batch_size)
            y_test[start:end] = rotate_batch(x_test[start:end])
        t3 = time.perf_counter()
        rot_test_ms = 1000.0 * (t3 - t2)

        # Coordinate-law metrics.
        coords = _gather_coordinate_samples(variant_rng, y_test, n_coords=config.n_coords_ks)
        ks_normal_scaled = ks_stat_1samp_vs_normal(coords * math.sqrt(config.d))

        # Beta-vs-method KS: compare to dense baseline distribution for fixed input.
        # For random_sphere, this will be ~0 regardless of rotation.
        beta_like = sample_unit_sphere(variant_rng, min(config.n_test, 20000), config.d)[:, 0]
        ks_beta = ks_stat_2samp(coords, beta_like)

        max_abs_cov, max_abs_corr = _max_offdiag_cov_corr(
            y_test[: min(5000, config.n_test)],
            max_cov_d=config.max_cov_d,
            n_cov_pairs=config.n_cov_pairs,
            rng=variant_rng,
        )

        dependence_metrics: Dict[str, float] = {}
        if config.compute_dependence_metrics:
            # Residual dependence proxy: use beta codebook if available, else empirical.
            dep_levels = levels_to_eval.get("beta")
            if dep_levels is None:
                dep_levels = levels_to_eval.get("empirical")
            q_dep = quantize_with_levels(y_test, dep_levels)
            r = y_test - q_dep
            max_abs_cov_r, max_abs_corr_r = _max_offdiag_cov_corr(
                r[: min(5000, config.n_test)],
                max_cov_d=config.max_cov_d,
                n_cov_pairs=config.n_cov_pairs,
                rng=variant_rng,
            )
            max_abs_cov_r2, max_abs_corr_r2 = _max_offdiag_cov_corr(
                (r * r)[: min(5000, config.n_test)],
                max_cov_d=config.max_cov_d,
                n_cov_pairs=config.n_cov_pairs,
                rng=variant_rng,
            )
            dependence_metrics = {
                "max_abs_cov_residual": float(max_abs_cov_r),
                "max_abs_corr_residual": float(max_abs_corr_r),
                "max_abs_cov_residual_sq": float(max_abs_cov_r2),
                "max_abs_corr_residual_sq": float(max_abs_corr_r2),
            }

        codebook_results: Dict[str, Any] = {}

        for cb_name, levels in levels_to_eval.items():
            t4 = time.perf_counter()
            q_test = quantize_with_levels(y_test, levels)
            t5 = time.perf_counter()
            quant_ms = 1000.0 * (t5 - t4)

            err = y_test - q_test
            mse_total = float(np.mean(np.sum(err * err, axis=1)))
            mse_per_coord = float(np.mean(err * err))

            ip_metrics: Dict[str, float] = {}
            if config.compute_ip_metrics and x_ip is not None:
                # Use y_test/q_test for IP stats; it is already a draw from the run's joint process.
                ip_metrics = _compute_ip_metrics(variant_rng, y_test, q_test, n_pairs=config.ip_pairs)

            codebook_results[cb_name] = {
                "mse_total": mse_total,
                "mse_per_coord": mse_per_coord,
                "runtime_ms": {
                    "rotation_calib_ms": rot_calib_ms,
                    "rotation_test_ms": rot_test_ms,
                    "quantization_ms": quant_ms,
                },
                "levels": levels.tolist(),
                **ip_metrics,
            }

            print(
                f"[{cb_name}] mse_per_coord={mse_per_coord:.6e} | ks_normal_scaled={ks_normal_scaled:.4f} | "
                f"max_abs_corr={max_abs_corr:.3e} | rot_test_ms={rot_test_ms:.1f} | quant_ms={quant_ms:.1f}"
            )

        # Save dense baseline for relative gaps.
        if variant == "dense" and "beta" in codebook_results:
            dense_beta_mse_per_coord = float(codebook_results["beta"]["mse_per_coord"])

        results[variant] = {
            "ks_normal_scaled": ks_normal_scaled,
            "ks_beta": ks_beta,
            "max_abs_cov": max_abs_cov,
            "max_abs_corr": max_abs_corr,
            **dependence_metrics,
            "codebooks": codebook_results,
        }

    # Add relative gaps where possible.
    if dense_beta_mse_per_coord is not None and dense_beta_mse_per_coord > 0:
        for variant, vinfo in results.items():
            cb = vinfo.get("codebooks", {}).get("beta")
            if cb is None:
                continue
            cb["relative_gap_to_dense_beta"] = float((cb["mse_per_coord"] - dense_beta_mse_per_coord) / dense_beta_mse_per_coord)

    # Build final output.
    script_path = os.path.abspath(__file__)
    snapshot = {
        "script_sha256": _sha256_of_file(script_path),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
    }

    final: Dict[str, Any] = {
        "timestamp": _dt.datetime.now(tz=_dt.timezone.utc).isoformat(),
        "out_dir": os.path.abspath(config.out_dir),
        "config": dataclasses.asdict(config),
        "snapshot": snapshot,
        "fixed_input": x_fixed.tolist() if x_fixed is not None else None,
        "results": results,
    }

    out_path = os.path.join(config.out_dir, "final_info.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2)

    # Append to notes.txt.
    notes_path = os.path.join(os.path.dirname(script_path), "notes.txt")
    with open(notes_path, "a", encoding="utf-8") as f:
        f.write(
            f"[{_dt.datetime.now().isoformat(timespec='seconds')}] out={config.out_dir} input={config.input_mode} "
            f"d={config.d} b={config.b} variants={','.join(config.rotation_variants)} codebook={config.codebook_mode}\n"
        )

    return final


def parse_args() -> RunConfig:
    p = argparse.ArgumentParser(description="Run HadamardQuant quantization experiments")
    p.add_argument("--out_dir", required=True, help="Output directory (e.g., run_1)")

    p.add_argument("--d", type=int, default=128, help="Dimension")
    p.add_argument("--b", type=int, default=2, help="Bits per coordinate (levels=2^b)")
    p.add_argument("--n_calib", type=int, default=50000, help="Calibration samples for codebook estimation")
    p.add_argument("--n_test", type=int, default=50000, help="Test samples")
    p.add_argument("--seed", type=int, default=0, help="RNG seed")

    p.add_argument(
        "--rotation_variants",
        type=str,
        default="dense,hadamard_d1hd2hd3,hadamard_d1hd2h",
        help="Comma-separated list. Options: dense, hadamard_dh, hadamard_d1hd2h, hadamard_d1hd2hd3, hadamard_d1hd2hd3h",
    )

    p.add_argument(
        "--input_mode",
        type=str,
        default="random_sphere",
        choices=["random_sphere", "e1", "k_sparse", "sign_spikes"],
        help="Input distribution / stress-test family",
    )
    p.add_argument("--k_sparse", type=int, default=4, help="k for k_sparse or sign_spikes")

    p.add_argument(
        "--codebook_mode",
        type=str,
        default="beta",
        choices=["beta", "empirical", "both"],
        help="Which codebook(s) to evaluate: beta (sphere), empirical (observed), or both",
    )

    p.add_argument(
        "--nonpower2_mode",
        type=str,
        default="block",
        choices=["strict", "block", "pad"],
        help="How to handle non-power-of-2 d for Hadamard variants",
    )
    p.add_argument("--block_size", type=int, default=256, help="Block size for block-diagonal Hadamard")

    p.add_argument("--batch_size", type=int, default=2048, help="Batch size for rotation application")
    p.add_argument("--n_coords_ks", type=int, default=200000, help="Number of coordinate samples for KS stats")

    p.add_argument("--max_cov_d", type=int, default=1024, help="Compute full covariance only when d <= this")
    p.add_argument("--n_cov_pairs", type=int, default=5000, help="Approx cov/corr pairs when d is large")

    p.add_argument("--compute_dependence_metrics", action="store_true", help="Also compute residual dependence proxies")

    p.add_argument("--compute_ip_metrics", action="store_true", help="Compute inner-product bias/MSE on quantized vectors")
    p.add_argument("--ip_pairs", type=int, default=20000, help="Number of random pairs for IP metrics")

    args = p.parse_args()

    variants = [v.strip() for v in args.rotation_variants.split(",") if v.strip()]

    if args.b <= 0 or args.b > 8:
        raise ValueError("--b must be in [1,8] (adjust if you really need more)")

    if args.nonpower2_mode == "strict" and not _is_power_of_two(args.d):
        raise ValueError(f"d={args.d} is not power-of-two; use --nonpower2_mode=block or pad")

    return RunConfig(
        out_dir=args.out_dir,
        d=args.d,
        b=args.b,
        n_calib=args.n_calib,
        n_test=args.n_test,
        seed=args.seed,
        rotation_variants=variants,
        input_mode=args.input_mode,
        k_sparse=args.k_sparse,
        codebook_mode=args.codebook_mode,
        nonpower2_mode=args.nonpower2_mode,
        block_size=args.block_size,
        batch_size=args.batch_size,
        n_coords_ks=args.n_coords_ks,
        max_cov_d=args.max_cov_d,
        n_cov_pairs=args.n_cov_pairs,
        compute_dependence_metrics=bool(args.compute_dependence_metrics),
        compute_ip_metrics=bool(args.compute_ip_metrics),
        ip_pairs=args.ip_pairs,
    )


def main() -> None:
    config = parse_args()
    print("\n" + "#" * 80)
    print("HadamardQuant experiment")
    print(
        "Goal: quantify MSE distortion + coordinate Gaussianity and test the necessity of D3 and codebook transfer stability."
    )
    print("#" * 80)
    run_one(config)


if __name__ == "__main__":
    main()
