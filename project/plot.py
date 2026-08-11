#!/usr/bin/env python
"""Plotting for HadamardQuant experiments.

Reads all run_*/final_info.json under this directory and produces:
  - Figure_1.png: baseline MSE-per-coordinate vs dimension (random_sphere)
  - Figure_2.png: stress-test (fixed input) coordinate KS vs Normal, and transfer gap (beta vs empirical)

Usage:
  python plot.py
  python plot.py --runs_glob "run_*" --out_dir .
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Any, Dict, List, Tuple

import numpy as np


def _safe_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def _load_final_info(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _collect_rows(run_dirs: List[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    for run_dir in run_dirs:
        final_path = os.path.join(run_dir, "final_info.json")
        if not os.path.exists(final_path):
            continue
        info = _load_final_info(final_path)

        cfg = info.get("config", {})
        d = int(cfg.get("d", -1))
        b = int(cfg.get("b", -1))
        input_mode = str(cfg.get("input_mode", ""))

        results = info.get("results", {})
        for variant, vinfo in results.items():
            ks_normal_scaled = _safe_float(vinfo.get("ks_normal_scaled"))
            ks_beta = _safe_float(vinfo.get("ks_beta"))
            max_abs_corr = _safe_float(vinfo.get("max_abs_corr"))

            codebooks = vinfo.get("codebooks", {})
            for cb_name, cbinfo in codebooks.items():
                rows.append(
                    {
                        "run_dir": os.path.basename(run_dir.rstrip("/\\")),
                        "d": d,
                        "b": b,
                        "input_mode": input_mode,
                        "variant": str(variant),
                        "codebook": str(cb_name),
                        "mse_per_coord": _safe_float(cbinfo.get("mse_per_coord")),
                        "mse_total": _safe_float(cbinfo.get("mse_total")),
                        "relative_gap_to_dense_beta": _safe_float(cbinfo.get("relative_gap_to_dense_beta")),
                        "ks_normal_scaled": ks_normal_scaled,
                        "ks_beta": ks_beta,
                        "max_abs_corr": max_abs_corr,
                    }
                )

    return rows


def _unique_sorted(vals: List[int]) -> List[int]:
    return sorted({int(v) for v in vals if int(v) >= 0})


def _filter_rows(rows: List[Dict[str, Any]], **conds: Any) -> List[Dict[str, Any]]:
    out = []
    for r in rows:
        ok = True
        for k, v in conds.items():
            if r.get(k) != v:
                ok = False
                break
        if ok:
            out.append(r)
    return out


def _group_by(rows: List[Dict[str, Any]], key: str) -> Dict[str, List[Dict[str, Any]]]:
    g: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        g.setdefault(str(r.get(key)), []).append(r)
    return g


def _plot_figure_1(rows: List[Dict[str, Any]], out_path: str) -> None:
    import matplotlib.pyplot as plt

    def save_fig(fig, base_path_no_ext: str) -> None:
        png_path = base_path_no_ext + ".png"
        pdf_path = base_path_no_ext + ".pdf"
        fig.savefig(png_path, dpi=300, bbox_inches="tight")
        fig.savefig(pdf_path, bbox_inches="tight")
        print(f"[plot] wrote {png_path}")
        print(f"[plot] wrote {pdf_path}")

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 10,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "figure.dpi": 300,
        }
    )

    baseline = [r for r in rows if r["input_mode"] == "random_sphere" and r["codebook"] == "beta"]
    if not baseline:
        print("[plot] Figure_1: no rows for input_mode=random_sphere & codebook=beta; skipping")
        return

    b_values = _unique_sorted([r["b"] for r in baseline])
    variants = sorted({r["variant"] for r in baseline})

    print(
        "[plot] Figure_1 shows baseline MSE-per-coordinate vs dimension on random unit vectors; "
        "it benchmarks average-case distortion and compares structured Hadamard vs dense."
    )

    nrows = len(b_values)
    fig, axes = plt.subplots(nrows=nrows, ncols=1, figsize=(7.2, 3.2 * nrows), squeeze=False)

    for i, b in enumerate(b_values):
        ax = axes[i][0]
        rows_b = [r for r in baseline if r["b"] == b]

        for variant in variants:
            rv = [r for r in rows_b if r["variant"] == variant]
            if not rv:
                continue
            rv = sorted(rv, key=lambda x: x["d"])
            ds = [r["d"] for r in rv]
            mses = [r["mse_total"] for r in rv]
            ax.plot(ds, mses, marker="o", linewidth=2, label=variant)

        ax.set_title(f"Baseline distortion (random_sphere), b={b}")
        ax.set_xlabel("dimension d")
        ax.set_ylabel(r"$D_{\mathrm{mse}} = \mathbb{E}[\|x-\tilde{x}\|_2^2]$")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=9)

    fig.tight_layout()
    save_fig(fig, base_path_no_ext=os.path.splitext(out_path)[0])
    plt.close(fig)


def _plot_figure_2(rows: List[Dict[str, Any]], out_path: str) -> None:
    import matplotlib.pyplot as plt

    def save_fig(fig, base_path_no_ext: str) -> None:
        png_path = base_path_no_ext + ".png"
        pdf_path = base_path_no_ext + ".pdf"
        fig.savefig(png_path, dpi=300, bbox_inches="tight")
        fig.savefig(pdf_path, bbox_inches="tight")
        print(f"[plot] wrote {png_path}")
        print(f"[plot] wrote {pdf_path}")

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 10,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "figure.dpi": 300,
        }
    )

    stress = [r for r in rows if r["input_mode"] != "random_sphere"]
    if not stress:
        print("[plot] Figure_2: no stress-test rows (input_mode != random_sphere); skipping")
        return

    # We'll focus on beta codebook rows for KS plots.
    stress_beta = [r for r in stress if r["codebook"] == "beta"]
    if not stress_beta:
        print("[plot] Figure_2: no codebook=beta rows in stress tests; skipping")
        return

    b_values = _unique_sorted([r["b"] for r in stress_beta])
    variants = sorted({r["variant"] for r in stress_beta})
    input_modes = sorted({r["input_mode"] for r in stress_beta})

    # Transfer gap needs both beta & empirical.
    by_key: Dict[Tuple[int, int, str, str], Dict[str, float]] = {}
    # key = (d, b, input_mode, variant) -> {"beta": mse_total, "empirical": mse_total}
    for r in stress:
        key = (int(r["d"]), int(r["b"]), str(r["input_mode"]), str(r["variant"]))
        by_key.setdefault(key, {})[str(r["codebook"])] = float(r["mse_total"])

    print(
        "[plot] Figure_2 (stress tests) shows (left) coordinate KS vs Normal after sqrt(d) scaling and "
        "(right) the transfer gap between beta and empirical codebooks; it is meant to highlight D3 necessity and transfer stability."
    )

    nrows = len(b_values) * max(1, len(input_modes))
    fig, axes = plt.subplots(nrows=nrows, ncols=2, figsize=(12.0, 3.0 * nrows), squeeze=False)

    row_idx = 0
    for input_mode in input_modes:
        for b in b_values:
            ax_ks = axes[row_idx][0]
            ax_gap = axes[row_idx][1]

            rows_ib = [r for r in stress_beta if r["input_mode"] == input_mode and r["b"] == b]

            for variant in variants:
                rv = [r for r in rows_ib if r["variant"] == variant]
                if not rv:
                    continue
                rv = sorted(rv, key=lambda x: x["d"])
                ds = [r["d"] for r in rv]
                ks = [r["ks_normal_scaled"] for r in rv]
                ax_ks.plot(ds, ks, marker="o", linewidth=2, label=variant)

                # Transfer gap.
                gaps_x = []
                gaps_y = []
                for d in ds:
                    k = (int(d), int(b), str(input_mode), str(variant))
                    dd = by_key.get(k, {})
                    if "beta" in dd and "empirical" in dd and dd["empirical"] > 0:
                        gaps_x.append(int(d))
                        gaps_y.append((dd["beta"] - dd["empirical"]) / dd["empirical"])
                if gaps_x:
                    ax_gap.plot(gaps_x, gaps_y, marker="o", linewidth=2, label=variant)

            ax_ks.set_title(f"KS vs N(0,1) for sqrt(d)·coords | input={input_mode}, b={b}")
            ax_ks.set_xlabel("dimension d")
            ax_ks.set_ylabel("KS statistic")
            ax_ks.grid(True, alpha=0.3)
            ax_ks.legend(fontsize=8)

            ax_gap.set_title(f"Transfer gap (beta vs empirical codebook) | input={input_mode}, b={b}")
            ax_gap.set_xlabel("dimension d")
            ax_gap.set_ylabel(r"$(D_{\mathrm{mse}}^{\beta} - D_{\mathrm{mse}}^{\mathrm{emp}})/D_{\mathrm{mse}}^{\mathrm{emp}}$")
            ax_gap.axhline(0.0, color="black", linewidth=1)
            ax_gap.grid(True, alpha=0.3)
            ax_gap.legend(fontsize=8)

            row_idx += 1

    fig.tight_layout()
    save_fig(fig, base_path_no_ext=os.path.splitext(out_path)[0])
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot HadamardQuant experiment results")
    parser.add_argument("--runs_glob", type=str, default="run_*", help="Glob for run directories")
    parser.add_argument(
        "--out_dir",
        type=str,
        default=os.path.join("..", "figures"),
        help="Where to write figures (default: ../figures)",
    )
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    run_dirs = sorted([p for p in glob.glob(os.path.join(here, args.runs_glob)) if os.path.isdir(p)])

    if not run_dirs:
        print(f"[plot] No run dirs matched {args.runs_glob} under {here}")
        return

    rows = _collect_rows(run_dirs)
    if not rows:
        print("[plot] No final_info.json files found")
        return

    out_dir = os.path.abspath(os.path.join(here, args.out_dir))
    os.makedirs(out_dir, exist_ok=True)

    _plot_figure_1(rows, out_path=os.path.join(out_dir, "Figure_1.png"))
    _plot_figure_2(rows, out_path=os.path.join(out_dir, "Figure_2.png"))


if __name__ == "__main__":
    main()
