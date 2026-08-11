"""Fixed-input KS-rate experiment: does the RHT coordinate law converge to the
Haar coordinate law as d grows, for a FIXED (structured) input x?

This addresses two reviewer points:
  (A) rem:sphere_tautology -- random-sphere inputs are rotationally invariant and
      CANNOT test "RHT ~ Haar on a fixed input"; we therefore use a fixed,
      non-invariant input (an unbalanced k-sparse vector), for which the rotated
      coordinate law genuinely depends on the rotation.
  (B) Reviewer Q3 -- the old pooled random-sphere KS showed ~no d-dependence
      (floor ~0.016). Here, for a fixed input at fixed coordinate j, the RHT
      coordinate is a weighted Rademacher sum whose normal-approximation error
      shrinks like ~sum u_k^3 = O(1/sqrt(d)) (Berry-Esseen / lem:berry_esseen_rht),
      so the KS gap to a fresh dense/sphere coordinate should DECREASE with d,
      unlike the tautological pooled test.

Metric: two-sample KS between
  * RHT coordinates:  sqrt(d)*y_j^{(r)} for r=1..n_rot rotations of fixed x
  * dense coordinates: coordinates of fresh uniform unit-sphere draws
                       (exactly the Haar-rotated coordinate law by invariance)
plus a dense-vs-dense control (sampling floor). We report KS*sqrt(d) to show the
O(1/sqrt(d)) rate has bounded scaled coefficient.

Writes runs/ks_fixed_inputs.json and prints a table.
"""
import json, os, math, platform, time
import numpy as np
from experiment import (sample_unit_sphere, ks_stat_2samp, hadamard_apply)


def fixed_sparse_unit(d, k, seed=0):
    x = np.zeros(d, dtype=np.float64)
    x[:k] = 1.0
    return x / np.linalg.norm(x)


def rht_rows(x, n_rot, rng):
    """Return (n_rot, d) array of independent RHT rotations of the fixed row x."""
    d = x.size
    A = np.tile(x, (n_rot, 1))            # (n_rot, d)
    d3 = np.where(rng.random((n_rot, d)) < 0.5, -1.0, 1.0)
    d2 = np.where(rng.random((n_rot, d)) < 0.5, -1.0, 1.0)
    d1 = np.where(rng.random((n_rot, d)) < 0.5, -1.0, 1.0)
    Y = hadamard_apply(A * d3)
    Y = hadamard_apply(Y * d2)
    return Y * d1


def run():
    d_list = [64, 128, 256, 512, 1024]
    k_sparse = 4
    n_rot = 4000          # RHT rotations -> 4000 samples of coordinate j
    n_dense = 4000        # dense coordinate samples
    n_seeds = 8
    coord = 0             # aggregating a fixed coordinate index j
    rng_master = np.random.default_rng(0)

    print(f"{'d':>6} {'KS(RHT,dense)':>14} {'KS ctrl':>9} {'KS*sqrt(d)':>11} {'floor 1/sqrt(n)':>15}")
    out = {}
    for d in d_list:
        x = fixed_sparse_unit(d, k_sparse, seed=0)
        ks_rd, ks_ctrl = [], []
        for s in range(n_seeds):
            rng = np.random.default_rng(1000 + s)
            Y = rht_rows(x, n_rot, rng)[:, coord] * math.sqrt(d)      # RHT coord samples
            dense = sample_unit_sphere(rng, n_dense, d)[:, coord] * math.sqrt(d)
            dense2 = sample_unit_sphere(rng, n_dense, d)[:, coord] * math.sqrt(d)
            ks_rd.append(ks_stat_2samp(Y, dense))
            ks_ctrl.append(ks_stat_2samp(dense, dense2))
        ks_rd = float(np.mean(ks_rd)); ks_ctrl = float(np.mean(ks_ctrl))
        out[d] = dict(ks_rht_dense=ks_rd, ks_ctrl=ks_ctrl,
                      ks_scaled=ks_rd * math.sqrt(d), floor=1.0/math.sqrt(n_rot),
                      n_rot=n_rot, n_dense=n_dense, n_seeds=n_seeds, k_sparse=k_sparse)
        print(f"{d:>6} {ks_rd:>14.5f} {ks_ctrl:>9.5f} {ks_rd*math.sqrt(d):>11.4f} {1.0/math.sqrt(n_rot):>15.5f}")

    os.makedirs("runs", exist_ok=True)
    meta = dict(python=platform.python_version(), numpy=np.__version__,
                note="fixed unbalanced sparse input; KS at fixed coord j vs dense/sphere law")
    with open("runs/ks_fixed_inputs.json", "w") as f:
        json.dump(dict(meta=meta, out=out), f, indent=2)
    print("wrote runs/ks_fixed_inputs.json")


if __name__ == "__main__":
    run()
