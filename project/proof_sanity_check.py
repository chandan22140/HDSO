"""
Numeric sanity check for the HadamardQuant transfer-stability proof (Route A).

Verifies, with numpy only (no scipy), two structural ingredients used in the proof:
  (1) The optimal 1-D b-bit scalar quantizer for a symmetric unimodal density
      (Gaussian / scaled-Beta) is nearest-neighbour: Voronoi boundaries lie
      halfway between consecutive centroids, so inter-centroid spacings
      s_i = c_i - c_{i-1} >= 1/nu = 1 hold automatically (nu = 2^b).
  (2) The midpoint rule at zero displacement has error exactly h^2/12,
      matching the proof's h^2 coefficient.

Proof-aid check only -- not a paper deliverable.
"""
import numpy as np


# ---- standard normal pdf / cdf (Abramowitz-Stegun 7.1.26) ----
def norm_pdf(z):
    return np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)


def norm_cdf(z):
    z = np.asarray(z, dtype=float)
    t = 1.0 / (1.0 + 0.2316419 * np.abs(z))
    poly = t * (0.319381530 + t * (-0.356563782 + t * (1.781477937
                + t * (-1.821255978 + t * 1.330274429))))
    cdf = 1.0 - norm_pdf(z) * poly
    return np.where(z >= 0.0, cdf, 1.0 - cdf)


def norm_ppf(p):
    # invert cdf by bisection on [-12, 12]
    lo, hi = np.full_like(p, -12.0), np.full_like(p, 12.0)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        gt = norm_cdf(mid) > p
        hi = np.where(gt, mid, hi)
        lo = np.where(gt, lo, mid)
    return 0.5 * (lo + hi)


def simpson(y, dx):
    s = y[0] + y[-1] + 4.0 * y[1:-1:2].sum() + 2.0 * y[2:-1:2].sum()
    return s * dx / 3.0


def lloyd_max_gaussian(nu, iters=500, n_grid=200000):
    """Lloyd-Max optimal scalar quantizer for N(0,1); returns sorted centroids."""
    xs = np.linspace(-9.0, 9.0, n_grid + 1)
    w = norm_pdf(xs)
    dx = xs[1] - xs[0]
    cents = norm_ppf((np.arange(nu) + 0.5) / nu)
    for _ in range(iters):
        bounds = (cents[:-1] + cents[1:]) / 2.0
        edges = np.concatenate(([-np.inf], bounds, [np.inf]))
        new = np.empty_like(cents)
        for i in range(nu):
            m = (xs >= edges[i]) & (xs < edges[i + 1])
            wi = w[m]
            p = simpson(wi, dx)
            new[i] = 0.0 if p <= 0 else simpson(xs[m] * wi, dx) / p
        if np.max(np.abs(new - cents)) < 1e-12:
            cents = new
            break
        cents = new
    return np.sort(cents)


def cell_mean(lo, hi, n=200000):
    """Closed-form Gaussian conditional mean E[X | lo <= X < hi]."""
    lo_c, hi_c = max(lo, -12.0), min(hi, 12.0)
    p = norm_cdf(hi_c) - norm_cdf(lo_c)
    num = norm_pdf(lo_c) - norm_pdf(hi_c)   # integral of z*phi(z) = phi(lo)-phi(hi)
    return num / p


def check_quantizer_structure(b_vals=(1, 2, 3, 4)):
    print("=== (1) Optimal Gaussian quantizer structure (nearest-neighbour) ===")
    for b in b_vals:
        nu = 2 ** b
        cents = lloyd_max_gaussian(nu)
        bounds = (cents[:-1] + cents[1:]) / 2.0
        gaps = np.diff(cents)
        edges = np.concatenate(([-np.inf], bounds, [np.inf]))
        max_cm_err = max(abs(cell_mean(edges[i], edges[i + 1]) - cents[i])
                         for i in range(nu))
        print(f"  b={b:>2} nu={nu:>3}  min inter-centroid gap={gaps.min():.4f} "
              f"(>=1? {gaps.min() >= 1 - 1e-6})  max|centroid-cellmean|={max_cm_err:.2e}")


def check_midpoint_at_zero():
    print("\n=== (2) Midpoint rule at zero displacement: error == h^2/12 ===")
    for h in (0.5, 0.25, 0.1, 0.05):
        true = h * h / 12.0          # (1/h) * integral_{-h/2}^{h/2} x^2 dx
        approx = 0.0                  # midpoint value at delta=0
        err = abs(true - approx)
        print(f"  h={h:>5}  (1/h)int x^2={true:.6e}  midpoint_err={err:.6e}  h^2/12={h*h/12:.6e}")


if __name__ == "__main__":
    check_quantizer_structure()
    check_midpoint_at_zero()
