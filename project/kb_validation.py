"""
Route B numerics: measured transfer-stability gap vs the theoretical C_b bound.

We apply the actual structured rotation  y = D1 H D2 H D3 x  (Randomized Hadamard
Transform, Definition def:rht) to a worst-case-style unit vector x, take one output
coordinate y_j, and scale by sqrt(d) to get the *scaled Hadamard coordinate law*
sqrt(d)*X^(H).  The design distribution P is N(0,1) -- the large-d limit of the
scaled dense-rotation (spherical/Beta) coordinate law sqrt(d)*X^(R), valid by
lem:convergence_beta at rate O(1/sqrt(d)).

We then:
  * build the optimal b-bit Lloyd-Max scalar codebook for P=N(0,1),
  * reuse that exact codebook on samples of sqrt(d)*X^(H)  -> transferred cost,
  * compare to the optimal cost on P,
and check the excess decays like O(1/sqrt(d)) and sits far below the theoretical
bound  C_b/sqrt(d),  C_b = 32*nu*m^2*C0*Gamma.

numpy only.  The FWHT is applied in row-batches to bound memory.
"""
import numpy as np

rng = np.random.default_rng(0)


# ---------- N(0,1) helpers ----------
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
    lo, hi = np.full_like(p, -12.0), np.full_like(p, 12.0)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        gt = norm_cdf(mid) > p
        hi = np.where(gt, mid, hi)
        lo = np.where(gt, lo, mid)
    return 0.5 * (lo + hi)


# ---------- FWHT (unnormalized, then we scale by 1/sqrt(d)) ----------
def fwht(a):
    """FWHT along the last axis, fully in-place on a contiguous row matrix
    (n_rows, d). Returns the unnormalized Walsh-Hadamard transform; divide by
    sqrt(d) for the orthonormal H. Views (not copies) are used per butterfly."""
    d = a.shape[-1]
    a = np.ascontiguousarray(a, dtype=np.float64)
    n2 = a.reshape(-1, d)            # one big matrix regardless of leading dims
    h = 1
    while h < d:
        v = n2.reshape(-1, d // (2 * h), 2, h)
        x = v[:, :, 0, :]
        y = v[:, :, 1, :]
        tmp = (x + y)                # one temporary, then assign
        y[...] = x - y
        x[...] = tmp
        h *= 2
    return a


def apply_H(rows):
    """Apply normalized H to each row."""
    d = rows.shape[1]
    return fwht(rows) / np.sqrt(d)


def rht_coord_samples(x, j, n, batch=None):
    """Return n samples of sqrt(d) * (D1 H D2 H D3 x)_j, the scaled Hadamard
    coordinate.  x is a fixed unit vector; randomness is only in D1,D2,D3.

    Conditional on u := H D3 x, the sign vectors D2 and D1 enter only through the
    Rademacher combination  eta_k = sigma_{jk} (D2)_kk (D1)_jj, so

        sqrt(d) * y_j  = sum_k eta_k u_k   (a dot product).

    Hence per batch we (i) sample D3, form u = H D3 x with one FWHT, and
    (ii) draw a (batch, d) Rademacher matrix ETA and take the row-wise dot
    ETA . u  -- which numpy dispatches to BLAS.  This is the exact Berry--Esseen
    sum of lem:berry_esseen_rht and runs at C speed.
    """
    d = x.shape[0]
    sq_d = np.sqrt(d)
    out = np.empty(n)
    done = 0
    if batch is None:
        batch = n
    # cap batch so the (batch, d) Rademacher matrix stays ~<= 1.6 GB
    max_rows = max(1, int(1.6e8 // d))          # 1.6 GB / (8 bytes * d)
    while done < n:
        b = int(min(batch, max_rows, n - done))
        d3 = rng.choice([-1.0, 1.0], size=d)                 # (d,)
        u = fwht((x * d3).reshape(1, -1))[0] / sq_d          # u = H D3 x, (d,)
        eta = rng.choice([-1.0, 1.0], size=(b, d))           # (b, d) Rademacher
        out[done:done + b] = eta @ u                          # (b,) row-wise dot
        done += b
    return out


# ---------- optimal Gaussian quantizer (vectorized Lloyd-Max) ----------
def lloyd_max_gaussian(nu, iters=200, n_grid=20000):
    xs = np.linspace(-8.0, 8.0, n_grid + 1)
    w = norm_pdf(xs)                        # density at grid points
    cents = norm_ppf((np.arange(nu) + 0.5) / nu)
    for _ in range(iters):
        bounds = (cents[:-1] + cents[1:]) / 2.0
        edges = np.concatenate(([-np.inf], bounds, [np.inf]))
        # quadrature weights (Simpson per interval via trap weights is fine at this res)
        # build cell index for each grid point
        cell = np.searchsorted(edges, xs, side="right") - 1
        cell = np.clip(cell, 0, nu - 1)
        # mass and first moment per cell (trapezoid: use simple sum, uniform grid)
        mass = np.bincount(cell, weights=w, minlength=nu) * (xs[1] - xs[0])
        mom = np.bincount(cell, weights=w * xs, minlength=nu) * (xs[1] - xs[0])
        new = np.where(mass > 0, mom / np.maximum(mass, 1e-300), cents)
        if np.max(np.abs(new - cents)) < 1e-13:
            cents = new
            break
        cents = new
    return np.sort(cents)


def quantize(xvals, cents):
    bounds = (cents[:-1] + cents[1:]) / 2.0
    return cents[np.searchsorted(bounds, xvals)]


def gaussian_optimal_mse(cents):
    nu = len(cents)
    bounds = (cents[:-1] + cents[1:]) / 2.0
    edges = np.concatenate(([-np.inf], bounds, [np.inf]))
    xs = np.linspace(-9, 9, 400001)
    w = norm_pdf(xs)
    dx = xs[1] - xs[0]
    cell = np.clip(np.searchsorted(edges, xs, side="right") - 1, 0, nu - 1)
    resid = (xs - cents[cell]) ** 2
    return float(np.sum(resid * w) * dx)


def gamma_const(b, cents):
    bounds = (cents[:-1] + cents[1:]) / 2.0
    R = cents[-1] + (cents[-1] - bounds[-1])
    T = (2.0 + 0.5 * R * R) * (1.0 - float(norm_cdf(R)))
    return 2.0 * T


def theoretical_Cb(b, cents, C0=1.0):
    nu = 2 ** b
    m = nu - 1
    return 32.0 * nu * m * m * C0 * gamma_const(b, cents)


def main():
    # worst-case-style dense unit vector (addressed by the D3 input sign layer)
    print(f"{'b':>2} {'d':>5} {'C(P,b)':>9} {'Csub(Q,b)':>10} "
          f"{'excess':>10} {'rel_excess':>11} {'MC_95%':>9} {'C_b/sqrt(d)':>12} {'|exc|/bound':>11}")
    results = {}
    for b in (1, 2, 3, 4):
        nu = 2 ** b
        cents = lloyd_max_gaussian(nu)
        Copt = gaussian_optimal_mse(cents)
        Cb = theoretical_Cb(b, cents)
        rows = []
        for d in (64, 128, 256, 512, 1024):
            x = np.ones(d) / np.sqrt(d)         # maximally spread (|x_k|=1/sqrt d)
            y = rht_coord_samples(x, j=0, n=120000)
            resid2 = (y - quantize(y, cents)) ** 2
            Csub = float(resid2.mean())
            excess = Csub - Copt
            se = float(resid2.std(ddof=1) / np.sqrt(resid2.size))
            mc95 = 1.96 * se                     # Monte-Carlo 95% half-width
            rel = excess / Copt
            bound = Cb / np.sqrt(d)
            rows.append((d, Csub, excess, rel, mc95, bound))
            print(f"{b:>2} {d:>5} {Copt:>9.5f} {Csub:>10.5f} "
                  f"{excess:>10.3e} {rel:>11.2e} {mc95:>9.2e} "
                  f"{bound:>12.3e} {abs(excess)/bound:>11.2e}")
        results[b] = (cents, Copt, Cb, rows)
    return results


if __name__ == "__main__":
    main()
