"""Patch statistics (DESIGN.md §2 as amended by C3).

A patch is centred on an integer pixel (x = column, y = row). Shape (config patch.shape):
  square  all (dx, dy) with |dx|, |dy| <= r, i.e. (2r+1)^2 pixels (C3 default; the old tool's patch)
  disc    all (dx, dy) with dx^2 + dy^2 <= r^2
Pixels outside the image count as invalid. P(ℓX) = per-channel median over the valid pixels (np.median, as the old
exporter). A patch is invalid if fewer than min_valid_frac of its pixels are valid.
SE (per channel) = se_median_factor * mad_to_sigma * MAD / sqrt(n), MAD = median |x - median|, n = valid count.
"""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=None)
def offsets(shape, r):
    if shape not in ("square", "disc"):
        raise ValueError(f"patch shape {shape!r}")
    r = int(r)
    d = np.arange(-r, r + 1)
    dy, dx = np.meshgrid(d, d, indexing="ij")
    keep = np.ones(dx.shape, bool) if shape == "square" else (dx * dx + dy * dy <= r * r)
    return dy[keep].ravel(), dx[keep].ravel()


def patch_pixels(valid_shape, x, y, r, shape):
    """(rows, cols) of the in-bounds patch pixels and the nominal pixel count (in- and out-of-bounds)."""
    dy, dx = offsets(shape, r)
    rr, cc = y + dy, x + dx
    H, W = valid_shape
    inb = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
    return rr[inb], cc[inb], len(dy)


def patch_stats(X, valid, x, y, r, P):
    """Statistics of map X (H, W, C) over the patch at (x, y), radius / half-size r. P = config['patch']."""
    rr, cc, n_total = patch_pixels(valid.shape, int(x), int(y), int(r), P["shape"])
    v = valid[rr, cc]
    vals = X[rr[v], cc[v]]
    n = int(v.sum())
    C = X.shape[-1]
    if n:
        med = np.median(vals, axis=0)
        mad = np.median(np.abs(vals - med), axis=0)
        se = P["se_median_factor"] * P["mad_to_sigma"] * mad / np.sqrt(n)
    else:
        med = mad = se = np.full(C, np.nan)
    frac = n / n_total
    return dict(median=med, mad=mad, se=se, n_valid=n, n_total=n_total, n_inbounds=len(rr), frac_valid=frac,
                ok=bool(frac >= P["min_valid_frac"]))


def low_snr(sa, sb, tau, divisor):
    """§2 noise guard on ℓI patches: RMS over channels of sqrt(SE_A^2 + SE_B^2) > tau / divisor. NaN SE -> True."""
    q = np.sqrt(np.mean(sa["se"] ** 2 + sb["se"] ** 2))
    return bool(not (q <= tau / divisor)), float(q)


def brightness(v):
    """b(v) = mean over channels (§2)."""
    return float(np.mean(v))
