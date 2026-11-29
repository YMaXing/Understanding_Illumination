"""Phase 7g addendum 2 (METRICS.md "Addendum 2 to Phase 7g"): penumbra width by a blurred-step profile fit.

L(d) ≈ c0 + c1·d + A·Φ(d/σ_b) on d = −40 … +40 px along the normal (map_coordinates order 1; outside-image samples
dropped; < 41 valid samples → skipped); σ_b ∈ {1, …, 20} minimising the residual sum of squares (ties → smaller).
Contour σ_b = lower median over its samples (every 8th branch point); 1 if none. Band radius r = min(max(2, 3σ_b − 2), 30).
numpy / scipy only; the branches and the luminance are passed in by the caller.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.special import ndtr

D = np.arange(-40, 41, dtype=np.float64)
GRID = np.arange(1, 21, dtype=np.float64)
MIN_VALID = 41
SPACING = 8


def radius(sigma_b: float) -> float:
    return float(min(max(2.0, 3.0 * sigma_b - 2.0), 30.0))


def profile(L, y, x, ny, nx):
    H, W = L.shape
    rows, cols = y + D * ny, x + D * nx
    ok = (rows >= 0) & (rows <= H - 1) & (cols >= 0) & (cols <= W - 1)
    if ok.sum() < MIN_VALID:
        return None, None
    return D[ok], ndi.map_coordinates(L.astype(np.float64), [rows[ok], cols[ok]], order=1)


def fit_sigma(d, v):
    best, best_sse = None, np.inf
    for s in GRID:
        X = np.c_[np.ones_like(d), d, ndtr(d / s)]
        coef, *_ = np.linalg.lstsq(X, v, rcond=None)
        sse = float(((X @ coef - v) ** 2).sum())
        if sse < best_sse - 1e-12:
            best, best_sse = float(s), sse
    return best


def normal_at(br, i, theta=None):
    """Unit normal (ny, nx) at branch point i: ⟂ the SVD direction of ±4 points; the cached orientation if < 3 points."""
    j0, j1 = max(i - 4, 0), min(i + 4, len(br) - 1)
    if j1 - j0 < 2:
        if theta is None:
            return None
        t = float(theta[int(br[i, 0]), int(br[i, 1])])
        return np.sin(t), np.cos(t)
    seg = br[j0:j1 + 1].astype(float)
    seg -= seg.mean(0)
    tg = np.linalg.svd(seg, full_matrices=False)[2][0]           # (d_row, d_col)
    nx, ny = -tg[0], tg[1]
    n = np.hypot(nx, ny)
    return ny / n, nx / n


def contour_sigma_b(L, branches, contour_map, contours: set, theta=None) -> dict:
    """{contour id: σ_b} for the given (relaxed) contours."""
    vals = {}
    for br in branches:
        for i in range(0, len(br), SPACING):
            r, c = int(br[i, 0]), int(br[i, 1])
            cid = int(contour_map[r, c])
            if cid not in contours:
                continue
            nrm = normal_at(br, i, theta)
            if nrm is None:
                continue
            d, v = profile(L, r, c, nrm[0], nrm[1])
            if d is None:
                continue
            vals.setdefault(cid, []).append(fit_sigma(d, v))
    out = {}
    for cid in contours:
        v = sorted(vals.get(cid, []))
        out[int(cid)] = float(v[(len(v) - 1) // 2]) if v else 1.0
    return out
