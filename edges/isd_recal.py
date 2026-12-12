"""ISD recalibrated from the image (METRICS.md "Image-recalibrated ISD and texture continuity", item 1). numpy only.

Candidates: |v| >= the image's P90 of |v| and within 10 deg of the per-pixel map ISD; unit oriented directions d, weights |v|.
Mean shift on the unit sphere with a von Mises kernel (sigma 1 deg), started at the component-wise median map ISD.
Local version: 256 x 256 tiles, stride 128, >= 200 candidates (else the image mode), bilinear blend of tile-centre modes.
"""

from __future__ import annotations

import numpy as np

SIGMA = np.deg2rad(1.0)
KAPPA = 1.0 / SIGMA ** 2
MAX_DEG = 10.0
TILE, STRIDE, MIN_TILE = 256, 128, 200


def unit(a):
    a = np.asarray(a, np.float64)
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip(unit(a) @ unit(b), -1.0, 1.0))))


def candidates(v, nmap):
    """(d (N, 3) unit oriented to n_map, w (N,), rows, cols) for one image; v (H, W, 3), nmap (H, W, 3) unit."""
    v = np.asarray(v, np.float64)
    vm = np.linalg.norm(v, axis=-1)
    fin = np.isfinite(vm)
    p90 = np.percentile(vm[fin], 90)
    rows, cols = np.nonzero(fin & (vm >= p90) & (vm > 0))
    vv, nn, w = v[rows, cols], nmap[rows, cols], vm[rows, cols]
    s = np.sign((vv * nn).sum(-1))
    s[s == 0] = 1.0
    d = vv * (s / w)[:, None]
    ok = (d * nn).sum(-1) >= np.cos(np.deg2rad(MAX_DEG))
    return d[ok], w[ok], rows[ok], cols[ok]


def mean_shift(d, w, m0, kappa=KAPPA, tol=1e-9, max_it=1000):
    """(mode, iterations, ok). ok False if the kernel has no support at the start (all weights underflow)."""
    m = unit(m0)
    for it in range(1, max_it + 1):
        k = w * np.exp(kappa * (d @ m - 1.0))
        s = k.sum()
        if not s > 0:
            return m, it, False
        mn = unit((k[:, None] * d).sum(0))
        step = 2 * np.arcsin(min(1.0, np.linalg.norm(mn - m) / 2))
        m = mn
        if step < tol:
            return m, it, True
    return m, max_it, True


def density(d, w, m, kappa=KAPPA):
    return float((w * np.exp(kappa * (d @ unit(m) - 1.0))).sum() / w.sum())


def relative_density(d, w, m, n_sub=2000, kappa=KAPPA):
    """f(m) / (|v|-weighted mean of f over a <= n_sub candidate subsample, rng 0)."""
    idx = np.arange(len(d)) if len(d) <= n_sub else np.random.default_rng(0).choice(len(d), n_sub, replace=False)
    f = np.empty(len(idx))
    for s in range(0, len(idx), 100):
        j = idx[s:s + 100]
        f[s:s + 100] = (w[None, :] * np.exp(kappa * (d[j] @ d.T - 1.0))).sum(1) / w.sum()
    return density(d, w, m, kappa) / float((w[idx] * f).sum() / w[idx].sum())


def tile_starts(L):
    if L <= TILE:
        return [0]
    st = list(range(0, L - TILE + 1, STRIDE))
    if st[-1] + TILE < L:
        st.append(L - TILE)
    return st


def local_modes(d, w, rows, cols, shape, n_emp):
    """Tile modes (ny, nx, 3), centre rows, centre cols, and per-tile (n candidates, used own mode)."""
    H, W = shape
    ys, xs = tile_starts(H), tile_starts(W)
    modes = np.zeros((len(ys), len(xs), 3))
    info = []
    for i, y0 in enumerate(ys):
        for j, x0 in enumerate(xs):
            sel = (rows >= y0) & (rows < y0 + TILE) & (cols >= x0) & (cols < x0 + TILE)
            n = int(sel.sum())
            m, ok = n_emp, False
            if n >= MIN_TILE:
                mm, _, ok = mean_shift(d[sel], w[sel], n_emp)
                if ok:
                    m = mm
            modes[i, j] = unit(m)
            info.append(dict(y0=y0, x0=x0, n=n, own=bool(ok and n >= MIN_TILE)))
    cy = np.array([y + (min(TILE, H) - 1) / 2 for y in ys])
    cx = np.array([x + (min(TILE, W) - 1) / 2 for x in xs])
    return modes, cy, cx, info


def local_at(modes, cy, cx, rows, cols):
    """Bilinear blend of tile modes at pixels (rows, cols), clamped outside the centre grid, renormalised."""
    fy = np.interp(np.asarray(rows, float), cy, np.arange(len(cy)))
    fx = np.interp(np.asarray(cols, float), cx, np.arange(len(cx)))
    y0 = np.minimum(np.floor(fy).astype(int), len(cy) - 1)
    x0 = np.minimum(np.floor(fx).astype(int), len(cx) - 1)
    y1, x1 = np.minimum(y0 + 1, len(cy) - 1), np.minimum(x0 + 1, len(cx) - 1)
    ay, ax = (fy - y0)[:, None], (fx - x0)[:, None]
    m = ((1 - ay) * (1 - ax) * modes[y0, x0] + (1 - ay) * ax * modes[y0, x1] + ay * (1 - ax) * modes[y1, x0]
         + ay * ax * modes[y1, x1])
    return unit(m)


def theta_dperp(v, n):
    """(theta rad, d_perp) of v against unit n (orientation-free)."""
    v, n = np.asarray(v, np.float64), unit(n)
    vn = (v * n).sum(-1)
    dp = np.linalg.norm(v - vn[..., None] * n, axis=-1)
    return np.arctan2(dp, np.abs(vn)), dp
