"""Phase 8r (METRICS.md "Phase 8r (parallel)"): θ under the five measurement factors between Phase 8p's and Phase 8o's
recipes. Label-free.

patch_sides   Q2-point 9 × 9 patches at offset o (12 far, 7.5 near), dark centre by median-compare or gradient, bright =
              mirror of dark (Phase 8p's convention); returns pooled (bright, dark) pixels per contour
strip_sides   theta_8o.side_steps' strips generalised to a band [d_min, d_max]; returns (bright, dark) pixels per contour
local_n       unit(per-channel median of the bundle isd over the contour's own pixels), as Phase 8o
theta         atan2(‖Δ⊥‖, |Δ·n|) in degrees
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

Q_HALF = 4
STRIP_MIN_PX = 20
PATCH_MIN_PX = 2


def theta(delta, n) -> float:
    n = np.asarray(n, float)
    par = float(delta @ n)
    perp = delta - par * n
    return float(np.degrees(np.arctan2(np.linalg.norm(perp), abs(par))))


def step(B, D, stat: str):
    f = np.median if stat == "median" else np.mean
    return f(B, 0) - f(D, 0)


def _box(p, valid, r, c, h=Q_HALF):
    H, W = valid.shape
    r0, r1, c0, c1 = max(r - h, 0), min(r + h + 1, H), max(c - h, 0), min(c + h + 1, W)
    return p[r0:r1, c0:c1][valid[r0:r1, c0:c1]]


def centres(r, c, gy, gx, o, H, W):
    """The two candidate centres round(p ± o·u), as cues.point_steps forms them (u = ∇L4 / ‖∇L4‖); None if ∇ vanishes."""
    ny, nx = gy[r, c], gx[r, c]
    nn = np.hypot(nx, ny)
    if nn < 1e-12:
        return None
    ny, nx = ny / nn, nx / nn
    return [(int(np.clip(round(r + s * o * ny), 0, H - 1)), int(np.clip(round(c + s * o * nx), 0, W - 1))) for s in (1, -1)]


def patch_sides(p, valid, gy, gx, pts, o: float, side: str):
    """pts: [(r, c)] of one contour. Returns (B, D, n_kept, dark_centres) with B, D (k, 3) pooled pixels."""
    from annotate_pairs import patch_stats
    H, W = valid.shape
    bad = np.zeros(valid.shape, bool)
    Bs, Ds, dks = [], [], []
    for r, c in pts:
        cs = centres(r, c, gy, gx, o, H, W)
        if cs is None:
            dks.append(None)
            continue
        if side == "median":
            m = [patch_stats(p, valid, bad, a, b, Q_HALF)[0] for a, b in cs]
            if not all(np.all(np.isfinite(x)) for x in m):
                dks.append(None)
                continue
            dk = cs[0] if m[0].mean() <= m[1].mean() else cs[1]
        else:
            dk = cs[1]                       # the −∇L4 side
        dks.append(dk)
        br, bc = int(np.clip(2 * r - dk[0], 0, H - 1)), int(np.clip(2 * c - dk[1], 0, W - 1))
        D, B = _box(p, valid, dk[0], dk[1]), _box(p, valid, br, bc)
        if len(D) and len(B):
            Bs.append(B)
            Ds.append(D)
    if not Bs:
        return None, None, 0, dks
    return np.concatenate(Bs), np.concatenate(Ds), len(Bs), dks


def strip_sides(p, valid, lab, ids, L4, d_min: float, d_max: float) -> dict:
    """{contour id: (B, D)} for every id (None where a side has < STRIP_MIN_PX pixels), plus counts: {id: (n_b, n_d)}."""
    out, cnt = {}, {}
    if not (lab > 0).any():
        return out, cnt
    d, (ir, ic) = ndi.distance_transform_edt(lab == 0, return_indices=True)
    gy, gx = np.gradient(L4.astype(np.float64))
    near = lab[ir, ic]
    sel = valid & (d >= d_min) & (d <= d_max) & (near > 0)
    rr, cc = np.nonzero(sel)
    qr, qc = ir[rr, cc], ic[rr, cc]
    bright = ((rr - qr) * gy[qr, qc] + (cc - qc) * gx[qr, qc]) > 0
    cid = near[rr, cc]
    order = np.lexsort((bright, cid))
    cid, bright, rr, cc = cid[order], bright[order], rr[order], cc[order]
    bounds = np.searchsorted(cid, np.arange(int(lab.max()) + 2))
    for c in ids:
        c = int(c)
        a0, a1 = bounds[c], bounds[c + 1]
        b = bright[a0:a1]
        nb, nd = int(b.sum()), int((~b).sum())
        cnt[c] = (nb, nd)
        if nb < STRIP_MIN_PX or nd < STRIP_MIN_PX:
            out[c] = None
            continue
        P = p[rr[a0:a1], cc[a0:a1]]
        out[c] = (P[b], P[~b])
    return out, cnt


def local_n(lab, isd, ids) -> dict:
    flat = lab.ravel()
    po = np.argsort(flat, kind="stable")
    fl = flat[po]
    isd_f = isd.reshape(-1, 3)
    out = {}
    for c in ids:
        c = int(c)
        px = po[np.searchsorted(fl, c):np.searchsorted(fl, c, side="right")]
        u = np.median(isd_f[px], 0)
        out[c] = u / np.linalg.norm(u) if np.all(np.isfinite(u)) and np.linalg.norm(u) > 0 else None
    return out
