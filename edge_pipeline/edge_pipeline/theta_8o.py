"""Phase 8o features (METRICS.md "Phase 8o (parallel)"): label-free, per step contour.

side_steps   θ (the angle between the contour's median log-RGB step and ±n) and z⊥ (the step's component off n over its
             noise SE), from Phase 8l's side strips.
clutter      the walkthrough's raw-step density proxy (QUEUE item 10) applied to a contour: the mean of step.raw over the
             pixels 2 < d ≤ 10 px from it.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

SIDE_MIN, SIDE_MAX, SIDE_PX = 3.0, 12.0, 20
MED_SE = 1.2533


def log_var(img: np.ndarray, noise) -> np.ndarray:
    """Per-pixel, per-channel variance of log I under var(I_c) = g_c I_c + r²_c."""
    I = np.maximum(img.astype(np.float64), 1.0)
    return np.stack([(g * I[..., c] + r2) / I[..., c] ** 2 for c, (g, r2) in enumerate(noise)], -1)


def theta_of(delta: np.ndarray, n: np.ndarray, var_b: np.ndarray, var_d: np.ndarray) -> tuple[float, float]:
    """(θ in degrees in [0, 90], z⊥) for step delta, unit n, and per-channel side-median variances var_b, var_d."""
    par = float(delta @ n)
    perp = delta - par * n
    th = float(np.degrees(np.arctan2(np.linalg.norm(perp), abs(par))))
    s2 = float(np.sum((1.0 - n ** 2) * (var_b + var_d)))
    return th, (float(np.linalg.norm(perp) / np.sqrt(s2)) if s2 > 0 else float("nan"))


def side_steps(logp, valid, lab, ids, L4, isd, lvar) -> dict:
    """{contour id: dict(theta, zperp, n_bright, n_dark)}; contours with < SIDE_PX pixels on a side are left out."""
    out = {}
    if not (lab > 0).any():
        return out
    d, (ir, ic) = ndi.distance_transform_edt(lab == 0, return_indices=True)
    gy, gx = np.gradient(L4.astype(np.float64))
    near = lab[ir, ic]
    sel = valid & (d >= SIDE_MIN) & (d <= SIDE_MAX) & (near > 0)
    rr, cc = np.nonzero(sel)
    qr, qc = ir[rr, cc], ic[rr, cc]
    bright = ((rr - qr) * gy[qr, qc] + (cc - qc) * gx[qr, qc]) > 0
    cid = near[rr, cc]
    order = np.lexsort((bright, cid))
    cid, bright, rr, cc = cid[order], bright[order], rr[order], cc[order]
    K = int(lab.max()) + 2
    bounds = np.searchsorted(cid, np.arange(K))
    flat = lab.ravel()
    po = np.argsort(flat, kind="stable")
    fl = flat[po]
    isd_f = isd.reshape(-1, 3)
    for c in ids:
        c = int(c)
        a0, a1 = bounds[c], bounds[c + 1]
        if a1 <= a0:
            continue
        b = bright[a0:a1]
        r_, c_ = rr[a0:a1], cc[a0:a1]
        nb, nd = int(b.sum()), int((~b).sum())
        if nb < SIDE_PX or nd < SIDE_PX:
            continue
        P = logp[r_, c_]
        V = lvar[r_, c_]
        delta = np.median(P[b], 0) - np.median(P[~b], 0)
        vb = MED_SE ** 2 * V[b].mean(0) / nb
        vd = MED_SE ** 2 * V[~b].mean(0) / nd
        px = po[np.searchsorted(fl, c):np.searchsorted(fl, c, side="right")]
        u = np.median(isd_f[px], 0)
        if not np.all(np.isfinite(u)) or np.linalg.norm(u) <= 0 or not np.all(np.isfinite(delta)):
            continue
        th, z = theta_of(delta, u / np.linalg.norm(u), vb, vd)
        out[c] = dict(theta=th, zperp=z, n_bright=nb, n_dark=nd)
    return out


def clutter(lab, ids, raw) -> dict:
    """{contour id: mean of raw over the pixels 2 < d ≤ 10 px from the contour's own pixels}."""
    out = {}
    H, W = lab.shape
    sl = ndi.find_objects(lab)
    raw = raw.astype(bool)
    for c in ids:
        c = int(c)
        s = sl[c - 1]
        if s is None:
            continue
        r0, r1 = max(s[0].start - 11, 0), min(s[0].stop + 11, H)
        c0, c1 = max(s[1].start - 11, 0), min(s[1].stop + 11, W)
        m = lab[r0:r1, c0:c1] == c
        dd = ndi.distance_transform_edt(~m)
        ann = (dd > 2) & (dd <= 10)
        out[c] = float(raw[r0:r1, c0:c1][ann].mean()) if ann.any() else 0.0
    return out
