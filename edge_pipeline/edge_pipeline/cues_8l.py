"""Phase 8l cues (METRICS.md "Phase 8l (parallel)"): label-free, per step contour.

texture_features   Part 1: texture continuity on log-image gradients across the contour.
sidedness          Part 2: the shadow detector's probability on the darker and brighter side (Q2 points, 4–8 px strips).
orientations       Part 3: the contour's edge-normal axis (doubled-angle mean of the L₄ gradient orientation).
shadow_angle       Part 3: each contour's angle to the image's dominant confident-shadow orientation.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

SIDE_MIN, SIDE_MAX, SIDE_PX = 3.0, 12.0, 20
N_ORI = 8
SMOOTH_Z2 = 4.0


def log_y_gradient(img: np.ndarray, valid: np.ndarray, noise) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(|∇ℓY|, orientation mod π, z = |∇ℓY| / σ_∇, ok) with ℓY = log of the channel mean and σ²_∇ the noise-only
    expected gradient energy from var(ℓY) = Σ_c (g_c I_c + r²_c) / 9 / Y²."""
    I = img.astype(np.float64)
    Y = np.maximum(I.mean(-1), 1e-6)
    lY = np.log(Y)
    vY = sum(g * np.maximum(I[..., c], 0) + r2 for c, (g, r2) in enumerate(noise)) / 9.0
    vl = vY / Y ** 2
    H, W = Y.shape
    gx = np.zeros((H, W))
    gy = np.zeros((H, W))
    gx[:, 1:-1] = (lY[:, 2:] - lY[:, :-2]) / 2
    gy[1:-1] = (lY[2:] - lY[:-2]) / 2
    s2 = np.full((H, W), np.inf)
    s2[1:-1, 1:-1] = (vl[1:-1, 2:] + vl[1:-1, :-2] + vl[2:, 1:-1] + vl[:-2, 1:-1]) / 4
    ok = np.zeros((H, W), bool)
    ok[1:-1, 1:-1] = valid[1:-1, 2:] & valid[1:-1, :-2] & valid[2:, 1:-1] & valid[:-2, 1:-1] & valid[1:-1, 1:-1]
    mag = np.hypot(gx, gy)
    ori = np.mod(np.arctan2(gy, gx), np.pi)
    z = mag / np.sqrt(s2)
    return mag, ori, z, ok


def ks_stat(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.sort(a), np.sort(b)
    x = np.concatenate([a, b])
    fa = np.searchsorted(a, x, side="right") / len(a)
    fb = np.searchsorted(b, x, side="right") / len(b)
    return float(np.abs(fa - fb).max())


def texture_features(img, valid, lab, ids, noise, L4) -> dict:
    """{contour id: tex_orient, tex_mag, tex_dist, both_smooth, z2med_bright, z2med_dark, n_bright, n_dark}."""
    mag, ori, z, ok = log_y_gradient(img, valid, noise)
    H, W = lab.shape
    out = {}
    if not (lab > 0).any():
        return out
    d, (ir, ic) = ndi.distance_transform_edt(lab == 0, return_indices=True)
    gy, gx = np.gradient(L4.astype(np.float64))
    near_c = lab[ir, ic]
    sel = ok & (d >= SIDE_MIN) & (d <= SIDE_MAX) & (near_c > 0) & np.isfinite(z)
    rr, cc = np.nonzero(sel)
    qr, qc = ir[rr, cc], ic[rr, cc]
    side = ((rr - qr) * gy[qr, qc] + (cc - qc) * gx[qr, qc]) > 0          # True = bright side
    cid = near_c[rr, cc]
    m, o, zz = mag[rr, cc], ori[rr, cc], z[rr, cc]
    ob = np.minimum((o / np.pi * N_ORI).astype(int), N_ORI - 1)
    order = np.lexsort((side, cid))
    cid, side, m, ob, zz = cid[order], side[order], m[order], ob[order], zz[order]
    bounds = np.searchsorted(cid, np.arange(int(lab.max()) + 2))
    for c in ids:
        c = int(c)
        a0, a1 = bounds[c], bounds[c + 1]
        if a1 <= a0:
            continue
        s, mm, bb, z_ = side[a0:a1], m[a0:a1], ob[a0:a1], zz[a0:a1]
        B, D = s, ~s
        if B.sum() < SIDE_PX or D.sum() < SIDE_PX:
            continue
        hb = np.bincount(bb[B], weights=mm[B], minlength=N_ORI)
        hd = np.bincount(bb[D], weights=mm[D], minlength=N_ORI)
        if hb.sum() <= 0 or hd.sum() <= 0:
            continue
        to = 0.5 * float(np.abs(hb / hb.sum() - hd / hd.sum()).sum())
        lz_b, lz_d = np.log2(np.maximum(z_[B], 1e-6)), np.log2(np.maximum(z_[D], 1e-6))
        tm = ks_stat(lz_b, lz_d)
        zb, zd = float(np.median(z_[B] ** 2)), float(np.median(z_[D] ** 2))
        out[c] = dict(tex_orient=to, tex_mag=tm, tex_dist=(to + tm) / 2, both_smooth=float(zb <= SMOOTH_Z2 and zd <= SMOOTH_Z2),
                      z2med_bright=zb, z2med_dark=zd, n_bright=int(B.sum()), n_dark=int(D.sum()))
    return out


def sidedness(prob: np.ndarray, pts: dict) -> dict:
    """{contour id: shadow_pdark, shadow_pbright, shadow_sdiff, n}: per Q2 darkening point, the mean probability over the
    5 × 5 strip 4–8 px towards its dark centre (lateral −2..2) and on the mirrored side; contour medians."""
    pb = prob.astype(np.float64)
    H, W = pb.shape
    dd, ll = np.meshgrid(np.arange(4, 9, dtype=float), np.arange(-2, 3, dtype=float), indexing="ij")
    acc = {}
    for r0, c0, s, cid, dr, dc in zip(pts["pr"], pts["pc"], pts["depth"], pts["contour"], pts["dark_r"], pts["dark_c"]):
        if not s < 0:
            continue
        v = np.array([dr - r0, dc - c0], float)
        n_ = np.linalg.norm(v)
        if n_ < 1e-6:
            continue
        v /= n_
        t = np.array([-v[1], v[0]])
        vals = []
        for sgn in (1.0, -1.0):
            yy = np.clip(np.round(r0 + sgn * dd * v[0] + ll * t[0]).astype(int), 0, H - 1)
            xx = np.clip(np.round(c0 + sgn * dd * v[1] + ll * t[1]).astype(int), 0, W - 1)
            vals.append(float(pb[yy, xx].mean()))
        acc.setdefault(int(cid), []).append(vals)
    out = {}
    for c, v in acc.items():
        a = np.array(v)
        out[c] = dict(shadow_pdark=float(np.median(a[:, 0])), shadow_pbright=float(np.median(a[:, 1])),
                      shadow_sdiff=float(np.median(a[:, 0] - a[:, 1])), n=len(a))
    return out


def orientations(L4: np.ndarray, lab: np.ndarray, ids) -> dict:
    """{contour id: (axis angle in [0, π), resultant length R in [0, 1], pixel count)}: the |∇L₄|-weighted doubled-angle
    mean of the gradient orientation over the contour's pixels."""
    gy, gx = np.gradient(L4.astype(np.float64))
    w = np.hypot(gx, gy)
    a2 = 2 * np.arctan2(gy, gx)
    flat = lab.ravel()
    K = int(lab.max()) + 1
    C = np.bincount(flat, weights=(w * np.cos(a2)).ravel(), minlength=K)
    S = np.bincount(flat, weights=(w * np.sin(a2)).ravel(), minlength=K)
    Wt = np.bincount(flat, weights=w.ravel(), minlength=K)
    n = np.bincount(flat, minlength=K)
    out = {}
    for c in ids:
        c = int(c)
        if Wt[c] <= 0:
            continue
        out[c] = (float(np.mod(np.arctan2(S[c], C[c]) / 2, np.pi)), float(np.hypot(S[c], C[c]) / Wt[c]), int(n[c]))
    return out


def shadow_angle(ori: dict, confident: set, min_conf: int = 3) -> dict:
    """{contour id: angle in degrees [0, 90] to the dominant orientation of the image's confident shadow contours
    (doubled-angle mean weighted by pixel count × resultant length; a confident contour's own term left out)}."""
    vec = {c: np.array([np.cos(2 * a), np.sin(2 * a)]) * n * R for c, (a, R, n) in ori.items() if c in confident}
    tot = sum(vec.values(), np.zeros(2))
    out = {}
    for c, (a, R, n) in ori.items():
        v = tot - vec[c] if c in vec else tot
        k = len(vec) - (1 if c in vec else 0)
        if k < min_conf or np.hypot(*v) <= 0:
            continue
        dom = np.arctan2(v[1], v[0]) / 2
        diff = abs(np.mod(a - dom + np.pi / 2, np.pi) - np.pi / 2)
        out[c] = float(np.degrees(diff))
    return out
