"""Shadow-selective ISD recalibration (METRICS.md "Shadow-selective ISD recalibration"; generalises Maxwell et al. 2019
section 3.2). OpenCV and numpy only.

Candidates: edge centres (local |v| maxima along e), then F1 beta < 0.5, F2 uniform flanks (1.4826 MAD <= 0.05 per
channel in t in [-12,-6] and [6,12]), F3 Delta >= 0.3 in every channel, F4 Delta^ . g <= 0.9985, F5 angle(Delta^, n_map)
<= 5 deg. Weight s |Delta|, s = clip((1.83 - r)/0.83, 0, 1). 3D mean shift (Gaussian, h 0.15) on Delta; fallback; 5 deg cap.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import edge_profile as EP
from . import isd_recal as IR

G = np.ones(3) / np.sqrt(3.0)
FL_L = EP.T <= -6
FL_R = EP.T >= 6
H_BW = 0.15
MAD_MAX, STEP_MIN, GREY_DOT, CONE_DEG = 0.05, 0.3, 0.9985, 5.0
MIN_CAND, MIN_SHARE, GREY_MAP_DEG, CAP_DEG = 50, 0.3, 3.1, 5.0
R_SHARP = 1.83


def edge_centres(vmag, e_angle):
    vm = np.ascontiguousarray(vmag, np.float32)
    H, W = vm.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ca, sa = np.cos(e_angle).astype(np.float32), np.sin(e_angle).astype(np.float32)
    plus = cv2.remap(vm, xx + ca, yy + sa, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    minus = cv2.remap(vm, xx - ca, yy - sa, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return np.isfinite(vm) & (vm > 0) & (vm > minus) & (vm >= plus)


def mad(x, axis):
    med = np.median(x, axis=axis, keepdims=True)
    return 1.4826 * np.median(np.abs(x - med), axis=axis)


def filters(P, n_pix, r) -> dict:
    """P (N, 49, 3) profiles, n_pix (N, 3) per-pixel ISD, r (N,) k3/k9 ratio -> flags F1-F4, Delta, s."""
    P = np.asarray(P, np.float64)
    beta = EP.descriptors(EP.project(P, n_pix))["beta"]
    L, R = P[:, FL_L, :], P[:, FL_R, :]
    F2 = (mad(L, 1) <= MAD_MAX).all(1) & (mad(R, 1) <= MAD_MAX).all(1)
    mL, mR = np.median(L, 1), np.median(R, 1)
    right = mR.mean(1) > mL.mean(1)
    delta = np.where(right[:, None], mR - mL, mL - mR)
    nd = np.linalg.norm(delta, axis=1)
    dhat = delta / np.where(nd > 0, nd, 1.0)[:, None]
    F3 = (delta >= STEP_MIN).all(1)
    F4 = dhat @ G <= GREY_DOT
    s = np.clip((R_SHARP - np.asarray(r, float)) / (R_SHARP - 1.0), 0.0, 1.0)
    s = np.where(np.isfinite(s), s, 0.0)
    return dict(beta=beta, F1=beta < 0.5, F2=F2, F3=F3, F4=F4, delta=delta, dhat=dhat, s=s)


def in_cone(dhat, n_map, deg=CONE_DEG):
    return dhat @ IR.unit(n_map) >= np.cos(np.deg2rad(deg))


def mean_shift_3d(X, w, M0, h=H_BW, tol=1e-9, max_it=1000):
    M = np.asarray(M0, np.float64)
    for it in range(1, max_it + 1):
        k = w * np.exp(-((X - M) ** 2).sum(1) / (2 * h * h))
        s = k.sum()
        if not s > 0:
            return M, it, False
        Mn = (k[:, None] * X).sum(0) / s
        step = np.linalg.norm(Mn - M)
        M = Mn
        if step < tol:
            return M, it, True
    return M, max_it, True


def cap_toward(a, b, deg=CAP_DEG):
    a, b = IR.unit(a), IR.unit(b)
    om = np.arccos(np.clip(a @ b, -1, 1))
    if om <= np.deg2rad(deg) or om < 1e-15:
        return b
    t = np.deg2rad(deg) / om
    return IR.unit((np.sin((1 - t) * om) * a + np.sin(t * om) * b) / np.sin(om))


def rotation(a, b):
    """Rotation matrix taking unit a to unit b about a x b (Rodrigues); identity if a == b."""
    a, b = IR.unit(a), IR.unit(b)
    k = np.cross(a, b)
    s, c = np.linalg.norm(k), float(a @ b)
    if s < 1e-15:
        return np.eye(3)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]) / s
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def estimate(delta, w, n_map, start=None) -> dict:
    """3D estimate with fallback and cap. Returns n_sel, n_sel_raw, D_sel, inliers, share, fallback reason (None if applied)."""
    n_map = IR.unit(n_map)
    out = dict(n_cand=int(len(delta)), n_sel=n_map.tolist(), n_sel_raw=None, D_sel=float("nan"), n_inliers=0, share=0.0,
               fallback=None, iterations=0, M=None)
    if IR.angle_deg(n_map, G) <= GREY_MAP_DEG:
        out["fallback"] = "map near grey"
        return out
    if len(delta) < MIN_CAND:
        out["fallback"] = "too few candidates"
        return out
    if not w.sum() > 0:
        out["fallback"] = "zero weight"
        return out
    nd = np.linalg.norm(delta, axis=1)
    M0 = n_map * EP.weighted_quantile(nd, w, 0.5) if start is None else np.asarray(start, float)
    M, it, ok = mean_shift_3d(delta, w, M0)
    out["iterations"] = it
    if not ok:
        out["fallback"] = "no kernel support"
        return out
    inl = np.linalg.norm(delta - M, axis=1) <= 2 * H_BW
    share = float(w[inl].sum() / w.sum())
    out.update(M=M.tolist(), n_inliers=int(inl.sum()), share=share, n_sel_raw=IR.unit(M).tolist())
    if share < MIN_SHARE:
        out["fallback"] = "inlier share < 0.3"
        return out
    out["n_sel"] = cap_toward(n_map, IR.unit(M)).tolist()
    out["D_sel"] = float(np.linalg.norm(M))
    return out


def estimate_2d(dhat, w, n_map) -> dict:
    n_map = IR.unit(n_map)
    out = dict(n_sel=n_map.tolist(), n_sel_raw=None, share=0.0, fallback=None)
    if IR.angle_deg(n_map, G) <= GREY_MAP_DEG:
        out["fallback"] = "map near grey"
        return out
    if len(dhat) < MIN_CAND or not w.sum() > 0:
        out["fallback"] = "too few candidates" if len(dhat) < MIN_CAND else "zero weight"
        return out
    m, it, ok = IR.mean_shift(dhat, w, n_map)
    if not ok:
        out["fallback"] = "no kernel support"
        return out
    inl = dhat @ m >= np.cos(np.deg2rad(2.0))
    share = float(w[inl].sum() / w.sum())
    out.update(n_sel_raw=m.tolist(), share=share)
    if share < MIN_SHARE:
        out["fallback"] = "inlier share < 0.3"
        return out
    out["n_sel"] = cap_toward(n_map, m).tolist()
    return out
