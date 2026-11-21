"""Copies of the frozen material detector with one change: alpha may be a scalar or a per-pixel map (U1).

  boundary_strength  = log_chromaticity/material_edges.boundary_strength, alpha scalar or (H, W) array
  detect_parts       = the parts of material_edges.detect that material_h29 reads (fine pass, coarse pass, coarse
                       edges, fine edges & support = the step - material base); the coarse pass gets alpha
                       downsampled to half resolution (INTER_AREA, as the ISD map is) when alpha is a map
  material_h29       = candidates_v2.material_h29 on top of detect_parts, reusing the fine pass (material_h29 computes
                       the identical fine pass twice)

Parity (study1/run_arm.py parity): at alpha = 0.06 every output equals the frozen functions bit for bit.
"""

import cv2
import numpy as np
from scipy import ndimage as ndi

import s1common  # noqa: F401  (sys.path)
import common as C

ME = C.ME
LO, HI, H29_SKIP, MIN_LEN = 2.0, 4.0, 8.0, 10


def _alpha_arg(alpha, shape):
    if np.isscalar(alpha):
        return float(alpha)
    a = np.asarray(alpha, np.float32)
    assert a.shape == tuple(shape), (a.shape, shape)
    return a


def boundary_strength(img, isd, radius=5.0, n_orient=8, alpha=0.06, floor=0.03, guard=1.5, noise=None, keep_all=False):
    """material_edges.boundary_strength with alpha scalar or per-pixel. keep_all: also return per-orientation dmu, dpar,
    TL + TR, Dmu, Dtex (lists over orientations) for the diagnostics."""
    H, W, _ = img.shape
    alpha = _alpha_arg(alpha, (H, W))
    I = img.astype(np.float64)
    valid = np.all((I > 0) & (I < 65000), axis=-1)
    p = np.log(np.maximum(I, 1.0))
    p -= p[valid].mean(axis=0)

    noise = noise or ME.estimate_noise(img)
    var_log = np.stack([(g * I[..., c] + r2) / np.maximum(I[..., c], 1.0) ** 2
                        for c, (g, r2) in enumerate(noise)], -1).mean(-1)
    inv = np.where(valid, 1.0 / var_log, 0.0)
    k = inv[valid].mean()
    w = inv / k

    u = isd.astype(np.float64)
    u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)

    chans = [w] + [w * p[..., c] for c in range(3)] + \
            [w * p[..., a] * p[..., b] for a, b in zip(*ME.IU)] + [valid.astype(np.float64)]
    chans = [c.astype(np.float32) for c in chans]
    u = u.astype(np.float32)
    pairs, thetas = ME.half_disk_kernels(radius, n_orient, guard)

    best, best_t, best_mu, best_par = (np.zeros((H, W), np.float32) for _ in range(4))
    allo = dict(dmu=[], dpar=[], T=[], Dmu=[], Dtex=[]) if keep_all else None
    for t, (kL, kR) in zip(thetas, pairs):
        mL, SL, wL, nL = ME._side([ME.conv(f, kL) for f in chans])
        mR, SR, wR, nR = ME._side([ME.conv(f, kR) for f in chans])
        dm = [a - b for a, b in zip(mL, mR)]
        dpar = sum(u[..., c] * dm[c] for c in range(3))
        dmu = np.sqrt(np.maximum(sum(x * x for x in dm) - dpar ** 2, 0))
        TL = np.maximum(ME._inplane_trace(SL, u) - 2 * nL / (k * wL), 0)
        TR = np.maximum(ME._inplane_trace(SR, u) - 2 * nR / (k * wR), 0)
        gap = np.maximum(dmu - alpha * np.abs(dpar), 0)
        Dmu = gap / np.sqrt(floor ** 2 + (TL + TR) / 4)
        Dtex = 0.5 * np.abs(np.log((TL / 2 + floor ** 2) / (TR / 2 + floor ** 2)))
        D = np.hypot(Dmu, Dtex)
        upd = D > best
        best[upd], best_t[upd] = D[upd], t
        best_mu[upd], best_par[upd] = dmu[upd], np.abs(dpar)[upd]
        if keep_all:
            allo["dmu"].append(dmu.astype(np.float32))
            allo["dpar"].append(dpar.astype(np.float32))
            allo["T"].append((TL + TR).astype(np.float32))
            allo["Dmu"].append(Dmu.astype(np.float32))
            allo["Dtex"].append(Dtex.astype(np.float32))
    best[~valid] = 0
    out = dict(strength=best, theta=best_t, dmu=best_mu, dpar=best_par, valid=valid)
    if keep_all:
        out["all"] = allo
        out["thetas"] = thetas
    return out


def detect_parts(img, isd, alpha=0.06, floor=0.03, fine_radius=4.0, coarse_radius=6.0, lo=LO, hi=HI, snap=3,
                 min_len=MIN_LEN, n_orient=8):
    """material_edges.detect (same steps, same order); also returns the fine pass and the noise model."""
    H, W = img.shape[:2]
    noise = ME.estimate_noise(img)
    fine = boundary_strength(img, isd, fine_radius, n_orient, alpha, floor, guard=1.5, noise=noise)

    small = cv2.resize(img.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    small_isd = cv2.resize(isd.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    a_small = alpha if np.isscalar(alpha) else cv2.resize(np.asarray(alpha, np.float32), (W // 2, H // 2),
                                                          interpolation=cv2.INTER_AREA)
    coarse = boundary_strength(small, small_isd, coarse_radius, n_orient, a_small, floor,
                               guard=1.0, noise=[(g / 4, r2 / 4) for g, r2 in noise])
    up = lambda x: cv2.resize(x.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    Sc = up(coarse["strength"])
    Tc = (np.arctan2(up(np.sin(2 * coarse["theta"])), up(np.cos(2 * coarse["theta"]))) / 2) % np.pi

    coarse_edges = ME.thin_edges(Sc, Tc, lo, hi, min_len)
    support = cv2.dilate(coarse_edges.astype(np.uint8), np.ones((2 * snap + 1,) * 2, np.uint8)) > 0
    edges = ME.thin_edges(fine["strength"], fine["theta"], lo, lo, 0) & support
    lab, n = ndi.label(edges, structure=np.ones((3, 3)))
    if n:
        edges &= (np.bincount(lab.ravel(), minlength=n + 1) >= min_len)[lab] & (lab > 0)
    strength = np.where(support, fine["strength"], 0).astype(np.float32)
    return dict(edges=edges, strength=strength, coarse_edges=coarse_edges, fine_strength=fine["strength"],
                coarse_strength=Sc, valid=fine["valid"], fine=fine, noise=noise)


def material_h29(img, isd, alpha=0.06, return_parts=False):
    """candidates_v2.material_h29 (H29 material, step - material material) with alpha passed to both passes."""
    r = detect_parts(img, isd, alpha=alpha)
    fine = r["fine"]
    support = cv2.dilate(r["coarse_edges"].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    S, T = fine["strength"], fine["theta"]
    H, W = S.shape
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float32)
    dy, dx = np.sin(T), np.cos(T)
    a = ndi.map_coordinates(S, [rr + dy, cc + dx], order=1, mode="nearest")
    b = ndi.map_coordinates(S, [rr - dy, cc - dx], order=1, mode="nearest")
    fcand = (S * ((S >= a) & (S >= b))) > LO
    f16 = r["fine_strength"].astype(np.float16).astype(np.float32)
    pre = fcand & (support | (f16 >= H29_SKIP))
    lab, n = ndi.label(pre, structure=np.ones((3, 3)))
    ln = np.bincount(lab.ravel(), minlength=n + 1)
    ln[0] = 0
    out = (pre & (ln >= MIN_LEN)[lab], r["edges"].astype(bool))
    return (out + (r,)) if return_parts else out
