"""Soft step detector (Continuous base Phase 1b; METRICS.md "Continuous base, Phase 1b").

The frozen step detector's evidence with every hard decision replaced by a soft one:
  g_s   = logistic((mag_s / k_s - m_g) / 0.05)                 soft hysteresis band (m_g = 0.30 + delta)
  dc_s  = |S_a(p + d n_s) - S_a(p - d n_s)|, a = max(s, 4), d = 3a, n_s the scale's own unit gradient direction
  t_s   = logistic((dc_s - m_t) / 0.05)                         soft step test (m_t = ln 1.4 + delta)
  e_s   = g_s t_s            (variant r: also x q_s = clip(2 - dc2_s / (dc_s + 1e-3), 0, 1), dc2_s at +-2d)
  e'_2  = e_2;  e'_s = e_s (1 - F_s),  F_s = disk max filter (radius 2s) of max over finer scales of e'
  s     = max over scales of e'_s
No NMS, hysteresis, threshold, morphology or distance test. Every map is 0 at invalid pixels.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from . import continuous_base as CB
from .canny_edges import smooth_and_gradient

SIGMAS = (2.0, 4.0, 8.0, 16.0)
M_G, M_T, WIDTH = 0.30, float(np.log(1.4)), 0.05


def ad(sigma: float) -> tuple[float, float]:
    a = max(sigma, 4.0)
    return a, 3.0 * a


def disk_max(x: np.ndarray, r: int) -> np.ndarray:
    """Exact max filter over the disk dx^2 + dy^2 <= r^2, zero outside the image: the max over row offsets dy of the
    row-wise running max of half-width floor(sqrt(r^2 - dy^2)), shifted by dy."""
    r = int(r)
    H, W = x.shape
    rowmax = {}
    out = np.zeros_like(x)
    for dy in range(-r, r + 1):
        hw = int(np.floor(np.sqrt(r * r - dy * dy) + 1e-9))
        if hw not in rowmax:
            rowmax[hw] = ndi.maximum_filter1d(x, size=2 * hw + 1, axis=1, mode="constant", cval=0.0)
        m = rowmax[hw]
        # out[y] = max(out[y], m[y + dy])
        if dy >= 0:
            if dy < H:
                np.maximum(out[:H - dy], m[dy:], out=out[:H - dy])
        else:
            if -dy < H:
                np.maximum(out[-dy:], m[:H + dy], out=out[-dy:])
    return out


def disk_footprint(r: int) -> np.ndarray:
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return xx * xx + yy * yy <= r * r


def evidence(L: np.ndarray, valid: np.ndarray) -> dict:
    """Delta-independent per-scale evidence: E_s = mag_s / k_s, dc_s, dc2_s (float64), plus validity."""
    sm = {}
    for s in sorted(set(SIGMAS) | {ad(s)[0] for s in SIGMAS}):
        sm[s] = smooth_and_gradient(L, valid, s)
    H, W = L.shape
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float64)
    out = dict(valid=valid, E={}, dc={}, dc2={})
    for s in SIGMAS:
        S, gr, gc, mag, _ = sm[s]
        n = np.hypot(gr, gc) + 1e-12
        nr, nc = gr / n, gc / n
        a, d = ad(s)
        Sa = sm[a][0]
        for key, dd in (("dc", d), ("dc2", 2 * d)):
            P = ndi.map_coordinates(Sa, [rr + dd * nr, cc + dd * nc], order=1, mode="nearest")
            Q = ndi.map_coordinates(Sa, [rr - dd * nr, cc - dd * nc], order=1, mode="nearest")
            out[key][s] = np.abs(P - Q)
        out["E"][s] = mag / CB.exact_k(s)
    return out


def logistic(z):
    return 0.5 * (1 + np.tanh(np.asarray(z, np.float64) / 2))


def soft_maps(ev: dict, delta: float = 0.0, ramp: bool = False) -> dict:
    """{'e': {s: e'_s float32}, 's': base map float32} for one midpoint shift delta and variant."""
    valid = ev["valid"]
    mg, mt = M_G + delta, M_T + delta
    ep, acc = {}, None
    for s in SIGMAS:
        e = logistic((ev["E"][s] - mg) / WIDTH) * logistic((ev["dc"][s] - mt) / WIDTH)
        if ramp:
            e = e * np.clip(2 - ev["dc2"][s] / (ev["dc"][s] + 1e-3), 0, 1)
        e = np.where(valid, e, 0.0)
        if acc is not None:
            e = e * (1 - disk_max(acc, int(round(2 * s))))
        ep[s] = e
        acc = e if acc is None else np.maximum(acc, e)
    return dict(e={s: v.astype(np.float32) for s, v in ep.items()}, s=acc.astype(np.float32))
