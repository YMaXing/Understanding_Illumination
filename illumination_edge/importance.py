"""Importance of an illumination boundary for the smoothness loss: the scale-space step s(sigma*).

Image-only (no ISD, no detector). L = mean over channels of log(max(I, 1)), smoothed with a Gaussian of sigma*.
  pair_s     per pair: the profile of L_sigma along the A-B segment (0.5 px steps), extended 2 sigma* + 1 px beyond both
             ends; edge = max |d/dt| inside the segment; s = L_sigma(t_e - 2 sigma*) - L_sigma(t_e + 2 sigma*), so A minus
             B (lit minus shadow on an i pair). Standard error from the noise model: the variance of L at a point is
             mean_c var(I_c)/I_c^2 / 3 (mean of 3 channels) times 1/(4 pi sigma^2) after smoothing (white noise); the two
             points are 4 sigma* apart, correlation exp(-2).
  pixel_s    per detection pixel: n = gradient direction of L_sigma; |L_sigma(p + 2 sigma* n) - L_sigma(p - 2 sigma* n)|.
  gt_s_*     synthetic: the same construction on the exact injected log change (benchmark v2: the model factor
             k_c = exp(-s n_c)(1 + gamma (exp(s n_c) - 1)), n = the injected ISD) or, for stress sets, on the smoothed
             difference of the two images' L (texture cancels; noise is reduced by the smoothing).
Weights: w = s^2 (quadratic smoothness loss) and |s| (total variation).
"""

import numpy as np
from scipy import ndimage as ndi
import cv2

SIGMAS = (2.0, 4.0, 8.0)


def lum(img):
    return np.log(np.maximum(img.astype(np.float64), 1.0)).mean(-1).astype(np.float32)


def smooth(L, sigma):
    return cv2.GaussianBlur(L.astype(np.float32), (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def var_L(img_s, noise):
    """Per-pixel variance of L (before spatial smoothing) from the noise model, at smoothed intensities img_s."""
    I = np.maximum(img_s.astype(np.float64), 1.0)
    return np.mean([(g * I[..., c] + r2) / I[..., c] ** 2 for c, (g, r2) in enumerate(noise)], 0) / 3.0


def pair_s(Ls, q, sigma, img_s=None, noise=None):
    """(s, t_edge, se) for one pair at scale sigma. Ls = smooth(lum(img), sigma); img_s = image smoothed at sigma."""
    ar, ac, br, bc = (float(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
    Lseg = float(np.hypot(br - ar, bc - ac))
    u = np.array([br - ar, bc - ac]) / max(Lseg, 1e-9)
    ext = 2 * sigma + 1
    t = np.arange(-ext, Lseg + ext + 1e-9, 0.5)
    rr, cc = ar + t * u[0], ac + t * u[1]
    prof = ndi.map_coordinates(Ls, [rr, cc], order=1, mode="nearest")
    g = np.abs(np.gradient(prof, 0.5))
    inside = (t >= 0) & (t <= Lseg)
    te = float(t[inside][np.argmax(g[inside])])
    at = lambda x: float(ndi.map_coordinates(Ls, [[ar + x * u[0]], [ac + x * u[1]]], order=1, mode="nearest")[0])
    s = at(te - 2 * sigma) - at(te + 2 * sigma)
    se = float("nan")
    if img_s is not None and noise is not None:
        v = []
        for x in (te - 2 * sigma, te + 2 * sigma):
            I = np.array([ndi.map_coordinates(img_s[..., c], [[ar + x * u[0]], [ac + x * u[1]]], order=1, mode="nearest")[0]
                          for c in range(3)])
            v.append(var_L(I[None, None], noise)[0, 0] / (4 * np.pi * sigma ** 2))
        rho = np.exp(-2.0)
        se = float(np.sqrt(max(v[0] + v[1] - 2 * rho * np.sqrt(v[0] * v[1]), 0)))
    return s, te, se


def pixel_s(Ls, rows, cols, sigma):
    """|s| at the given pixels: L_sigma difference 2 sigma on either side along the L_sigma gradient."""
    gy, gx = np.gradient(Ls)
    nx, ny = gx[rows, cols], gy[rows, cols]
    nn = np.maximum(np.hypot(nx, ny), 1e-12)
    nx, ny = nx / nn, ny / nn
    d = 2 * sigma
    a = ndi.map_coordinates(Ls, [rows + d * ny, cols + d * nx], order=1, mode="nearest")
    b = ndi.map_coordinates(Ls, [rows - d * ny, cols - d * nx], order=1, mode="nearest")
    return np.abs(a - b).astype(np.float32)


def model_logchange(gt, isd):
    """Benchmark v2: exact mean-over-channels log factor of the injected shadow (scalar-s base set)."""
    import make_benchmark as MB
    import common as C
    Rm = MB.rotation(gt["axis"], float(gt["delta"]))
    n = C.unit(isd.astype(np.float64) @ Rm.T)
    s = float(gt["s"])
    v = s * n
    gam = gt["gamma"].astype(np.float64)[..., None]
    return (-v + np.log1p(gam * np.expm1(v))).mean(-1).astype(np.float32)


def gt_s(D, rows, cols, sigma):
    """|s| of a log-change map D (exact or a difference of L) at boundary pixels."""
    return pixel_s(smooth(D, sigma), rows, cols, sigma)
