import numpy as np
from scipy import ndimage as ndi
from skimage.feature import canny
from common import nsmooth

def accepted(L, valid, s, r_hi, r_lo, r_step, d_mult=3.0, a_min=4.0):
    """Canny at sigma s with scale-normalised absolute thresholds + two-sided wide-support step test."""
    k = 8 / (s * np.sqrt(2 * np.pi))
    E = canny(L, sigma=s, low_threshold=k * np.log(r_lo), high_threshold=k * np.log(r_hi), mask=valid)
    S = nsmooth(L, valid, s); gr, gc = ndi.sobel(S, 0), ndi.sobel(S, 1)
    rr, cc = np.nonzero(E)
    n = np.hypot(gr[rr, cc], gc[rr, cc]) + 1e-12; nr, nc = gr[rr, cc] / n, gc[rr, cc] / n
    a = max(s, a_min); d = d_mult * a; Sa = nsmooth(L, valid, a)
    P = ndi.map_coordinates(Sa, [rr + d * nr, cc + d * nc], order=1, mode="nearest")
    Q = ndi.map_coordinates(Sa, [rr - d * nr, cc - d * nc], order=1, mode="nearest")
    dc = P - Q
    ok = dc >= np.log(r_step)
    M = np.zeros(L.shape, bool); M[rr[ok], cc[ok]] = True
    C = np.zeros(L.shape, np.float32); C[rr[ok], cc[ok]] = dc[ok]
    return M, C

def step_edges3(L, valid, sigmas=(2, 4, 8, 16), r_hi=1.5, r_lo=1.25, r_step=1.4, r_step_top=1.6):
    """v3 = v1 + scale persistence: an edge at scale s is kept only if the next coarser scale also has an
    accepted step within max(3, s/2) px; the coarsest scale uses a stricter step threshold instead.
    Then fine->coarse fill-in, so each edge is reported once, at the finest persistent scale."""
    acc = {}
    for i, s in enumerate(sigmas):
        acc[s] = accepted(L, valid, s, r_hi, r_lo, r_step_top if i == len(sigmas) - 1 else r_step)
    kept = np.zeros(L.shape, bool); scale = np.zeros(L.shape, np.float32); contrast = np.zeros(L.shape, np.float32)
    for i, s in enumerate(sigmas):
        M, C = acc[s]
        if i < len(sigmas) - 1:
            nxt = acc[sigmas[i + 1]][0]
            M = M & (ndi.distance_transform_edt(~nxt) <= max(3.0, s / 2))
        if kept.any():
            M = M & (ndi.distance_transform_edt(~kept) > s)
        kept |= M; scale[M] = s; contrast[M] = C[M]
    return kept, scale, contrast
