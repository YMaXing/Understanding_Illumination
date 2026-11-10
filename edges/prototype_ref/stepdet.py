import numpy as np
from scipy import ndimage as ndi
from skimage.feature import canny
from common import nsmooth

def step_edges(L, valid, sigmas=(2, 4, 8, 16), r_hi=1.5, r_lo=1.25, r_step=1.4, d_mult=3.0, a_min=4.0):
    """Multi-scale Canny (scale-normalised absolute thresholds) + wide-support two-sided step test.
    Returns kept mask, selected scale per pixel (0 = none), step contrast (log units) per pixel."""
    H, W = L.shape
    kept = np.zeros((H, W), bool); scale = np.zeros((H, W), np.float32); contrast = np.zeros((H, W), np.float32)
    for s in sigmas:
        k = 8 / (s * np.sqrt(2 * np.pi))                     # Sobel peak per unit log step (README formula, s>>1)
        E = canny(L, sigma=s, low_threshold=k * np.log(r_lo), high_threshold=k * np.log(r_hi), mask=valid)
        S = nsmooth(L, valid, s); gr, gc = ndi.sobel(S, 0), ndi.sobel(S, 1)
        rr, cc = np.nonzero(E)
        n = np.hypot(gr[rr, cc], gc[rr, cc]) + 1e-12; nr, nc = gr[rr, cc] / n, gc[rr, cc] / n
        a = max(s, a_min); d = d_mult * a
        Sa = nsmooth(L, valid, a)
        P = ndi.map_coordinates(Sa, [rr + d * nr, cc + d * nc], order=1, mode="nearest")
        Q = ndi.map_coordinates(Sa, [rr - d * nr, cc - d * nc], order=1, mode="nearest")
        dc = np.abs(P - Q); ok = dc >= np.log(r_step)
        rr, cc, dc = rr[ok], cc[ok], dc[ok]
        if kept.any():                                       # fine->coarse fill-in: coarse only where finer found nothing
            dist = ndi.distance_transform_edt(~kept)
            far = dist[rr, cc] > s
            rr, cc, dc = rr[far], cc[far], dc[far]
        kept[rr, cc] = True; scale[rr, cc] = s; contrast[rr, cc] = dc
    return kept, scale, contrast
