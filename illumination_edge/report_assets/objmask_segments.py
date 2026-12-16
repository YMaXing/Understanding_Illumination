"""Object masks: shadow-side / lit-side outline segments (owner 2026-12-15; shared by objmask_profiles.py,
objmask_lit_jobs.py and objmask_figs.py; pure numpy + scipy).

Outline of a mask = its inner 4-neighbour crack (mask pixels with a 4-neighbour outside). Each pixel is assigned to its
nearest outline pixel (Euclidean distance transform with indices). Signed distance: + outside (distance to the mask),
- inside (distance to the outside).
An outline pixel is SHADOW-SIDE when the band 3-8 px outside the mask that is nearest to it (valid pixels, i.e. not sky /
saturated) lies, by majority of its pixels,
  (i) on the dark side of a detected illumination edge: within 8 px of an illumination-edge node of the detector (bundle
      graph nodes with src_step) and darker (mean-channel log I, 3x3 box-smoothed) than the 17x17 box mean of
      mean-channel log I around the nearest such node; or
  (ii) in the darker Otsu class of the object's ring (Otsu threshold of mean-channel log I over the whole 3-8 px band),
       judged on the median of the outline pixel's band pixels.
Otherwise it is LIT-SIDE. Outline pixels with no band pixel of their own (the band lies outside the image or is masked)
take the class of the nearest outline pixel that has one. The labels are then smoothed along the outline by a majority
over the outline pixels within 4 px.
"""
import numpy as np

BAND_LO, BAND_HI = 3.0, 8.0
EDGE_NEAR = 8.0
EDGE_BOX = 17
SMOOTH_R = 4.0


def otsu(v, bins=256):
    h, e = np.histogram(v, bins=bins)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return float(c[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def inner_crack(m):
    b = np.zeros_like(m)
    b[:-1] |= m[:-1] & ~m[1:]
    b[1:] |= m[1:] & ~m[:-1]
    b[:, :-1] |= m[:, :-1] & ~m[:, 1:]
    b[:, 1:] |= m[:, 1:] & ~m[:, :-1]
    return b


def geometry(m):
    """(outline bool map, signed distance, nearest-outline row / col index maps)."""
    from scipy import ndimage as ndi
    ol = inner_crack(m)
    d_out = ndi.distance_transform_edt(~m)
    d_in = ndi.distance_transform_edt(m)
    sd = np.where(m, -d_in, d_out)
    _, (ir, ic) = ndi.distance_transform_edt(~ol, return_indices=True)
    return ol, sd, ir, ic


def classify(m, mI, valid, step_nodes):
    """m: mask (H, W) bool; mI: mean-channel log I; valid: not sky / saturated; step_nodes: (H, W) bool of src_step nodes.
    Returns dict(ol, sd, ir, ic, shadow (H, W) bool on outline pixels, share_shadow, ring_thr, n_outline)."""
    from scipy import ndimage as ndi
    H, W = m.shape
    ol, sd, ir, ic = geometry(m)
    band = (~m) & (sd >= BAND_LO) & (sd <= BAND_HI) & valid
    thr = otsu(mI[band]) if band.sum() > 10 else -np.inf
    sm = ndi.uniform_filter(mI, 3)
    dark_edge = np.zeros((H, W), bool)
    if step_nodes.any():
        de, (er, ec) = ndi.distance_transform_edt(~step_nodes, return_indices=True)
        vf = valid.astype(np.float64)
        num = ndi.uniform_filter(np.where(valid, mI, 0.0), EDGE_BOX)
        den = ndi.uniform_filter(vf, EDGE_BOX)
        loc = num / np.maximum(den, 1e-9)
        dark_edge = (de <= EDGE_NEAR) & (sm < loc[er, ec])
    # per outline pixel: majority / median over its own band pixels
    rr, cc = np.nonzero(band)
    key = ir[rr, cc] * W + ic[rr, cc]
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    frac_dark = np.bincount(inv, weights=dark_edge[rr, cc].astype(float)) / cnt
    med = np.array([np.median(mI[rr[inv == i], cc[inv == i]]) for i in range(len(uk))]) if len(uk) else np.zeros(0)
    lab = np.full((H, W), -1, np.int8)
    lab.ravel()[uk] = ((frac_dark >= 0.5) | (med < thr)).astype(np.int8)
    # outline pixels without band pixels: nearest labelled outline pixel
    olr, olc = np.nonzero(ol)
    has = lab[olr, olc] >= 0
    if has.any() and (~has).any():
        lm = np.zeros((H, W), bool)
        lm[olr[has], olc[has]] = True
        _, (nr, nc) = ndi.distance_transform_edt(~lm, return_indices=True)
        lab[olr[~has], olc[~has]] = lab[nr[olr[~has], olc[~has]], nc[olr[~has], olc[~has]]]
    lab[olr[lab[olr, olc] < 0], olc[lab[olr, olc] < 0]] = 0
    # majority smoothing along the outline (outline pixels within SMOOTH_R)
    r = int(SMOOTH_R)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    fp = ((yy ** 2 + xx ** 2) <= SMOOTH_R ** 2).astype(float)
    s1 = ndi.convolve((ol & (lab == 1)).astype(float), fp, mode="constant")
    s0 = ndi.convolve((ol & (lab == 0)).astype(float), fp, mode="constant")
    shadow = ol & (s1 > s0)
    return dict(ol=ol, sd=sd, ir=ir, ic=ic, shadow=shadow, share_shadow=float(shadow[ol].mean()) if ol.any() else float("nan"),
                ring_thr=thr, n_outline=int(ol.sum()))


def segment_of(pixels_r, pixels_c, C):
    """1 = shadow-side, 0 = lit-side, for pixels assigned to their nearest outline pixel."""
    return C["shadow"][C["ir"][pixels_r, pixels_c], C["ic"][pixels_r, pixels_c]].astype(np.int8)


def step_map(b):
    H, W = b["w"].shape
    st = np.zeros((H, W), bool)
    s = b["graph/src_step"].astype(bool)
    st[b["graph/rr"][s], b["graph/cc"][s]] = True
    return st
