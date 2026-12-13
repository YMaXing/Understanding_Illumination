"""Ceiling contour integration (METRICS.md "Ceiling contour integration: contour voting, stripe filling and regions",
items 2 and 5a). OpenCV and numpy only on image data.

  nodes     k = 7 edge centres (row, col) with orientation theta = the k = 7 e_angle (e = (cos, sin) in (col, row))
  links     8-adjacent: |theta_p - theta_q| <= omega (mod pi)
            gap (Chebyshev 2 .. g + 1): also the direction of q - p within omega of the tangent at p and at q
  contour   a connected component (numpy union-find); length = number of centres
  vote      length >= L_c and share of called centres >= v -> the whole contour is material
  stripes   material contours whose called centres are mostly bright bands: cross segments x + t e, t in [t_lo, t_hi],
            closed (3 x 3 ellipse), holes filled; components of area >= A_s
"""

from __future__ import annotations

import cv2
import numpy as np

BRIGHT_BAND = 1          # edges.ceiling.CLS_BRIGHT_BAND
MATERIAL = 1             # edges.ceiling.MATERIAL


def _dang(a, b):
    """Orientation difference mod pi, in [0, pi/2]."""
    d = np.mod(np.abs(a - b), np.pi)
    return np.minimum(d, np.pi - d)


def offsets(g: int):
    """Half-plane offsets (dy, dx): the four 8-adjacent ones, then gap offsets with Chebyshev distance 2 .. g + 1."""
    adj = [(0, 1), (1, -1), (1, 0), (1, 1)]
    gap = []
    for d in range(2, g + 2):
        for dy in range(0, d + 1):
            for dx in range(-d, d + 1):
                if max(abs(dy), abs(dx)) != d or (dy == 0 and dx <= 0):
                    continue
                gap.append((dy, dx))
    return adj, gap


def link_edges(rows, cols, theta, shape, omega_deg: float, g: int):
    """Edge list (i, j) between centre indices for one (omega, g)."""
    H, W = shape
    idx = np.full((H, W), -1, np.int64)
    idx[rows, cols] = np.arange(len(rows))
    om = np.radians(omega_deg)
    adj, gap = offsets(g)
    E = []
    for (dy, dx), is_gap in [(o, False) for o in adj] + [(o, True) for o in gap]:
        r2, c2 = rows + dy, cols + dx
        ok = (r2 >= 0) & (r2 < H) & (c2 >= 0) & (c2 < W)
        i = np.nonzero(ok)[0]
        j = idx[r2[i], c2[i]]
        m = j >= 0
        i, j = i[m], j[m]
        keep = _dang(theta[i], theta[j]) <= om
        if is_gap:
            phi = np.arctan2(dy, dx)
            keep &= (_dang(phi, theta[i] + np.pi / 2) <= om) & (_dang(phi, theta[j] + np.pi / 2) <= om)
        E.append(np.stack([i[keep], j[keep]], 1))
    return np.concatenate(E) if E else np.zeros((0, 2), np.int64)


def components(n: int, edges: np.ndarray) -> np.ndarray:
    """Component label 0..K-1 of each node (labels in order of each component's smallest node index)."""
    parent = np.arange(n)
    if len(edges):
        ei, ej = edges[:, 0], edges[:, 1]
        while True:
            pi, pj = parent[ei], parent[ej]
            lo, hi = np.minimum(pi, pj), np.maximum(pi, pj)
            m = lo != hi
            if not m.any():
                break
            np.minimum.at(parent, hi[m], lo[m])
            while True:
                pp = parent[parent]
                if np.array_equal(pp, parent):
                    break
                parent = pp
    _, lab = np.unique(parent, return_inverse=True)
    return lab.astype(np.int64)


def vote(lab: np.ndarray, called: np.ndarray, L_c: int, v: float):
    """Per node: on a material contour. Also per contour: length, called share, material flag."""
    K = int(lab.max()) + 1 if len(lab) else 0
    length = np.bincount(lab, minlength=K)
    ncall = np.bincount(lab, weights=called.astype(np.float64), minlength=K)
    share = ncall / np.maximum(length, 1)
    mat = (length >= L_c) & (share >= v)
    return mat[lab], dict(length=length, share=share, material=mat)


def to_mask(rows, cols, sel, shape) -> np.ndarray:
    M = np.zeros(shape, bool)
    M[rows[sel], cols[sel]] = True
    return M


def stripe_contours(lab, node_mat, called, cls) -> np.ndarray:
    """Per contour: material and bright bands make up at least half of its called centres."""
    K = int(lab.max()) + 1 if len(lab) else 0
    nc = np.bincount(lab, weights=called.astype(np.float64), minlength=K)
    nb = np.bincount(lab, weights=(called & (cls == BRIGHT_BAND)).astype(np.float64), minlength=K)
    mat = np.zeros(K, bool)
    mat[lab[node_mat]] = True
    return mat & (nc > 0) & (nb >= 0.5 * nc)


def stripe_mask(rows, cols, ang, lab, is_stripe, cls, W, W_cens, tl, tr, shape, step=0.5, near=2.0) -> np.ndarray:
    """Union over stripe contours of each contour's closed, hole-filled strip of cross segments."""
    H, Wd = shape
    sel = is_stripe[lab] & (cls == BRIGHT_BAND) & np.isfinite(W) & ~W_cens & np.isfinite(tl) & np.isfinite(tr)
    sel &= (tl - near <= 0) & (tr + near >= 0)
    out = np.zeros(shape, bool)
    ix = np.nonzero(sel)[0]
    if not len(ix):
        return out
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    order = ix[np.argsort(lab[ix], kind="stable")]
    cl = lab[order]
    cuts = np.nonzero(np.diff(cl))[0] + 1
    for grp in np.split(order, cuts):
        pr, pc = [], []
        for i in grp:
            t = np.arange(tl[i], tr[i] + 1e-9, step)
            if not len(t):
                t = np.array([0.5 * (tl[i] + tr[i])])
            pr.append(np.rint(rows[i] + t * np.sin(ang[i])))
            pc.append(np.rint(cols[i] + t * np.cos(ang[i])))
        pr = np.concatenate(pr).astype(np.int64)
        pc = np.concatenate(pc).astype(np.int64)
        ok = (pr >= 0) & (pr < H) & (pc >= 0) & (pc < Wd)
        if not ok.any():
            continue
        r0, r1, c0, c1 = pr[ok].min(), pr[ok].max(), pc[ok].min(), pc[ok].max()
        pad = 2
        sub = np.zeros((r1 - r0 + 1 + 2 * pad, c1 - c0 + 1 + 2 * pad), np.uint8)
        sub[pr[ok] - r0 + pad, pc[ok] - c0 + pad] = 1
        sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, k3)
        cs, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(sub, cs, -1, 1, thickness=cv2.FILLED)
        ys, xs = np.nonzero(sub)
        ys, xs = ys + r0 - pad, xs + c0 - pad
        k = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < Wd)
        out[ys[k], xs[k]] = True
    return out


def stripe_regions(mask: np.ndarray, A_s: int):
    """8-connected components of mask with area >= A_s: (label map 0 = none, 1..K, count K)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= A_s
    new = np.zeros(n, np.int64)
    new[keep] = np.arange(1, keep.sum() + 1)
    return new[lab], int(keep.sum())


def carve(regions: np.ndarray, slab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Give each stripe region (slab 1..K) a new label above the map's maximum; return the map and the stripe labels."""
    out = regions.astype(np.int64).copy()
    K = int(slab.max())
    base = int(out.max())
    m = slab > 0
    out[m] = base + slab[m]
    return out, np.arange(base + 1, base + K + 1, dtype=np.int64)
