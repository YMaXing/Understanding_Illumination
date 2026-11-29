"""Phase 7g Part B (METRICS.md "Phase 7g"): deep strip continuity samples.

samples(inp, D, mode) -> dict(omega, ip, wp, im, wm, kind, cy, cx) for pd_mat.MatProblem, where inp holds numpy maps:
  w (H, W), s2 (H, W), sky, sat (H, W) bool, pmat (H, W) rasterised node p_mat, step_nodes (rr, cc, contour id) with the
  contour lengths, relaxed-node mask a (per node), cutoff per contour (band cut-off radius; 5 for the reference band).
mode "clip": strips clipped to the start region; fallback to the ±4 px 5×5 patches when the start regions differ or a
strip has < 8 pixels. mode "trunc": no region clip, no fallback; samples with a strip of < 8 pixels are dropped.
Both: exclude sky, saturated, material evidence (m ≥ 0.5, m = max p_mat within 2 px) and other relaxed bands (w < 1);
each column is truncated at its first material-evidence pixel.
Weight ω = clip((1 − w(p))/0.95, 0, 1)·(1 − m(p))·k, k = min(n⁺, n⁻)/(8·D) (strip) or /25 (patch fallback).
"""

from __future__ import annotations

import sys

import numpy as np
from scipy.ndimage import maximum_filter

from . import common as CM

WIDTH = 8
MIN_PIX = 8
MIN_CONTOUR = 16
SPACING = 4


def _contours():
    p = str(CM.CODEBASE / "illumination_edge")
    if p not in sys.path:
        sys.path.insert(0, p)
    import contours as CT
    return CT


def evidence(pmat_raster):
    yy, xx = np.mgrid[-2:3, -2:3]
    return maximum_filter(pmat_raster, footprint=(yy ** 2 + xx ** 2) <= 4.0, mode="constant", cval=0.0)


def base_points(step_mask, w, contour_map, contour_len, theta=None):
    """Every 4th point along the ordered branches of the step nodes, kept where w < 1 and the point's step contour has
    ≥ 16 px; fitted normal (±4 branch points, SVD; < 3 points → None, the sample is dropped here as no cached
    orientation is used for strips). Returns arrays cy, cx, ny, nx, contour."""
    CT = _contours()
    brs, _ = CT.branches(step_mask)
    out = []
    for br in brs:
        for i in range(0, len(br), SPACING):
            r, c = int(br[i, 0]), int(br[i, 1])
            if w[r, c] >= 1.0:
                continue
            cid = contour_map[r, c]
            if cid < 0 or contour_len[cid] < MIN_CONTOUR:
                continue
            j0, j1 = max(i - 4, 0), min(i + 4, len(br) - 1)
            if j1 - j0 < 2:                                      # < 3 points: the cached orientation (Phase 7f revision)
                if theta is None:
                    continue
                out.append((r, c, np.sin(theta[r, c]), np.cos(theta[r, c]), cid))
                continue
            seg = br[j0:j1 + 1].astype(float)
            seg -= seg.mean(0)
            tg = np.linalg.svd(seg, full_matrices=False)[2][0]     # (d_row, d_col)
            nx, ny = -tg[0], tg[1]
            nrm = np.hypot(nx, ny)
            out.append((r, c, ny / nrm, nx / nrm, cid))
    a = np.array(out, float).reshape(-1, 5)
    return dict(cy=a[:, 0], cx=a[:, 1], ny=a[:, 2], nx=a[:, 3], contour=a[:, 4].astype(int))


EXTRAP_MIN_EXTENT = 8.0


def extrap_weights(idx, W, cy, cx, ny, nx):
    """Weights c_j (sum 1) giving the least-squares linear fit of a per-pixel quantity against the distance s_j from the
    edge, evaluated at s = 0 (Phase 7g addendum); the mean when the depth extent is < 8 px."""
    y, x = idx // W, idx % W
    sd = np.abs((x - cx) * nx + (y - cy) * ny)
    n = len(idx)
    if n == 0:
        return np.zeros(0)
    if sd.max() - sd.min() < EXTRAP_MIN_EXTENT:
        return np.full(n, 1.0 / n)
    sm = sd.mean()
    return 1.0 / n - sm * (sd - sm) / ((sd - sm) ** 2).sum()


def samples(inp: dict, D: int, mode: str = "clip", extrapolate: bool = False) -> dict:
    w, s2, sky, sat = inp["w"], inp["s2"], inp["sky"], inp["sat"]
    H, W = w.shape
    m = evidence(inp["pmat"])
    bp = base_points(inp["step_mask"], w, inp["contour_map"], inp["contour_len"], inp.get("theta"))
    S = len(bp["cy"])
    cy, cx, ny, nx = bp["cy"], bp["cx"], bp["ny"], bp["nx"]
    s0 = np.array([inp["cutoff"].get(int(c), 5.0) for c in bp["contour"]], float) + 1.0
    tx, ty = -ny, nx                                             # tangent (x, y) ⟂ normal (x, y) = (nx, ny)
    u = np.arange(WIDTH) - (WIDTH - 1) / 2.0                     # −3.5 … 3.5
    sd = np.arange(D, dtype=float)
    blocked = (sky | sat | (m >= 0.5) | (w < 1.0))
    sides = []
    for sg in (1.0, -1.0):
        dist = s0[:, None, None] + sd[None, None, :]             # (S, 1, D)
        X = cx[:, None, None] + sg * dist * nx[:, None, None] + u[None, :, None] * tx[:, None, None]
        Y = cy[:, None, None] + sg * dist * ny[:, None, None] + u[None, :, None] * ty[:, None, None]
        xi, yi = np.rint(X).astype(int), np.rint(Y).astype(int)  # (S, 8, D)
        inb = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        xc, yc = np.clip(xi, 0, W - 1), np.clip(yi, 0, H - 1)
        if "long_band" in inp:                                   # addendum 3: stop at material, sky, saturated, long-contour bands
            stop = (sky | sat | (m >= 0.5) | inp["long_band"])[yc, xc] & inb
            trunc = np.cumsum(stop, axis=2) > 0
            ok = inb & ~trunc
        else:
            mat = (m[yc, xc] >= 0.5) & inb
            trunc = np.cumsum(mat, axis=2) > 0                   # at and beyond the first material pixel in each column
            ok = inb & ~blocked[yc, xc] & ~trunc
        lab = s2[yc, xc]
        first = lab[:, :, 0]                                     # start region: majority of the first row (in-image)
        start = np.array([np.bincount(f[ib]).argmax() if ib.any() else -1 for f, ib in zip(first, inb[:, :, 0])])
        if mode == "clip":
            ok &= lab == start[:, None, None]
        idx = np.where(ok, yc * W + xc, -1).reshape(S, -1)
        anyrow = ok.any(axis=1)                                  # (S, D): some column kept at this depth
        depth = np.where(anyrow.any(1), D - np.argmax(anyrow[:, ::-1], axis=1), 0)
        sides.append((idx, start, depth))
    # dedupe per strip, counts
    def pack(idx):
        lists = [np.unique(r[r >= 0]) for r in idx]
        return lists, np.array([len(l) for l in lists])
    Lp, np_ = pack(sides[0][0])
    Lm, nm_ = pack(sides[1][0])
    same = sides[0][1] == sides[1][1]
    strip_ok = (np_ >= MIN_PIX) & (nm_ >= MIN_PIX)
    r_ = np.clip((1.0 - w[cy.astype(int), cx.astype(int)]) / 0.95, 0, 1)
    m_ = m[cy.astype(int), cx.astype(int)]
    kind = np.where(strip_ok & (same if mode == "clip" else True), "strip", "fallback" if mode == "clip" else "dropped")
    # patch fallback (Phase 7f): 5×5 at ±4 px along the normal, in-image pixels
    def patch(sg):
        py, px = np.rint(cy + sg * 4 * ny).astype(int), np.rint(cx + sg * 4 * nx).astype(int)
        d = np.arange(5) - 2
        yy, xx = py[:, None, None] + d[None, :, None], px[:, None, None] + d[None, None, :]
        okp = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
        idx = yy * W + xx
        return [np.unique(v[o]) for v, o in zip(idx, okp)]
    Pp, Pm = patch(1.0), patch(-1.0)
    sets_p, sets_m, wts_p, wts_m, k = [], [], [], [], np.zeros(S)
    mean = lambda x: np.full(len(x), 1.0 / max(len(x), 1))
    for i in range(S):
        if kind[i] == "strip":
            sets_p.append(Lp[i]); sets_m.append(Lm[i]); k[i] = min(np_[i], nm_[i]) / (WIDTH * D)
            if extrapolate:
                wts_p.append(extrap_weights(Lp[i], W, cy[i], cx[i], ny[i], nx[i]))
                wts_m.append(extrap_weights(Lm[i], W, cy[i], cx[i], ny[i], nx[i]))
            else:
                wts_p.append(mean(Lp[i])); wts_m.append(mean(Lm[i]))
        elif kind[i] == "fallback":
            sets_p.append(Pp[i]); sets_m.append(Pm[i]); k[i] = min(len(Pp[i]), len(Pm[i])) / 25.0
            wts_p.append(mean(Pp[i])); wts_m.append(mean(Pm[i]))
        else:
            sets_p.append(np.zeros(0, int)); sets_m.append(np.zeros(0, int)); k[i] = 0.0
            wts_p.append(np.zeros(0)); wts_m.append(np.zeros(0))
    omega = r_ * (1.0 - m_) * k
    M = max([len(x) for x in sets_p + sets_m] + [1])
    def dense(sets, wts):
        ip = np.full((S, M), H * W, np.int64)
        wp = np.zeros((S, M))
        for i, (x, c) in enumerate(zip(sets, wts)):
            if len(x):
                ip[i, :len(x)] = x
                wp[i, :len(x)] = c
        return ip, wp
    ip, wp = dense(sets_p, wts_p)
    im, wm = dense(sets_m, wts_m)
    return dict(omega=omega, ip=ip, wp=wp, im=im, wm=wm, kind=kind, cy=cy, cx=cx, n_plus=np_, n_minus=nm_,
                depth_plus=sides[0][2], depth_minus=sides[1][2], D=D)


def long_band_mask(b: dict, cutoff: dict) -> np.ndarray:
    """Addendum 3: pixels within the cut-off of a relaxed node (p_illum ≥ 0.5, no p_mat ≥ 0.5 within 2 px) of a step contour
    with step_contour_len ≥ 16."""
    import cv2
    g = b["graph"]
    H, W = b["w"].shape
    mat = np.zeros((H, W), np.uint8)
    mm = g["p_mat"] >= 0.5
    mat[g["rr"][mm], g["cc"][mm]] = 1
    dm = cv2.distanceTransform((1 - mat).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) if mat.any() else np.full((H, W), np.inf, np.float32)
    cid = g["step_contour_id"]
    rel = (g["p_illum"] >= 0.5) & ~(dm[g["rr"], g["cc"]] <= 2.0) & (cid >= 0)
    long_ = np.zeros(len(cid), bool)
    long_[rel] = g["step_contour_len"][cid[rel]] >= MIN_CONTOUR
    out = np.zeros((H, W), bool)
    co = np.array([cutoff.get(int(c), 5.0) for c in cid])
    for cv in np.unique(co[long_]):
        sel = long_ & (co == cv)
        node = np.zeros((H, W), np.uint8)
        node[g["rr"][sel], g["cc"][sel]] = 1
        d = cv2.distanceTransform((1 - node).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        out |= d <= cv
    return out


def inputs_from_bundle(b: dict, cutoff: dict, theta=None) -> dict:
    """b: matinputs.read(...) output plus the region masks; cutoff: {contour id: cut-off radius} (5 for reference)."""
    g = b["graph"]
    H, W = b["w"].shape
    step = np.zeros((H, W), bool)
    st = g["src_step"]
    step[g["rr"][st], g["cc"][st]] = True
    cmap = np.full((H, W), -1, np.int64)
    cmap[g["rr"][st], g["cc"][st]] = g["step_contour_id"][st]
    pm = np.zeros((H, W), np.float32)
    np.maximum.at(pm, (g["rr"], g["cc"]), g["p_mat"].astype(np.float32))
    return dict(w=b["w"], s2=b["s2"], sky=b["sky"], sat=b["sat"], pmat=pm, step_mask=step, contour_map=cmap,
                contour_len=g["step_contour_len"], cutoff=cutoff, theta=theta, long_band=long_band_mask(b, cutoff))


def adaptive_cutoff(b: dict, scale: np.ndarray) -> dict:
    """Per relaxed step contour: ρ + 2 with ρ = clip(1.5·σ*, 2, 16), σ* = median step.scale (> 0) over its relaxed nodes
    (relaxed: p_illum ≥ 0.5 and no p_mat ≥ 0.5 node within 2 px, as policy.suppressed), as edge_pipeline.adaptive_band."""
    import cv2
    g = b["graph"]
    H, W = b["w"].shape
    mat = np.zeros((H, W), np.uint8)
    mm = g["p_mat"] >= 0.5
    mat[g["rr"][mm], g["cc"][mm]] = 1
    d = cv2.distanceTransform((1 - mat).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) if mat.any() else np.full((H, W), np.inf)
    rel = (g["p_illum"] >= 0.5) & ~(d[g["rr"], g["cc"]] <= 2.0)
    cid = g["step_contour_id"]
    out = {}
    sv = scale[g["rr"], g["cc"]]
    for c in np.unique(cid[rel & (cid >= 0)]):
        v = sv[rel & (cid == c)]
        v = v[v > 0]
        s_star = float(np.median(v)) if len(v) else 2.0
        out[int(c)] = float(np.clip(1.5 * s_star, 2.0, 16.0)) + 2.0
    return out
