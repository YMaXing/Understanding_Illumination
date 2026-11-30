"""Phase 7j Part B (METRICS.md "Phase 7j"): the revised continuity sampler. Narrow band; samples every 2 px along relaxed
step contours ≥ 16 px; per side a 5×5 patch at the farthest usable offset in {4, 8, 12, min(3σ_b, 24)} px; weight
r·(1 − m_eff), with the shadow-like override (score v4 not marked at 5%, and the colour step's residual outside
span{n̂, g} < 0.05). Returns pd_mat.MatProblem samples (ip, wp, im, wm, omega) plus per-sample diagnostics.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from . import strips as ST

SPACING = 2
MIN_CONTOUR = 16
BAND_CUTOFF = 4.0
G3 = np.ones(3) / np.sqrt(3)


def _cn(v):
    return float(np.sqrt(np.mean(np.square(v))))


def points(step_mask, w, contour_map, contour_len, theta):
    CT = ST._contours()
    brs, _ = CT.branches(step_mask)
    out = []
    for br in brs:
        for i in range(0, len(br), SPACING):
            r, c = int(br[i, 0]), int(br[i, 1])
            cid = int(contour_map[r, c])
            if w[r, c] >= 1.0 or cid < 0 or contour_len[cid] < MIN_CONTOUR:
                continue
            j0, j1 = max(i - 4, 0), min(i + 4, len(br) - 1)
            if j1 - j0 < 2:
                t = float(theta[r, c])
                out.append((r, c, np.sin(t), np.cos(t), cid))
                continue
            seg = br[j0:j1 + 1].astype(float)
            seg -= seg.mean(0)
            tg = np.linalg.svd(seg, full_matrices=False)[2][0]
            nx, ny = -tg[0], tg[1]
            nn = np.hypot(nx, ny)
            out.append((r, c, ny / nn, nx / nn, cid))
    a = np.array(out, float).reshape(-1, 5)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4].astype(int)


def samples(inp: dict, sigma_b: dict, marks5: set | None, lI, nmap, override=True) -> dict:
    """inp: strips.inputs_from_bundle(...) fields (w, s2, sky, sat, pmat, step_mask, contour_map, contour_len, theta).
    sigma_b: {contour id: σ_b}; marks5: contour ids marked at 5% by score v4 (None = no scores: no override)."""
    w, sky, sat = inp["w"], inp["sky"], inp["sat"]
    H, W = w.shape
    m = ST.evidence(inp["pmat"])
    cy, cx, ny, nx, cid = points(inp["step_mask"], w, inp["contour_map"], inp["contour_len"], inp["theta"])
    # relaxed nodes of long contours (w at the floor), for "the band of another contour"
    cmap = inp["contour_map"]
    rr, cc = np.nonzero(inp["step_mask"])
    nc = cmap[rr, cc]
    keep = (w[rr, cc] <= 0.0501) & (nc >= 0)
    keep[keep] &= inp["contour_len"][nc[keep]] >= MIN_CONTOUR
    tree = cKDTree(np.c_[rr[keep], cc[keep]]) if keep.any() else None
    node_c = nc[keep]
    blocked = sky | sat | (m >= 0.5)
    d5 = np.arange(5) - 2
    S = len(cy)
    ip = np.full((S, 25), H * W, np.int64)
    im = np.full((S, 25), H * W, np.int64)
    wp = np.zeros((S, 25))
    wm = np.zeros((S, 25))
    omega = np.zeros(S)
    info = dict(off_plus=np.zeros(S), off_minus=np.zeros(S), override=np.zeros(S, bool), resid=np.full(S, np.nan), dropped=np.zeros(S, bool))
    for i in range(S):
        sb = sigma_b.get(int(cid[i]), 1.0)
        offs = sorted({4.0, 8.0, 12.0, float(min(3.0 * sb, 24.0))}, reverse=True)
        chosen = []
        for sg in (1.0, -1.0):
            got = None
            for off in offs:
                py, px = int(round(cy[i] + sg * off * ny[i])), int(round(cx[i] + sg * off * nx[i]))
                ys, xs = py + d5[:, None], px + d5[None, :]
                if ys.min() < 0 or ys.max() >= H or xs.min() < 0 or xs.max() >= W:
                    continue
                if blocked[ys, xs].any():
                    continue
                if tree is not None:
                    Y, X = np.broadcast_arrays(ys, xs)
                    hits = tree.query_ball_point(np.c_[Y.ravel(), X.ravel()], BAND_CUTOFF)
                    if any(node_c[h] != cid[i] for hs in hits for h in hs):
                        continue
                got = (off, (ys * W + xs).ravel())
                break
            chosen.append(got)
        if chosen[0] is None or chosen[1] is None:
            info["dropped"][i] = True
            continue
        (op, pidx), (om, midx) = chosen
        ip[i], im[i] = pidx, midx
        wp[i], wm[i] = 1.0 / 25, 1.0 / 25
        info["off_plus"][i], info["off_minus"][i] = op, om
        r_ = float(np.clip((1.0 - w[int(cy[i]), int(cx[i])]) / 0.95, 0, 1))
        mm = float(m[int(cy[i]), int(cx[i])])
        meff = mm
        if override and marks5 is not None and (int(cid[i]) + 1) not in marks5:
            Lf = lI.reshape(-1, 3)
            dI = Lf[pidx].mean(0) - Lf[midx].mean(0)
            nf = nmap.reshape(-1, 3)
            nh = np.concatenate([nf[pidx], nf[midx]]).mean(0)
            nh = nh / np.linalg.norm(nh)
            gp = G3 - (G3 @ nh) * nh
            gp = gp / np.linalg.norm(gp)
            res = _cn(dI - (dI @ nh) * nh - (dI @ gp) * gp)
            info["resid"][i] = res
            if res < 0.05:
                meff = 0.0
                info["override"][i] = mm > 0
        omega[i] = r_ * (1.0 - meff)
    return dict(omega=omega, ip=ip, wp=wp, im=im, wm=wm, cy=cy, cx=cx, contour=cid, **info)
