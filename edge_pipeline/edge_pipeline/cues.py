"""Phase 8c (parallel): colour-blind cues for lightness edges, sizing only (METRICS.md "Phase 8c (parallel)"). Every feature
is label-free; labels are used only by the evaluation tool.

Conventions: n = the bundle isd (unit, positive sum); along-n step of a step-contour pixel p: s∥_p = −dlogrgb4_p · n_p
(export_fields step.dlogrgb4 is bright minus dark, so s∥ < 0 is a darkening step along n). A step contour is an 8-connected
component of the raw step set (step.raw) with ≥ MIN_CONTOUR px.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize

MIN_CONTOUR = 16
KDE_BW = 0.05                 # log units
KDE_GRID = 0.002
MIN_GROUP_CONTOURS = 3
SPREAD_FLOOR = KDE_BW         # the mode's own resolution (label-free: a 3-contour group gave a spread of 0.003)
DARK_OFFSET = 8.0             # px, = 2σ at σ 4 (the pixel_s sampling distance)
P_RADIUS = 3.0
X_ANNULUS = (3.0, 8.0)
X_RUN_MAX = 8
X_WINDOW = 10
ANCHOR_Q = 99.5


# ---------------------------------------------------------------- contours and the along-n step
def contours(step_raw: np.ndarray):
    lab, n = ndi.label(step_raw, structure=np.ones((3, 3), bool))
    size = np.bincount(lab.ravel(), minlength=n + 1)
    keep = size >= MIN_CONTOUR
    keep[0] = False
    lab = np.where(keep[lab], lab, 0)
    return lab, np.flatnonzero(keep)


def s_par_map(dlogrgb4: np.ndarray, isd: np.ndarray) -> np.ndarray:
    return -(dlogrgb4.astype(np.float64) * isd.astype(np.float64)).sum(-1)


def contour_medians(lab, ids, spar):
    """{contour id: (median s∥, pixel count)} for every contour."""
    flat, sp = lab.ravel(), spar.ravel()
    order = np.argsort(flat, kind="stable")
    fl = flat[order]
    out = {}
    for k in ids:
        a, b = np.searchsorted(fl, k), np.searchsorted(fl, k, side="right")
        v = sp[order[a:b]]
        out[int(k)] = (float(np.median(v)), int(len(v)))
    return out


def kde_mode(x: np.ndarray, w: np.ndarray, bw: float = KDE_BW):
    """(mode, robust spread) of the weighted values: Gaussian KDE argmax on a 0.002 grid; spread = 1.4826 × the weighted
    median |x − mode|. (nan, nan) with fewer than MIN_GROUP_CONTOURS values."""
    if len(x) < MIN_GROUP_CONTOURS:
        return float("nan"), float("nan")
    g = np.arange(x.min() - 3 * bw, x.max() + 3 * bw + KDE_GRID, KDE_GRID)
    dens = (w[None, :] * np.exp(-0.5 * ((g[:, None] - x[None, :]) / bw) ** 2)).sum(1)
    mode = float(g[int(np.argmax(dens))])
    d = np.abs(x - mode)
    o = np.argsort(d)
    cw = np.cumsum(w[o])
    med = float(d[o][np.searchsorted(cw, 0.5 * cw[-1])])
    return mode, 1.4826 * med


# ---------------------------------------------------------------- orientation groups (R2)
def spherical_kmeans(X: np.ndarray, K: int, iters: int = 30) -> np.ndarray:
    """Deterministic spherical k-means: centre 1 = the normalised mean, each next centre = the point least similar to the
    current centres; then `iters` rounds of assign (max dot) / update (normalised sum). Returns (K, 3) centres."""
    m = X.mean(0)
    C = [m / max(np.linalg.norm(m), 1e-12)]
    while len(C) < K:
        sim = np.max(X @ np.array(C).T, axis=1)
        C.append(X[int(np.argmin(sim))])
    C = np.array(C)
    for _ in range(iters):
        a = np.argmax(X @ C.T, axis=1)
        for k in range(K):
            s = X[a == k].sum(0)
            if np.linalg.norm(s) > 0:
                C[k] = s / np.linalg.norm(s)
    return C


def normal_groups(n_hat: np.ndarray, valid: np.ndarray, K: int, shape) -> np.ndarray:
    """Full-resolution group map (nearest-upsampled from network resolution); −1 where the normal is invalid."""
    X = n_hat[valid].astype(np.float64)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    C = spherical_kmeans(X, K) if len(X) else np.zeros((K, 3))
    g = np.full(valid.shape, -1, np.int64)
    if len(X):
        g[valid] = np.argmax(X @ C.T, axis=1)
    H, W = shape
    h, w = g.shape
    return g[(np.arange(H) * h // H)][:, (np.arange(W) * w // W)]


def dark_points(L4: np.ndarray, rr: np.ndarray, cc: np.ndarray):
    gy, gx = np.gradient(L4.astype(np.float64))
    ny, nx = gy[rr, cc], gx[rr, cc]
    nn = np.maximum(np.hypot(nx, ny), 1e-12)
    H, W = L4.shape
    r = np.clip(np.round(rr - DARK_OFFSET * ny / nn).astype(int), 0, H - 1)
    c = np.clip(np.round(cc - DARK_OFFSET * nx / nn).astype(int), 0, W - 1)
    return r, c


def contour_groups(lab, ids, groups, L4):
    """{contour id: majority group at its pixels' dark-side points (8 px down the L4 gradient); −1 if none valid}."""
    rr, cc = np.nonzero(lab)
    r, c = dark_points(L4, rr, cc)
    g = groups[r, c]
    k = lab[rr, cc]
    out = {}
    for cid in ids:
        v = g[(k == cid) & (g >= 0)]
        out[int(cid)] = int(np.bincount(v).argmax()) if len(v) else -1
    return out


def modes(cm: dict, cg: dict | None, K: int) -> dict:
    """{group: (mode, spread)} over darkening contours (median s∥ < 0), weighted by length; key −1 = the whole image."""
    ids = [k for k, (m, n) in cm.items() if m < 0]
    x = np.array([cm[k][0] for k in ids])
    w = np.array([cm[k][1] for k in ids], float)
    out = {-1: kde_mode(x, w)}
    if cg is not None:
        for gid in range(K):
            sel = np.array([cg[k] == gid for k in ids], bool)
            out[gid] = kde_mode(x[sel], w[sel]) if sel.any() else (float("nan"), float("nan"))
    return out


# ---------------------------------------------------------------- P: profile width
def disc_pixels(mask, er, ec, r=P_RADIUS):
    H, W = mask.shape
    R = int(np.ceil(r))
    r0, r1, c0, c1 = max(int(np.floor(er)) - R, 0), min(int(np.ceil(er)) + R + 1, H), max(int(np.floor(ec)) - R, 0), min(int(np.ceil(ec)) + R + 1, W)
    rr, cc = np.nonzero(mask[r0:r1, c0:c1])
    rr, cc = rr + r0, cc + c0
    keep = (rr - er) ** 2 + (cc - ec) ** 2 <= r * r
    return rr[keep], cc[keep]


def profile_features(s2, s4, s8, rr, cc):
    if not len(rr):
        return dict(p_r82=float("nan"), p_r42=float("nan"), p_peak=float("nan"))
    a2, a4, a8 = s2[rr, cc].astype(np.float64), s4[rr, cc].astype(np.float64), s8[rr, cc].astype(np.float64)
    f = np.maximum(a2, 1e-6)
    m = [np.median(a2), np.median(a4), np.median(a8)]
    return dict(p_r82=float(np.median(a8 / f)), p_r42=float(np.median(a4 / f)), p_peak=float((2, 4, 8)[int(np.argmax(m))]))


# ---------------------------------------------------------------- X: X-junction ratio preservation
def crossing_values(lab, ids, mat, spar):
    """{contour id: (median over its valid crossings of |median s∥ side A − median s∥ side B|, number of valid crossings)}.
    A crossing is an 8-connected run (≤ X_RUN_MAX px) of the contour's pixels within 1 px of an H29 material pixel; its
    sides are the 4-connected components of the non-material pixels (material dilated by 1) in a ±X_WINDOW window; side
    pixels are the contour's pixels 3–8 px from the run's centroid, outside the dilated material; the two components
    holding the most such pixels (≥ 2 each) are the two sides."""
    matd_full = ndi.binary_dilation(mat, structure=np.ones((3, 3), bool))
    H, W = lab.shape
    slices = ndi.find_objects(lab)
    out = {}
    m = X_WINDOW + 1
    for cid in ids:
        sl = slices[int(cid) - 1]
        if sl is None:
            continue
        R0, R1 = max(sl[0].start - m, 0), min(sl[0].stop + m, H)
        C0, C1 = max(sl[1].start - m, 0), min(sl[1].stop + m, W)
        on = lab[R0:R1, C0:C1] == cid
        matd = matd_full[R0:R1, C0:C1]
        sp = spar[R0:R1, C0:C1]
        h, w = on.shape
        cross = on & matd
        if not cross.any():
            continue
        cl, nc = ndi.label(cross, structure=np.ones((3, 3), bool))
        vals = []
        for j in range(1, nc + 1):
            rr, cc = np.nonzero(cl == j)
            if len(rr) > X_RUN_MAX:
                continue
            r0, c0 = rr.mean(), cc.mean()
            a0, a1 = max(int(r0) - X_WINDOW, 0), min(int(r0) + X_WINDOW + 1, h)
            b0, b1 = max(int(c0) - X_WINDOW, 0), min(int(c0) + X_WINDOW + 1, w)
            side, _ = ndi.label(~matd[a0:a1, b0:b1])
            pr, pc = np.nonzero(on[a0:a1, b0:b1] & ~matd[a0:a1, b0:b1])
            d = np.hypot(pr + a0 - r0, pc + b0 - c0)
            k = (d >= X_ANNULUS[0]) & (d <= X_ANNULUS[1])
            pr, pc = pr[k], pc[k]
            lab_s = side[pr, pc]
            u, cnt = np.unique(lab_s[lab_s > 0], return_counts=True)
            if len(u) < 2:
                continue
            o2 = np.argsort(-cnt, kind="stable")
            if cnt[o2[1]] < 2:
                continue
            sa = np.median(sp[pr[lab_s == u[o2[0]]] + a0, pc[lab_s == u[o2[0]]] + b0])
            sb = np.median(sp[pr[lab_s == u[o2[1]]] + a0, pc[lab_s == u[o2[1]]] + b0])
            vals.append(abs(sa - sb))
        if vals:
            out[int(cid)] = (float(np.median(vals)), len(vals))
    return out


# ---------------------------------------------------------------- evaluation helpers
def auc(pos: np.ndarray, neg: np.ndarray, wp=None, wn=None) -> float:
    """P(score_pos > score_neg) + ½ P(tie), optionally weighted by w_pos × w_neg."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    wp = np.ones(len(pos)) if wp is None else np.asarray(wp, float)
    wn = np.ones(len(neg)) if wn is None else np.asarray(wn, float)
    o = np.argsort(neg, kind="stable")
    ns, cw = neg[o], np.concatenate([[0.0], np.cumsum(wn[o])])
    lo = np.searchsorted(ns, pos, side="left")
    hi = np.searchsorted(ns, pos, side="right")
    below, ties = cw[lo], cw[hi] - cw[lo]
    return float((wp * (below + 0.5 * ties)).sum() / (wp.sum() * wn.sum()))


def fit_logistic(X: np.ndarray, y: np.ndarray, C: float = 1.0):
    """L2-regularised logistic regression (intercept unpenalised): minimise Σ log-loss + ‖w‖² / (2C). Returns (w, b)."""
    d = X.shape[1]

    def f(theta):
        w, b = theta[:d], theta[d]
        z = X @ w + b
        ll = np.logaddexp(0, z) - y * z
        p = 1 / (1 + np.exp(-z))
        g = X.T @ (p - y) + w / C
        return ll.sum() + 0.5 * (w @ w) / C, np.concatenate([g, [(p - y).sum()]])
    r = minimize(f, np.zeros(d + 1), jac=True, method="L-BFGS-B", options=dict(maxiter=2000, gtol=1e-9))
    return r.x[:d], r.x[d]


# ---------------------------------------------------------------- Phase 8d Q2: shadow depth ρ at pair scale
Q_SPACING = 8.0               # px between sample points on a step contour
Q_OFFSET = 12.0               # px from the contour to each patch centre, along the L4 gradient (3σ at σ 4)
Q_HALF = 4                    # patch half-size of the pair code's patch extraction (annotate_pairs.patch_stats)
GMM_MIN_N = 10
GMM_MIN_DEEP_WEIGHT = 0.1
GMM_VAR_FLOOR = 1e-4


def sample_points(lab, ids, spacing=Q_SPACING):
    """Per contour, a greedy raster-order subsample with kept points ≥ spacing apart. Returns (rows, cols, contour ids)."""
    slices = ndi.find_objects(lab)
    R, C, K = [], [], []
    for cid in ids:
        sl = slices[int(cid) - 1]
        rr, cc = np.nonzero(lab[sl] == cid)
        rr, cc = rr + sl[0].start, cc + sl[1].start
        kr, kc = [], []
        for r, c in zip(rr, cc):
            if not kr or np.min((np.array(kr) - r) ** 2 + (np.array(kc) - c) ** 2) >= spacing ** 2:
                kr.append(r)
                kc.append(c)
        R += kr
        C += kc
        K += [int(cid)] * len(kr)
    return np.array(R, int), np.array(C, int), np.array(K, int)


def point_steps(rr, cc, p, isd, valid, L4, patch_stats):
    """Per sample point: (s = (dark − bright)·n̄, dark-centre row, col) from the pair code's patch extraction (patch_stats,
    half Q_HALF) at ± Q_OFFSET px along the L4 gradient, n̄ = unit(n_A/‖n_A‖ + n_B/‖n_B‖) of the isd patch medians;
    None where a patch has no valid pixel or the gradient vanishes."""
    gy, gx = np.gradient(L4.astype(np.float64))
    H, W = valid.shape
    bad = np.zeros(valid.shape, bool)
    out = []
    for r, c in zip(rr, cc):
        ny, nx = gy[r, c], gx[r, c]
        nn = np.hypot(nx, ny)
        if nn < 1e-12:
            out.append(None)
            continue
        ny, nx = ny / nn, nx / nn
        pts = [(int(np.clip(round(r + s * Q_OFFSET * ny), 0, H - 1)), int(np.clip(round(c + s * Q_OFFSET * nx), 0, W - 1))) for s in (1, -1)]
        m = [patch_stats(p, valid, bad, a, b, Q_HALF)[0] for a, b in pts]
        n = [patch_stats(isd, valid, bad, a, b, Q_HALF)[0] for a, b in pts]
        if not all(np.all(np.isfinite(x)) for x in m + n):
            out.append(None)
            continue
        nb = n[0] / np.linalg.norm(n[0]) + n[1] / np.linalg.norm(n[1])
        nb /= np.linalg.norm(nb)
        dk = 0 if m[0].mean() <= m[1].mean() else 1
        out.append((float((m[dk] - m[1 - dk]) @ nb), pts[dk]))
    return out


def rho_fit(x: np.ndarray):
    """(ρ, kind) from darkening depths x (< 0): the deeper component mean of a 2-component 1-D Gaussian mixture (EM; means
    at the 25th / 75th percentiles, variances var/2, weights ½; ≤ 500 iterations, 1e-10 log-likelihood tolerance;
    variance floor 1e-4). Degenerate (n < 10, the deep component's weight < 0.1, or the two means within 1e-3): the 90th
    percentile of the depth |x|, i.e. ρ = the 10th percentile of x ("p90"). (nan, "none") if n < 3."""
    x = np.asarray(x, float)
    if len(x) < 3:
        return float("nan"), "none"
    p90 = float(np.percentile(x, 10))
    if len(x) < GMM_MIN_N:
        return p90, "p90"
    mu = np.percentile(x, [25, 75]).astype(float)
    var = np.full(2, max(x.var() / 2, GMM_VAR_FLOOR))
    w = np.array([0.5, 0.5])
    prev = -np.inf
    for _ in range(500):
        d = np.stack([w[k] * np.exp(-0.5 * (x - mu[k]) ** 2 / var[k]) / np.sqrt(2 * np.pi * var[k]) for k in range(2)], 1) + 1e-300
        ll = float(np.log(d.sum(1)).sum())
        g = d / d.sum(1, keepdims=True)
        nk = g.sum(0)
        w = nk / len(x)
        mu = (g * x[:, None]).sum(0) / np.maximum(nk, 1e-12)
        var = np.maximum((g * (x[:, None] - mu) ** 2).sum(0) / np.maximum(nk, 1e-12), GMM_VAR_FLOOR)
        if abs(ll - prev) < 1e-10:
            break
        prev = ll
    deep = int(np.argmin(mu))
    if w[deep] < GMM_MIN_DEEP_WEIGHT or abs(mu[0] - mu[1]) < 1e-3:
        return p90, "p90"
    return float(mu[deep]), "gmm"
