"""Edge-profile descriptors on the Sobel-base caches (METRICS.md "Edge-profile cue on the Sobel-base caches", items 1-3).

OpenCV and numpy only on image data. No threshold in any descriptor (the D_full candidate rule is the owner's analysis
pick and lives in `d_full`).

  profile    P(t) = log I(x + t e) (3 channels) for t in -12 ... 12 step 0.5, cv2.remap INTER_LINEAR, BORDER_REFLECT_101;
             p(t) = P(t) . n, n = the unit ISD at x
  L, R       medians of p over t in [-12, -8] and [8, 12]
  c          max p - min p
  delta      p - l(t), l = the line through (-10, L) and (10, R); t* = argmax |delta| over |t| <= 8; D* = delta(t*)
  beta       |D*| / (|D*| + |R - L|)                polarity = sign(D*)
  W          FWHM of sign(D*) delta around t* (censored flag if the run reaches t = +-12)
  w_e        amplitude-weighted mean of the 10-90 % widths of the two transitions split at t* (L -> p(t*) from t = -12,
             R -> p(t*) from t = +12: each traversed from its flank toward t*)
"""

from __future__ import annotations

import cv2
import numpy as np

T = np.round(np.arange(-12.0, 12.0 + 1e-9, 0.5), 6)          # 49 samples
NT = len(T)
DT = 0.5
FLANK_L = T <= -8
FLANK_R = T >= 8
MID = np.abs(T) <= 8
CHUNK = 30000                                               # cv2.remap needs dst rows < SHRT_MAX


def sample_profiles(logI: np.ndarray, rows, cols, e_angle) -> np.ndarray:
    """(N, 49, 3) float32 3-channel profiles at pixel centres (rows, cols) along e = (cos a, sin a) (x = col, y = row)."""
    src = np.ascontiguousarray(logI, np.float32)
    rows = np.asarray(rows, np.float64)
    cols = np.asarray(cols, np.float64)
    a = np.asarray(e_angle, np.float64)
    X = cols[:, None] + T[None, :] * np.cos(a)[:, None]
    Y = rows[:, None] + T[None, :] * np.sin(a)[:, None]
    out = np.empty((len(rows), NT, src.shape[2]), np.float32)
    for s in range(0, len(rows), CHUNK):
        mx = np.ascontiguousarray(X[s:s + CHUNK], np.float32)
        my = np.ascontiguousarray(Y[s:s + CHUNK], np.float32)
        r = cv2.remap(src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        out[s:s + CHUNK] = r.reshape(len(mx), NT, src.shape[2])
    return out


def project(P: np.ndarray, n: np.ndarray) -> np.ndarray:
    """p(t) = P(t) . n, float64. P (N, 49, 3), n (N, 3) unit."""
    n = np.asarray(n, np.float64)
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    return np.einsum("ntc,nc->nt", P.astype(np.float64), n)


def _transition_width(p, s, e, a, b):
    """10-90 % width (px) of the transition from level a to level b over sample indices [s, e] (forward), per row."""
    N = p.shape[0]
    A = np.abs(b - a)
    sg = np.sign(b - a)
    y = sg[:, None] * (p - a[:, None])
    idx = np.arange(NT)[None, :]
    y = np.where(idx >= s[:, None], y, -np.inf)
    m = np.maximum.accumulate(y, axis=1)
    out = {}
    for f in (0.1, 0.9):
        lev = f * A
        hit = (m >= lev[:, None]) & (idx >= s[:, None]) & (idx <= e[:, None])
        j = np.argmax(hit, 1)
        ok = hit.any(1)
        r = np.arange(N)
        jm = np.maximum(j - 1, 0)
        m0, m1 = m[r, jm], m[r, j]
        at_start = j <= s
        with np.errstate(invalid="ignore", divide="ignore"):
            u = np.where(at_start, T[j], T[jm] + (lev - m0) / (m1 - m0) * DT)
        out[f] = np.where(ok, u, np.nan)
    w = out[0.9] - out[0.1]
    return np.where(A > 0, w, np.nan), A


def descriptors(p: np.ndarray) -> dict:
    """All threshold-free descriptors of scalar profiles p (N, 49)."""
    p = np.asarray(p, np.float64)
    N = p.shape[0]
    r = np.arange(N)
    L = np.median(p[:, FLANK_L], 1)
    R = np.median(p[:, FLANK_R], 1)
    c = p.max(1) - p.min(1)
    ell = 0.5 * (L + R)[:, None] + (R - L)[:, None] * T[None, :] / 20.0
    d = p - ell
    ist = np.argmax(np.where(MID[None, :], np.abs(d), -1.0), 1)
    Ds = d[r, ist]
    den = np.abs(Ds) + np.abs(R - L)
    beta = np.divide(np.abs(Ds), den, out=np.full(N, np.nan), where=den > 0)
    pol = np.sign(Ds)
    # band width W: FWHM of g = sign(D*) delta around t*
    g = pol[:, None] * d
    half = 0.5 * np.abs(Ds)
    good = g >= half[:, None]
    idx = np.arange(NT)[None, :]
    bad_l = ~good & (idx < ist[:, None])
    bad_r = ~good & (idx > ist[:, None])
    lb = np.where(bad_l.any(1), NT - 1 - np.argmax(bad_l[:, ::-1], 1), -1)
    rb = np.where(bad_r.any(1), np.argmax(bad_r, 1), NT)
    l, rr = lb + 1, rb - 1
    with np.errstate(invalid="ignore", divide="ignore"):
        lbc = np.maximum(lb, 0)
        tl = np.where(lb >= 0, T[lbc] + (half - g[r, lbc]) / (g[r, l] - g[r, lbc]) * DT, T[0])
        rbc = np.minimum(rb, NT - 1)
        tr = np.where(rb <= NT - 1, T[rr] + (g[r, rr] - half) / (g[r, rr] - g[r, rbc]) * DT, T[-1])
    W = np.where(Ds != 0, tr - tl, np.nan)
    W_cens = (lb < 0) | (rb > NT - 1)
    # edge width: two transitions split at t*
    ps = p[r, ist]
    w_l, a_l = _transition_width(p, np.zeros(N, int), ist, L, ps)
    # right transition traversed from its flank (t = 12) toward t*, like the left one (t -> -t invariance)
    w_r, a_r = _transition_width(p[:, ::-1], np.zeros(N, int), NT - 1 - ist, R, ps)
    asum = a_l + a_r
    num = np.nan_to_num(w_l) * a_l + np.nan_to_num(w_r) * a_r
    w_e = np.divide(num, asum, out=np.full(N, np.nan), where=asum > 0)
    return dict(L=L, R=R, c=c, Dstar=Ds, tstar=T[ist], beta=beta, pol=pol, W=W, W_cens=W_cens, w_e=w_e, w_l=w_l,
                w_r=w_r, a_l=a_l, a_r=a_r)


def weighted_quantile(x, w, q) -> float:
    """First x (ascending) at which the cumulative weight reaches q of the total; NaN if empty."""
    x, w = np.asarray(x, float), np.asarray(w, float)
    if not len(x) or w.sum() <= 0:
        return float("nan")
    o = np.argsort(x, kind="mergesort")
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, q * cw[-1], side="left")])


def d_full(logI, isd, cache7) -> dict:
    """METRICS item 3: candidates = top-decile finite k=7 cos, beta < 0.5, w_e >= 4 px; D_full = |v|-weighted P75 of c."""
    cos = cache7["cos"]
    fin = np.isfinite(cos)
    cut = float(np.percentile(cos[fin], 90))
    rows, cols = np.nonzero(fin & (cos >= cut))
    P = sample_profiles(logI, rows, cols, cache7["e_angle"][rows, cols])
    p = project(P, isd[rows, cols])
    D = descriptors(p)
    cand = (D["beta"] < 0.5) & (D["w_e"] >= 4.0)
    wv = cache7["vmag"][rows, cols].astype(np.float64)
    val = weighted_quantile(D["c"][cand], wv[cand], 0.75)
    return dict(D_full=val, cos_cutoff=cut, n_pool=int(len(rows)), n_cand=int(cand.sum()), weight_sum=float(wv[cand].sum()),
                median_c_cand=float(np.median(D["c"][cand])) if cand.any() else float("nan"))


def candidates(logI, isd, cache7) -> tuple[np.ndarray, np.ndarray, float]:
    """The D_full candidates (top-decile finite k=7 cos, beta < 0.5, w_e >= 4 px): (c, |v|_7 weights, cos cutoff)."""
    cos = cache7["cos"]
    fin = np.isfinite(cos)
    cut = float(np.percentile(cos[fin], 90))
    rows, cols = np.nonzero(fin & (cos >= cut))
    P = sample_profiles(logI, rows, cols, cache7["e_angle"][rows, cols])
    D = descriptors(project(P, isd[rows, cols]))
    cand = (D["beta"] < 0.5) & (D["w_e"] >= 4.0)
    return D["c"][cand], cache7["vmag"][rows, cols].astype(np.float64)[cand], cut


def d_peak(c, w, n_grid=4096) -> dict:
    """Rerun item 1: the highest peak of the w-weighted Gaussian KDE of log c, Silverman bandwidth (unweighted) on log c."""
    c, w = np.asarray(c, float), np.asarray(w, float)
    pos = c > 0
    x, w = np.log(c[pos]), w[pos]
    n = len(x)
    if n < 2:
        return dict(D_peak=float("nan"), n=n, n_dropped=int((~pos).sum()))
    q75, q25 = np.percentile(x, [75, 25])
    h = 0.9 * min(np.std(x, ddof=1), (q75 - q25) / 1.34) * n ** (-0.2)
    g = np.linspace(x.min() - 3 * h, x.max() + 3 * h, n_grid)
    f = np.zeros(n_grid)
    for s in range(0, n_grid, 256):
        z = (g[s:s + 256, None] - x[None, :]) / h
        f[s:s + 256] = (np.exp(-0.5 * z * z) * w[None, :]).sum(1)
    f /= h * np.sqrt(2 * np.pi) * w.sum()
    k = int(np.argmax(f))
    inside = (g >= x.min()) & (g <= x.max())
    loc = np.flatnonzero((f[1:-1] > f[:-2]) & (f[1:-1] >= f[2:])) + 1
    return dict(D_peak=float(np.exp(g[k])), log_peak=float(g[k]), h=float(h), n=n, n_dropped=int((~pos).sum()),
                prominence=float(f[k] / f[inside].mean()),
                local_maxima=[dict(D=float(np.exp(g[i])), f=float(f[i])) for i in loc[np.argsort(-f[loc])][:5]])
