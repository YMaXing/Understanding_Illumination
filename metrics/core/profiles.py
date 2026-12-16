"""Path profile and excursion (DESIGN.md §2).

Sampling: n = ceil(T) + 1 points evenly spaced from A (t = 0) to B (t = T), so the step is <= 1 px (T = |B - A|).
At each t, 2w + 1 band samples at perpendicular offsets -w..w px (w = band_half_width_px), each bilinear-interpolated;
a band sample is valid only if every neighbour with non-zero weight is a valid pixel. Per channel, the median across
the valid band samples; then Gaussian smoothing along t (sigma_t px) as a normalized convolution over the t that
have a valid band median (no padding at the ends).

One degree of freedom per pixel (§1): p_L is defined as p_I - p_R (both use the same samples and weights), so the
identity holds along the profile exactly, as ΔℓL = ΔℓI - ΔℓR does at the endpoints.

Excursion H_X = max_t of the channel-norm distance from p_X(t) to the segment [P_A(ℓX), P_B(ℓX)] in C-space.
"""

import math
import warnings

import numpy as np


def channel_norm(v, axis=-1):
    return np.sqrt(np.mean(np.square(v), axis=axis))


def _corners(valid, xs, ys):
    """Bilinear corners: [(rows, cols, weight)] x 4 and the validity of each sample (in bounds; every neighbour with
    non-zero weight valid). Depends only on the geometry and the validity mask."""
    H, W = valid.shape
    inb = (xs >= 0) & (xs <= W - 1) & (ys >= 0) & (ys <= H - 1)
    xs = np.clip(xs, 0, W - 1)
    ys = np.clip(ys, 0, H - 1)
    x0 = np.clip(np.floor(xs).astype(int), 0, max(W - 2, 0))
    y0 = np.clip(np.floor(ys).astype(int), 0, max(H - 2, 0))
    fx, fy = xs - x0, ys - y0
    x1, y1 = np.minimum(x0 + 1, W - 1), np.minimum(y0 + 1, H - 1)
    ok = inb.copy()
    corners = []
    for yy, xx, w in ((y0, x0, (1 - fy) * (1 - fx)), (y0, x1, (1 - fy) * fx), (y1, x0, fy * (1 - fx)), (y1, x1, fy * fx)):
        ok &= valid[yy, xx] | (w == 0)
        corners.append((yy, xx, w))
    return corners, ok


def _interp(X, corners):
    out = 0.0
    for yy, xx, w in corners:
        out = out + w[..., None] * X[yy, xx]
    return out


def _bilinear(X, valid, xs, ys):
    corners, ok = _corners(valid, xs, ys)
    return _interp(X, corners), ok


def band_geometry(valid, A, B, w):
    """Sample positions along A->B and their bilinear corners / validity (prediction-independent; reusable)."""
    ax, ay, bx, by = float(A["x"]), float(A["y"]), float(B["x"]), float(B["y"])
    T = math.hypot(bx - ax, by - ay)
    n = int(math.ceil(T)) + 1 if T > 0 else 1
    t = np.linspace(0.0, T, n)
    ux, uy = ((bx - ax) / T, (by - ay) / T) if T > 0 else (1.0, 0.0)
    nx, ny = -uy, ux
    s = np.arange(-w, w + 1, dtype=float)
    xs = ax + t[:, None] * ux + s[None, :] * nx
    ys = ay + t[:, None] * uy + s[None, :] * ny
    corners, ok = _corners(valid, xs, ys)                 # (n, 2w+1); ok depends only on valid
    return dict(t=t, corners=corners, ok=ok, n_ok=ok.sum(axis=1))


def band_median(geo, X):
    """Per-t median across the band of map X (H, W, C) at the samples of band_geometry: (n, C)."""
    vals = _interp(X, geo["corners"])                     # (n, 2w+1, C)
    v = np.where(geo["ok"][..., None], vals, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)            # all-NaN band -> NaN median
        return np.nanmedian(v, axis=1)


def sample_band(maps, valid, A, B, w):
    """Band medians along A->B for each map in `maps` (name -> (H, W, C)). Returns t (n,), {name: (n, C)}, n_ok (n,)."""
    geo = band_geometry(valid, A, B, w)
    return geo["t"], {name: band_median(geo, X) for name, X in maps.items()}, geo["n_ok"]


def smooth_weights(t, fin, sigma):
    """The normalized-convolution weights of smooth() for the finite-sample mask fin: (W, den)."""
    W = np.exp(-0.5 * ((t[:, None] - t[None, :]) / sigma) ** 2) * fin[None, :]
    return W, W.sum(axis=1)


def smooth_apply(Wd, p, fin):
    W, den = Wd
    num = W @ np.where(fin[:, None], p, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den[:, None] > 0, num / den[:, None], np.nan)


def smooth(t, p, sigma):
    """Normalized Gaussian convolution along t over finite samples; NaN where no finite sample has weight."""
    fin = np.all(np.isfinite(p), axis=-1)
    if sigma <= 0:
        return p.copy()
    return smooth_apply(smooth_weights(t, fin, sigma), p, fin)


def profile_I(lI, valid, A, B, P, sigma_t=None):
    """The prediction-independent half of profiles(): band geometry, p_I and the smoothing weights."""
    s = P["sigma_t_px"] if sigma_t is None else sigma_t
    geo = band_geometry(valid, A, B, P["band_half_width_px"])
    bI = band_median(geo, lI)
    fin = np.all(np.isfinite(bI), axis=-1)
    Wd = smooth_weights(geo["t"], fin, s) if s > 0 else None
    pI = smooth_apply(Wd, bI, fin) if s > 0 else bI.copy()
    return dict(geo=geo, sigma_t=s, fin=fin, Wd=Wd, pI=pI)


def profile_R(st, lR):
    """p_I, p_R, p_L (= p_I - p_R) from profile_I's state and ℓR; identical to profiles()."""
    bR = band_median(st["geo"], lR)
    fin = np.all(np.isfinite(bR), axis=-1)
    if st["sigma_t"] <= 0:
        pR = bR.copy()
    elif np.array_equal(fin, st["fin"]):
        pR = smooth_apply(st["Wd"], bR, fin)
    else:                                                  # non-finite ℓR in the band: weights from its own mask
        pR = smooth(st["geo"]["t"], bR, st["sigma_t"])
    pI = st["pI"]
    return dict(t=st["geo"]["t"], I=pI, R=pR, L=pI - pR, n_ok=st["geo"]["n_ok"], sigma_t=st["sigma_t"])


def profiles(lI, lR, valid, A, B, P, sigma_t=None):
    """p_I, p_R, p_L (= p_I - p_R) along A->B. P = config['profile']; sigma_t overrides P['sigma_t_px'].
    Returns dict(t, I, R, L, n_ok, sigma_t)."""
    return profile_R(profile_I(lI, valid, A, B, P, sigma_t), lR)


def excursion(p, a, b):
    """max_t channel-norm distance from p(t) (n, C) to the segment [a, b]; NaN if no finite p(t)."""
    d = b - a
    dd = float(d @ d)
    if dd > 0:
        s = np.clip(((p - a) @ d) / dd, 0.0, 1.0)
        q = a + s[:, None] * d
    else:
        q = a[None, :]
    dist = channel_norm(p - q)
    return float(np.nanmax(dist)) if np.isfinite(dist).any() else float("nan")


def _pav_increasing(y):
    """Pool-adjacent-violators: least-squares non-decreasing fit of the 1-D array y."""
    vals, wts, lens = [], [], []
    for v in y:
        vals.append(float(v))
        wts.append(1.0)
        lens.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            v2 = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            n2 = lens[-2] + lens[-1]
            del vals[-1], wts[-1], lens[-1]
            vals[-1], wts[-1], lens[-1] = v2, w, n2
    return np.repeat(vals, lens)


def isotonic(y):
    """Per channel, the better (smaller SSE) of the non-decreasing and non-increasing least-squares fits."""
    up = _pav_increasing(y)
    dn = -_pav_increasing(-y)
    return up if np.sum((y - up) ** 2) <= np.sum((y - dn) ** 2) else dn


def iso_excursion(p):
    """H_ref = max_t channel-norm of p(t) - iso(t) (Checkpoint 2, D1 alternative): the input's wiggle about its own
    per-channel monotone fit (removes the step, keeps the texture). NaN if no finite sample."""
    fin = np.all(np.isfinite(p), axis=-1)
    if not fin.any():
        return float("nan")
    q = p[fin]
    fit = np.stack([isotonic(q[:, c]) for c in range(q.shape[1])], axis=-1)
    return float(np.max(channel_norm(q - fit)))
