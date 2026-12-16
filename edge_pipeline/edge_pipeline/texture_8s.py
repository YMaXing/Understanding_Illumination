"""Phase 8s (METRICS.md "Phase 8s (parallel)"): noise-matched texture continuity. Label-free.

noise_fit      per-channel var(I) = a·Ī + b on flat 8 × 8 tiles (lowest-20% smoothed log-gradient per intensity bin, plane
               removed); bin medians; relative-weighted NNLS; residual = median |v_bin − pred| / pred
log_maps       ℓY, the high-pass hp = ℓY − G_σ2 ∗ ℓY and the predicted log-noise variance n(p)
kappa          diagnostic: median over flat tiles of var(hp) / mean n (the high-pass noise gain)
sides          8o-recipe strips (3–12 px, nearest step-contour pixel, ∇L4 sign): pixel coordinates per contour side
side_texture   v (noise-corrected high-pass variance), N (mean predicted noise), SNR
ltp_hist       512-bin local ternary pattern histogram at threshold t over a side's pixels
stat1, chi2    the two statistics
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import nnls

TILE = 8
N_BINS = 20
FLAT_Q = 20.0
MIN_FLAT_PER_BIN = 20
MIN_BINS = 5
BAD_RESID = 0.30
SIG = 2.0
SIDE_MIN, SIDE_MAX, SIDE_PX = 3.0, 12.0, 20
EPS_FRAC = 0.01
SNR_MIN = 2.0
NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


def _gauss(x):
    return ndi.gaussian_filter(x, SIG, mode="nearest")


def _tiles(H, W):
    nr, nc = H // TILE, W // TILE
    return nr, nc


def flat_tiles(img: np.ndarray, valid: np.ndarray):
    """(tile rows, tile cols) of the flat tiles and their bin index; plus the bin edges."""
    I = img.astype(np.float64)
    Y = np.maximum(I.mean(-1), 1e-6)
    lYs = _gauss(np.log(Y))
    gy, gx = np.gradient(lYs)
    G = np.hypot(gx, gy)
    H, W = Y.shape
    nr, nc = _tiles(H, W)
    crop = (slice(0, nr * TILE), slice(0, nc * TILE))
    blk = lambda a: a[crop].reshape(nr, TILE, nc, TILE).swapaxes(1, 2)
    allvalid = blk(valid).all(axis=(2, 3))
    s = blk(G).mean(axis=(2, 3))
    ym = blk(Y).mean(axis=(2, 3))
    tr, tc = np.nonzero(allvalid)
    sv, yv = s[tr, tc], ym[tr, tc]
    edges = np.geomspace(yv.min(), yv.max() * (1 + 1e-9), N_BINS + 1)
    bi = np.clip(np.digitize(yv, edges) - 1, 0, N_BINS - 1)
    keep = np.zeros(len(tr), bool)
    for b in range(N_BINS):
        m = bi == b
        if m.sum() == 0:
            continue
        keep[m] = sv[m] <= np.percentile(sv[m], FLAT_Q)
    return tr[keep], tc[keep], bi[keep]


def _plane_resid_var(block: np.ndarray) -> float:
    """block (8, 8): variance of the residual of a least-squares plane, ddof 3."""
    yy, xx = np.mgrid[0:TILE, 0:TILE]
    A = np.c_[np.ones(TILE * TILE), yy.ravel(), xx.ravel()]
    z = block.ravel()
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    r = z - A @ coef
    return float(r @ r / (TILE * TILE - 3))


def noise_fit(img: np.ndarray, valid: np.ndarray) -> dict:
    I = img.astype(np.float64)
    tr, tc, bi = flat_tiles(img, valid)
    out = dict(n_flat_tiles=int(len(tr)), channels=[])
    for c in range(3):
        Ib, vb = [], []
        for b in range(N_BINS):
            m = np.flatnonzero(bi == b)
            if len(m) < MIN_FLAT_PER_BIN:
                continue
            means, vars_ = [], []
            for k in m:
                blk = I[tr[k] * TILE:(tr[k] + 1) * TILE, tc[k] * TILE:(tc[k] + 1) * TILE, c]
                means.append(blk.mean())
                vars_.append(_plane_resid_var(blk))
            Ib.append(float(np.median(means)))
            vb.append(float(np.median(vars_)))
        Ib, vb = np.array(Ib), np.array(vb)
        if len(Ib) < 2:
            out["channels"].append(dict(a=float("nan"), b=float("nan"), resid=float("nan"), n_bins=int(len(Ib)), bins=[]))
            continue
        w = 1.0 / np.maximum(vb, 1e-12)
        coef, _ = nnls(np.c_[Ib * w, w], np.ones(len(Ib)))
        a, b = float(coef[0]), float(coef[1])
        pred = a * Ib + b
        resid = float(np.median(np.abs(vb - pred) / np.maximum(pred, 1e-12)))
        out["channels"].append(dict(a=a, b=b, resid=resid, n_bins=int(len(Ib)), bins=np.c_[Ib, vb, pred].tolist()))
    ch = out["channels"]
    out["bad"] = bool(any(not np.isfinite(x["resid"]) or x["resid"] > BAD_RESID or x["n_bins"] < MIN_BINS for x in ch))
    out["max_resid"] = float(max((x["resid"] for x in ch), default=float("nan")))
    out["_tiles"] = (tr, tc)
    return out


def log_maps(img: np.ndarray, ab) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ℓY, hp, n): n(p) = Σ_c (a_c Ī_c + b_c) / 9 / Ȳ², with Ī_c = G_σ2 ∗ I_c and Ȳ = mean_c Ī_c."""
    I = img.astype(np.float64)
    lY = np.log(np.maximum(I.mean(-1), 1e-6))
    hp = lY - _gauss(lY)
    Ibar = np.stack([_gauss(I[..., c]) for c in range(3)], -1)
    Yb = np.maximum(Ibar.mean(-1), 1e-6)
    vY = sum(a * np.maximum(Ibar[..., c], 0) + b for c, (a, b) in enumerate(ab)) / 9.0
    return lY, hp, vY / Yb ** 2


def kappa(hp, n, tiles) -> float:
    tr, tc = tiles
    r = []
    for i, j in zip(tr, tc):
        sl = (slice(i * TILE, (i + 1) * TILE), slice(j * TILE, (j + 1) * TILE))
        r.append(hp[sl].var(ddof=1) / n[sl].mean())
    return float(np.median(r)) if r else float("nan")


def sides(valid, lab, ids, L4) -> dict:
    """{contour id: (rr_b, cc_b, rr_d, cc_d)} or None (< SIDE_PX on a side) — the 8o recipe's strips."""
    out = {}
    if not (lab > 0).any():
        return out
    d, (ir, ic) = ndi.distance_transform_edt(lab == 0, return_indices=True)
    gy, gx = np.gradient(L4.astype(np.float64))
    near = lab[ir, ic]
    sel = valid & (d >= SIDE_MIN) & (d <= SIDE_MAX) & (near > 0)
    rr, cc = np.nonzero(sel)
    qr, qc = ir[rr, cc], ic[rr, cc]
    bright = ((rr - qr) * gy[qr, qc] + (cc - qc) * gx[qr, qc]) > 0
    cid = near[rr, cc]
    order = np.lexsort((bright, cid))
    cid, bright, rr, cc = cid[order], bright[order], rr[order], cc[order]
    bounds = np.searchsorted(cid, np.arange(int(lab.max()) + 2))
    for c in ids:
        c = int(c)
        a0, a1 = bounds[c], bounds[c + 1]
        b = bright[a0:a1]
        if b.sum() < SIDE_PX or (~b).sum() < SIDE_PX:
            out[c] = None
            continue
        r_, c_ = rr[a0:a1], cc[a0:a1]
        out[c] = (r_[b], c_[b], r_[~b], c_[~b])
    return out


def side_texture(hp, n, r, c) -> dict:
    vr = float(hp[r, c].var(ddof=1))
    N = float(n[r, c].mean())
    v = max(vr - N, 0.0)
    return dict(v_raw=vr, N=N, v=v, snr=float(np.sqrt(v) / np.sqrt(N)) if N > 0 else float("nan"))


def ltp_hist(lY, valid, r, c, t):
    """512-bin LTP histogram (upper 256 ‖ lower 256), normalised to sum 1, over centre pixels with 8 valid in-image
    neighbours; (hist or None, n centres)."""
    H, W = lY.shape
    ok = (r >= 1) & (r <= H - 2) & (c >= 1) & (c <= W - 2)
    r, c = r[ok], c[ok]
    for dr, dc in NB8:
        m = valid[r + dr, c + dc]
        r, c = r[m], c[m]
    if len(r) < SIDE_PX:
        return None, int(len(r))
    up = np.zeros(len(r), int)
    lo = np.zeros(len(r), int)
    ctr = lY[r, c]
    for k, (dr, dc) in enumerate(NB8):
        dlt = lY[r + dr, c + dc] - ctr
        up |= (dlt > t).astype(int) << k
        lo |= (dlt < -t).astype(int) << k
    h = np.concatenate([np.bincount(up, minlength=256), np.bincount(lo, minlength=256)]).astype(np.float64)
    return h / h.sum(), int(len(r))


def chi2(h1, h2) -> float:
    s = h1 + h2
    m = s > 0
    return float(0.5 * np.sum((h1[m] - h2[m]) ** 2 / s[m]))


def stat1(tb: dict, td: dict) -> float:
    eps = EPS_FRAC * (tb["N"] + td["N"]) / 2
    return float(abs(np.log(max(tb["v"], eps)) - np.log(max(td["v"], eps))))
