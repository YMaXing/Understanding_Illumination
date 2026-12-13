"""Illumination ceiling for bright lightness-like material edges (METRICS.md "Illumination ceiling for bright
lightness-like material edges", item 1). OpenCV and numpy only on image data.

  b        mean of the three log channels                    chi   log I minus its projection on the per-pixel ISD
  sat      any channel >= 0.98 x the image's raw maximum      (excluded from every level and pool)
  profile  edge_profile.sample_profiles at x along e; b(t) = channel mean; descriptors on b(t)
  levels   bands (beta >= 0.5, pol +1): reference = median b over both flanks, interior = median over |t - c| <= W/4
           steps (beta < 0.5): sides [3, 8] / [-8, -3]; reference = dark side, bright = bright side
  pool     |p - x| <= Rp, not saturated, outside the corridor (s = (p - x).e in [t_lo - 3, t_hi + 3] or [-3, 3]),
           |chi(p) - chi_ref| <= delta;   ell = P-th percentile of b over the pool (>= 200 pixels)
  rule     material iff ell <= min(reference + m1, bright - m2)
"""

from __future__ import annotations

import cv2
import numpy as np

from edges import edge_profile as EP

T = EP.T
NT = EP.NT
SAT_FRAC = 0.98
CORRIDOR = 3.0
MIN_POOL = 200
FLANKS = (T <= -8) | (T >= 8)
SIDE_P = (T >= 3) & (T <= 8)
SIDE_M = (T >= -8) & (T <= -3)

MATERIAL, NOT_MATERIAL, NO_DECISION, NOT_APPLICABLE = 1, 0, -1, -2
CLS_FLAT, CLS_BRIGHT_BAND, CLS_DARK_BAND, CLS_STEP = 0, 1, 2, 3
CLS_NAMES = {CLS_FLAT: "flat", CLS_BRIGHT_BAND: "bright band", CLS_DARK_BAND: "dark band", CLS_STEP: "step"}


def setting_ids():
    return [f"R{r}_P{p}_d{d}_a{a}_b{b}" for r in (40, 80) for p in (75, 90) for d in (0.03, 0.06) for a in (0.1, 0.2)
            for b in (0.1, 0.2, 0.3)]


def parse(sid):
    r, p, d, a, b = sid.split("_")
    return dict(Rp=int(r[1:]), P=int(p[1:]), delta=float(d[1:]), m1=float(a[1:]), m2=float(b[1:]))


# ---------------------------------------------------------------- per-pixel maps
def sat_mask(img: np.ndarray) -> np.ndarray:
    M = int(img.max())
    return (img.astype(np.float64) >= SAT_FRAC * M).any(-1)


def maps(img: np.ndarray, isdu: np.ndarray, logI: np.ndarray | None = None):
    """b (H, W) float32, chi (H, W, 3) float32, sat (H, W) bool."""
    if logI is None:
        logI = np.log(np.maximum(img.astype(np.float64), 1.0)).astype(np.float32)
    l = logI.astype(np.float64)
    n = isdu.astype(np.float64)
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    chi = l - (l * n).sum(-1, keepdims=True) * n
    return l.mean(-1).astype(np.float32), chi.astype(np.float32), sat_mask(img)


def sample(src: np.ndarray, rows, cols, ang) -> np.ndarray:
    """(N, 49[, C]) samples of src along e at the sampler's t (the edge-profile sampler itself)."""
    s = src if src.ndim == 3 else src[..., None]
    out = EP.sample_profiles(np.ascontiguousarray(s, np.float32), rows, cols, ang)
    return out if src.ndim == 3 else out[..., 0]


# ---------------------------------------------------------------- profile levels
def band_ends(b: np.ndarray, D: dict):
    """Half-maximum run ends (t_lo, t_hi) of sign(D*) delta around t*, as edge_profile.descriptors computes W."""
    p = np.asarray(b, np.float64)
    N = p.shape[0]
    r = np.arange(N)
    L, R = D["L"], D["R"]
    ell = 0.5 * (L + R)[:, None] + (R - L)[:, None] * T[None, :] / 20.0
    d = p - ell
    ist = np.argmax(np.where(EP.MID[None, :], np.abs(d), -1.0), 1)
    Ds = d[r, ist]
    pol = np.sign(Ds)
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
        tl = np.where(lb >= 0, T[lbc] + (half - g[r, lbc]) / (g[r, l] - g[r, lbc]) * EP.DT, T[0])
        rbc = np.minimum(rb, NT - 1)
        tr = np.where(rb <= NT - 1, T[rr] + (g[r, rr] - half) / (g[r, rr] - g[r, rbc]) * EP.DT, T[-1])
    return tl, tr


def _wmed(x, m):
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(np.where(m, x, np.nan), 1)


def _wmean(x, m):
    """x (N, 49, 3), m (N, 49) -> (N, 3) mean over m (NaN if empty)."""
    c = m.sum(1)
    s = (x * m[..., None]).sum(1)
    with np.errstate(all="ignore"):
        return np.where(c[:, None] > 0, s / np.maximum(c, 1)[:, None], np.nan)


def point_levels(logI, chi, satf, rows, cols, ang) -> dict:
    """Class, levels, reference chi and corridor at points (rows, cols) with k=7 e_angle ang. satf = sat as float32."""
    rows = np.asarray(rows)
    N = len(rows)
    P = EP.sample_profiles(logI, rows, cols, ang).astype(np.float64)
    b = P.mean(-1)
    X = sample(chi, rows, cols, ang).astype(np.float64)
    ok = sample(satf, rows, cols, ang) <= 0
    D = EP.descriptors(b)
    tl, tr = band_ends(b, D)
    beta, pol = D["beta"], D["pol"]
    cls = np.full(N, CLS_FLAT)
    fin = np.isfinite(beta) & (pol != 0)
    cls[fin & (beta >= 0.5) & (pol > 0)] = CLS_BRIGHT_BAND
    cls[fin & (beta >= 0.5) & (pol < 0)] = CLS_DARK_BAND
    cls[fin & (beta < 0.5)] = CLS_STEP
    band = cls == CLS_BRIGHT_BAND
    # bands
    c = 0.5 * (tl + tr)
    W = tr - tl
    inner = np.abs(T[None, :] - c[:, None]) <= (W / 4.0)[:, None]
    near = np.argmin(np.abs(T[None, :] - c[:, None]), 1)
    none = ~inner.any(1)
    inner[none, near[none]] = True
    flank = np.broadcast_to(FLANKS, (N, NT))
    ref_band = _wmed(b, flank & ok)
    int_band = _wmed(b, inner & ok)
    chi_band = _wmean(X, flank & ok)
    # steps
    sp = _wmed(b, np.broadcast_to(SIDE_P, (N, NT)) & ok)
    sm = _wmed(b, np.broadcast_to(SIDE_M, (N, NT)) & ok)
    plus_bright = ~(sm > sp)                       # ties (and NaN) -> the + side is bright
    dark_m = np.where(plus_bright[:, None], SIDE_M[None, :], SIDE_P[None, :]) & ok
    chi_step = _wmean(X, dark_m)
    bright_m = np.where(plus_bright[:, None], SIDE_P[None, :], SIDE_M[None, :]) & ok
    chi_bright_step = _wmean(X, bright_m)
    refmask = np.where(band[:, None], flank & ok, dark_m)
    ref = np.where(band, ref_band, np.where(plus_bright, sm, sp))
    hi = np.where(band, int_band, np.where(plus_bright, sp, sm))
    chi_ref = np.where(band[:, None], chi_band, chi_step)
    lo_c = np.where(band, tl - CORRIDOR, -CORRIDOR)
    hi_c = np.where(band, tr + CORRIDOR, CORRIDOR)
    n_excl = (~ok).sum(1)
    lev_ok = np.isfinite(ref) & np.isfinite(hi) & np.isfinite(chi_ref).all(1)
    return dict(cls=cls, beta=beta, pol=pol, W=W, W_cens=D["W_cens"], tl=tl, tr=tr, tstar=D["tstar"], ref=ref, hi=hi,
                chi_ref=chi_ref, lo_c=lo_c, hi_c=hi_c, n_excl=n_excl, lev_ok=lev_ok, b=b, ok=ok, plus_bright=plus_bright,
                refmask=refmask, chi_dark_step=chi_step, chi_bright_step=chi_bright_step)


# ---------------------------------------------------------------- pools
class Pools:
    """Disc pools around points: b and chi gathered from arrays padded by Rmax (NaN outside the image / saturated)."""

    def __init__(self, b, chi, sat, rmax=80, stride=1):
        H, W = b.shape
        self.H, self.W, self.R, self.stride = H, W, rmax, stride
        F = np.full((H + 2 * rmax, W + 2 * rmax, 4), np.nan, np.float32)
        bb = np.where(sat, np.nan, b).astype(np.float32)
        F[rmax:rmax + H, rmax:rmax + W, 0] = bb
        F[rmax:rmax + H, rmax:rmax + W, 1:] = chi
        self.Wp = W + 2 * rmax
        self.F = F.reshape(-1, 4)
        self._offs = {}

    def offsets(self, Rp):
        if Rp not in self._offs:
            r = np.arange(-Rp, Rp + 1)
            oy, ox = np.meshgrid(r, r, indexing="ij")
            m = oy * oy + ox * ox <= Rp * Rp
            oy, ox = oy[m], ox[m]
            self._offs[Rp] = (oy, ox, (oy * self.Wp + ox).astype(np.int64))
        return self._offs[Rp]

    def ell(self, rows, cols, ang, lo_c, hi_c, chi_ref, Rp, delta, Ps, chunk=48, chi_alt=None):
        """(N, len(Ps)) lit levels (NaN where the pool has < MIN_POOL pixels) and (N,) pool sizes.
        chi_alt (N, 3), second iteration's shift pooling: also keep pixels within delta of chi_alt."""
        oy, ox, off = self.offsets(Rp)
        rows, cols = np.asarray(rows, np.int64), np.asarray(cols, np.int64)
        if self.stride > 1:
            raise NotImplementedError("stride lattice is only the registered fallback")
        N = len(rows)
        out = np.full((N, len(Ps)), np.nan)
        npool = np.zeros(N, np.int64)
        base = (rows + self.R) * self.Wp + (cols + self.R)
        ca, sa = np.cos(ang), np.sin(ang)
        d2 = delta * delta
        qs = np.asarray(Ps, float)
        for s in range(0, N, chunk):
            sl = slice(s, s + chunk)
            G = self.F[base[sl, None] + off[None, :]]                     # (n, K, 4)
            bg = G[..., 0]
            sc = ox[None, :] * ca[sl, None] + oy[None, :] * sa[sl, None]
            keep = np.isfinite(bg) & ((sc < lo_c[sl, None]) | (sc > hi_c[sl, None]))
            dc = G[..., 1:] - chi_ref[sl, None, :].astype(np.float32)
            near = (dc * dc).sum(-1) <= d2
            if chi_alt is not None:
                da = G[..., 1:] - chi_alt[sl, None, :].astype(np.float32)
                near |= (da * da).sum(-1) <= d2
            keep &= near
            cnt = keep.sum(1)
            npool[sl] = cnt
            for j in np.nonzero(cnt >= MIN_POOL)[0]:
                out[s + j] = np.percentile(bg[j][keep[j]].astype(np.float64), qs)
        return out, npool

    def mask(self, row, col, ang, lo_c, hi_c, chi_ref, Rp, delta, chi_alt=None):
        """Pool pixels of one point as (rows, cols) image coordinates."""
        oy, ox, off = self.offsets(Rp)
        G = self.F[(row + self.R) * self.Wp + (col + self.R) + off]
        sc = ox * np.cos(ang) + oy * np.sin(ang)
        dc = G[:, 1:] - np.asarray(chi_ref, np.float32)[None, :]
        near = (dc * dc).sum(-1) <= delta * delta
        if chi_alt is not None:
            da = G[:, 1:] - np.asarray(chi_alt, np.float32)[None, :]
            near |= (da * da).sum(-1) <= delta * delta
        keep = np.isfinite(G[:, 0]) & ((sc < lo_c) | (sc > hi_c)) & near
        return row + oy[keep], col + ox[keep]


def calls(L: dict, ell: np.ndarray, m1: float, m2: float) -> np.ndarray:
    """Per point: MATERIAL / NOT_MATERIAL / NO_DECISION / NOT_APPLICABLE for one setting (ell for its (Rp, P, delta))."""
    out = np.full(len(L["cls"]), NO_DECISION)
    out[L["cls"] == CLS_DARK_BAND] = NOT_APPLICABLE
    app = ((L["cls"] == CLS_BRIGHT_BAND) | (L["cls"] == CLS_STEP)) & L["lev_ok"] & np.isfinite(ell)
    U = np.minimum(L["ref"] + m1, L["hi"] - m2)
    out[app] = np.where(ell[app] <= U[app], MATERIAL, NOT_MATERIAL)
    return out


def margin(L: dict, ell: np.ndarray, m1: float, m2: float) -> np.ndarray:
    """min(reference + m1, bright - m2) - ell (>= 0 means material)."""
    return np.minimum(L["ref"] + m1, L["hi"] - m2) - ell


# ---------------------------------------------------------------- paint in shadow: texture
def robust_std_plane(v, s, u):
    """1.4826 MAD of the residuals of a least-squares plane v ~ 1 + s + u (NaN if < 10 finite samples)."""
    m = np.isfinite(v)
    if m.sum() < 10:
        return np.nan
    A = np.stack([np.ones(m.sum()), s[m], u[m]], 1)
    coef, *_ = np.linalg.lstsq(A, v[m], rcond=None)
    res = v[m] - A @ coef
    return float(1.4826 * np.median(np.abs(res - np.median(res))))


def texture(bimg, satf, row, col, ang, tl, tr):
    """|log(sigma_band / sigma_flank)| and the three robust stds (bands with W >= 6, not censored)."""
    W = tr - tl
    c = 0.5 * (tl + tr)
    ns = max(3, int(round(0.6 * W)))
    sgrid = np.arange(ns) - (ns - 1) / 2.0
    ugrid = np.arange(-6.0, 6.0 + 1e-9, 1.0)
    e = np.array([np.cos(ang), np.sin(ang)])
    tdir = np.array([-np.sin(ang), np.cos(ang)])

    def win(s0):
        S, U = np.meshgrid(s0 + sgrid, ugrid, indexing="ij")
        X = (col + S * e[0] + U * tdir[0]).astype(np.float32)
        Y = (row + S * e[1] + U * tdir[1]).astype(np.float32)
        v = cv2.remap(np.ascontiguousarray(bimg, np.float32), X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).astype(np.float64)
        sv = cv2.remap(np.ascontiguousarray(satf, np.float32), X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        v = np.where(sv > 0, np.nan, v)
        return robust_std_plane(v.ravel(), S.ravel(), U.ravel())

    sb = win(c)
    s1 = win(tr + 1 + 0.3 * W)
    s2 = win(tl - 1 - 0.3 * W)
    sf = np.nanmean([s1, s2]) if np.isfinite([s1, s2]).all() else np.nan
    with np.errstate(all="ignore"):
        score = abs(np.log(sb / sf)) if (np.isfinite(sb) and np.isfinite(sf) and sb > 0 and sf > 0) else np.nan
    return dict(score=score, s_band=sb, s_flank1=s1, s_flank2=s2)


# ---------------------------------------------------------------- second iteration
def ref_percentiles(L: dict, Ps) -> np.ndarray:
    """(N, len(Ps)) percentiles of b over each point's valid reference samples (NaN if none)."""
    b, m = L["b"], L["refmask"]
    out = np.full((len(b), len(Ps)), np.nan)
    for j in np.nonzero(m.any(1))[0]:
        out[j] = np.percentile(b[j][m[j]], np.asarray(Ps, float))
    return out


def theta(v, n):
    """Angle (rad) of v to the axis n: atan2(|v - (v.n) n|, |v.n|)."""
    v = np.asarray(v, np.float64)
    n = np.asarray(n, np.float64)
    vn = (v * n).sum(-1)
    return np.arctan2(np.linalg.norm(v - vn[..., None] * n, axis=-1), np.abs(vn))


def shift_estimate(d: np.ndarray, min_n=50) -> dict:
    """s_chi = component-wise median of side differences d (N, 3); spread = median |d - s_chi|; 0 below min_n."""
    d = np.asarray(d, np.float64)
    d = d[np.isfinite(d).all(1)]
    if len(d) < min_n:
        return dict(s=[0.0, 0.0, 0.0], n=int(len(d)), spread=float("nan"), fallback=True)
    s = np.median(d, 0)
    return dict(s=s.tolist(), n=int(len(d)), spread=float(np.median(np.linalg.norm(d - s, axis=1))), fallback=False)


def calls2(cls, lev_ok, refPL, poolPL, hi, poolPH, r, m1, m2, rg, scope):
    """Second-iteration calls. scope 'bb' (bright bands) or 'bs' (bright bands + steps); rg None or a float."""
    out = np.full(len(cls), NO_DECISION)
    inscope = (cls == CLS_BRIGHT_BAND) | ((cls == CLS_STEP) if scope == "bs" else False)
    out[~inscope] = NOT_APPLICABLE
    app = inscope & lev_ok & np.isfinite(poolPL) & np.isfinite(poolPH) & np.isfinite(refPL)
    with np.errstate(invalid="ignore"):
        mat = (refPL >= poolPL - m1) & (hi >= poolPH + m2)
        if rg is not None:
            mat &= np.isfinite(r) & (r >= rg)
    out[app] = np.where(mat[app], MATERIAL, NOT_MATERIAL)
    return out


def ridge_filter(C: np.ndarray, L: int) -> np.ndarray:
    """Keep the 8-connected components of C with at least L pixels."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(C.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= L
    return keep[lab]
