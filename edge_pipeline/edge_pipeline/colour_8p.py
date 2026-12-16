"""Phase 8p (METRICS.md "Phase 8p (parallel)"): colour identifiability of lightness-like material steps under BIDR.

Label-free building blocks:
image_params    S, n, σ_n from an image's lit-dark pair patches (per-channel log-RGB pixel arrays)
basis           ĝ, ê, ĉ with ê·n > 0
ang             the in-plane angle atan2(v·ê, v·ĝ)
s_curve         the BIDR step s(γ) = log(1 + γ/S) − log(1 + 1/S)
contour_scores  ψ, φ_chord, z_c, m_sector, m_chord, combined, θ, |d⊥| for one contour step Δ with per-channel var(Δ)
"""

from __future__ import annotations

import numpy as np

G = np.ones(3) / np.sqrt(3.0)
N_BOOT_PAIR = 500
GAMMA_GRID = np.linspace(0.0, 1.0, 10001)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def angle(u, v) -> float:
    """Unsigned angle between u and v, radians."""
    c = float(np.dot(unit(u), unit(v)))
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def basis(n):
    """(ĝ, ê, ĉ): ĉ = unit(ĝ × n), ê = ĉ × ĝ, signed so that ê·n > 0."""
    c = unit(np.cross(G, n))
    e = np.cross(c, G)
    if e @ n < 0:
        e, c = -e, -c
    return G, e, c


def ang(v, g, e) -> float:
    return float(np.arctan2(np.dot(v, e), np.dot(v, g)))


def pair_step(lit_px: np.ndarray, dark_px: np.ndarray):
    """N_i = mean log I(lit) − mean log I(dark), per channel (pixels: (k, 3) log RGB)."""
    return lit_px.mean(0) - dark_px.mean(0)


def orient_pair(a_px: np.ndarray, b_px: np.ndarray):
    """(lit, dark): lit is the end with the higher mean log intensity (mean over channels of the patch-mean log RGB)."""
    return (a_px, b_px) if a_px.mean(0).mean() >= b_px.mean(0).mean() else (b_px, a_px)


def image_params(pairs: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """pairs: [(lit_px, dark_px)] usable pairs. Returns N, S (or None), n, σ_n (radians), spread records."""
    k = len(pairs)
    if k == 0:
        return dict(n_pairs=0, N=None, S=None, n=None, sigma_n=float("nan"), sigma_n_kind="none")
    Ni = np.array([pair_step(l, d) for l, d in pairs])
    N = Ni.mean(0)
    n = unit(N)
    S = 1.0 / (np.exp(N) - 1.0) if np.all(N > 0) else None
    with np.errstate(divide="ignore", invalid="ignore"):
        Si = 1.0 / (np.exp(Ni) - 1.0)
    rec = dict(n_pairs=k, N=N.tolist(), S=None if S is None else S.tolist(), n=n.tolist(),
               N_sd=Ni.std(0, ddof=1).tolist() if k >= 2 else [float("nan")] * 3,
               S_sd=np.nanstd(np.where(np.all(Ni > 0, 1)[:, None], Si, np.nan), 0, ddof=1).tolist() if k >= 2 else [float("nan")] * 3,
               n_pairs_nonpositive=int((~np.all(Ni > 0, 1)).sum()))
    if k >= 2:
        a = np.array([angle(x, N) for x in Ni])
        rec |= dict(sigma_n=float(np.sqrt(np.mean(a ** 2))), sigma_n_kind="pairs")
    else:
        l, d = pairs[0]
        rng = np.random.default_rng(0)
        a = []
        for _ in range(N_BOOT_PAIR):
            lb = l[rng.integers(0, len(l), len(l))]
            db = d[rng.integers(0, len(d), len(d))]
            a.append(angle(pair_step(lb, db), N))
        rec |= dict(sigma_n=float(np.sqrt(np.mean(np.square(a)))), sigma_n_kind="bootstrap")
    return rec


def image_angles(n, S) -> dict:
    """α, φ_lit, φ_umbra (radians, in-plane) and the out-of-plane angles of 1/(1 + S) and 1/S."""
    g, e, c = basis(n)
    out = dict(alpha=ang(n, g, e))
    if S is None:
        return out | dict(phi_lit=float("nan"), phi_umbra=float("nan"), oop_lit=float("nan"), oop_umbra=float("nan"))
    S = np.asarray(S, float)
    vl, vu = 1.0 / (1.0 + S), 1.0 / S
    return out | dict(phi_lit=ang(vl, g, e), phi_umbra=ang(vu, g, e),
                      oop_lit=float(np.arcsin(min(1.0, abs(unit(vl) @ c)))), oop_umbra=float(np.arcsin(min(1.0, abs(unit(vu) @ c)))))


def s_curve(gamma, S):
    """s(γ) per channel; gamma scalar or (k,) -> (3,) or (k, 3)."""
    gm = np.asarray(gamma, float)[..., None]
    S = np.asarray(S, float)
    return np.log1p(gm / S) - np.log1p(1.0 / S)


def chord(delta, S, g, e, phi_lit):
    """(γ*, φ_chord): γ* ∈ [0, 1] minimising |Δ + s(γ)| on the 10,001-point grid (smallest minimiser); φ_chord =
    ang(−s(γ*)), or φ_lit when γ* = 1."""
    r = np.linalg.norm(delta[None, :] + s_curve(GAMMA_GRID, S), axis=1)
    i = int(np.argmin(r))
    gs = float(GAMMA_GRID[i])
    if i == len(GAMMA_GRID) - 1:
        return gs, float(phi_lit)
    return gs, ang(-s_curve(gs, S), g, e)


def contour_scores(delta, var, img: dict) -> dict:
    """Per-contour quantities. delta (3,), var (3,) = var(Δ_c); img: n (3,), S (3,) or None, sigma_n, phi_lit, N."""
    delta, var = np.asarray(delta, float), np.asarray(var, float)
    n = np.asarray(img["n"], float)
    g, e, c = basis(n)
    a, b = float(delta @ g), float(delta @ e)
    psi = float(np.arctan2(b, a))
    jac = (a * e - b * g) / (a * a + b * b)
    se_psi = float(np.sqrt(np.sum(jac ** 2 * var)))
    sig_n = float(img["sigma_n"])
    sig_psi = float(np.sqrt(se_psi ** 2 + sig_n ** 2))
    cc = float(delta @ c)
    se_c = float(np.sqrt(np.sum(c ** 2 * var)))
    dn = float(np.linalg.norm(delta))
    zc = cc / float(np.sqrt(se_c ** 2 + (dn * sig_n) ** 2))
    par = float(delta @ n)
    perp = float(np.linalg.norm(delta - par * n))
    out = dict(psi=psi, se_psi=se_psi, sigma_psi=sig_psi, c=cc, se_c=se_c, z_c=zc, abs_z_c=abs(zc),
               theta=float(np.degrees(np.arctan2(perp, abs(par)))), dperp=perp,
               depth_frac=par / float(np.linalg.norm(img["N"])))
    if img.get("S") is None:
        return out | dict(gamma_star=float("nan"), phi_chord=float("nan"), m_sector=float("nan"), m_chord=float("nan"),
                          combined=float("nan"))
    gs, phc = chord(delta, img["S"], g, e, img["phi_lit"])
    ms = (img["phi_lit"] - psi) / sig_psi
    return out | dict(gamma_star=gs, phi_chord=phc, m_sector=ms, m_chord=(phc - psi) / sig_psi, combined=max(abs(zc), ms))
