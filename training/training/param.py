"""Phase 8a Part D (parallel; code and unit tests only, nothing adopted): parameterisation variants of log L.

Kinds (DECISIONS.md "Phase 8a (parallel)"; METRICS.md "Phase 8a (parallel)"):
  an      log L = a·n                                  1 output per pixel (Phase 7: n = the bundle's isd)
  an_bg   D1: log L = a·n + b·g, g = (1, 1, 1)/√3     2 outputs per pixel
  free    D2: log L = ℓ, a free 3-vector per pixel       3 outputs per pixel, plus μ·P(ℓ) below

D2's penalty P (Phase 8b ruling 1: P⊥ on log L itself, so that D2 → D1 exactly as μ → ∞):
  - per pixel p, P⊥_p projects onto the orthogonal complement of span{n_p, g}: Gram–Schmidt from g, e = n_p − (n_p·g) g,
    k = e/|e| (k = 0 where |e| < 1e-9, i.e. n ∥ g, where the span is g alone), P⊥ℓ = ℓ − (g·ℓ) g − (k·ℓ) k;
  - P = Σ_p ρ_ε(P⊥_p log L_p) / (number of pixels), ρ_ε(v) = sqrt(‖v‖² + ε²) − ε with the loss's ε = 1e-3 (accepted by
    the owner; the plain norm has no gradient at 0, and log L = 0 at the U-Net's step 0); unweighted, batch-pooled.
  P = 0 exactly on D1's set (any n), so D2's optimum rises to D1's as μ grows (gap ≈ 1/μ: ρ_ε is smooth at 0).
  (Phase 8a applied P⊥ to the link differences; superseded.)

Shared pieces, identical for every kind:
  - S, M and Q are the Phase 7c functions of log L and log R = log I − log L (loss.smoothness, loss.material,
    loss.quadratic_smoothness): same links, weights, masks and anchors;
  - η term: η·mean over pixels of Σ_k coef_k² (coefficient form; for "an" this is the Phase 7c η·mean(a²));
    eta_on="logL" uses η·mean‖log L‖² instead (equal for "an" when |n| = 1; used by the D2 → D1 limit test so that both
    kinds minimise the same function on D1's set).
Total (stop-gradient form, the U-Net's loss): S + λ_m M + δ Q + η·(η term) + μ·P (μ only for "free").
"""

from __future__ import annotations

import math

import torch

from . import loss as LS

KINDS = {"an": 1, "an_bg": 2, "free": 3}
G = (1.0 / math.sqrt(3.0),) * 3
DEGENERATE = 1e-9


def n_out(kind: str) -> int:
    if kind not in KINDS:
        raise ValueError(f"unknown parameterisation {kind!r}; one of {sorted(KINDS)}")
    return KINDS[kind]


def g_like(n: torch.Tensor) -> torch.Tensor:
    """g = (1, 1, 1)/√3 broadcast to n's shape (channel dim 1 for (B, 3, H, W), dim 0 for (3, H, W))."""
    shape = [1] * n.dim()
    shape[1 if n.dim() == 4 else 0] = 3
    return torch.tensor(G, dtype=n.dtype, device=n.device).reshape(shape).expand_as(n)


def log_L(coef: torch.Tensor, n: torch.Tensor, kind: str) -> torch.Tensor:
    """coef (B, k, H, W), n (B, 3, H, W) -> log L (B, 3, H, W)."""
    k = n_out(kind)
    if coef.shape[1] != k:
        raise ValueError(f"{kind}: expected {k} coefficient channels, got {coef.shape[1]}")
    if kind == "an":
        return coef * n
    if kind == "an_bg":
        return coef[:, :1] * n + coef[:, 1:2] * g_like(n)
    return coef


def eta_term(coef: torch.Tensor, logL: torch.Tensor, eta_on: str = "coef") -> torch.Tensor:
    if eta_on == "coef":
        return coef.pow(2).sum(1).mean()
    if eta_on == "logL":
        return logL.pow(2).sum(1).mean()
    raise ValueError(eta_on)


def pixel_complement(n: torch.Tensor) -> torch.Tensor:
    """Per pixel, the unit vector k completing (g, k) to an orthonormal basis of span{n_p, g}; same shape as n
    (B, 3, H, W). k = 0 where n_p ∥ g."""
    nl = n / n.norm(dim=1, keepdim=True).clamp_min(1e-30)
    g = g_like(nl)
    e = nl - (nl * g).sum(1, keepdim=True) * g
    en = e.norm(dim=1, keepdim=True)
    return torch.where(en > DEGENERATE, e / en.clamp_min(1e-30), torch.zeros_like(e))


def perp(d: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """P⊥ d for vectors d (B, 3, ...) and their complement vectors k (same shape)."""
    g = g_like(d)
    return d - (d * g).sum(1, keepdim=True) * g - (d * k).sum(1, keepdim=True) * k


def perp_penalty(logL: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """P = Σ_p ρ_ε(P⊥_p log L_p) / number of pixels (Charbonnier, ε = loss.EPS; unweighted, batch-pooled)."""
    p = perp(logL, pixel_complement(n))
    return LS.charbonnier_joint(p).sum() / max(p[:, 0].numel(), 1)


def amended_total_loss_param(log_I, coef, n, w, regions, eligible, lam_m, q=0.95, delta=1e-4, eta=1e-6, kind="an",
                             mu=0.0, eta_on="coef") -> dict:
    """The amended loss (Phase 7c rulings 2–3) for any kind, in stop-gradient form (the U-Net's loss):
    S + λ_m M + δ Q + η·eta_term + μ P (P only for "free"; μ must be 0 otherwise). For kind "an" with eta_on "coef" this
    is loss.amended_total_loss term for term."""
    if kind != "free" and mu:
        raise ValueError("mu applies to the free kind (D2) only")
    lL = log_L(coef, n, kind)
    S = LS.smoothness(lL, w)
    M = LS.material(log_I - lL, regions, eligible, q)
    Q = LS.quadratic_smoothness(lL, w)
    E = eta_term(coef, lL, eta_on)
    P = perp_penalty(lL, n) if kind == "free" else lL.new_zeros(())
    return dict(S=S, M=M, Q=Q, E=E, P=P, total=S + lam_m * M + delta * Q + eta * E + mu * P)
