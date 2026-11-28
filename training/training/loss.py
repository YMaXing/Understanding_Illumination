"""The training loss (DECISIONS.md 2026-11-27, Phase 7 Part A). Parameterisation: log L = a·n (n = the bundle's isd, a one
scalar per pixel), log R = log I − log L.

S, smoothness (the existing branch's form, origin/illumination-pipeline 19a1abd pipeline/losses.py
IlluminationSmoothnessLoss): Charbonnier ρ(d) = sqrt(Σ_c d_c² + ε²) − ε, ε = 1e-3, joint over channels, on log L; forward
4-neighbour differences (links inside the image only); each link weighted by min(w_p, w_q); S = Σ w_link ρ / Σ w_link,
pooled over the batch (denominator clamped at 1, as there). γ = 1: w is used as the bundle gives it.

M, material (Phase 7 review ruling 1, exact pinball): per pixel and channel, u = log R_c − a_r,c and
ρ_q(u) = q·u for u ≥ 0, (1 − q)·(−u) for u < 0 (no smoothing of the kink); summed over channels, averaged over anchored
pixels (pooled over the batch). The anchor a_r,c is the stop-gradient inverted-CDF q-quantile of predicted log R_c over
region r's eligible pixels: the ⌈q·N⌉-th smallest value, which minimises Σ ρ_q(x − c) over c exactly, so by the envelope
theorem the stop-gradient gradient is the exact gradient of the convex F_r(x) = min_c Σ ρ_q(x − c). Eligible = not in the
boundary band, sky, saturated or small-region (< A_min) masks; the anchor statistic and the loss use exactly that set.
Region ids are the bundle's group ids; they may be non-connected (one id = one group). The quantile is vectorised: one
stable sort by value, then a stable sort by region id, offsets from bincount / cumsum; no Python loop over regions.

Total = S + λ_m · M.
"""

from __future__ import annotations

import torch

EPS = 1e-3


def charbonnier_joint(d: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """(B, C, ...) -> (B, 1, ...): sqrt(Σ_c d_c² + ε²) − ε."""
    return torch.sqrt(d.pow(2).sum(dim=1, keepdim=True) + eps ** 2) - eps


def smoothness(log_L: torch.Tensor, w: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """log_L (B, 3, H, W); w (B, 1, H, W) or (B, H, W)."""
    if w.dim() == 3:
        w = w.unsqueeze(1)
    w = w.to(log_L.dtype)
    dx = log_L[..., :, 1:] - log_L[..., :, :-1]
    dy = log_L[..., 1:, :] - log_L[..., :-1, :]
    wx = torch.minimum(w[..., :, 1:], w[..., :, :-1])
    wy = torch.minimum(w[..., 1:, :], w[..., :-1, :])
    num = (wx * charbonnier_joint(dx, eps)).sum() + (wy * charbonnier_joint(dy, eps)).sum()
    den = wx.sum() + wy.sum()
    return num / den.clamp_min(1.0)


def order_index(counts: torch.Tensor, q: float) -> torch.Tensor:
    """0-based index of the inverted-CDF q-quantile: ⌈q·N⌉ − 1, floored at 0 (q·N rounded at 1e-9 so that float noise
    cannot move an exact integer, e.g. 0.95 × 20)."""
    qn = torch.round(q * counts.to(torch.float64) * 1e9) / 1e9
    return torch.clamp(torch.ceil(qn).long() - 1, min=0)


def region_order_stat(values: torch.Tensor, labels: torch.Tensor, n_regions: int, q: float) -> torch.Tensor:
    """values (P, C), labels (P,) in [0, n_regions): per region and channel the ⌈q·N⌉-th smallest value (inverted-CDF
    quantile), (n_regions, C); NaN for regions with no pixel. Vectorised, no loop over regions."""
    P, C = values.shape
    counts = torch.bincount(labels, minlength=n_regions)
    starts = torch.cumsum(counts, 0) - counts
    out = torch.full((n_regions, C), float("nan"), dtype=values.dtype, device=values.device)
    has = counts > 0
    if not bool(has.any()):
        return out
    k = order_index(counts[has], q)
    for c in range(C):                                         # channels only (3), never regions
        o1 = torch.argsort(values[:, c], stable=True)
        o2 = torch.argsort(labels[o1], stable=True)
        sv = values[o1[o2], c]
        out[has, c] = sv[starts[has] + k]
    return out


def pinball(u: torch.Tensor, q: float) -> torch.Tensor:
    return torch.where(u >= 0, q * u, (q - 1.0) * u)


def region_quantile(values: torch.Tensor, labels: torch.Tensor, n_regions: int, q: float) -> torch.Tensor:
    """SUPERSEDED (Phase 7, interpolated quantile; kept for the record): values (P, C), labels (P,) in [0, n_regions): the
    per-region, per-channel q-quantile (linear interpolation between order statistics, numpy's default), (n_regions, C);
    NaN for regions with no pixel. Vectorised, no loop over regions."""
    P, C = values.shape
    counts = torch.bincount(labels, minlength=n_regions)
    starts = torch.cumsum(counts, 0) - counts
    out = torch.full((n_regions, C), float("nan"), dtype=values.dtype, device=values.device)
    has = counts > 0
    if not bool(has.any()):
        return out
    pos = q * (counts[has] - 1).to(values.dtype)
    lo = torch.floor(pos).long()
    hi = torch.minimum(lo + 1, counts[has] - 1)
    frac = pos - lo.to(values.dtype)
    for c in range(C):                                         # channels only (3), never regions
        o1 = torch.argsort(values[:, c], stable=True)
        o2 = torch.argsort(labels[o1], stable=True)
        sv = values[o1[o2], c]                                 # sorted by region, then by value within a region
        base = starts[has]
        vlo, vhi = sv[base + lo], sv[base + hi]
        out[has, c] = vlo + frac * (vhi - vlo)
    return out


def material(log_R: torch.Tensor, regions: torch.Tensor, eligible: torch.Tensor, q: float = 0.95,
             eps: float = EPS, return_anchor: bool = False, anchor_grad: bool = False):
    """log_R (B, 3, H, W); regions (B, H, W) int64 group ids; eligible (B, H, W) bool. Mean over anchored pixels of
    Σ_c ρ_q(log R_c − anchor_r,c), anchor = stop-gradient inverted-CDF region q-quantile over the same eligible pixels.
    (eps and anchor_grad are unused by the pinball form; kept for the Phase 7 drift diagnostic's signature.)"""
    B, C = log_R.shape[:2]
    total = log_R.new_zeros(())
    count = 0
    anchors = []
    for b in range(B):                                         # batch only
        m = eligible[b].reshape(-1)
        if not bool(m.any()):
            anchors.append(None)
            continue
        vals = log_R[b].reshape(C, -1)[:, m].T                 # (P, C)
        lab = regions[b].reshape(-1)[m]
        uniq, inv = torch.unique(lab, return_inverse=True)
        with torch.no_grad():
            anc = region_order_stat(vals.detach(), inv, len(uniq), q)
        u = vals - anc[inv]                                    # anchor detached: no gradient
        total = total + pinball(u, q).sum()
        count += int(m.sum())
        anchors.append((uniq, anc))
    loss = total / max(count, 1)
    return (loss, anchors) if return_anchor else loss


def total_loss(log_I: torch.Tensor, a: torch.Tensor, n: torch.Tensor, w: torch.Tensor, regions: torch.Tensor,
               eligible: torch.Tensor, lam_m: float, q: float = 0.95, anchor_grad: bool = False) -> dict:
    """log_I, n (B, 3, H, W); a (B, 1, H, W). Returns S, M and total = S + λ_m M."""
    log_L = a * n
    log_R = log_I - log_L
    S = smoothness(log_L, w)
    M = material(log_R, regions, eligible, q, anchor_grad=anchor_grad)
    return dict(S=S, M=M, total=S + lam_m * M)


def quadratic_smoothness(log_L: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Q (Phase 7c ruling 2): Σ w_link ‖Δ log L‖² / Σ w_link over the same links and weights as S (denominator clamped at 1)."""
    if w.dim() == 3:
        w = w.unsqueeze(1)
    w = w.to(log_L.dtype)
    dx = log_L[..., :, 1:] - log_L[..., :, :-1]
    dy = log_L[..., 1:, :] - log_L[..., :-1, :]
    wx = torch.minimum(w[..., :, 1:], w[..., :, :-1])
    wy = torch.minimum(w[..., 1:, :], w[..., :-1, :])
    num = (wx * dx.pow(2).sum(1, keepdim=True)).sum() + (wy * dy.pow(2).sum(1, keepdim=True)).sum()
    return num / (wx.sum() + wy.sum()).clamp_min(1.0)


def amended_total_loss(log_I, a, n, w, regions, eligible, lam_m, q=0.95, delta=1e-4, eta=1e-6) -> dict:
    """The amended loss in stop-gradient form (Phase 7c rulings 2–3; the U-Net's loss): S + λ_m M + δ Q + η mean(a²)."""
    log_L = a * n
    S = smoothness(log_L, w)
    M = material(log_I - log_L, regions, eligible, q)
    Q = quadratic_smoothness(log_L, w)
    return dict(S=S, M=M, Q=Q, total=S + lam_m * M + delta * Q + eta * a.pow(2).mean())
