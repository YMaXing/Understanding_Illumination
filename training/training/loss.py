"""The training loss (DECISIONS.md 2026-11-27, Phase 7 Part A). Parameterisation: log L = a·n (n = the bundle's isd, a one
scalar per pixel), log R = log I − log L.

S, smoothness (the existing branch's form, origin/illumination-pipeline 19a1abd pipeline/losses.py
IlluminationSmoothnessLoss): Charbonnier ρ(d) = sqrt(Σ_c d_c² + ε²) − ε, ε = 1e-3, joint over channels, on log L; forward
4-neighbour differences (links inside the image only); each link weighted by min(w_p, w_q); S = Σ w_link ρ / Σ w_link,
pooled over the batch (denominator clamped at 1, as there). γ = 1: w is used as the bundle gives it.

M, material: per pixel and per channel near-L1 toward the region anchor, ρ1(d) = sqrt(d² + ε²) − ε, ε = 1e-3, summed over
channels, averaged over anchored pixels (pooled over the batch). The anchor a_r,c is the stop-gradient q-quantile (q = 0.95,
linear interpolation as numpy's default) of predicted log R_c over region r's eligible pixels; eligible = not in the
boundary band, sky, saturated or small-region (< A_min) masks; the same pixels are the only ones the loss acts on.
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


def region_quantile(values: torch.Tensor, labels: torch.Tensor, n_regions: int, q: float) -> torch.Tensor:
    """values (P, C), labels (P,) in [0, n_regions): the per-region, per-channel q-quantile (linear interpolation between
    order statistics, numpy's default), (n_regions, C); NaN for regions with no pixel. Vectorised, no loop over regions."""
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
    Σ_c ρ1(log R_c − anchor_r,c), anchor = stop-gradient region q-quantile over eligible pixels."""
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
        if anchor_grad:                                        # DIAGNOSTIC ONLY (drift analysis); the loss uses stop-gradient
            anc = region_quantile(vals, inv, len(uniq), q)
        else:
            with torch.no_grad():
                anc = region_quantile(vals.detach(), inv, len(uniq), q)
        d = vals - anc[inv]                                    # anchor detached: no gradient
        total = total + (torch.sqrt(d * d + eps ** 2) - eps).sum()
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
