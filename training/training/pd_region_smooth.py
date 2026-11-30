"""Phase 7m Part E (METRICS.md "Phase 7m, consolidated"): region-masked coarse flattening. As pd_smooth (Phase 7l Part I),
but the normalised Gaussian is confined to each region, so no material boundary is crossed:

    (G^R_σ z)(p) = Σ_q k_σ(p − q) [r(q) = r(p)] e(q) z(q) / Σ_q k_σ(p − q) [r(q) = r(p)] e(q)

(r = the region ids, e = the eligible mask, k_σ the separable Gaussian truncated at 4σ, zero padding).

Exact computation by colouring: two regions conflict when one lies within the kernel's square support (half-width
⌈4σ⌉, Chebyshev distance) of the other; a greedy colouring gives classes whose members never see each other through
the kernel. Per class c with mask M_c: num_c = k ∗ (z e M_c), den_c = k ∗ (e M_c); then
G z = e · (1 / den_{c(p)}) · Σ_c M_c num_c and Gᵀ u = e · Σ_c M_c · k ∗ (u e iden M_c), all classes in one batched
convolution. Everything else (K₂ = G restricted to eligible rows, b, γ, ‖K‖²) is pd_smooth's.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage as ndi

from . import pd_smooth as PS


def colour_regions(regions: np.ndarray, radius: int) -> np.ndarray:
    """Greedy colouring of the region ids (labels → colour index) so that no two regions of one colour come within
    Chebyshev distance `radius` of each other. Returns colour[label] for label 0..max."""
    lab = np.asarray(regions, np.int64)
    R = int(lab.max()) + 1
    objs = ndi.find_objects(lab + 1)                    # label k at index k
    H, W = lab.shape
    nbrs = [set() for _ in range(R)]
    st = np.ones((2 * radius + 1, 2 * radius + 1), bool)
    for k, sl in enumerate(objs):
        if sl is None:
            continue
        y0, y1 = max(0, sl[0].start - radius), min(H, sl[0].stop + radius)
        x0, x1 = max(0, sl[1].start - radius), min(W, sl[1].stop + radius)
        sub = lab[y0:y1, x0:x1]
        dil = ndi.binary_dilation(sub == k, structure=st)
        for j in np.unique(sub[dil]):
            if j != k:
                nbrs[k].add(int(j))
                nbrs[int(j)].add(k)
    present = [k for k in range(R) if objs[k] is not None]
    colour = np.full(R, -1, np.int64)
    for k in sorted(present, key=lambda k: (-len(nbrs[k]), k)):
        used = {colour[j] for j in nbrs[k] if colour[j] >= 0}
        c = 0
        while c in used:
            c += 1
        colour[k] = c
    return colour


class RegionSmoothParamProblem(PS.SmoothParamProblem):
    def __init__(self, log_I, n, w, regions, eligible, q, lam, delta, eta, sigma_px: float, kind="an_bg", device="cuda",
                 dtype=torch.float64):
        if not sigma_px > 0:
            raise ValueError("region-masked smoothing needs sigma > 0")
        self._regions_np = np.asarray(regions, np.int64)
        super().__init__(log_I, n, w, regions, eligible, q, lam, delta, eta, sigma_px, kind=kind, device=device, dtype=dtype)

    def _setup_colours(self):
        if hasattr(self, "Mc"):
            return
        dev, dt = self.n.device, self.m.dtype
        radius = (self.k1.numel() - 1) // 2
        col = colour_regions(self._regions_np, radius)
        cmap = col[self._regions_np]
        K = int(cmap.max()) + 1
        self.n_colours = K
        self.Mc = torch.as_tensor(np.stack([cmap == c for c in range(K)]), dtype=dt, device=dev)[:, None]   # (K, 1, H, W)
        den = self._conv((self.m[None] * self.Mc))                                                          # (K, 1, H, W)
        den_p = (den * self.Mc).sum(0)                                                                      # (1, H, W)
        self.iden_r = torch.where(self.m > 0, 1.0 / den_p.clamp_min(1e-300), torch.zeros_like(den_p))

    def _conv(self, zK):
        """(K, C, H, W) -> the separable convolution of every (class, channel) plane."""
        K, C, H, W = zK.shape
        return PS.conv_sep(zK.reshape(K * C, H, W), self.k1).reshape(K, C, H, W)

    def G(self, z):
        self._setup_colours()
        num = self._conv((z * self.m)[None] * self.Mc)
        return (num * self.Mc).sum(0) * self.iden_r

    def GT(self, u):
        self._setup_colours()
        out = self._conv((u * self.iden_r)[None] * self.Mc)
        return (out * self.Mc).sum(0) * self.m


solve = PS.solve
