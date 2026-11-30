"""Phase 7l Part I (METRICS.md "Addendum 2 to Phase 7l"): coarse flattening. The old term (pd_param.ParamProblem, the
flattening reference's solver) with its material term applied to a Gaussian-smoothed copy of log R:

    M = mean over eligible p of Σ_c ρ_q((G_σ log R)_c(p) − c_r(p),c),   log R = ℓI − Bx,
    (G_σ z)(p) = Σ_q k_σ(p − q) m(q) z(q) / Σ_q k_σ(p − q) m(q)      (m = the eligible mask; separable, 4σ, zero padding).

Only K₂ (the material operator), its adjoint and b change: K₂(x, c) = (G_σ Bx)_eligible + c̃_r/√N_r, b = (G_σ ℓI)_eligible,
K₂ᵀ = Bᵀ G_σᵀ (scatter) with G_σᵀ u = m · k ∗ (u / den). ‖K‖² ≤ 8β² + γβ² + max(β², 1), γ = the largest column sum of G_σ
restricted to the eligible rows (its rows sum to 1, so ‖G_σ‖² ≤ γ). The step, the warm start, the objective and the
tight certificate are pd_param's, through these operators. σ = 0 is the identity (pd_param's problem exactly).
pd_param.py is not modified.
"""

from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F

from . import pd_param as PP
from .pd_solver import NORM_K2


def kernel1d(sigma: float, dtype, device):
    r = int(math.ceil(4 * sigma))
    t = torch.arange(-r, r + 1, dtype=dtype, device=device)
    return torch.exp(-0.5 * (t / sigma) ** 2)


def conv_sep(z, k):
    """z (C, H, W) → separable correlation with the symmetric 1-D kernel k, zero padding (same size)."""
    C = z.shape[0]
    r = (k.numel() - 1) // 2
    zz = z[:, None]
    zz = F.conv2d(F.pad(zz, (r, r, 0, 0)), k.view(1, 1, 1, -1))
    zz = F.conv2d(F.pad(zz, (0, 0, r, r)), k.view(1, 1, -1, 1))
    return zz[:, 0].reshape(C, *z.shape[1:])


class SmoothParamProblem(PP.ParamProblem):
    def __init__(self, log_I, n, w, regions, eligible, q, lam, delta, eta, sigma_px: float, kind="an_bg", device="cuda",
                 dtype=torch.float64):
        super().__init__(log_I, n, w, regions, eligible, q, lam, delta, eta, kind=kind, device=device, dtype=dtype)
        self.sigma_px = float(sigma_px)
        dev = self.n.device
        m = torch.as_tensor(eligible, dtype=dtype, device=dev)
        self.m = m[None]
        if self.sigma_px > 0:
            self.k1 = kernel1d(self.sigma_px, dtype, dev)
            den = conv_sep(self.m, self.k1)
            self.iden = torch.where(self.m > 0, 1.0 / den.clamp_min(1e-300), torch.zeros_like(den))
            self.gamma = float(self.GT(self.m.expand(self.C, -1, -1).contiguous()).max())
        else:
            self.k1, self.iden, self.gamma = None, self.m, 1.0
        lI = torch.as_tensor(log_I, dtype=dtype, device=dev)
        self.b = self.G(lI).reshape(self.C, -1)[:, self.idx].T.contiguous()
        b2 = self.basis_norm2()
        self.normK2 = max(NORM_K2, 8 * b2 + self.gamma * b2 + max(b2, 1.0))

    # ---- G_σ and its adjoint on (C, H, W) ----
    def G(self, z):
        if self.k1 is None:
            return z * self.m
        return conv_sep(z * self.m, self.k1) * self.iden

    def GT(self, u):
        if self.k1 is None:
            return u * self.m
        return conv_sep(u * self.iden, self.k1) * self.m

    # ---- the material operator ----
    def K2(self, x, ct):
        return self.G(self.Lmap(x)).reshape(self.C, -1)[:, self.idx].T + (ct * self.isq[:, None])[self.lab]

    def K2T(self, v):
        z = torch.zeros((self.C, self.H * self.W), dtype=v.dtype, device=v.device)
        z[:, self.idx] = v.T
        gx = self.LT(self.GT(z.reshape(self.C, self.H, self.W)))
        gc = torch.zeros((self.R, self.C), dtype=v.dtype, device=v.device).index_add_(0, self.lab, v)
        return gx, gc * self.isq[:, None]


def solve(Pf: SmoothParamProblem, Pg: SmoothParamProblem, s=0.25, tol=1e-3, cap=40000, check_every=1000, compile_step=True):
    """Condat–Vũ with Pf's step (float32; compiled) and Pg's certificate (float64), as pd_fast.solve does for an_bg: from x = 0,
    c = the warm start, duals 0; the step sizes from Pg (the float64 bounds). Returns x, ct (float64), the gap record."""
    tau, sigma, lo, hi = PP.steps(Pg, s)
    st = PP.init_state(Pf)
    st = (st[0], Pg.warm_c().to(Pf.dt), *st[2:])
    step = Pf.step
    if compile_step:
        step = torch.compile(Pf.step, fullgraph=False, dynamic=False)
    tc = time.time()
    st = step(*[t.clone() for t in st], tau, sigma, lo, hi) and st      # compile on a copy; the state is not advanced
    torch.cuda.synchronize()
    compile_s = time.time() - tc
    t0 = time.time()
    it, G, hist = 0, None, []
    while it < cap:
        st = step(*st, tau, sigma, lo, hi)
        it += 1
        if it % check_every == 0 or it == cap:
            s64 = [t.to(torch.float64) for t in st]
            G = Pg.gap_tight(*s64)
            hist.append(dict(it=it, rel=G["rel"], NP=G["NP"]))
            if G["rel"] <= tol:
                break
    torch.cuda.synchronize()
    x, ct = st[0].to(torch.float64), st[1].to(torch.float64)
    return dict(x=x, ct=ct, it=it, seconds=time.time() - t0, compile_seconds=compile_s, gap=G, hist=hist,
                converged=bool(G is not None and G["rel"] <= tol), objective=Pg.objective(x, ct))
