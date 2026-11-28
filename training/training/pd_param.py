"""Phase 8a Part D (parallel; code and unit tests only, nothing adopted): the Phase 7c joint (a, c) primal–dual solver
for every parameterisation of param.py. pd_solver.py (the Phase 7d solver) is not modified; for kind "an" this class
runs the same iteration, operation for operation (tests/test_param.py checks the iterates against pd_solver.Problem).

Primal x = (coefficients (k, H, W), c̃ (R, C)), log L = B x with B per pixel: [n] (an), [n, g] (an_bg, D1), I (free, D2).
    P(x, c) = S(Bx) + λ_m M(Bx, c) + δ Q(Bx) + η E(x) + μ P⊥(Bx)        (original units; the solver works on N·P)
    E = mean Σ_k x_k² (eta_on "coef", default) or mean ‖Bx‖² (eta_on "logL");  P⊥ = param.perp_penalty (free only).
Condat–Vũ as pd_solver: f = N(δQ + ηE) through its gradient; h(Kx) = Σ α ρ_ε(K₁x) + λ Σ ρ_q(b − K₂x) [+ β Σ ‖K₃x‖₂]
with K₁ = link differences of Bx, K₂ = Bx at eligible pixels + c̃_r/√N_r, K₃ = P⊥_link K₁ and h₃ = β ρ_ε per link
(β = N μ / number of links; the same Charbonnier and conjugate prox as K₁'s term), and g(x) = the indicator of the
fixed coefficients (fix=(False, True) holds b at 0 in D1: then the iteration is the "an" iteration).
Step sizes: ‖K‖² ≤ max(10, 8β² + 2β² [+ 8]) with β² = max_p ‖B_p‖² over the active (unfixed) columns (for "an" that is
pd_solver's bound), σ = s/√‖K‖², τ = 0.99 / (L_f/2 + ‖K‖² σ).
Stop: the tightened certificate of pd_solver.gap_tight, extended by the K₃ term and the fixed set (a fixed coefficient
cannot move: its box term is 0); with eta_on "logL" the strong-convexity credit is ke·λ_min(B_pᵀB_p) per pixel.
Uncompiled and device-agnostic (CPU here); the compiled, padded GPU step of pd_solver is not extended in Phase 8a.
"""

from __future__ import annotations

import math
import time

import torch

from . import loss as LS
from . import param as PM
from .pd_solver import BOX, EPS, NORM_K2, _prox_charb_conj


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


class ParamProblem:
    def __init__(self, log_I, n, w, regions, eligible, q, lam, delta, eta, kind="an", mu=0.0, fix=None, eta_on="coef",
                 device="cpu", dtype=torch.float64):
        self.kind, self.k = kind, PM.n_out(kind)
        if mu and kind != "free":
            raise ValueError("mu applies to the free kind (D2) only")
        self.eta_on = eta_on
        self.dt = dtype
        t = lambda x, dt=dtype: torch.as_tensor(x, dtype=dt, device=device)
        self.q, self.lam, self.delta, self.eta, self.mu = float(q), float(lam), float(delta), float(eta), float(mu)
        self.n = t(n)
        self.C, self.H, self.W = self.n.shape
        self.g = PM.g_like(self.n).contiguous()
        fix = tuple(fix) if fix is not None else (False,) * self.k
        if len(fix) != self.k:
            raise ValueError("fix needs one flag per coefficient")
        self.fix = fix
        self.free_mask = t([0.0 if f else 1.0 for f in fix]).reshape(self.k, 1, 1)
        w = t(w)
        self.wx = torch.minimum(w[:, 1:], w[:, :-1])
        self.wy = torch.minimum(w[1:, :], w[:-1, :])
        self.Wsum = float(max((self.wx.sum() + self.wy.sum()).item(), 1.0))
        el = t(eligible, torch.bool).reshape(-1)
        self.idx = torch.nonzero(el).squeeze(1)
        self.N = int(self.idx.numel())
        lab = t(regions, torch.int64).reshape(-1)[self.idx]
        self.uniq, self.lab = torch.unique(lab, return_inverse=True)
        self.R = int(self.uniq.numel())
        self.Nr_long = torch.bincount(self.lab, minlength=self.R)
        self.Nr = self.Nr_long.to(dtype)
        self.isq = 1.0 / torch.sqrt(self.Nr)
        self.b = t(log_I).reshape(self.C, -1)[:, self.idx].T.contiguous()
        self.ne = self.n.reshape(self.C, -1)[:, self.idx].T.contiguous()
        self.ax = self.N * self.wx / self.Wsum
        self.ay = self.N * self.wy / self.Wsum
        self.n_links = self.wx.numel() + self.wy.numel()
        self.beta = self.N * self.mu / max(self.n_links, 1)
        if self.kind == "free":
            kx, ky = PM.link_complement(self.n[None])
            self.kx, self.ky = kx[0], ky[0]
            self.bx = torch.full_like(self.wx, self.beta)
            self.by = torch.full_like(self.wy, self.beta)
        self.kq = 2.0 * self.N * self.delta / self.Wsum
        self.ke = 2.0 * self.N * self.eta / (self.H * self.W)
        wmax = float(torch.maximum(self.wx.max(), self.wy.max()).item()) if self.wx.numel() else 0.0
        b2 = self.basis_norm2()
        self.normK2 = max(NORM_K2, 8 * b2 + 2 * b2 + (8 * b2 if self.mu else 0.0))
        self.L_f = self.kq * wmax * 8 * b2 + self.ke * (1.0 if eta_on == "coef" else max(b2, 1.0))

    # ---- the basis ----
    def basis_norm2(self) -> float:
        """max over pixels of ‖B_p‖² (operator norm) over the active columns."""
        nn2 = (self.n ** 2).sum(0)
        if self.kind == "an" or (self.kind == "an_bg" and self.fix[1]):
            return float(nn2.max().item())
        if self.kind == "an_bg" and self.fix[0]:
            return 1.0
        if self.kind == "an_bg":
            ng = (self.n * self.g).sum(0)
            lam_max = 0.5 * ((nn2 + 1) + torch.sqrt((nn2 - 1) ** 2 + 4 * ng ** 2))
            return float(lam_max.max().item())
        return 1.0

    def gram_min(self):
        """Per pixel, the smallest eigenvalue of B_pᵀB_p over the active columns (1, H, W): the strong-convexity modulus of
        mean‖Bx‖² per coordinate block (eta_on "logL"); separable, so ½ μ_p ‖d_p‖² lower-bounds ½ ‖B_p d_p‖² · ke."""
        nn2 = (self.n ** 2).sum(0)
        if self.kind == "an" or (self.kind == "an_bg" and self.fix[1]):
            m = nn2
        elif self.kind == "an_bg" and not self.fix[0]:
            ng = (self.n * self.g).sum(0)
            m = 0.5 * ((nn2 + 1) - torch.sqrt((nn2 - 1) ** 2 + 4 * ng ** 2))
        else:
            m = torch.ones_like(nn2)
        return m[None]

    def Lmap(self, x):
        if self.kind == "an":
            return x[0][None] * self.n
        if self.kind == "an_bg":
            return x[0][None] * self.n + x[1][None] * self.g
        return x

    def LT(self, z):
        if self.kind == "an":
            return (z * self.n).sum(0)[None]
        if self.kind == "an_bg":
            return torch.stack([(z * self.n).sum(0), (z * self.g).sum(0)])
        return z

    # ---- linear operators ----
    @staticmethod
    def D(l):
        return l[:, :, 1:] - l[:, :, :-1], l[:, 1:, :] - l[:, :-1, :]

    def DT(self, zx, zy):
        g = torch.zeros((self.C, self.H, self.W), dtype=zx.dtype, device=zx.device)
        g[:, :, 1:] += zx
        g[:, :, :-1] -= zx
        g[:, 1:, :] += zy
        g[:, :-1, :] -= zy
        return g

    def K1(self, x):
        return self.D(self.Lmap(x))

    def K1T(self, zx, zy):
        return self.LT(self.DT(zx, zy))

    def K2(self, x, ct):
        return self.Lmap(x).reshape(self.C, -1)[:, self.idx].T + (ct * self.isq[:, None])[self.lab]

    def K2T(self, v):
        z = torch.zeros((self.C, self.H * self.W), dtype=v.dtype, device=v.device)
        z[:, self.idx] = v.T
        gx = self.LT(z.reshape(self.C, self.H, self.W))
        gc = torch.zeros((self.R, self.C), dtype=v.dtype, device=v.device).index_add_(0, self.lab, v)
        return gx, gc * self.isq[:, None]

    def P3(self, zx, zy):
        """P⊥ per link (self-adjoint)."""
        return PM.perp(zx[None], self.kx[None])[0], PM.perp(zy[None], self.ky[None])[0]

    def K3(self, x):
        return self.P3(*self.K1(x))

    def K3T(self, ux, uy):
        return self.K1T(*self.P3(ux, uy))

    # ---- smooth part ----
    def E(self, x):
        return x.pow(2).sum(0).mean() if self.eta_on == "coef" else self.Lmap(x).pow(2).sum(0).mean()

    def f_val(self, x):
        zx, zy = self.K1(x)
        Q = ((self.wx * zx.pow(2).sum(0)).sum() + (self.wy * zy.pow(2).sum(0)).sum()) / self.Wsum
        return self.N * (self.delta * Q + self.eta * self.E(x)), Q

    def f_grad(self, x):
        zx, zy = self.K1(x)
        ge = self.ke * x if self.eta_on == "coef" else self.ke * self.LT(self.Lmap(x))
        return self.kq * self.K1T(self.wx * zx, self.wy * zy) + ge

    # ---- nonsmooth part ----
    def charb(self, zx, zy):
        r = lambda z: torch.sqrt(z.pow(2).sum(0) + EPS ** 2) - EPS
        return (self.ax * r(zx)).sum() + (self.ay * r(zy)).sum()

    def pinball_sum(self, v):
        return LS.pinball(self.b - v, self.q).sum()

    @staticmethod
    def perp_sum(ux, uy):
        r = lambda z: torch.sqrt(z.pow(2).sum(0) + EPS ** 2) - EPS
        return r(ux).sum() + r(uy).sum()

    def h_val(self, x, ct):
        zx, zy = self.K1(x)
        h = self.charb(zx, zy) + self.lam * self.pinball_sum(self.K2(x, ct))
        if self.mu:
            h = h + self.beta * self.perp_sum(*self.P3(zx, zy))
        return h

    @staticmethod
    def c1(y, al):
        """(α ρ_ε)*(y) summed over links (y inside its ball |y| ≤ α, as the prox keeps it)."""
        s = torch.where(al > 0, y.pow(2).sum(0) / al.clamp_min(1e-30).pow(2), torch.zeros_like(al))
        return (al * EPS * (1 - torch.sqrt((1 - s).clamp_min(0)))).sum()

    def hstar_val(self, yx, yy, y2, y3=None):
        h = self.c1(yx, self.ax) + self.c1(yy, self.ay) + (self.b * y2).sum()
        if self.mu and y3 is not None:
            h = h + self.c1(y3[0], self.bx) + self.c1(y3[1], self.by)
        return h

    # ---- one Condat–Vũ iteration ----
    def step(self, x, ct, yx, yy, y2, y3, tau, sigma, lo, hi):
        gx2, gc = self.K2T(y2)
        gx = self.f_grad(x) + self.K1T(yx, yy) + gx2
        if self.mu:
            gx = gx + self.K3T(*y3)
        x_new = (x - tau * gx) * self.free_mask
        ct_new = ct - tau * gc
        xb, cb = 2 * x_new - x, 2 * ct_new - ct
        zx, zy = self.K1(xb)
        yx = _prox_charb_conj(yx + sigma * zx, self.ax, sigma)
        yy = _prox_charb_conj(yy + sigma * zy, self.ay, sigma)
        y2 = torch.clamp(y2 + sigma * self.K2(xb, cb) - sigma * self.b, lo, hi)
        if self.mu:
            ux, uy = self.P3(zx, zy)
            y3 = (_prox_charb_conj(y3[0] + sigma * ux, self.bx, sigma), _prox_charb_conj(y3[1] + sigma * uy, self.by, sigma))
        return x_new, ct_new, yx, yy, y2, y3

    # ---- warm start, objective, certificate ----
    def warm_c(self):
        return LS.region_order_stat(self.b, self.lab, self.R, self.q) * torch.sqrt(self.Nr)[:, None]

    def c_from_ct(self, ct):
        return ct * self.isq[:, None]

    def objective(self, x, ct):
        zx, zy = self.K1(x)
        fv, Q = self.f_val(x)
        Sn = self.charb(zx, zy)
        Mn = self.pinball_sum(self.K2(x, ct))
        Pn = float(self.perp_sum(*self.P3(zx, zy))) / max(self.n_links, 1) if self.kind == "free" else 0.0
        NP = fv + Sn + self.lam * Mn + (self.beta * Pn * max(self.n_links, 1) if self.mu else 0.0)
        return dict(NP=float(NP), total=float(NP) / self.N, S=float(Sn) / self.N, M=float(Mn) / self.N, Q=float(Q),
                    E=float(self.E(x)), P=float(Pn))

    def repair_y2(self, y2):
        lo, hi = -self.lam * self.q, self.lam * (1 - self.q)
        s = torch.zeros((self.R, self.C), dtype=y2.dtype, device=y2.device).index_add_(0, self.lab, y2)
        sp = s[self.lab]
        slack = torch.where(sp > 0, y2 - lo, hi - y2)
        tot = torch.zeros_like(s).index_add_(0, self.lab, slack)
        frac = torch.clamp(s.abs() / tot.clamp_min(1e-30), max=1.0)
        return y2 - torch.sign(sp) * slack * frac[self.lab]

    def gap_tight(self, x, ct, yx, yy, y2, y3):
        """pd_solver.gap_tight extended by K₃ (Fenchel–Young term h₃(K₃x) + h₃*(y₃) − ⟨K₃x, y₃⟩) and the fixed set."""
        y2r = self.repair_y2(y2)
        zx, zy = self.K1(x)
        v = self.K2(x, ct)
        fv, _ = self.f_val(x)
        hv = self.h_val(x, ct)
        inner = (zx * yx).sum() + (zy * yy).sum() + (v * y2r).sum()
        gx2, gc = self.K2T(y2r)
        gx = self.f_grad(x) + self.K1T(yx, yy) + gx2
        if self.mu:
            ux, uy = self.P3(zx, zy)
            inner = inner + (ux * y3[0]).sum() + (uy * y3[1]).sum()
            gx = gx + self.K3T(*y3)
        fy = float(hv + self.hstar_val(yx, yy, y2r, y3) - inner)
        gx = gx * self.free_mask
        mu_ = self.ke if self.eta_on == "coef" else self.ke * self.gram_min()

        def mins(g, z, A, m):
            lo, hi = -A - z, A - z
            if torch.is_tensor(m) or m > 0:
                d = torch.clamp(-g / (m.clamp_min(1e-300) if torch.is_tensor(m) else m), lo, hi)
                return g * d + 0.5 * m * d * d
            return torch.minimum(g * lo, g * hi)

        mx = float((mins(gx, x, BOX, mu_) * self.free_mask).sum())
        mc = float(mins(gc, ct, BOX * torch.sqrt(self.Nr)[:, None], 0.0).sum())
        NP = float(fv + hv)
        G = fy - mx - mc
        return dict(G=G, rel=G / max(abs(NP), 1e-30), fenchel_young=fy, x_term=-mx, c_term=-mc, NP=NP)


def init_state(P: ParamProblem, x0=None, ct0=None):
    dev = P.n.device
    x = torch.zeros((P.k, P.H, P.W), dtype=P.dt, device=dev) if x0 is None else x0.clone().to(P.dt)
    ct = P.warm_c() if ct0 is None else ct0.clone().to(P.dt)
    yx = torch.zeros((P.C, P.H, P.W - 1), dtype=P.dt, device=dev)
    yy = torch.zeros((P.C, P.H - 1, P.W), dtype=P.dt, device=dev)
    y2 = torch.zeros((P.N, P.C), dtype=P.dt, device=dev)
    y3 = (torch.zeros_like(yx), torch.zeros_like(yy))
    return x, ct, yx, yy, y2, y3


def steps(P: ParamProblem, s: float = 1.0):
    sigma = s / math.sqrt(P.normK2)
    tau = 0.99 / (P.L_f / 2 + P.normK2 * sigma)
    return tau, sigma, -P.lam * P.q, P.lam * (1 - P.q)


def solve(P: ParamProblem, s: float = 1.0, tol: float = 1e-3, cap: int = 40000, check_every: int = 100, x0=None, ct0=None,
          min_iters: int = 0):
    """Condat–Vũ from x = 0 (log L = 0), c = the warm start (region q-quantile of ℓI), y = 0; stop on gap_tight."""
    tau, sigma, lo, hi = steps(P, s)
    st = init_state(P, x0, ct0)
    dev = P.n.device
    _sync(dev)
    t0 = time.time()
    it, G, hist = 0, None, []
    while it < cap:
        st = P.step(*st, tau, sigma, lo, hi)
        it += 1
        if it % check_every == 0 or it == cap:
            G = P.gap_tight(*st)
            G.update(it=it)
            hist.append(G)
            if it >= min_iters and G["rel"] <= tol:
                break
    _sync(dev)
    x, ct = st[0], st[1]
    return dict(x=x, ct=ct, c=P.c_from_ct(ct), y=st[2:], it=it, seconds=time.time() - t0, gap=G, hist=hist,
                converged=bool(G is not None and G["rel"] <= tol), sigma=sigma, tau=tau, log_L=P.Lmap(x))


def c_optimality(P: ParamProblem, x, c, slack=1e-3):
    """Each c_r,ch inside the exact minimiser interval of Σ ρ_q(r − c) over the region's eligible residuals r = ℓI − Bx."""
    r = P.b - P.Lmap(x).reshape(P.C, -1)[:, P.idx].T
    k_lo = LS.order_index(P.Nr.long(), P.q)
    qn = torch.round(P.q * P.Nr * 1e9) / 1e9
    k_hi = torch.maximum(torch.clamp(torch.floor(qn).long(), max=(P.Nr.long() - 1)), k_lo)
    starts = torch.cumsum(P.Nr.long(), 0) - P.Nr.long()
    viol = torch.zeros_like(c)
    for ch in range(P.C):
        o1 = torch.argsort(r[:, ch], stable=True)
        o2 = torch.argsort(P.lab[o1], stable=True)
        sv = r[o1[o2], ch]
        viol[:, ch] = torch.clamp(sv[starts + k_lo] - c[:, ch], min=0) + torch.clamp(c[:, ch] - sv[starts + k_hi], min=0)
    return dict(max_violation=float(viol.max()), n_violating=int((viol > slack).sum()), n=int(viol.numel()))
