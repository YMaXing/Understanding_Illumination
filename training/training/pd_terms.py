"""Pipeline study (METRICS.md "Pipeline study, GPU side", item 5): loss-term variants for the smoothness term of the
per-image optimum. Implemented and unit-tested; configuration 3's own path (pd_param.py, pd_fast.py, e2e_solve.py) is
not modified, and the "first" variant is run through pd_fast.solve itself (training/tools/pipeline_study.py).

Variants (kind an_bg, log L = a·n + b·g; every term acts on log L jointly over channels, as configuration 3's does):
  first      γ = 1, β = 0: configuration 3's term Σ w_ℓ ρ_ε(Δ_ℓ log L) / Σ w_ℓ
  hessian    γ = 0, β = 1: Σ ω_p ρ_ε(k·H_p) / Σ ω_p, H_p = (L_xx, √2·L_xy, L_yy) at interior pixels (‖H_p‖² is the
             Hessian norm L_xx² + 2·L_xy² + L_yy², summed over channels)
  laplacian  γ = 0, β = 1: the same with the 5-point Laplacian L_xx + L_yy
  mix        γ = β = 0.5: first + hessian
  At an interior pixel p = (r, c): L_xx = L(r, c−1) − 2L(r, c) + L(r, c+1), L_yy = L(r−1, c) − 2L(r, c) + L(r+1, c),
  L_xy = L(r, c) − L(r, c+1) − L(r+1, c) + L(r+1, c+1). Site weight ω_p = min of w over the stencil's pixels.
  k > 0 is the per-image scale (scale_k): ρ_ε(k·v) = k·ρ_{ε/k}(v), so k multiplies the term and divides its ε.
The material term, δ·Q (first differences), η·E, the step-size rule and the stop rule are pd_param's.

Condat–Vũ as pd_param.ParamProblem, plus one dual block y4 for the second-derivative term (conjugate prox
pd_solver._prox_charb_conj, which uses ε = 1e-3: the scale k is folded into the operator K4 = k·D2∘B).
‖K‖² ≤ max(10, [8β² if γ > 0] + 2β² + [64 k² β² if β > 0]), β² = max_p ‖B_p‖² (64 bounds ‖(D_xx, √2 D_xy, D_yy)‖² =
sup (|d_x|² + |d_y|²)² and ‖Δ‖² alike). The gap certificate is pd_param's tightened one plus K4's Fenchel–Young part.
"""

from __future__ import annotations

import math
import time

import torch

from . import pd_fast as PF
from . import pd_param as PP
from . import pd_solver as PD
from .pd_solver import BOX, EPS, NORM_K2, _prox_charb_conj

VARIANTS = {"first": (1.0, 0.0, None), "hessian": (0.0, 1.0, "hessian"), "laplacian": (0.0, 1.0, "laplacian"),
            "mix": (0.5, 0.5, "hessian")}
SQ2 = math.sqrt(2.0)
D2_NORM2 = 64.0


# ---- second-difference operators on (C, H, W) → (C·m, H−2, W−2) and back ----
def d2(l, op):
    c = l[:, 1:-1, 1:-1]
    lxx = l[:, 1:-1, :-2] - 2 * c + l[:, 1:-1, 2:]
    lyy = l[:, :-2, 1:-1] - 2 * c + l[:, 2:, 1:-1]
    if op == "laplacian":
        return lxx + lyy
    lxy = c - l[:, 1:-1, 2:] - l[:, 2:, 1:-1] + l[:, 2:, 2:]
    C, h, w = c.shape
    return torch.stack([lxx, SQ2 * lxy, lyy], 1).reshape(C * 3, h, w)


def d2t(u, op, C, H, W):
    g = torch.zeros((C, H, W), dtype=u.dtype, device=u.device)
    if op == "laplacian":
        uxx = uyy = u
    else:
        u3 = u.reshape(C, 3, H - 2, W - 2)
        uxx, uyy = u3[:, 0], u3[:, 2]
        s = SQ2 * u3[:, 1]
        g[:, 1:-1, 1:-1] += s
        g[:, 1:-1, 2:] -= s
        g[:, 2:, 1:-1] -= s
        g[:, 2:, 2:] += s
    g[:, 1:-1, :-2] += uxx
    g[:, 1:-1, 1:-1] -= 2 * uxx
    g[:, 1:-1, 2:] += uxx
    g[:, :-2, 1:-1] += uyy
    g[:, 1:-1, 1:-1] -= 2 * uyy
    g[:, 2:, 1:-1] += uyy
    return g


def site_weight(w, op):
    """ω_p = min of w over the stencil's pixels (hessian: (r, c), (r, c±1), (r±1, c), (r+1, c+1); laplacian: 5-point)."""
    m = torch.minimum(w[1:-1, 1:-1], w[1:-1, :-2])
    for t in (w[1:-1, 2:], w[:-2, 1:-1], w[2:, 1:-1]):
        m = torch.minimum(m, t)
    if op == "hessian":
        m = torch.minimum(m, w[2:, 2:])
    return m


def charb(z):
    """ρ_ε of the per-site norm over dim 0."""
    return torch.sqrt(z.pow(2).sum(0) + EPS ** 2) - EPS


# ---- term values (original units) and the per-image scale ----
def first_value(L, w):
    """Σ w_ℓ ρ_ε(Δ_ℓ L) / Σ w_ℓ, configuration 3's smoothness term (L (C, H, W), w (H, W))."""
    wx, wy = torch.minimum(w[:, 1:], w[:, :-1]), torch.minimum(w[1:, :], w[:-1, :])
    zx, zy = L[:, :, 1:] - L[:, :, :-1], L[:, 1:, :] - L[:, :-1, :]
    return float(((wx * charb(zx)).sum() + (wy * charb(zy)).sum()) / max(float(wx.sum() + wy.sum()), 1.0))


def second_value(L, w, op, k):
    om = site_weight(w, op)
    return float((om * charb(k * d2(L, op))).sum() / max(float(om.sum()), 1e-300))


def scale_k(L, w, op, rel=1e-12, max_iter=400):
    """k > 0 with second_value(L, w, op, k) = first_value(L, w), by bisection (increasing in k, 0 at k = 0)."""
    L, w = L.double(), w.double()
    target = first_value(L, w)
    f = lambda k: second_value(L, w, op, k) - target
    lo, hi = 0.0, 1.0
    n = 0
    while f(hi) < 0:
        lo, hi = hi, hi * 2
        n += 1
        if n > 200:
            raise ValueError("scale_k: the second-derivative term is 0 at this optimum")
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= rel * hi:
            break
    k = 0.5 * (lo + hi)
    return dict(k=k, first_value=target, second_value=second_value(L, w, op, k), op=op)


# ---- the problem ----
class TermProblem(PP.ParamProblem):
    def __init__(self, log_I, n, w, regions, eligible, q, lam, delta, eta, variant="first", k=1.0, device="cpu",
                 dtype=torch.float64):
        super().__init__(log_I, n, w, regions, eligible, q, lam, delta, eta, kind="an_bg", device=device, dtype=dtype)
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        self.variant = variant
        self.gamma, self.beta2, self.op = VARIANTS[variant]
        self.kscale = float(k)
        self.ax = self.gamma * self.ax
        self.ay = self.gamma * self.ay
        wt = torch.as_tensor(w, dtype=dtype, device=device)
        if self.op:
            self.om = site_weight(wt, self.op)
            self.Om = float(max(float(self.om.sum()), 1e-300))
            self.a2 = self.beta2 * self.N * self.om / self.Om
        else:
            self.om = self.a2 = None
            self.Om = 0.0
        b2 = self.basis_norm2()
        self.normK2 = max(NORM_K2, (8 * b2 if self.gamma > 0 else 0.0) + 2 * b2 + (D2_NORM2 * self.kscale ** 2 * b2 if self.op else 0.0))

    def m(self):
        return 0 if not self.op else (3 if self.op == "laplacian" else 9)

    def K4(self, x):
        return self.kscale * d2(self.Lmap(x), self.op)

    def K4T(self, u):
        return self.LT(self.kscale * d2t(u, self.op, self.C, self.H, self.W))

    def charb2(self, z4):
        return (self.a2 * charb(z4)).sum()

    def h_val4(self, x, ct):
        zx, zy = self.K1(x)
        h = self.charb(zx, zy) + self.lam * self.pinball_sum(self.K2(x, ct))
        if self.op:
            h = h + self.charb2(self.K4(x))
        return h

    def objective(self, x, ct):
        zx, zy = self.K1(x)
        fv, Q = self.f_val(x)
        S1 = self.charb(zx, zy)
        S2 = self.charb2(self.K4(x)) if self.op else torch.zeros((), dtype=x.dtype, device=x.device)
        Mn = self.pinball_sum(self.K2(x, ct))
        NP = fv + S1 + S2 + self.lam * Mn
        return dict(NP=float(NP), total=float(NP) / self.N, S=float(S1 + S2) / self.N, S_first=float(S1) / self.N,
                    S_second=float(S2) / self.N, M=float(Mn) / self.N, Q=float(Q), E=float(self.E(x)))

    def init4(self, x0=None, ct0=None):
        x, ct, yx, yy, y2, _ = PP.init_state(self, x0, ct0)
        y4 = torch.zeros((self.m(), self.H - 2, self.W - 2), dtype=self.dt, device=self.n.device) if self.op else None
        return x, ct, yx, yy, y2, y4

    def step4(self, x, ct, yx, yy, y2, y4, tau, sigma, lo, hi):
        gx2, gc = self.K2T(y2)
        gx = self.f_grad(x) + self.K1T(yx, yy) + gx2
        if self.op:
            gx = gx + self.K4T(y4)
        x_new = (x - tau * gx) * self.free_mask
        ct_new = ct - tau * gc
        xb, cb = 2 * x_new - x, 2 * ct_new - ct
        zx, zy = self.K1(xb)
        yx = _prox_charb_conj(yx + sigma * zx, self.ax, sigma)
        yy = _prox_charb_conj(yy + sigma * zy, self.ay, sigma)
        y2 = torch.clamp(y2 + sigma * self.K2(xb, cb) - sigma * self.b, lo, hi)
        if self.op:
            y4 = _prox_charb_conj(y4 + sigma * self.K4(xb), self.a2, sigma)
        return x_new, ct_new, yx, yy, y2, y4

    def gap_tight4(self, x, ct, yx, yy, y2, y4):
        """pd_param.gap_tight (mu = 0, nothing fixed) plus K4's Fenchel–Young term h4(K4x) + h4*(y4) − ⟨K4x, y4⟩."""
        y2r = self.repair_y2(y2)
        zx, zy = self.K1(x)
        v = self.K2(x, ct)
        fv, _ = self.f_val(x)
        hv = self.h_val4(x, ct)
        inner = (zx * yx).sum() + (zy * yy).sum() + (v * y2r).sum()
        gx2, gc = self.K2T(y2r)
        gx = self.f_grad(x) + self.K1T(yx, yy) + gx2
        hs = self.hstar_val(yx, yy, y2r)
        if self.op:
            inner = inner + (self.K4(x) * y4).sum()
            gx = gx + self.K4T(y4)
            hs = hs + self.c1(y4, self.a2)
        fy = float(hv + hs - inner)
        mu_ = self.ke

        def mins(g, z, A, m):
            lo, hi = -A - z, A - z
            if m > 0:
                d = torch.clamp(-g / m, lo, hi)
                return g * d + 0.5 * m * d * d
            return torch.minimum(g * lo, g * hi)

        mx = float(mins(gx, x, BOX, mu_).sum())
        mc = float(mins(gc, ct, BOX * torch.sqrt(self.Nr)[:, None], 0.0).sum())
        NP = float(fv + hv)
        G = fy - mx - mc
        return dict(G=G, rel=G / max(abs(NP), 1e-30), fenchel_young=fy, x_term=-mx, c_term=-mc, NP=NP)


def steps(P: TermProblem, s=0.25):
    sigma = s / math.sqrt(P.normK2)
    tau = 0.99 / (P.L_f / 2 + P.normK2 * sigma)
    return tau, sigma, -P.lam * P.q, P.lam * (1 - P.q)


def solve_ref(P: TermProblem, s=0.25, tol=PD.TOL, cap=20000, check_every=100):
    """Uncompiled, device-agnostic reference iteration (tests)."""
    tau, sigma, lo, hi = steps(P, s)
    st = P.init4()
    it, G, hist = 0, None, []
    while it < cap:
        st = P.step4(*st, tau, sigma, lo, hi)
        it += 1
        if it % check_every == 0 or it == cap:
            G = P.gap_tight4(*st)
            G.update(it=it)
            hist.append(G)
            if G["rel"] <= tol:
                break
    return dict(x=st[0], ct=st[1], state=st, it=it, gap=G, hist=hist, converged=bool(G and G["rel"] <= tol))


# ---- the padded, compiled GPU step (pd_fast._step_bg plus y4) ----
def _step_terms(x, ct, yx, yy, y2, y4, n, g3, ne, ge, idx, lab, isq, b, ax, ay, wx, wy, sc, labk, a2, op):
    kq, ke, tau, sigma, lo, hi, kk = sc[0], sc[1], sc[2], sc[3], sc[4], sc[5], sc[6]
    C, H, W = n.shape

    def Lmap(z):
        return z[0][None] * n + z[1][None] * g3

    def LT(u):
        return torch.stack([(u * n).sum(0), (u * g3).sum(0)])

    def D(l):
        return l[:, :, 1:] - l[:, :, :-1], l[:, 1:, :] - l[:, :-1, :]

    def DT(zx, zy):
        g = torch.zeros_like(n)
        g[:, :, 1:] += zx
        g[:, :, :-1] -= zx
        g[:, 1:, :] += zy
        g[:, :-1, :] -= zy
        return g

    ga = torch.stack([torch.zeros(H * W + 1, dtype=x.dtype, device=x.device).index_copy_(0, idx, (y2 * ne).sum(1))[:H * W].reshape(H, W),
                      torch.zeros(H * W + 1, dtype=x.dtype, device=x.device).index_copy_(0, idx, (y2 * ge).sum(1))[:H * W].reshape(H, W)])
    R_, C_ = ct.shape
    gc = torch.zeros((R_ * PD.REP, C_), dtype=ct.dtype, device=ct.device).index_add_(0, labk, y2).view(R_, PD.REP, C_).sum(1) * isq[:, None]
    zx, zy = D(Lmap(x))
    fg = kq * LT(DT(wx * zx, wy * zy)) + ke * x
    x_new = x - tau * (fg + LT(DT(yx, yy)) + LT(kk * d2t(y4, op, C, H, W)) + ga)
    ct_new = ct - tau * gc
    xb, cb = 2 * x_new - x, 2 * ct_new - ct
    Lb3 = Lmap(xb)
    zx, zy = D(Lb3)
    yx = PD._prox_charb_conj(yx + sigma * zx, ax, sigma)
    yy = PD._prox_charb_conj(yy + sigma * zy, ay, sigma)
    y4 = PD._prox_charb_conj(y4 + sigma * kk * d2(Lb3, op), a2, sigma)
    Lb = Lb3.reshape(3, -1)
    v = torch.cat([Lb, Lb.new_zeros(3, 1)], 1)[:, idx].T + (cb * isq[:, None])[lab]
    y2 = torch.minimum(torch.maximum(y2 + sigma * v - sigma * b, lo), hi)
    return x_new, ct_new, yx, yy, y2, y4


_COMPILED = {}


def compiled_terms(op):
    if op not in _COMPILED:
        import functools
        _COMPILED[op] = torch.compile(functools.partial(_step_terms, op=op), fullgraph=True, dynamic=False)
    return _COMPILED[op]


def padded_terms(P: TermProblem, tau, sigma, lo, hi):
    data, pad5, crop5 = PF.padded_bg(P, tau, sigma, lo, hi)
    n = data[0]
    Hp, Wp = n.shape[1:]
    # data = (n, g3, ne, ge, idx, lab, isq, b, ax, ay, wx, wy, sc, labk); sc gains k as its 7th entry
    sc = torch.cat([data[12], torch.tensor([P.kscale], dtype=P.dt, device=n.device)])
    data = data[:12] + (sc, data[13])
    a2 = torch.zeros((Hp - 2, Wp - 2), dtype=P.dt, device=n.device)
    a2[:P.H - 2, :P.W - 2] = P.a2
    m = P.m()

    def pad(x, ct, yx, yy, y2, y4):
        y4p = torch.zeros((m, Hp - 2, Wp - 2), dtype=P.dt, device=n.device)
        y4p[:, :P.H - 2, :P.W - 2] = y4
        return pad5(x, ct, yx, yy, y2) + (y4p,)

    def crop(x, ct, yx, yy, y2, y4):
        return crop5(x, ct, yx, yy, y2) + (y4[:, :P.H - 2, :P.W - 2],)
    return data + (a2,), pad, crop


def solve_fast(Pf: TermProblem, Pg: TermProblem, s=0.25, tol=PD.TOL, cap=20000, check_every=1000):
    """GPU solve of a second-derivative variant: float32 compiled iterations (Pf), float64 gap checks (Pg), as
    pd_fast.solve's plain path. Returns x (2, H, W) float64, ct, it, seconds, compile_seconds, gap, hist, converged."""
    if not Pf.op:
        raise ValueError("solve_fast is for the second-derivative variants; the first variant runs pd_fast.solve")
    tau, sigma, lo, hi = steps(Pf, s)
    data, pad, crop = padded_terms(Pf, tau, sigma, lo, hi)
    f = compiled_terms(Pf.op)
    st = pad(*Pf.init4(ct0=Pg.warm_c().to(Pf.dt)))
    tc = time.time()
    f(*(t.clone() for t in st), *data)
    torch.cuda.synchronize()
    compile_s = time.time() - tc
    d64 = lambda t: t.to(torch.float64)
    t0 = time.time()
    it, G, hist = 0, None, []
    while it < cap:
        st = f(*st, *data)
        it += 1
        if it % check_every == 0 or it == cap:
            G = Pg.gap_tight4(*(d64(t) for t in crop(*st)))
            G.update(it=it, seconds=time.time() - t0)
            hist.append(dict(it=it, rel=G["rel"], NP=G["NP"]))
            if G["rel"] <= tol:
                break
    torch.cuda.synchronize()
    xc, ctc, *_ = crop(*st)
    return dict(x=d64(xc), ct=d64(ctc), it=it, seconds=time.time() - t0, compile_seconds=compile_s, gap=G, hist=hist,
                converged=bool(G is not None and G["rel"] <= tol), tau=tau, sigma=sigma)


# ================================================================ convergence remedies (DECISIONS 2026-12-12, before Stage 2)
# a. power-iteration ‖K‖²; b. diagonal preconditioning (Pock–Chambolle 2011, α = 1); warm starts via solve_conv(x0, ct0).
def active_blocks(P):
    return dict(k1=P.gamma > 0, k4=bool(P.op))


def KtK(P, x, ct):
    """Kᵀ K (x, ct) over the active blocks (K1 if γ > 0, K2, K4)."""
    ab = active_blocks(P)
    v2 = P.K2(x, ct)
    gx, gc = P.K2T(v2)
    if ab["k1"]:
        zx, zy = P.K1(x)
        gx = gx + P.K1T(zx, zy)
    if ab["k4"]:
        gx = gx + P.K4T(P.K4(x))
    return gx, gc


def power_norm2(P, iters=200, seed=0):
    """Power-iteration estimate of ‖K‖² over the active blocks (float64 recommended)."""
    g = torch.Generator(device=P.n.device).manual_seed(seed)
    x = torch.randn((2, P.H, P.W), generator=g, dtype=P.dt, device=P.n.device)
    ct = torch.randn((P.R, P.C), generator=g, dtype=P.dt, device=P.n.device)
    lam = 0.0
    for _ in range(iters):
        nrm = math.sqrt(float(x.pow(2).sum() + ct.pow(2).sum()))
        x, ct = x / nrm, ct / nrm
        x, ct = KtK(P, x, ct)
        lam = math.sqrt(float(x.pow(2).sum() + ct.pow(2).sum()))
    return lam


def set_power_norm(P, iters=200, safety=1.05, est=None):
    est = power_norm2(P, iters) if est is None else est
    P.normK2_bound = P.normK2
    P.normK2 = safety * est
    return est


def d2abs(l, op):
    c = l[:, 1:-1, 1:-1]
    lxx = l[:, 1:-1, :-2] + 2 * c + l[:, 1:-1, 2:]
    lyy = l[:, :-2, 1:-1] + 2 * c + l[:, 2:, 1:-1]
    if op == "laplacian":
        return lxx + lyy
    lxy = SQ2 * (c + l[:, 1:-1, 2:] + l[:, 2:, 1:-1] + l[:, 2:, 2:])
    C, h, w = c.shape
    return torch.stack([lxx, lxy, lyy], 1).reshape(C * 3, h, w)


def d2abs_t_ones(op, H, W, dtype, device):
    """Σ over the second-difference rows touching each pixel of |coefficient| (one channel): (H, W)."""
    g = torch.zeros((H, W), dtype=dtype, device=device)
    o = torch.ones((H - 2, W - 2), dtype=dtype, device=device)
    for sl, cf in (((slice(1, -1), slice(0, -2)), 1), ((slice(1, -1), slice(1, -1)), 2), ((slice(1, -1), slice(2, None)), 1),
                   ((slice(0, -2), slice(1, -1)), 1), ((slice(1, -1), slice(1, -1)), 2), ((slice(2, None), slice(1, -1)), 1)):
        g[sl] += cf * o
    if op == "hessian":
        for sl in ((slice(1, -1), slice(1, -1)), (slice(1, -1), slice(2, None)), (slice(2, None), slice(1, -1)), (slice(2, None), slice(2, None))):
            g[sl] += SQ2 * o
    return g


def pc_steps(P, s=1.0, margin=0.99):
    """Pock–Chambolle α = 1 diagonal steps for Condat–Vũ: σ_i = s / Σ_j |K_ij| (min within a Charbonnier group),
    τ_j = margin / (s · Σ_i |K_ij| + L_f / 2). Returns a dict of tensors on P's device."""
    ab = active_blocks(P)
    nb, gb = P.n.abs(), P.g.abs()
    rowB = nb + gb                                                   # Σ_k |B_{p,c,k}|          (C, H, W)
    colB = torch.stack([nb.sum(0), gb.sum(0)])                       # Σ_c |B_{p,c,k}|          (2, H, W)
    H, W = P.H, P.W
    colx = torch.zeros((2, H, W), dtype=P.dt, device=P.n.device)
    out = {}
    if ab["k1"]:
        deg = torch.zeros((H, W), dtype=P.dt, device=P.n.device)
        deg[:, 1:] += 1; deg[:, :-1] += 1; deg[1:, :] += 1; deg[:-1, :] += 1
        colx = colx + colB * deg
        out["s1x"] = s / (rowB[:, :, 1:] + rowB[:, :, :-1]).amax(0)
        out["s1y"] = s / (rowB[:, 1:, :] + rowB[:, :-1, :]).amax(0)
    else:
        out["s1x"] = torch.full((H, W - 1), s, dtype=P.dt, device=P.n.device)   # inert: α = 0 keeps y = 0
        out["s1y"] = torch.full((H - 1, W), s, dtype=P.dt, device=P.n.device)
    el = torch.zeros(H * W, dtype=P.dt, device=P.n.device)
    el[P.idx] = 1
    colx = colx + colB * el.reshape(H, W)
    r2 = rowB.reshape(P.C, -1)[:, P.idx].T + P.isq[P.lab][:, None]
    out["s2"] = s / r2
    if ab["k4"]:
        k = P.kscale
        r4 = k * d2abs(rowB, P.op)
        out["s4"] = s / r4.amax(0)
        colx = colx + k * colB * d2abs_t_ones(P.op, H, W, P.dt, P.n.device)[None]
    else:
        out["s4"] = torch.full((max(H - 2, 1), max(W - 2, 1)), s, dtype=P.dt, device=P.n.device)
    out["tx"] = margin / (s * colx + P.L_f / 2)
    out["tc"] = (margin / (s * torch.sqrt(P.Nr)))[:, None].expand(P.R, P.C).contiguous()
    return out


def step4_pc(P, x, ct, yx, yy, y2, y4, pc, lo, hi):
    """step4 with diagonal steps (reference, uncompiled)."""
    gx2, gc = P.K2T(y2)
    gx = P.f_grad(x) + P.K1T(yx, yy) + gx2
    if P.op:
        gx = gx + P.K4T(y4)
    x_new = x - pc["tx"] * gx
    ct_new = ct - pc["tc"] * gc
    xb, cb = 2 * x_new - x, 2 * ct_new - ct
    zx, zy = P.K1(xb)
    yx = _prox_charb_conj(yx + pc["s1x"] * zx, P.ax, pc["s1x"])
    yy = _prox_charb_conj(yy + pc["s1y"] * zy, P.ay, pc["s1y"])
    y2 = torch.clamp(y2 + pc["s2"] * (P.K2(xb, cb) - P.b), lo, hi)
    if P.op:
        y4 = _prox_charb_conj(y4 + pc["s4"] * P.K4(xb), P.a2, pc["s4"])
    return x_new, ct_new, yx, yy, y2, y4


def _step_pc(x, ct, yx, yy, y2, y4, n, g3, ne, ge, idx, lab, isq, b, ax, ay, wx, wy, sc, labk, a2,
             tx, tc, s1x, s1y, s2, s4, op):
    kq, ke, lo, hi, kk = sc[0], sc[1], sc[4], sc[5], sc[6]
    C, H, W = n.shape

    def Lmap(z):
        return z[0][None] * n + z[1][None] * g3

    def LT(u):
        return torch.stack([(u * n).sum(0), (u * g3).sum(0)])

    def D(l):
        return l[:, :, 1:] - l[:, :, :-1], l[:, 1:, :] - l[:, :-1, :]

    def DT(zx, zy):
        g = torch.zeros_like(n)
        g[:, :, 1:] += zx
        g[:, :, :-1] -= zx
        g[:, 1:, :] += zy
        g[:, :-1, :] -= zy
        return g

    ga = torch.stack([torch.zeros(H * W + 1, dtype=x.dtype, device=x.device).index_copy_(0, idx, (y2 * ne).sum(1))[:H * W].reshape(H, W),
                      torch.zeros(H * W + 1, dtype=x.dtype, device=x.device).index_copy_(0, idx, (y2 * ge).sum(1))[:H * W].reshape(H, W)])
    R_, C_ = ct.shape
    gc = torch.zeros((R_ * PD.REP, C_), dtype=ct.dtype, device=ct.device).index_add_(0, labk, y2).view(R_, PD.REP, C_).sum(1) * isq[:, None]
    zx, zy = D(Lmap(x))
    gx = kq * LT(DT(wx * zx, wy * zy)) + ke * x + LT(DT(yx, yy)) + ga
    if op is not None:
        gx = gx + LT(kk * d2t(y4, op, C, H, W))
    x_new = x - tx * gx
    ct_new = ct - tc * gc
    xb, cb = 2 * x_new - x, 2 * ct_new - ct
    Lb3 = Lmap(xb)
    zx, zy = D(Lb3)
    yx = PD._prox_charb_conj(yx + s1x * zx, ax, s1x)
    yy = PD._prox_charb_conj(yy + s1y * zy, ay, s1y)
    if op is not None:
        y4 = PD._prox_charb_conj(y4 + s4 * kk * d2(Lb3, op), a2, s4)
    Lb = Lb3.reshape(3, -1)
    v = torch.cat([Lb, Lb.new_zeros(3, 1)], 1)[:, idx].T + (cb * isq[:, None])[lab]
    y2 = torch.minimum(torch.maximum(y2 + s2 * (v - b), lo), hi)
    return x_new, ct_new, yx, yy, y2, y4


_COMPILED_PC = {}


def compiled_pc(op):
    if op not in _COMPILED_PC:
        import functools
        _COMPILED_PC[op] = torch.compile(functools.partial(_step_pc, op=op), fullgraph=True, dynamic=False)
    return _COMPILED_PC[op]


def padded_any(P: TermProblem, tau, sigma, lo, hi):
    """padded_terms for any variant (first: a dummy y4 with zero weight, never used by the step)."""
    if P.op:
        return padded_terms(P, tau, sigma, lo, hi)
    data, pad5, crop5 = PF.padded_bg(P, tau, sigma, lo, hi)
    n = data[0]
    sc = torch.cat([data[12], torch.tensor([0.0], dtype=P.dt, device=n.device)])
    data = data[:12] + (sc, data[13])
    a2 = torch.zeros((n.shape[1] - 2, n.shape[2] - 2), dtype=P.dt, device=n.device)

    def pad(x, ct, yx, yy, y2, y4):
        return pad5(x, ct, yx, yy, y2) + (torch.zeros((1, n.shape[1] - 2, n.shape[2] - 2), dtype=P.dt, device=n.device),)

    def crop(x, ct, yx, yy, y2, y4):
        return crop5(x, ct, yx, yy, y2) + (None,)
    return data + (a2,), pad, crop


def pad_pc(P, pc, Hp, Wp):
    """Pad the diagonal steps to the padded shape: τ 0 and σ 1 outside (inert there: zero gradient, zero weight)."""
    dev, dt = P.n.device, P.dt

    def padv(t, shape, fill):
        o = torch.full(shape, fill, dtype=dt, device=dev)
        o[tuple(slice(0, s) for s in t.shape)] = t
        return o
    Np = Hp * Wp
    return (padv(pc["tx"], (2, Hp, Wp), 0.0), padv(pc["tc"], (PD.R_PAD, P.C), 0.0), padv(pc["s1x"], (Hp, Wp - 1), 1.0),
            padv(pc["s1y"], (Hp - 1, Wp), 1.0), padv(pc["s2"], (Np, P.C), 1.0), padv(pc["s4"], (Hp - 2, Wp - 2), 1.0))


def solve_conv(Pf: TermProblem, Pg: TermProblem, mode="bound", s=0.25, tol=PD.TOL, cap=200000, check_every=1000, x0=None,
               ct0=None, stop=True, power_est=None, cont_factor=None):
    """GPU solve of any variant with the remedies. mode: "bound" (registered ‖K‖² bound), "power" (a), "pc" (b).
    x0 (2, H, W) / ct0 (R, 3) warm start (c, d); duals start at 0. stop=False runs to the cap (diagnosis).
    cont_factor: on reaching tol at it_tol, keep (x, ct) there and continue the same run to cont_factor · it_tol.
    Returns x, ct (float64), it, it_tol (first check at gap ≤ tol), seconds, seconds_tol, compile_seconds, hist, steps."""
    info = dict(mode=mode, s=s, k=Pf.kscale, variant=Pf.variant, normK2_bound=Pf.normK2)
    if mode == "power":
        est = set_power_norm(Pg, est=power_est)
        Pf.normK2 = Pg.normK2
        info["normK2_power_est"] = est
    tau, sigma, lo, hi = steps(Pf, s)
    info.update(normK2=Pf.normK2, tau=tau, sigma=sigma, L_f=Pf.L_f)
    data, pad, crop = padded_any(Pf, tau, sigma, lo, hi)
    st0 = Pf.init4(x0=None if x0 is None else x0.to(Pf.dt), ct0=(Pg.warm_c() if ct0 is None else ct0).to(Pf.dt))
    if not Pf.op:
        st0 = st0[:5] + (None,)
    st = pad(*st0)
    if mode == "pc":
        pc = pc_steps(Pg, s)
        info.update(tau_x_median=float(pc["tx"].median()), tau_x_min=float(pc["tx"].min()), sigma2_median=float(pc["s2"].median()),
                    sigma4_median=float(pc["s4"].median()) if Pf.op else None, sigma1_median=float(pc["s1x"].median()))
        Hp, Wp = data[0].shape[1:]
        pcd = tuple(t.to(Pf.dt) for t in pad_pc(Pg, pc, Hp, Wp))
        f = compiled_pc(Pf.op)
        call = lambda st: f(*st, *data, *pcd)
    else:
        f = compiled_terms(Pf.op) if Pf.op else None
        if f is None:                                    # first variant, scalar steps: the pc step with constant tensors
            Hp, Wp = data[0].shape[1:]
            cst = dict(tx=torch.full((2, Pg.H, Pg.W), tau), tc=torch.full((Pg.R, Pg.C), tau), s1x=torch.full((Pg.H, Pg.W - 1), sigma),
                       s1y=torch.full((Pg.H - 1, Pg.W), sigma), s2=torch.full((Pg.N, Pg.C), sigma), s4=torch.full((Pg.H - 2, Pg.W - 2), sigma))
            pcd = tuple(t.to(Pf.dt) for t in pad_pc(Pg, {k: v.to(Pg.n.device, Pg.dt) for k, v in cst.items()}, Hp, Wp))
            f = compiled_pc(None)
            call = lambda st: f(*st, *data, *pcd)
        else:
            call = lambda st: f(*st, *data)
    tc0 = time.time()
    call(tuple(t.clone() for t in st))
    torch.cuda.synchronize()
    compile_s = time.time() - tc0
    d64 = lambda t: None if t is None else t.to(torch.float64)
    t0 = time.time()
    it, G, hist, it_tol, sec_tol = 0, None, [], None, None
    x_tol = ct_tol = None
    while it < cap:
        st = call(st)
        it += 1
        if it % check_every == 0 or it == cap:
            c = tuple(d64(t) for t in crop(*st))
            G = Pg.gap_tight4(*c[:5], c[5] if Pf.op else None) if Pf.op else Pg.gap_tight4(*c[:5], None)
            hist.append(dict(it=it, rel=G["rel"], NP=G["NP"], seconds=time.time() - t0))
            if G["rel"] <= tol and it_tol is None:
                it_tol, sec_tol = it, time.time() - t0
                if cont_factor:
                    xt, ctt, *_ = crop(*st)
                    x_tol, ct_tol = d64(xt).clone(), d64(ctt).clone()
                    cap = min(cap, int(cont_factor * it_tol))      # never past the registered cap (fixed 2026-12-13)
                elif stop:
                    break
    torch.cuda.synchronize()
    xc, ctc, *_ = crop(*st)
    return dict(x=d64(xc), ct=d64(ctc), it=it, it_tol=it_tol, seconds=time.time() - t0, seconds_tol=sec_tol, compile_seconds=compile_s,
                gap=G, hist=hist, converged=it_tol is not None, info=info, x_tol=x_tol, ct_tol=ct_tol)
