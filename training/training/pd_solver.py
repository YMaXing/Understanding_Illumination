"""Phase 7c Part B1: the amended per-image loss and its joint (a, c) primal–dual solver (Phase 7b review rulings 2–3;
METRICS.md "Phase 7c").

Amended loss, original units, log L = a·n, log R = ℓI − a·n:
    P(a, c) = S(a) + λ_m M(a, c) + δ Q(a) + η mean(a²)
    S = Σ_ℓ w_ℓ ρ_ε(Δ_ℓ(a n)) / W          (Charbonnier, joint over channels; the loss.smoothness links and weights)
    Q = Σ_ℓ w_ℓ ‖Δ_ℓ(a n)‖² / W             (same links and weights; W = Σ_ℓ w_ℓ, clamped at 1)
    M = Σ_{p eligible} Σ_ch ρ_q(ℓI − a n − c_r(p))_p,ch / N        (N = eligible pixels; exact pinball)
with an explicit c per region and channel and no stop-gradient. min_c M(a, c) is the Phase 7b M (loss.material).

Solver, Condat–Vũ on N·P, x = (a, c̃) with c̃_r = c_r sqrt(N_r):
    f(x) = N(δ Q + η mean a²)                        smooth, through its gradient (Lipschitz L_f)
    h(Kx) = Σ_ℓ α_ℓ ρ_ε(K₁a)_ℓ + λ Σ_p,ch ρ_q(b − K₂x)   α_ℓ = N w_ℓ / W, b = ℓI on eligible pixels
    K₁a = forward link differences of a·n (3 per link); K₂x = a_p n_p + c̃_r / sqrt(N_r); ‖K‖² ≤ 10 for unit n.
    x⁺ = x − τ(∇f(x) + Kᵀy);  y⁺ = prox_{σh*}(y + σ K(2x⁺ − x));  σ = s/√10, τ = 0.99 / (L_f/2 + 10σ).
    h₁* : prox by Moreau from the radial Charbonnier prox (safeguarded Newton from below, monotone);
    h₂* (y) = b·y on the box [−λq, λ(1 − q)] per entry: prox = clip(v − σb, −λq, λ(1 − q)).
Duality-gap bound on the box B = {|a| ≤ A, |c| ≤ A} (A = 50; c̃ half-width A sqrt(N_r)):
    G = [h(Kx) + h*(y) − ⟨Kx, y⟩] + ⟨g, x⟩ + Σ_j A_j |g_j|,  g = ∇f(x) + Kᵀy.   Stop when G / (N·P) ≤ tol, or at the cap.
Iterations run in float32 through a compiled step (torch.compile); the gap and all checks are in float64.
"""

from __future__ import annotations

import math
import time

import torch

from . import loss as LS

EPS = LS.EPS
BOX = 50.0
NORM_K2 = 10.0
# Registered after the label-free prototype (METRICS.md "Phase 7c, B1 prototype revisions"): the stop uses the
# tightened certificate (gap_tight); the registered box form is recorded alongside.
GAP_KIND = "tight"
TOL = 1e-3
CAP = 40000


class Problem:
    """Per-image data on the device. log_I, n: (3, H, W); w: (H, W); regions (H, W) int; eligible (H, W) bool."""

    def __init__(self, log_I, n, w, regions, eligible, q, lam, delta, eta, device="cuda", dtype=torch.float64):
        self.dt = dtype
        t = lambda x, dt=dtype: torch.as_tensor(x, dtype=dt, device=device)
        self.q, self.lam, self.delta, self.eta = float(q), float(lam), float(delta), float(eta)
        self.n = t(n)
        self.C, self.H, self.W = self.n.shape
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
        self.order = torch.argsort(self.lab, stable=True)
        ends = torch.cumsum(self.Nr_long, 0)
        self.seg_end = ends - 1                                                   # last sorted index of each region
        self.seg_prev = torch.clamp(ends - self.Nr_long - 1, min=0)
        self.seg_has_prev = (ends - self.Nr_long) > 0
        self.isq = 1.0 / torch.sqrt(self.Nr)
        self.b = t(log_I).reshape(self.C, -1)[:, self.idx].T.contiguous()          # (N, C)
        self.ne = self.n.reshape(self.C, -1)[:, self.idx].T.contiguous()           # (N, C)
        self.ax = self.N * self.wx / self.Wsum
        self.ay = self.N * self.wy / self.Wsum
        self.kq = 2.0 * self.N * self.delta / self.Wsum                            # ∇ of N δ Q: kq K₁ᵀ(w ⊙ K₁a)
        self.ke = 2.0 * self.N * self.eta / (self.H * self.W)
        wmax = float(torch.maximum(self.wx.max(), self.wy.max()).item()) if self.wx.numel() else 0.0
        nmax2 = float((self.n ** 2).sum(0).max().item())
        self.normK2 = max(NORM_K2, 8 * nmax2 + 2 * nmax2)
        self.L_f = self.kq * wmax * 8 * nmax2 + self.ke

    # ---- linear operators ----
    def K1(self, a):
        an = a[None] * self.n
        return an[:, :, 1:] - an[:, :, :-1], an[:, 1:, :] - an[:, :-1, :]

    def K1T(self, zx, zy):
        """Adjoint of K1: (3, H, W−1), (3, H−1, W) -> (H, W)."""
        g = torch.zeros((self.C, self.H, self.W), dtype=zx.dtype, device=zx.device)
        g[:, :, 1:] += zx
        g[:, :, :-1] -= zx
        g[:, 1:, :] += zy
        g[:, :-1, :] -= zy
        return (g * self.n).sum(0)

    def K2(self, a, ct):
        return a.reshape(-1)[self.idx][:, None] * self.ne + (ct * self.isq[:, None])[self.lab]

    def K2T(self, v):
        """idx is unique (index_copy_, deterministic); the per-region sums use index_add_ (float atomics: run-to-run
        differences at rounding level; deterministic alternatives cost 3-50x per iteration, measured in Phase 7c)."""
        ga = torch.zeros(self.H * self.W, dtype=v.dtype, device=v.device).index_copy_(0, self.idx, (v * self.ne).sum(1))
        gc = torch.zeros((self.R, self.C), dtype=v.dtype, device=v.device).index_add_(0, self.lab, v)
        return ga.reshape(self.H, self.W), gc * self.isq[:, None]

    # ---- smooth part ----
    def f_val(self, a):
        zx, zy = self.K1(a)
        Q = ((self.wx * zx.pow(2).sum(0)).sum() + (self.wy * zy.pow(2).sum(0)).sum()) / self.Wsum
        return self.N * (self.delta * Q + self.eta * a.pow(2).mean()), Q

    def f_grad(self, a):
        zx, zy = self.K1(a)
        return self.kq * self.K1T(self.wx * zx, self.wy * zy) + self.ke * a

    # ---- nonsmooth part ----
    def charb(self, zx, zy):
        r = lambda z: torch.sqrt(z.pow(2).sum(0) + EPS ** 2) - EPS
        return (self.ax * r(zx)).sum() + (self.ay * r(zy)).sum()

    def pinball_sum(self, v):
        return LS.pinball(self.b - v, self.q).sum()

    def h_val(self, zx, zy, v):
        return self.charb(zx, zy) + self.lam * self.pinball_sum(v)

    def hstar_val(self, yx, yy, y2):
        def c1(y, al):
            s = torch.where(al > 0, y.pow(2).sum(0) / al.clamp_min(1e-30).pow(2), torch.zeros_like(al))
            return (al * EPS * (1 - torch.sqrt((1 - s).clamp_min(0)))).sum()
        return c1(yx, self.ax) + c1(yy, self.ay) + (self.b * y2).sum()

    @staticmethod
    def prox_charb_conj(v, al, sigma, iters=12):
        """prox_{σ (α ρ_ε)*}(v) per link, v (3, ...), α (...) by Moreau: v − σ prox_{(α/σ)ρ_ε}(v/σ)."""
        z0 = v / sigma
        r0 = torch.sqrt(z0.pow(2).sum(0))
        t = al / sigma
        r = torch.maximum(r0 - t, r0 / (1 + t / EPS))                 # both are ≤ the root: Newton increases monotonically
        for _ in range(iters):
            s = torch.sqrt(r * r + EPS ** 2)
            phi = r - r0 + t * r / s
            dphi = 1 + t * EPS ** 2 / s ** 3
            r = torch.minimum(torch.maximum(r - phi / dphi, r), r0)
        scale = torch.where(r0 > 0, r / r0.clamp_min(1e-30), torch.zeros_like(r0))
        return v - sigma * z0 * scale[None]

    # ---- one Condat–Vũ iteration ----
    def step(self, a, ct, yx, yy, y2, tau, sigma, lo, hi):
        ga2, gc = self.K2T(y2)
        a_new = a - tau * (self.f_grad(a) + self.K1T(yx, yy) + ga2)
        ct_new = ct - tau * gc
        ab, cb = 2 * a_new - a, 2 * ct_new - ct
        zx, zy = self.K1(ab)
        yx = self.prox_charb_conj(yx + sigma * zx, self.ax, sigma)
        yy = self.prox_charb_conj(yy + sigma * zy, self.ay, sigma)
        y2 = torch.clamp(y2 + sigma * self.K2(ab, cb) - sigma * self.b, lo, hi)
        return a_new, ct_new, yx, yy, y2

    # ---- warm start ----
    def warm_c(self):
        """c = the per-region, per-channel inverted-CDF q-quantile of ℓI over eligible pixels; returned as c̃."""
        c = LS.region_order_stat(self.b, self.lab, self.R, self.q)
        return c * torch.sqrt(self.Nr)[:, None]

    def c_from_ct(self, ct):
        return ct * self.isq[:, None]

    def objective(self, a, ct):
        """N·P and its parts (original units: divide by N)."""
        zx, zy = self.K1(a)
        fv, Q = self.f_val(a)
        Sn = self.charb(zx, zy)
        Mn = self.pinball_sum(self.K2(a, ct))
        return dict(NP=float(fv + Sn + self.lam * Mn), S=float(Sn) / self.N, M=float(Mn) / self.N, Q=float(Q),
                    mean_a2=float(a.pow(2).mean()))

    def gap(self, a, ct, yx, yy, y2):
        zx, zy = self.K1(a)
        v = self.K2(a, ct)
        fv, _ = self.f_val(a)
        hv = self.h_val(zx, zy, v)
        hs = self.hstar_val(yx, yy, y2)
        inner = (zx * yx).sum() + (zy * yy).sum() + (v * y2).sum()
        ga1 = self.K1T(yx, yy)
        ga2, gc = self.K2T(y2)
        ga = self.f_grad(a) + ga1 + ga2
        fy = float(hv + hs - inner)
        lin = float((ga * a).sum() + (gc * ct).sum())
        box_a = float(BOX * ga.abs().sum())
        box_c = float((BOX * torch.sqrt(self.Nr)[:, None] * gc.abs()).sum())
        NP = float(fv + hv)
        return dict(G=fy + lin + box_a + box_c, fenchel_young=fy, linear=lin, box_a=box_a, box_c=box_c, NP=NP,
                    rel=(fy + lin + box_a + box_c) / max(abs(NP), 1e-30), dual_c_max=float(gc.abs().max()) if self.R else 0.0)

    def repair_y2(self, y2):
        """A dual point feasible for c: per region and channel, shift y2 within its box so that Σ_p y2 = 0 (the c-part
        of Kᵀy vanishes), moving each entry in proportion to its slack toward the needed side. Regions where the box
        cannot absorb the sum keep the remainder (then the box term on c covers them)."""
        lo, hi = -self.lam * self.q, self.lam * (1 - self.q)
        s = torch.zeros((self.R, self.C), dtype=y2.dtype, device=y2.device).index_add_(0, self.lab, y2)
        sp = s[self.lab]
        slack = torch.where(sp > 0, y2 - lo, hi - y2)
        tot = torch.zeros_like(s).index_add_(0, self.lab, slack)
        frac = torch.clamp(s.abs() / tot.clamp_min(1e-30), max=1.0)
        return y2 - torch.sign(sp) * slack * frac[self.lab]

    def gap_tight(self, a, ct, yx, yy, y2):
        """Duality-gap bound on the same box B, at the repaired dual point y' = (y₁, repair(y₂)), using the strong
        convexity of f in a (modulus μ = 2Nη/(HW); f(a') ≥ f(a) + ⟨∇f, a' − a⟩ + μ/2 ‖a' − a‖²):
            G' = [h(Kx) + h*(y') − ⟨Kx, y'⟩] − Σ_j min_{x'_j ∈ B_j} (g_j d_j + μ_j/2 d_j²),  d = x' − x, g = ∇f + Kᵀy'.
        Valid for any y', and ≤ the plain box form at y'. μ_j = 0 for c."""
        y2r = self.repair_y2(y2)
        zx, zy = self.K1(a)
        v = self.K2(a, ct)
        fv, _ = self.f_val(a)
        hv = self.h_val(zx, zy, v)
        fy = float(hv + self.hstar_val(yx, yy, y2r) - ((zx * yx).sum() + (zy * yy).sum() + (v * y2r).sum()))
        ga2, gc = self.K2T(y2r)
        ga = self.f_grad(a) + self.K1T(yx, yy) + ga2
        mu = self.ke

        def mins(g, x, A, mu):
            lo, hi = -A - x, A - x                               # d range
            if mu > 0:
                d = torch.clamp(-g / mu, lo, hi)
                return g * d + 0.5 * mu * d * d
            return torch.minimum(g * lo, g * hi)

        ma = float(mins(ga, a, BOX, mu).sum())
        mc = float(mins(gc, ct, BOX * torch.sqrt(self.Nr)[:, None], 0.0).sum())
        NP = float(fv + hv)
        G = fy - ma - mc
        return dict(G=G, rel=G / max(abs(NP), 1e-30), fenchel_young=fy, a_term=-ma, c_term=-mc, NP=NP,
                    dual_c_max=float(gc.abs().max()) if self.R else 0.0)



# ---- the same iteration as a free function of tensors (compiled once per process, dynamic shapes; Phase 7d) ----
def _prox_charb_conj(v, al, sigma, iters=12):
    z0 = v / sigma
    r0 = torch.sqrt(z0.pow(2).sum(0))
    t = al / sigma
    r = torch.maximum(r0 - t, r0 / (1 + t / EPS))
    for _ in range(iters):
        s = torch.sqrt(r * r + EPS ** 2)
        phi = r - r0 + t * r / s
        dphi = 1 + t * EPS ** 2 / s ** 3
        r = torch.minimum(torch.maximum(r - phi / dphi, r), r0)
    scale = torch.where(r0 > 0, r / r0.clamp_min(1e-30), torch.zeros_like(r0))
    return v - sigma * z0 * scale[None]


REP = 64


def _step_free(a, ct, yx, yy, y2, n, ne, idx, lab, isq, b, ax, ay, wx, wy, sc, labk=None):
    """sc = [kq, ke, tau, sigma, lo, hi] (a tensor, so new values do not recompile). labk (optional): lab·REP + a
    replica index, to spread the per-region atomic adds over REP rows per region (summed afterwards)."""
    kq, ke, tau, sigma, lo, hi = sc[0], sc[1], sc[2], sc[3], sc[4], sc[5]
    H, W = a.shape

    def K1(x):
        an = x[None] * n
        return an[:, :, 1:] - an[:, :, :-1], an[:, 1:, :] - an[:, :-1, :]

    def K1T(zx, zy):
        g = torch.zeros_like(n)
        g[:, :, 1:] += zx
        g[:, :, :-1] -= zx
        g[:, 1:, :] += zy
        g[:, :-1, :] -= zy
        return (g * n).sum(0)

    ga2 = torch.zeros(H * W + 1, dtype=a.dtype, device=a.device).index_copy_(0, idx, (y2 * ne).sum(1))[:H * W].reshape(H, W)
    if labk is None:
        gc = torch.zeros_like(ct).index_add_(0, lab, y2) * isq[:, None]
    else:
        R_, C_ = ct.shape
        gc = torch.zeros((R_ * REP, C_), dtype=ct.dtype, device=ct.device).index_add_(0, labk, y2).view(R_, REP, C_).sum(1) * isq[:, None]
    zx, zy = K1(a)
    fg = kq * K1T(wx * zx, wy * zy) + ke * a
    a_new = a - tau * (fg + K1T(yx, yy) + ga2)
    ct_new = ct - tau * gc
    ab, cb = 2 * a_new - a, 2 * ct_new - ct
    zx, zy = K1(ab)
    yx = _prox_charb_conj(yx + sigma * zx, ax, sigma)
    yy = _prox_charb_conj(yy + sigma * zy, ay, sigma)
    v = torch.cat([ab.reshape(-1), ab.new_zeros(1)])[idx][:, None] * ne + (cb * isq[:, None])[lab]
    y2 = torch.minimum(torch.maximum(y2 + sigma * v - sigma * b, lo), hi)
    return a_new, ct_new, yx, yy, y2


_STEP_COMPILED = None


def compiled_step():
    global _STEP_COMPILED
    if _STEP_COMPILED is None:
        _STEP_COMPILED = torch.compile(_step_free, fullgraph=True, dynamic=False)
    return _STEP_COMPILED


R_PAD = 384


def padded_data(P, tau, sigma, lo, hi, mult=64):
    """P's iteration data padded to a canonical shape (H, W up to a multiple of 64; eligible entries to Hp·Wp; regions
    to R_PAD), so that one static compile serves every image of that shape. Padding is inert: n = 0 and link weights 0
    outside the image; padded entries point at a sink slot (index Hp·Wp) with ne = 0, b = 0, and a sink region with
    isq = 0, so they keep y₂ = 0 and contribute nothing. Returns (data, pad, crop)."""
    H, W, N, R, C = P.H, P.W, P.N, P.R, P.C
    Hp, Wp = -(-H // mult) * mult, -(-W // mult) * mult
    Np = Hp * Wp
    if R >= R_PAD:
        raise ValueError(f"{R} regions >= R_PAD {R_PAD}")
    dev, dt = P.n.device, P.dt
    n = torch.zeros((C, Hp, Wp), dtype=dt, device=dev); n[:, :H, :W] = P.n
    pad2 = lambda x, h, w: torch.nn.functional.pad(x, (0, w - x.shape[-1], 0, h - x.shape[-2]))
    ax, ay = pad2(P.ax, Hp, Wp - 1), pad2(P.ay, Hp - 1, Wp)
    wx, wy = pad2(P.wx, Hp, Wp - 1), pad2(P.wy, Hp - 1, Wp)
    r, c = P.idx // W, P.idx % W
    idx = torch.full((Np,), Np, dtype=P.idx.dtype, device=dev); idx[:N] = r * Wp + c
    ne = torch.zeros((Np, C), dtype=dt, device=dev); ne[:N] = P.ne
    b = torch.zeros((Np, C), dtype=dt, device=dev); b[:N] = P.b
    lab = torch.full((Np,), R_PAD - 1, dtype=P.lab.dtype, device=dev); lab[:N] = P.lab
    isq = torch.zeros(R_PAD, dtype=dt, device=dev); isq[:R] = P.isq
    sc = torch.tensor([P.kq, P.ke, tau, sigma, lo, hi], dtype=dt, device=dev)
    labk = lab * REP + torch.arange(Np, device=dev) % REP
    data = (n, ne, idx, lab, isq, b, ax, ay, wx, wy, sc, labk)

    def pad(a, ct, yx, yy, y2):
        a_p = torch.zeros((Hp, Wp), dtype=dt, device=dev); a_p[:H, :W] = a
        ct_p = torch.zeros((R_PAD, C), dtype=dt, device=dev); ct_p[:R] = ct
        y2_p = torch.zeros((Np, C), dtype=dt, device=dev); y2_p[:N] = y2
        return a_p, ct_p, pad2(yx, Hp, Wp - 1), pad2(yy, Hp - 1, Wp), y2_p

    def crop(a, ct, yx, yy, y2):
        return a[:H, :W], ct[:R], yx[:, :H, :W - 1], yy[:, :H - 1, :W], y2[:N]
    return data, pad, crop

def solve(P: Problem, s: float = 1.0, tol: float = 1e-4, cap: int = 20000, check_every: int = 100, a0=None, ct0=None,
          log=None, min_iters: int = 0, Pg: Problem | None = None, gap_kind: str = "box", compile_step: bool = False,
          shared_compile: bool = False):
    """Condat–Vũ from a = 0, c = the warm start, y = 0. Iterates in P's dtype; the gap is evaluated on Pg (the same
    problem in float64; default P) with the iterates cast to float64. gap_kind "box" (the registered form) or "tight"
    (gap_tight). Returns a dict with a, c, gap record, iterations, seconds."""
    Pg = P if Pg is None else Pg
    gapf = Pg.gap if gap_kind == "box" else Pg.gap_tight
    d64 = lambda *z: tuple(t.to(torch.float64) for t in z)
    sigma = s / math.sqrt(P.normK2)
    tau = 0.99 / (P.L_f / 2 + P.normK2 * sigma)
    a = torch.zeros((P.H, P.W), dtype=P.dt, device=P.n.device) if a0 is None else a0.clone().to(P.dt)
    ct = Pg.warm_c().to(P.dt) if ct0 is None else ct0.clone().to(P.dt)
    yx = torch.zeros((P.C, P.H, P.W - 1), dtype=P.dt, device=a.device)
    yy = torch.zeros((P.C, P.H - 1, P.W), dtype=P.dt, device=a.device)
    y2 = torch.zeros((P.N, P.C), dtype=P.dt, device=a.device)
    lo, hi = -P.lam * P.q, P.lam * (1 - P.q)
    torch.cuda.synchronize()
    t0 = time.time()
    hist, it, G = [], 0, None
    step = P.step
    compile_s = 0.0
    if compile_step:
        step = torch.compile(P.step, fullgraph=True, dynamic=False)
        tc = time.time()
        step(a.clone(), ct.clone(), yx.clone(), yy.clone(), y2.clone(), tau, sigma, lo, hi)   # compile (result discarded)
        torch.cuda.synchronize()
        compile_s = time.time() - tc
        t0 = time.time()
    crop = None
    if shared_compile:                         # one static compile per canonical padded shape, reused across images and configs
        f = compiled_step()
        data, pad, crop = padded_data(P, tau, sigma, lo, hi)
        a, ct, yx, yy, y2 = pad(a, ct, yx, yy, y2)
        tc = time.time()
        f(a.clone(), ct.clone(), yx.clone(), yy.clone(), y2.clone(), *data)
        torch.cuda.synchronize()
        compile_s = time.time() - tc
        t0 = time.time()
        step = lambda a, ct, yx, yy, y2, *_: f(a, ct, yx, yy, y2, *data)
    view = (lambda *z: crop(*z)) if crop else (lambda *z: z)
    while it < cap:
        a, ct, yx, yy, y2 = step(a, ct, yx, yy, y2, tau, sigma, lo, hi)
        it += 1
        if it % check_every == 0 or it == cap:
            G = gapf(*d64(*view(a, ct, yx, yy, y2)))
            G.update(it=it, seconds=time.time() - t0)
            hist.append(G)
            if log:
                log(G, a)
            if it >= min_iters and G["rel"] <= tol:
                break
    torch.cuda.synchronize()
    a, ct, yx, yy, y2 = view(a, ct, yx, yy, y2)
    a, ct = d64(a, ct)
    return dict(a=a, ct=ct, c=Pg.c_from_ct(ct), y=(yx, yy, y2), it=it, seconds=time.time() - t0, compile_seconds=compile_s, gap=G, hist=hist,
                converged=bool(G is not None and G["rel"] <= tol), sigma=sigma, tau=tau, s=s,
                box_hit=bool(a.abs().max() >= BOX or Pg.c_from_ct(ct).abs().max() >= BOX))


def c_optimality(P: Problem, a, c, slack=1e-3):
    """Each c_r,ch inside [x_(⌈qN⌉), x_(⌊qN⌋+1)] (1-based order statistics of ℓI − a n over the region's eligible
    pixels), widened by slack: the exact minimiser set of Σ ρ_q(x − c). Returns the max violation and the count."""
    x = P.b - a.reshape(-1)[P.idx][:, None] * P.ne
    k_lo = LS.order_index(P.Nr.long(), P.q)                                   # 0-based ⌈qN⌉ − 1
    qn = torch.round(P.q * P.Nr * 1e9) / 1e9
    k_hi = torch.clamp(torch.floor(qn).long(), max=(P.Nr.long() - 1))         # 0-based ⌊qN⌋ (= ⌊qN⌋+1 1-based)
    k_hi = torch.maximum(k_hi, k_lo)
    starts = torch.cumsum(P.Nr.long(), 0) - P.Nr.long()
    viol = torch.zeros_like(c)
    for ch in range(P.C):
        o1 = torch.argsort(x[:, ch], stable=True)
        o2 = torch.argsort(P.lab[o1], stable=True)
        sv = x[o1[o2], ch]
        lo, hi = sv[starts + k_lo], sv[starts + k_hi]
        viol[:, ch] = torch.clamp(lo - c[:, ch], min=0) + torch.clamp(c[:, ch] - hi, min=0)
    return dict(max_violation=float(viol.max()), n_violating=int((viol > slack).sum()), n=int(viol.numel()))


def stopgrad_objective(P: Problem, a):
    """The stop-gradient formulation at the same a (original units): S + λ M_7b + δ Q + η mean a², with M_7b the
    Phase 7b material term (pinball against the inverted-CDF order-statistic anchor, loss.region_order_stat)."""
    x = P.b - a.reshape(-1)[P.idx][:, None] * P.ne
    anc = LS.region_order_stat(x, P.lab, P.R, P.q)
    M = float(LS.pinball(x - anc[P.lab], P.q).sum()) / P.N
    zx, zy = P.K1(a)
    S = float(P.charb(zx, zy)) / P.N
    fv, Q = P.f_val(a)
    return dict(total=S + P.lam * M + float(fv) / P.N, S=S, M=M, Q=float(Q))
