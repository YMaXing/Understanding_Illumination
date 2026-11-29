"""Phase 7e (METRICS.md "Phase 7e"): the GPU path for the illumination models, the exact per-region offset solve, and
block alternation.

  - kind "an": the Phase 7d padded, compiled float32 step itself (pd_solver._step_free via pd_solver.padded_data).
  - kind "an_bg" (a·n + grey): the same iteration generalised to two coefficients per pixel (basis [n, g]), with the step
    sizes, gap certificate and checks of pd_param.ParamProblem (the cherry-picked prep-8b solver), padded and compiled
    the same way. Equal to pd_param's iterates (tests/test_pd_fast.py).
  - offset_solve: one offset per S2 region per coefficient (added over all of the region's pixels) plus the region levels
    c, minimising the full amended loss with the per-pixel coefficients and duals fixed; majorise–minimise with exact
    quadratic surrogate minimisation (dense normal equations, float64). Tolerance: relative decrease ≤ 1e-10, or 300 steps.
  - solve: plain or block-alternating (one offset solve after every `alt_every` iterations); gap check every 1,000; stop
    at the tight-gap tolerance or the cap.
"""

from __future__ import annotations

import math
import time

import torch

from . import loss as LS
from . import pd_param as PP
from . import pd_solver as PD

OFFSET_TOL = 1e-10
OFFSET_MAX_STEPS = 300
PIN_FLOOR = 1e-9


# ---- the a·n + grey step (two coefficients), padded and compiled ----
def _step_bg(x, ct, yx, yy, y2, n, g3, ne, ge, idx, lab, isq, b, ax, ay, wx, wy, sc, labk):
    kq, ke, tau, sigma, lo, hi = sc[0], sc[1], sc[2], sc[3], sc[4], sc[5]
    _, H, W = x.shape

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
    x_new = x - tau * (fg + LT(DT(yx, yy)) + ga)
    ct_new = ct - tau * gc
    xb, cb = 2 * x_new - x, 2 * ct_new - ct
    zx, zy = D(Lmap(xb))
    yx = PD._prox_charb_conj(yx + sigma * zx, ax, sigma)
    yy = PD._prox_charb_conj(yy + sigma * zy, ay, sigma)
    Lb = Lmap(xb).reshape(3, -1)
    v = torch.cat([Lb, Lb.new_zeros(3, 1)], 1)[:, idx].T + (cb * isq[:, None])[lab]
    y2 = torch.minimum(torch.maximum(y2 + sigma * v - sigma * b, lo), hi)
    return x_new, ct_new, yx, yy, y2


_BG = None


def compiled_bg():
    global _BG
    if _BG is None:
        _BG = torch.compile(_step_bg, fullgraph=True, dynamic=False)
    return _BG


def padded_bg(P, tau, sigma, lo, hi):
    """pd_solver.padded_data for a ParamProblem of kind an_bg (same attribute names), plus the padded g and g at eligible
    entries; pad/crop handle x of shape (2, H, W)."""
    data, pad1, crop1 = PD.padded_data(P, tau, sigma, lo, hi)
    n, ne, idx, lab, isq, b, ax, ay, wx, wy, sc, labk = data
    Hp, Wp = n.shape[1:]
    g3 = torch.zeros_like(n)
    g3[:, :P.H, :P.W] = P.g
    ge = torch.zeros_like(ne)
    ge[:P.N] = P.g.reshape(3, -1)[:, :1].T
    H, W = P.H, P.W

    def pad(x, ct, yx, yy, y2):
        a_p, ct_p, yx_p, yy_p, y2_p = pad1(x[0], ct, yx, yy, y2)
        x_p = torch.zeros((2, Hp, Wp), dtype=x.dtype, device=x.device)
        x_p[:, :H, :W] = x
        return x_p, ct_p, yx_p, yy_p, y2_p

    def crop(x, ct, yx, yy, y2):
        _, ct_c, yx_c, yy_c, y2_c = crop1(x[0], ct, yx, yy, y2)
        return x[:, :H, :W], ct_c, yx_c, yy_c, y2_c
    return (n, g3, ne, ge, idx, lab, isq, b, ax, ay, wx, wy, sc, labk), pad, crop


# ---- the exact per-region offset solve ----
class OffsetSolver:
    """For a ParamProblem Pg (float64) and the full S2 label map: offsets t (R_all, k) and region levels c (R, 3)."""

    def __init__(self, Pg: PP.ParamProblem, regions_full):
        self.P = Pg
        dev = Pg.n.device
        lab_full = torch.as_tensor(regions_full, dtype=torch.int64, device=dev).reshape(-1)
        self.uall, self.rall = torch.unique(lab_full, return_inverse=True)       # every pixel's offset region
        self.Ra = int(self.uall.numel())
        self.k = Pg.k
        # map eligible-region index (Pg.lab over Pg.uniq) is separate: c variables
        self.nt = self.Ra * self.k
        self.nv = self.nt + Pg.R * 3
        self.cnt = torch.bincount(self.rall, minlength=self.Ra).to(torch.float64)
        B = [Pg.n] + ([Pg.g] if self.k == 2 else [])
        self.B = torch.stack(B)                                                  # (k, 3, H, W)
        H, W = Pg.H, Pg.W
        r2 = self.rall.reshape(H, W)
        self.links = []
        for (sl_p, sl_q, wl, al) in (((slice(None), slice(0, W - 1)), (slice(None), slice(1, W)), Pg.wx, Pg.ax),
                                     ((slice(0, H - 1), slice(None)), (slice(1, H), slice(None)), Pg.wy, Pg.ay)):
            rp, rq = r2[sl_p].reshape(-1), r2[sl_q].reshape(-1)
            Bp = self.B[:, :, sl_p[0], sl_p[1]].reshape(self.k, 3, -1)
            Bq = self.B[:, :, sl_q[0], sl_q[1]].reshape(self.k, 3, -1)
            self.links.append((sl_p, sl_q, rp, rq, Bp, Bq, wl.reshape(-1), al.reshape(-1)))
        self.ridx = self.rall[Pg.idx]                                           # eligible pixels' offset region
        self.Be = self.B.reshape(self.k, 3, -1)[:, :, Pg.idx]                    # (k, 3, N)

    def _acc(self, Hm, g, vi, ai, vj, aj, wq, d0):
        """Add Σ wq·|d0 + Σ a z|² terms: H[vi, vj] += 2 wq aᵢ·aⱼ, g[vi] += 2 wq aᵢ·d0 (a are (3, M) vectors)."""
        Hm.view(-1).index_add_(0, vi * self.nv + vj, 2 * wq * (ai * aj).sum(0))
        if g is not None:
            g.index_add_(0, vi, 2 * wq * (ai * d0).sum(0))

    def objective(self, x, c):
        return self.P.objective(x, c * torch.sqrt(self.P.Nr)[:, None])["NP"]

    def solve(self, x, c):
        """x (k, H, W) float64, c (R, 3) float64 → (x + offsets, c_new, record)."""
        P = self.P
        x, c = x.clone(), c.clone()
        J0 = J = self.objective(x, c)
        steps, rel = 0, float("inf")
        t0 = time.time()
        while steps < OFFSET_MAX_STEPS:
            Hm = torch.zeros((self.nv, self.nv), dtype=torch.float64, device=x.device)
            g = torch.zeros(self.nv, dtype=torch.float64, device=x.device)
            L = P.Lmap(x)
            for (sl_p, sl_q, rp, rq, Bp, Bq, wl, al) in self.links:
                d0 = (L[:, sl_q[0], sl_q[1]] - L[:, sl_p[0], sl_p[1]]).reshape(3, -1)
                s = torch.sqrt(d0.pow(2).sum(0) + PD.EPS ** 2)
                wq = al / (2 * s) + P.N * P.delta * wl / P.Wsum
                m = wq > 0
                d0, wq, rp_, rq_, Bp_, Bq_ = d0[:, m], wq[m], rp[m], rq[m], Bp[:, :, m], Bq[:, :, m]
                terms = [(rq_ * self.k + kk, Bq_[kk]) for kk in range(self.k)] + [(rp_ * self.k + kk, -Bp_[kk]) for kk in range(self.k)]
                for vi, ai in terms:
                    for vj, aj in terms:
                        self._acc(Hm, None, vi, ai, vj, aj, wq, None)
                    g.index_add_(0, vi, 2 * wq * (ai * d0).sum(0))
            # pinball: u = b − L − Σ B t − c, surrogate λ[u²/(4m) + (q − ½)u]
            Le = L.reshape(3, -1)[:, P.idx].T
            u0 = P.b - Le - c[P.lab]                                           # (N, 3)
            mden = u0.abs().clamp_min(PIN_FLOOR)
            wq = P.lam / (4 * mden)                                             # (N, 3)
            lin = P.lam * (u0 / (2 * mden) + (P.q - 0.5))                       # d/du of the surrogate at u0
            for ch in range(3):
                vt = [(self.ridx * self.k + kk, -self.Be[kk, ch]) for kk in range(self.k)]
                vc = (self.nt + P.lab * 3 + ch, -torch.ones_like(u0[:, ch]))
                terms = vt + [vc]
                for vi, ai in terms:
                    for vj, aj in terms:
                        Hm.view(-1).index_add_(0, vi * self.nv + vj, 2 * wq[:, ch] * ai * aj)
                    g.index_add_(0, vi, lin[:, ch] * ai)
            # η: (ke/2) Σ_p Σ_kk (x + t)²
            for kk in range(self.k):
                v = torch.arange(self.Ra, device=x.device) * self.k + kk
                Hm[v, v] += P.ke * self.cnt
                g.index_add_(0, self.rall * self.k + kk, P.ke * x[kk].reshape(-1))
            Hm = 0.5 * (Hm + Hm.T)
            Hm += torch.eye(self.nv, dtype=torch.float64, device=x.device) * (1e-12 * float(Hm.diagonal().abs().max()) + 1e-300)
            try:
                z = -torch.cholesky_solve(g[:, None], torch.linalg.cholesky(Hm))[:, 0]
            except RuntimeError:
                z = -torch.linalg.lstsq(Hm, g[:, None]).solution[:, 0]
            t = z[:self.nt].reshape(self.Ra, self.k)
            x_new = x + t[self.rall].T.reshape(self.k, P.H, P.W)
            c_new = c + z[self.nt:].reshape(P.R, 3)
            J_new = self.objective(x_new, c_new)
            steps += 1
            if J_new > J:                                                       # cannot happen for an exact majoriser; guard
                break
            rel = (J - J_new) / max(abs(J), 1e-300)
            x, c, J = x_new, c_new, J_new
            if rel <= OFFSET_TOL:
                break
        return x, c, dict(J_before=J0, J_after=J, rel_decrease_total=(J0 - J) / max(abs(J0), 1e-300), steps=steps,
                          last_rel_decrease=rel, seconds=time.time() - t0)


# ---- solve: plain or block-alternating ----
SNAPS = (10000, 20000, 40000, 80000, 120000, 160000, 200000)


def solve(kind, Pf, Pg, Pp64, regions_full, s=0.25, tol=PD.TOL, cap=PD.CAP, check_every=1000, alt_every=None, snap=None):
    """kind "an": Pf/Pg are pd_solver.Problem (float32 / float64); kind "an_bg": ParamProblem (float32 / float64).
    Pp64: a float64 ParamProblem of the same kind (the offset solve's objective; for "an_bg" it is Pg itself).
    alt_every: None (plain) or the alternation period. snap: optional callback(it, x64, c64) called at the SNAPS iterations
    (after any offset solve there). Returns x (k, H, W) float64, c, gap, iterations, offset records."""
    sigma = s / math.sqrt(Pf.normK2)
    tau = 0.99 / (Pf.L_f / 2 + Pf.normK2 * sigma)
    lo, hi = -Pf.lam * Pf.q, Pf.lam * (1 - Pf.q)
    dev = Pf.n.device
    k = 1 if kind == "an" else 2
    x = torch.zeros((k, Pf.H, Pf.W), dtype=Pf.dt, device=dev)
    ct = Pg.warm_c().to(Pf.dt)
    yx = torch.zeros((3, Pf.H, Pf.W - 1), dtype=Pf.dt, device=dev)
    yy = torch.zeros((3, Pf.H - 1, Pf.W), dtype=Pf.dt, device=dev)
    y2 = torch.zeros((Pf.N, 3), dtype=Pf.dt, device=dev)
    if kind == "an":
        data, pad1, crop1 = PD.padded_data(Pf, tau, sigma, lo, hi)
        f = PD.compiled_step()
        pad = lambda x, ct, yx, yy, y2: (lambda r: (r[0][None],) + r[1:])(pad1(x[0], ct, yx, yy, y2))
        crop = lambda x, ct, yx, yy, y2: (lambda r: (r[0][None],) + r[1:])(crop1(x[0], ct, yx, yy, y2))
        step = lambda st: (lambda r: (r[0][None],) + r[1:])(f(st[0][0], *st[1:], *data))
    else:
        data, pad, crop = padded_bg(Pf, tau, sigma, lo, hi)
        f = compiled_bg()
        step = lambda st: f(*st, *data)
    st = pad(x, ct, yx, yy, y2)
    tc = time.time()
    step(tuple(t.clone() for t in st))
    torch.cuda.synchronize()
    compile_s = time.time() - tc
    d64 = lambda t: t.to(torch.float64)

    def gap_of(st):
        xc, ctc, yxc, yyc, y2c = crop(*st)
        if kind == "an":
            return Pg.gap_tight(d64(xc[0]), d64(ctc), d64(yxc), d64(yyc), d64(y2c))
        y3 = torch.zeros((3, Pg.H, Pg.W), dtype=torch.float64, device=dev)
        return Pg.gap_tight(d64(xc), d64(ctc), d64(yxc), d64(yyc), d64(y2c), y3)

    off = OffsetSolver(Pp64, regions_full) if alt_every else None
    offsets = []
    t0 = time.time()
    it, G, hist = 0, None, []
    while it < cap:
        st = step(st)
        it += 1
        if alt_every and it % alt_every == 0 and it < cap:
            xc, ctc, yxc, yyc, y2c = crop(*st)
            c = d64(ctc) * Pg.isq[:, None] if kind == "an" else Pg.c_from_ct(d64(ctc))
            x_new, c_new, rec = off.solve(d64(xc), c)
            rec["it"] = it
            offsets.append(rec)
            st = pad(x_new.to(Pf.dt), (c_new * torch.sqrt(Pg.Nr)[:, None]).to(Pf.dt), yxc, yyc, y2c)
        if snap is not None and it in SNAPS:
            xc, ctc, *_ = crop(*st)
            snap(it, d64(xc), d64(ctc) * Pg.isq[:, None])
        if it % check_every == 0 or it == cap:
            G = gap_of(st)
            G.update(it=it, seconds=time.time() - t0)
            hist.append(dict(it=it, rel=G["rel"], NP=G["NP"]))
            if G["rel"] <= tol:
                break
    torch.cuda.synchronize()
    xc, ctc, *_ = crop(*st)
    x64, ct64 = d64(xc), d64(ctc)
    return dict(x=x64, ct=ct64, it=it, seconds=time.time() - t0, compile_seconds=compile_s, gap=G, hist=hist,
                converged=bool(G is not None and G["rel"] <= tol), offsets=offsets, tau=tau, sigma=sigma)
