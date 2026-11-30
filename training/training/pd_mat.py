"""Phase 7f (METRICS.md "Phase 7f"): the three-layer material loss and its primal–dual solver.

Original units, log L = Bx (a·n, or a·n + b·g with g = (1, 1, 1)/√3), log R = ℓI − log L:
    P(x, c) = S + λ_c·C + λ_a·A + δ·Q + η·E
    S = Σ_links w ρ_ε(Δ log L) / Σw                      (unchanged smoothness; ρ_ε joint Charbonnier, ε 1e-3)
    C = Σ_s ω_s ρ_ε(m⁺_s − m⁻_s) / Σ_s ω_s               layer 1: m± = the mean log R over the 5×5 patch on each side
    A = Σ_k Σ_ch ρ_dz(ū_k,ch − c_r(k),ch) / K               layer 2: ū_k = the mean log R over block k (8×8 tile ∩ region core)
        ρ_dz(u) = q·max(u − ε_dz, 0) + (1 − q)·max(−u − ε_dz, 0)
    Q = Σ_links w ‖Δ log L‖² / Σw,  E = mean Σ_k x_k²     (the Phase 7c strict-convexity terms, δ 1e-4, η 1e-6)
c is one explicit anchor per region and channel (regions with ≥ 1 block), solved jointly with x; no stop-gradient.

Condat–Vũ on Nsc·P (Nsc = H·W): f = Nsc(δQ + ηE) through its gradient; h = links (Charbonnier) + continuity samples
(Charbonnier of dI − K_c x) + blocks (dead-zone pinball of bI − (A x + c)); every h is handled through its conjugate:
    links / samples: prox by Moreau from the radial Charbonnier prox (pd_solver._prox_charb_conj; for samples the shift dI);
    blocks: g*(y) = y·bI + ε_dz|y| on the box [−βq, β(1 − q)]: prox = clip(soft(v − σ bI, σ ε_dz), box).
Step sizes σ = s/√‖K‖², τ = 0.99 / (L_f/2 + ‖K‖² σ), ‖K‖² ≤ b²(8 + Schur(K_c)) + b²/min_block + 1.
Gap: the tight certificate (Fenchel–Young of every term, the box term on c after repairing the block duals so that each
region's sum vanishes, f's strong convexity on x). The same operator functions serve the float64 reference and the
padded, compiled float32 step.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from . import loss as LS
from . import param as PM
from .pd_solver import BOX, EPS, REP, _prox_charb_conj

PATCH = 5
OFFSET_PX = 4
BLOCK = 8
MIN_BLOCK_PX = 16


# ---- operators (free functions; tensors only) ----
def Lmap(x, n, g):
    return x[0][None] * n if x.shape[0] == 1 else x[0][None] * n + x[1][None] * g


def LT(u, n, g, k):
    return (u * n).sum(0)[None] if k == 1 else torch.stack([(u * n).sum(0), (u * g).sum(0)])


def D(l):
    return l[:, :, 1:] - l[:, :, :-1], l[:, 1:, :] - l[:, :-1, :]


def DT(zx, zy, like):
    gr = torch.zeros_like(like)
    gr[:, :, 1:] += zx
    gr[:, :, :-1] -= zx
    gr[:, 1:, :] += zy
    gr[:, :-1, :] -= zy
    return gr


SINKS = 1024                                                   # zero sink columns: padded entries spread over them (no atomic hot spot)


def flatz(l):
    """(3, H, W) -> (3, H·W + SINKS) with zero sink columns (index H·W and above)."""
    f = l.reshape(3, -1)
    return torch.cat([f, f.new_zeros(3, SINKS)], 1)


def Kc(Lf, ip, wp, im, wm):
    """Sample differences of patch means of log L: (S, 3)."""
    return ((Lf[:, ip] * wp[None]).sum(-1) - (Lf[:, im] * wm[None]).sum(-1)).T


def KcT(y, ip, wp, im, wm, npix):
    """Adjoint into (3, npix + SINKS)."""
    z = y.new_zeros(3, npix + SINKS)
    S = y.shape[0]
    for idx, wt, sgn in ((ip, wp, 1.0), (im, wm, -1.0)):
        v = (sgn * y.T[:, :, None] * wt[None]).reshape(3, -1)
        z.index_add_(1, idx.reshape(-1), v)
    return z


def Ka(Lf, bpix, bid, binv, K):
    """Block means of log L: (K, 3)."""
    v = Lf[:, bpix].T
    return v.new_zeros(K, 3).index_add_(0, bid, v) * binv[:, None]


def KaT(y, bpix, bid, binv, npix):
    z = y.new_zeros(3, npix + SINKS)
    z.index_copy_(1, bpix, (y * binv[:, None])[bid].T)
    return z


def _step(x, ct, yx, yy, yc, ya, n, g, ax, ay, wx, wy, ip, wp, im, wm, dI, alc, bpix, bid, binv, breg, isqb, bI, lo, hi, sc):
    """One Condat–Vũ iteration. sc = [kq, ke, tau, sigma, eps_dz]; lo, hi: per-block box bounds (K,) (0 on padding)."""
    return _step_impl(x, ct, yx, yy, yc, ya, n, g, ax, ay, wx, wy, ip, wp, im, wm, dI, alc, bpix, bid, binv, breg, isqb, bI, lo, hi, sc, False)


def _step_group(x, ct, yx, yy, yc, ya, n, g, ax, ay, wx, wy, ip, wp, im, wm, dI, alc, bpix, bid, binv, breg, isqb, bI, lo, hi, sc):
    """The same iteration with the Phase 7l group-anchor term: blocks = region cores, anchors = groups, the joint
    Charbonnier conjugate prox with weights lo (K,) (0 on padding); hi is unused."""
    return _step_impl(x, ct, yx, yy, yc, ya, n, g, ax, ay, wx, wy, ip, wp, im, wm, dI, alc, bpix, bid, binv, breg, isqb, bI, lo, hi, sc, True)


def _step_impl(x, ct, yx, yy, yc, ya, n, g, ax, ay, wx, wy, ip, wp, im, wm, dI, alc, bpix, bid, binv, breg, isqb, bI, lo, hi, sc, group):
    kq, ke, tau, sigma, edz = sc[0], sc[1], sc[2], sc[3], sc[4]
    k, H, W = x.shape
    npix = H * W
    K = bI.shape[0]
    R = ct.shape[0]
    zx, zy = D(Lmap(x, n, g))
    fg = kq * LT(DT(wx * zx, wy * zy, n), n, g, k) + ke * x
    u = DT(yx, yy, n) + (KcT(yc, ip, wp, im, wm, npix) + KaT(ya, bpix, bid, binv, npix))[:, :npix].reshape(3, H, W)
    x_new = x - tau * (fg + LT(u, n, g, k))
    gc = ct.new_zeros(R, 3).index_add_(0, breg, ya) * isqb[:, None]
    ct_new = ct - tau * gc
    xb, cb = 2 * x_new - x, 2 * ct_new - ct
    Lb = Lmap(xb, n, g)
    zx, zy = D(Lb)
    yx = _prox_charb_conj(yx + sigma * zx, ax, sigma)
    yy = _prox_charb_conj(yy + sigma * zy, ay, sigma)
    Lf = flatz(Lb)
    yc = _prox_charb_conj((yc + sigma * (Kc(Lf, ip, wp, im, wm) - dI)).T, alc, sigma).T
    va = ya + sigma * (Ka(Lf, bpix, bid, binv, K) + (cb * isqb[:, None])[breg] - bI)
    if group:
        ya = _prox_charb_conj(va.T, lo, sigma).T
    else:
        va = torch.sign(va) * torch.clamp(va.abs() - sigma * edz, min=0)
        ya = torch.minimum(torch.maximum(va, lo[:, None]), hi[:, None])
    return x_new, ct_new, yx, yy, yc, ya


# ---- the problem ----
class MatProblem:
    """log_I, n: (3, H, W); w (H, W); eligible (H, W) bool; regions (H, W) int; samples: dict cy, cx, ny, nx (normal,
    unit, pointing to the "+" side), omega (≥ 0); lam_c, lam_a, eps_dz, q; kind "an" or "an_bg"."""

    def __init__(self, log_I, n, w, eligible, regions, samples, lam_c, lam_a, eps_dz=0.3, q=0.95, delta=1e-4, eta=1e-6,
                 kind="an_bg", device="cuda", dtype=torch.float64, anchor="pinball", group_of=None):
        """anchor "pinball" (Phase 7f layer 2) or "group" (Phase 7l D2: one block per region core, anchors per group,
        weight ω_r = n_r / Σ n, joint Charbonnier; lam_a = λ_g; group_of[region id] = group id)."""
        if anchor not in ("pinball", "group") or (anchor == "group" and group_of is None):
            raise ValueError("anchor must be 'pinball' or 'group' (group needs group_of)")
        self.anchor = anchor
        self.dt, self.dev = dtype, device
        t = lambda a, dt=dtype: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=device)
        self.k = 1 if kind == "an" else 2
        self.kind = kind
        self.lam_c, self.lam_a, self.eps_dz, self.q, self.delta, self.eta = float(lam_c), float(lam_a), float(eps_dz), float(q), float(delta), float(eta)
        self.n = t(n)
        self.C, self.H, self.W = self.n.shape
        self.g = PM.g_like(self.n).contiguous()
        self.npix = self.H * self.W
        self.Nsc = float(self.npix)
        lI = t(log_I)
        w = t(w)
        self.wx = torch.minimum(w[:, 1:], w[:, :-1])
        self.wy = torch.minimum(w[1:, :], w[:-1, :])
        self.Wsum = float(max((self.wx.sum() + self.wy.sum()).item(), 1.0))
        self.ax = self.Nsc * self.wx / self.Wsum
        self.ay = self.Nsc * self.wy / self.Wsum
        self.kq = 2.0 * self.Nsc * self.delta / self.Wsum
        self.ke = 2.0 * self.Nsc * self.eta / self.npix
        # layer 1: per-sample pixel sets (Phase 7g strips) given directly, or the Phase 7f ±4 px 5×5 patches
        om = np.asarray(samples["omega"], float)
        keep = om > 0
        om = om[keep]
        self.S = len(om)
        self.omega_sum = float(om.sum())
        if "ip" in samples:
            ipl = [np.asarray(samples["ip"])[keep], np.asarray(samples["im"])[keep]]
            wpl = [np.asarray(samples["wp"])[keep], np.asarray(samples["wm"])[keep]]
        else:
            cy, cx = np.asarray(samples["cy"], float)[keep], np.asarray(samples["cx"], float)[keep]
            ny, nx = np.asarray(samples["ny"], float)[keep], np.asarray(samples["nx"], float)[keep]
            ipl, wpl = [], []
            for sgn in (1.0, -1.0):
                py = np.rint(cy + sgn * OFFSET_PX * ny).astype(int)
                px = np.rint(cx + sgn * OFFSET_PX * nx).astype(int)
                d = np.arange(PATCH) - PATCH // 2
                yy_ = py[:, None, None] + d[None, :, None]
                xx_ = px[:, None, None] + d[None, None, :]
                ok = (yy_ >= 0) & (yy_ < self.H) & (xx_ >= 0) & (xx_ < self.W)
                idx = np.where(ok, yy_ * self.W + xx_, self.npix).reshape(len(om), PATCH * PATCH)
                cnt = np.maximum(ok.reshape(len(om), PATCH * PATCH).sum(1), 1)
                wt = ok.reshape(len(om), PATCH * PATCH) / cnt[:, None]
                ipl.append(idx)
                wpl.append(wt)
        self.ip, self.im = t(ipl[0], torch.int64), t(ipl[1], torch.int64)
        self.wp, self.wm = t(wpl[0]), t(wpl[1])
        lIf = flatz(lI)
        self.dI = Kc(lIf, self.ip, self.wp, self.im, self.wm)
        self.alc = t(self.Nsc * self.lam_c * om / max(self.omega_sum, 1e-30)) if self.S else t(np.zeros(0))
        # layer 2: blocks (8×8 tile ∩ region, eligible pixels, ≥ MIN_BLOCK_PX)
        el = np.asarray(eligible, bool)
        reg = np.asarray(regions)
        ty, tx = np.meshgrid(np.arange(self.H) // BLOCK, np.arange(self.W) // BLOCK, indexing="ij")
        tile = ty * ((self.W + BLOCK - 1) // BLOCK) + tx
        pix = np.flatnonzero(el.ravel())
        if anchor == "group":                                  # one block per region core (all its eligible pixels)
            key = reg.ravel()[pix].astype(np.int64)
            min_px = 1
        else:
            key = tile.ravel()[pix].astype(np.int64) * (int(reg.max()) + 1) + reg.ravel()[pix]
            min_px = MIN_BLOCK_PX
        uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        good = cnt[inv] >= min_px
        pix, inv = pix[good], inv[good]
        uk2, bid = np.unique(inv, return_inverse=True)
        self.K = len(uk2)
        breg_lab = reg.ravel()[pix]
        blab = np.zeros(self.K, np.int64)
        blab[bid] = breg_lab
        self.block_region = blab.copy()
        if anchor == "group":
            blab = np.asarray(group_of, np.int64)[blab]
        self.ureg, breg = np.unique(blab, return_inverse=True)
        self.R = len(self.ureg)
        self.bpix, self.bid = t(pix, torch.int64), t(bid, torch.int64)
        self.bcnt = t(np.bincount(bid, minlength=self.K))
        self.binv = 1.0 / self.bcnt
        self.breg = t(breg, torch.int64)
        self.nbr = t(np.bincount(breg, minlength=self.R))
        self.isqb = 1.0 / torch.sqrt(self.nbr)
        self.bI = Ka(lIf, self.bpix, self.bid, self.binv, self.K)
        if anchor == "group":
            self.omega_r = self.bcnt / self.bcnt.sum().clamp_min(1)          # ω_r = n_r / Σ n
            self.lo = self.Nsc * self.lam_a * self.omega_r                   # the Charbonnier weights (carried in lo)
            self.hi = torch.zeros((self.K,), dtype=dtype, device=device)
            self.beta = 0.0
        else:
            self.beta = self.Nsc * self.lam_a / max(self.K, 1)
            self.lo = torch.full((self.K,), -self.beta * self.q, dtype=dtype, device=device)
            self.hi = torch.full((self.K,), self.beta * (1 - self.q), dtype=dtype, device=device)
        # norms
        nn2 = (self.n ** 2).sum(0)
        if self.k == 1:
            b2 = float(nn2.max())
        else:
            ng = (self.n * self.g).sum(0)
            b2 = float((0.5 * ((nn2 + 1) + torch.sqrt((nn2 - 1) ** 2 + 4 * ng ** 2))).max())
        self.b2 = b2
        schur = 0.0
        if self.S:
            rows = float((self.wp.abs().sum(1) + self.wm.abs().sum(1)).max())    # absolute weights: extrapolation weights can be < 0
            col = torch.zeros(self.npix + 1, dtype=dtype, device=device)
            col.index_add_(0, self.ip.reshape(-1), self.wp.abs().reshape(-1))
            col.index_add_(0, self.im.reshape(-1), self.wm.abs().reshape(-1))
            schur = rows * float(col[:self.npix].max())
        min_bc = float(self.bcnt.min()) if self.K else 1.0
        self.normK2 = b2 * (8.0 + schur) + (b2 / min(min_bc, MIN_BLOCK_PX) + 1.0 if self.K else 0.0)
        wmax = float(torch.maximum(self.wx.max(), self.wy.max()))
        self.L_f = self.kq * wmax * 8 * b2 + self.ke

    # ---- values ----
    def parts(self, x, ct):
        L = Lmap(x, self.n, self.g)
        zx, zy = D(L)
        r = lambda z: torch.sqrt(z.pow(2).sum(0) + EPS ** 2) - EPS
        S = float(((self.wx * r(zx)).sum() + (self.wy * r(zy)).sum()) / self.Wsum)
        Q = float(((self.wx * zx.pow(2).sum(0)).sum() + (self.wy * zy.pow(2).sum(0)).sum()) / self.Wsum)
        Lf = flatz(L)
        C = 0.0
        if self.S:
            d = self.dI - Kc(Lf, self.ip, self.wp, self.im, self.wm)
            om = self.alc / (self.Nsc * self.lam_c) if self.lam_c else self.alc
            C = float((om * (torch.sqrt(d.pow(2).sum(1) + EPS ** 2) - EPS)).sum())
        A = 0.0
        if self.K:
            u = self.bI - Ka(Lf, self.bpix, self.bid, self.binv, self.K) - (ct * self.isqb[:, None])[self.breg]
            if self.anchor == "group":
                A = float((self.omega_r * (torch.sqrt(u.pow(2).sum(1) + EPS ** 2) - EPS)).sum())
            else:
                A = float((self.q * torch.clamp(u - self.eps_dz, min=0) + (1 - self.q) * torch.clamp(-u - self.eps_dz, min=0)).sum() / self.K)
        E = float(x.pow(2).sum(0).mean())
        total = S + self.lam_c * C + self.lam_a * A + self.delta * Q + self.eta * E
        return dict(total=total, S=S, C=C, A=A, Q=Q, E=E)

    def warm_c(self):
        """c = the per-region, per-channel inverted-CDF q-quantile of the block means of ℓI; returned as c̃."""
        if not self.K:
            return torch.zeros((0, 3), dtype=self.dt, device=self.dev)
        if self.anchor == "group":                            # the ω-weighted mean of the region levels of ℓI
            wsum = torch.zeros(self.R, dtype=self.dt, device=self.dev).index_add_(0, self.breg, self.omega_r)
            c = torch.zeros((self.R, 3), dtype=self.dt, device=self.dev).index_add_(0, self.breg, self.bI * self.omega_r[:, None]) / wsum[:, None]
            return c * torch.sqrt(self.nbr)[:, None]
        c = LS.region_order_stat(self.bI, self.breg, self.R, self.q)
        return c * torch.sqrt(self.nbr)[:, None]

    def repair_ya(self, ya):
        s = torch.zeros((self.R, 3), dtype=ya.dtype, device=ya.device).index_add_(0, self.breg, ya)
        sp = s[self.breg]
        slack = torch.where(sp > 0, ya - self.lo[:, None], self.hi[:, None] - ya)
        tot = torch.zeros_like(s).index_add_(0, self.breg, slack)
        frac = torch.clamp(s.abs() / tot.clamp_min(1e-30), max=1.0)
        return ya - torch.sign(sp) * slack * frac[self.breg]

    def gap(self, x, ct, yx, yy, yc, ya):
        """The tight certificate on the box |x|, |c| ≤ 50 (c̃ half-width 50·sqrt(nb_r))."""
        ya = self.repair_ya(ya) if self.K and self.anchor == "pinball" else ya
        L = Lmap(x, self.n, self.g)
        zx, zy = D(L)
        Lf = flatz(L)

        def c1(y, al):
            s = torch.where(al > 0, y.pow(2).sum(0) / al.clamp_min(1e-30).pow(2), torch.zeros_like(al))
            return (al * EPS * (1 - torch.sqrt((1 - s).clamp_min(0)))).sum()
        r = lambda z: torch.sqrt(z.pow(2).sum(0) + EPS ** 2) - EPS
        fy = float((self.ax * r(zx)).sum() + (self.ay * r(zy)).sum() + c1(yx, self.ax) + c1(yy, self.ay) - (zx * yx).sum() - (zy * yy).sum())
        if self.S:
            zc = Kc(Lf, self.ip, self.wp, self.im, self.wm)
            d = self.dI - zc
            fy += float((self.alc * r(d.T)).sum() + (yc * self.dI).sum() + c1(yc.T, self.alc) - (zc * yc).sum())
        if self.K and self.anchor == "group":
            za = Ka(Lf, self.bpix, self.bid, self.binv, self.K) + (ct * self.isqb[:, None])[self.breg]
            u = self.bI - za
            fy += float((self.lo * r(u.T)).sum() + (ya * self.bI).sum() + c1(ya.T, self.lo) - (za * ya).sum())
        elif self.K:
            za = Ka(Lf, self.bpix, self.bid, self.binv, self.K) + (ct * self.isqb[:, None])[self.breg]
            u = self.bI - za
            h = (self.beta * (self.q * torch.clamp(u - self.eps_dz, min=0) + (1 - self.q) * torch.clamp(-u - self.eps_dz, min=0))).sum()
            fy += float(h + (ya * self.bI).sum() + self.eps_dz * ya.abs().sum() - (za * ya).sum())
        gx = self.kq * LT(DT(self.wx * zx, self.wy * zy, self.n), self.n, self.g, self.k) + self.ke * x
        u = DT(yx, yy, self.n) + (KcT(yc, self.ip, self.wp, self.im, self.wm, self.npix) + KaT(ya, self.bpix, self.bid, self.binv, self.npix))[:, :self.npix].reshape(3, self.H, self.W)
        gx = gx + LT(u, self.n, self.g, self.k)
        gc = (torch.zeros((self.R, 3), dtype=x.dtype, device=x.device).index_add_(0, self.breg, ya) * self.isqb[:, None]) if self.K else None

        def mins(gr, z, A, m):
            lo, hi = -A - z, A - z
            if m > 0:
                dd = torch.clamp(-gr / m, lo, hi)
                return gr * dd + 0.5 * m * dd * dd
            return torch.minimum(gr * lo, gr * hi)
        mx = float(mins(gx, x, BOX, self.ke).sum())
        mc = float(mins(gc, ct, BOX * torch.sqrt(self.nbr)[:, None], 0.0).sum()) if self.K else 0.0
        NP = self.Nsc * self.parts(x, ct)["total"]
        G = fy - mx - mc
        return dict(G=G, rel=G / max(abs(NP), 1e-30), NP=NP, fenchel_young=fy)

    def data(self):
        return (self.n, self.g, self.ax, self.ay, self.wx, self.wy, self.ip, self.wp, self.im, self.wm, self.dI, self.alc,
                self.bpix, self.bid, self.binv, self.breg, self.isqb, self.bI, self.lo, self.hi)

    def init(self):
        x = torch.zeros((self.k, self.H, self.W), dtype=self.dt, device=self.dev)
        return (x, self.warm_c(), torch.zeros((3, self.H, self.W - 1), dtype=self.dt, device=self.dev),
                torch.zeros((3, self.H - 1, self.W), dtype=self.dt, device=self.dev),
                torch.zeros((self.S, 3), dtype=self.dt, device=self.dev), torch.zeros((self.K, 3), dtype=self.dt, device=self.dev))

    def steps(self, s):
        sigma = s / math.sqrt(self.normK2)
        tau = 0.99 / (self.L_f / 2 + self.normK2 * sigma)
        return tau, sigma

    def sc(self, tau, sigma):
        return torch.tensor([self.kq, self.ke, tau, sigma, self.eps_dz], dtype=self.dt, device=self.dev)


# ---- padding to bucketed shapes for one compile per bucket ----
def _bucket(v, m):
    return max(m, -(-v // m) * m)


def padded(P: MatProblem, Pf_dtype=torch.float32, mult=64, sb=512, kb=8192, rb=512):
    """P's data in float32 padded to: H, W up to a multiple of 64; samples and blocks to multiples of 8192; regions to a
    multiple of 512. Padded samples and blocks point at the sink pixel with weight 0 and box [0, 0], so their duals stay
    0; padded regions have isqb = 0. Returns (data, sc_fn, pad, crop)."""
    dt, dev = Pf_dtype, P.dev
    H, W = P.H, P.W
    Hp, Wp = _bucket(H, mult), _bucket(W, mult)
    Sp, Kp, Rp, Bp = _bucket(P.S, sb), _bucket(P.K, kb), _bucket(P.R, rb), _bucket(int(P.bpix.numel()), 65536)
    npp = Hp * Wp
    f = lambda a: a.to(dt)
    pad2 = lambda a, h, w: torch.nn.functional.pad(f(a), (0, w - a.shape[-1], 0, h - a.shape[-2]))
    n, g = pad2(P.n, Hp, Wp), pad2(P.g, Hp, Wp)
    ax, ay, wx, wy = pad2(P.ax, Hp, Wp - 1), pad2(P.ay, Hp - 1, Wp), pad2(P.wx, Hp, Wp - 1), pad2(P.wy, Hp - 1, Wp)

    def remap(idx):
        y, x = idx // W, idx % W
        spread = npp + torch.arange(idx.numel(), device=idx.device).reshape(idx.shape) % SINKS
        return torch.where(idx >= P.npix, spread, y * Wp + x)

    def sinks(shape):
        return npp + torch.arange(int(np.prod(shape)), device=dev).reshape(shape) % SINKS
    M = int(P.ip.shape[1]) if P.ip.dim() == 2 else PATCH * PATCH
    ip = sinks((Sp, M)); ip[:P.S] = remap(P.ip)
    im = sinks((Sp, M)); im[:P.S] = remap(P.im)
    wp = torch.zeros((Sp, M), dtype=dt, device=dev); wp[:P.S] = f(P.wp)
    wm = torch.zeros_like(wp); wm[:P.S] = f(P.wm)
    dI = torch.zeros((Sp, 3), dtype=dt, device=dev); dI[:P.S] = f(P.dI)
    alc = torch.zeros(Sp, dtype=dt, device=dev); alc[:P.S] = f(P.alc)
    bpix = sinks((Bp,)); bpix[:P.bpix.numel()] = remap(P.bpix)
    bid = torch.full((Bp,), Kp - 1, dtype=torch.int64, device=dev); bid[:P.bid.numel()] = P.bid
    binv = torch.zeros(Kp, dtype=dt, device=dev); binv[:P.K] = f(P.binv)
    breg = torch.full((Kp,), Rp - 1, dtype=torch.int64, device=dev); breg[:P.K] = P.breg
    isqb = torch.zeros(Rp, dtype=dt, device=dev); isqb[:P.R] = f(P.isqb)
    bI = torch.zeros((Kp, 3), dtype=dt, device=dev); bI[:P.K] = f(P.bI)
    lo = torch.zeros(Kp, dtype=dt, device=dev); lo[:P.K] = f(P.lo)
    hi = torch.zeros(Kp, dtype=dt, device=dev); hi[:P.K] = f(P.hi)
    if P.K and Kp - 1 < P.K:
        raise ValueError("block padding needs a spare sink block")
    data = (n, g, ax, ay, wx, wy, ip, wp, im, wm, dI, alc, bpix, bid, binv, breg, isqb, bI, lo, hi)

    def pad(x, ct, yx, yy, yc, ya):
        xp = torch.zeros((P.k, Hp, Wp), dtype=dt, device=dev); xp[:, :H, :W] = f(x)
        cp = torch.zeros((Rp, 3), dtype=dt, device=dev); cp[:P.R] = f(ct)
        ycp = torch.zeros((Sp, 3), dtype=dt, device=dev); ycp[:P.S] = f(yc)
        yap = torch.zeros((Kp, 3), dtype=dt, device=dev); yap[:P.K] = f(ya)
        return xp, cp, pad2(yx, Hp, Wp - 1), pad2(yy, Hp - 1, Wp), ycp, yap

    def crop(x, ct, yx, yy, yc, ya):
        return x[:, :H, :W], ct[:P.R], yx[:, :H, :W - 1], yy[:, :H - 1, :W], yc[:P.S], ya[:P.K]
    return data, pad, crop


_COMPILED = None
_COMPILED_GROUP = None


def compiled_step(group=False):
    global _COMPILED, _COMPILED_GROUP
    import torch._dynamo
    torch._dynamo.config.recompile_limit = 1024                 # one static compile per padded shape; many shapes per sweep
    torch._dynamo.config.accumulated_recompile_limit = 4096
    if group:
        if _COMPILED_GROUP is None:
            _COMPILED_GROUP = torch.compile(_step_group, fullgraph=True, dynamic=False)
        return _COMPILED_GROUP
    if _COMPILED is None:
        _COMPILED = torch.compile(_step, fullgraph=True, dynamic=False)
    return _COMPILED


SNAPS = (10000, 20000, 30000)


def solve(P: MatProblem, s=0.25, tol=1e-3, cap=30000, check_every=1000, snap=None, fast=True):
    """From x = 0, c = the warm start, duals 0. fast: the padded compiled float32 step (else P's dtype, eager).
    snap(it, x64, c64) at SNAPS. Returns x, c (float64), the gap record, iterations, seconds."""
    tau, sigma = P.steps(s)
    st = P.init()
    d64 = lambda t: t.to(torch.float64)
    if fast:
        data, pad, crop = padded(P)
        sc = P.sc(tau, sigma).to(torch.float32)
        f = compiled_step(P.anchor == "group")
        st = pad(*st)
        tc = time.time()
        f(*[t.clone() for t in st], *data, sc)
        torch.cuda.synchronize()
        compile_s = time.time() - tc
        step = lambda st: f(*st, *data, sc)
    else:
        data, crop, sc = P.data(), (lambda *z: z), P.sc(tau, sigma)
        fe = _step_group if P.anchor == "group" else _step
        step = lambda st: fe(*st, *data, sc)
        compile_s = 0.0
    t0 = time.time()
    it, G, hist = 0, None, []
    while it < cap:
        st = step(st)
        it += 1
        if snap is not None and it in SNAPS:
            c = crop(*st)
            snap(it, d64(c[0]), d64(c[1]) * P.isqb[:, None] if P.K else d64(c[1]))
        if it % check_every == 0 or it == cap:
            c = crop(*st)
            G = P.gap(*[d64(t) for t in c])
            hist.append(dict(it=it, rel=G["rel"], NP=G["NP"]))
            if G["rel"] <= tol:
                break
    if P.dev == "cuda":
        torch.cuda.synchronize()
    c = crop(*st)
    x64, ct64 = d64(c[0]), d64(c[1])
    return dict(x=x64, ct=ct64, c=ct64 * P.isqb[:, None] if P.K else ct64, it=it, seconds=time.time() - t0, compile_seconds=compile_s,
                gap=G, hist=hist, converged=bool(G is not None and G["rel"] <= tol), tau=tau, sigma=sigma,
                parts=P.parts(x64, ct64))
