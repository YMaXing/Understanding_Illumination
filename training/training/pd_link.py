"""Soft linking in the solver (soft-link session, 2026-12-13, amended the same day; code and CPU tests only, nothing
adopted).

Arm d's first-derivative model (pd_param.ParamProblem, kind "an_bg"; pd_fast.solve's an_bg path) plus one link term on
the material anchors c_g (one row per label of the region map with ≥ 1 eligible pixel; c = c̃/√N_g). The groups stay
those of the region map; links only act on their anchors. Two forms (owner's amendment):

  symmetric:  λ_link · Σ_{(g,h)} w_gh · ρ_ε(c_g − c_h)
  lift-only:  λ_link · Σ_{(g,h)} [ w_g · ρ⁺_ε(ĉ_h − m − c_g) + w_h · ρ⁺_ε(ĉ_g − m − c_h) ]

ρ_ε(v) = √(‖v‖² + ε²) − ε (the smoothness term's joint 3-channel Charbonnier, ε = loss.EPS = 1e-3);
ρ⁺_ε(v) = ρ_ε(max(v, 0)) (componentwise positive part: zero when no channel is short of its target; convex).
ĉ are fixed targets (each group's anchor from arm d's solve on the same base regions), m the margin (0.1). A group can
only be lifted toward a partner's first-pass anchor less m, never pulled down by it.
Degree scaling (both forms): deg_g = the number of kept pairs on g; lift-only w_g = 1/deg_g (so the lift terms on one
group sum to at most λ_link in force), symmetric w_gh = 1/max(deg_g, deg_h) (the total pull on any group is ≤ λ_link).
Pairs naming a label with no eligible pixel have no anchor and are dropped (`dropped`), before degrees are counted.
Original units as ParamProblem.objective (every term divided by N, the eligible pixel count): the solver works on N·P
and each term carries α = N·λ_link·w.

Condat–Vũ as pd_fast, plus one dual block y₄ (3, T):
  symmetric: K₄ c̃ = c_g − c_h per pair (T = pairs), h₄ = α ρ_ε, conjugate prox = pd_solver._prox_charb_conj's, written exactly 0 at α = 0;
  lift-only: K₄ c̃ = c_g per directed term (T = 2·pairs), h₄(z) = α ρ⁺_ε(t − z) with t = ĉ_src − m;
             prox_{σh₄*}(v) = v − σ(t − prox_{(α/σ)ρ⁺}(t − v/σ)), and prox of ρ⁺ = the radial Charbonnier prox on the
             positive components (non-positive ones unchanged); dom h₄* = {y ≤ 0, ‖y‖ ≤ α}.
‖K₄‖² = λ_max(K₄ᵀK₄) on c̃ (exact, dense R × R), added to ParamProblem's bound only when λ_link > 0. At λ_link = 0 every
α is 0, y₄ stays 0 and the bound is ParamProblem's: the iterates are bit-equal to pd_fast.solve's (tests).
Lift-only gauge pin (λ_link > 0): the model has a near-free global offset (a uniform shift of b moves log L by a
constant grey vector and every anchor with it, leaving S and M unchanged; a uniform shift of a does so up to the
variation of n; only η E pays). Fixed targets ĉ can then be met by brightening R everywhere (seen on the test crop: every
anchor, linked or not, rose by ≈ 0.75 along n). So the image means of a and b are held at the first-pass solve's (the
solve the targets come from): the projection x_k ← x_k + (pin_k − mean x_k), exact and cheap; the certificate's x-term
is then the minimum over {Σ_p d_p = 0} ∩ box per coefficient (bisection on its multiplier). Not applied at λ_link = 0.
Lift-only anchor floor (option `floor`, registered for the lift-only settings): c_g ≥ ĉ_g per channel, a box on c̃.
With the pin alone the compensation for a lift lands unevenly (on the crop an unlinked group fell by 0.149).

"Never brighter than lit" (owner, 2026-12-13; soft, replacing a hard cap): λ_lit · (1/N) Σ_p Σ_c ρ⁺(log L_c − u_c),
u = ℓ_lit + m, ρ⁺(v) = √(max(v, 0)² + ε²) − ε per pixel and channel (scalar hinge; exactly 0 below). In N·P units each
pixel-channel carries λ_lit, the material term's per-pixel pinball scale (λ_m = 1; q = 0.95 resists lowering L where
the residual sits at or above its anchor). Dual block y₅ (3, H, W) on K₅x = log L = a·n + b·g (per pixel, the basis
map), h₅(z) = λ_lit Σ ρ⁺(z − u); prox_{σ₅h₅*}(v) = σ₅·δ, δ = a⁺(1 − scale), a = v/σ₅ − u (exactly 0 where inactive).
Its dual step σ₅ = 0.005·(L_f/2 + ‖K‖²σ)/‖B‖² (a block-diagonal dual preconditioner inside Condat–Vũ's 1 % safety
margin), so τ and σ are unchanged and an inactive hinge leaves every iterate bit-equal. Gauge: like fixed lift targets,
an absolute level is escaped by the global offset (L lowered everywhere), so λ_lit > 0 needs the x pin (pin_x, the
first-pass means of a and b, the run ℓ_lit comes from).
Certificate: pd_param.gap_tight plus h₄'s Fenchel–Young term; the y₂ repair moves each region's sum to −ℓ_g (ℓ the net
link dual on g), which is ParamProblem's repair at ℓ = 0; lift-only duals are projected onto y ≤ 0 for the certificate.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from . import pd_fast as PF
from . import pd_param as PP
from .pd_solver import BOX, EPS, R_PAD, _prox_charb_conj

PAIR_PAD = 8192                                                 # link terms padded to a multiple of this
FORMS = ("sym", "lift")
MARGIN = 0.1
BOUND_TOL = 1e-6                                                # relative; float32 c̃ (≈ c·√N_g, up to ~1e3) rounds at ~6e-5


def clique_pairs(labels, groups):
    """Every pair (a < b) of labels sharing a group: the registered link-list rule (reflection-sizing b34cfd0, item 2)."""
    labels, groups = np.asarray(labels, np.int64), np.asarray(groups, np.int64)
    out = []
    for g in np.unique(groups):
        m = np.sort(labels[groups == g])
        if len(m) > 1:
            i, j = np.triu_indices(len(m), 1)
            out.append(np.stack([m[i], m[j]], 1))
    return np.concatenate(out) if out else np.zeros((0, 2), np.int64)


def _charb_scale(r0, kap, iters=12):
    """r/r0 for the prox of κ ρ_ε at radius r0 (r + κ r/√(r² + ε²) = r0): the Newton solve of _prox_charb_conj."""
    t = kap
    r = torch.maximum(r0 - t, r0 / (1 + t / EPS))
    for _ in range(iters):
        s = torch.sqrt(r * r + EPS ** 2)
        phi = r - r0 + t * r / s
        dphi = 1 + t * EPS ** 2 / s ** 3
        r = torch.minimum(torch.maximum(r - phi / dphi, r), r0)
    return torch.where(r0 > 0, r / r0.clamp_min(1e-30), torch.ones_like(r0))


def _prox_sym_conj(v, al, sigma):
    """prox_{σ h*} for h = α ρ_ε (radial): pd_solver._prox_charb_conj written as v·(1 − scale), so that it is exactly 0
    at α = 0 (_prox_charb_conj's v − σ(v/σ)·1 leaves rounding there)."""
    sc = _charb_scale(torch.sqrt((v / sigma).pow(2).sum(0)), al / sigma)
    return v * (1 - sc)[None]


def _prox_lift_conj(v, tgt, al, sigma):
    """prox_{σ h*} for h(z) = α ρ⁺_ε(t − z), columnwise: v, tgt (C, T), al (T,).
    Moreau: y = v − σ z, z = t − u, u = prox_{(α/σ)ρ⁺}(a) with a = t − v/σ; u = a − δ, δ = a⁺·(1 − scale) (the radial
    shrink of the positive part; non-positive components unchanged), so y = −σ δ exactly (0 at α = 0, ≤ 0 always)."""
    ap = torch.clamp(tgt - v / sigma, min=0)
    sc = _charb_scale(torch.sqrt(ap.pow(2).sum(0)), al / sigma)
    return -sigma * (ap * (1 - sc)[None])


class LinkProblem(PP.ParamProblem):
    """ParamProblem (kind an_bg) plus pairs (P, 2) of region-map labels, λ_link ≥ 0 and the form. Lift-only needs c_hat
    (R, 3): the targets' anchors, in the order of this problem's labels (self.uniq). Optional: the lit penalty (lit_u
    (3,) = ℓ_lit + m, lam_lit), the x pin (pin_x (2,)), the lift floor."""

    def __init__(self, log_I, n, w, regions, eligible, q, lam, delta, eta, pairs, lam_link, form="sym", c_hat=None,
                 margin=MARGIN, degree_scale=True, pin_x=None, floor=False, ceiling=False, lit_u=None, lam_lit=0.0, kind="an_bg", device="cpu",
                 dtype=torch.float64):
        if kind != "an_bg":
            raise ValueError("soft linking is implemented for arm d's model (an_bg) only")
        if form not in FORMS:
            raise ValueError(f"form must be one of {FORMS}")
        if lam_link < 0 or lam_lit < 0:
            raise ValueError("lam_link and lam_lit must be ≥ 0")
        super().__init__(log_I, n, w, regions, eligible, q, lam, delta, eta, kind=kind, device=device, dtype=dtype)
        self.form, self.lam_link, self.margin, self.degree_scale = form, float(lam_link), float(margin), bool(degree_scale)
        dev = self.n.device
        u = self.uniq.cpu().numpy()
        pr = np.sort(np.asarray(pairs, np.int64).reshape(-1, 2), 1)
        pr = pr[pr[:, 0] != pr[:, 1]]
        pr = np.unique(pr, axis=0) if len(pr) else pr
        ok = np.isin(pr[:, 0], u) & np.isin(pr[:, 1], u)
        self.n_pairs_in, self.dropped = int(len(pr)), int((~ok).sum())
        pr = pr[ok]
        self.pairs = pr
        self.n_pairs = int(len(pr))
        a, b = np.searchsorted(u, pr[:, 0]), np.searchsorted(u, pr[:, 1])
        deg = np.bincount(np.concatenate([a, b]), minlength=self.R).astype(np.float64)
        self.deg = deg
        dg = deg if degree_scale else np.ones_like(deg)
        if form == "sym":
            gi, hj = a, b
            wt = 1.0 / np.maximum(dg[a], dg[b]) if len(a) else np.zeros(0)
        else:
            gi, hj = np.concatenate([a, b]), np.concatenate([b, a])          # receiver, source
            wt = 1.0 / dg[gi] if len(gi) else np.zeros(0)
        self.gi_np, self.hj_np, self.w_np = gi, hj, wt
        self.T = int(len(gi))
        self.gi = torch.as_tensor(gi, dtype=torch.int64, device=dev)
        self.hj = torch.as_tensor(hj, dtype=torch.int64, device=dev)
        self.alpha = torch.as_tensor(self.N * self.lam_link * wt, dtype=dtype, device=dev)
        if form == "lift":
            if c_hat is None:
                raise ValueError("lift-only needs c_hat (R, 3)")
            ch = np.asarray(c_hat, np.float64)
            if ch.shape != (self.R, self.C):
                raise ValueError(f"c_hat {ch.shape} != ({self.R}, {self.C})")
            self.c_hat = torch.as_tensor(ch, dtype=dtype, device=dev)
            self.tgt = (self.c_hat[self.hj] - self.margin).T.contiguous()     # (3, T)
        else:
            self.c_hat = None if c_hat is None else torch.as_tensor(np.asarray(c_hat, np.float64), dtype=dtype, device=dev)
            self.tgt = torch.zeros((self.C, self.T), dtype=dtype, device=dev)
        self.lift_on = form == "lift" and self.lam_link > 0 and self.T > 0
        # the lit penalty
        self.lam_lit = float(lam_lit)
        self.lit_u = None if lit_u is None else torch.as_tensor(np.asarray(lit_u, np.float64).reshape(3), dtype=dtype, device=dev)
        self.lit_on = self.lit_u is not None and self.lam_lit > 0
        # the x pin: required when the lit penalty is active, and for lift-only unless the ceiling fixes the gauge; used
        # whenever given
        self.ceil = None
        if ceiling and self.lift_on:
            if not floor:
                raise ValueError("the ceiling is registered together with the floor")
            ch = self.c_hat.cpu().numpy().copy()                 # max(ĉ_g, max over g's kept partners ĉ_h), per channel
            cw = ch.copy()
            np.maximum.at(cw, self.gi_np, ch[self.hj_np])        # lift terms are directed both ways: every partner
            self.ceil = torch.as_tensor(cw, dtype=dtype, device=dev) * torch.sqrt(self.Nr)[:, None]   # in c̃ units
        if (self.lit_on or (self.lift_on and self.ceil is None)) and pin_x is None:
            raise ValueError("lift-only (λ_link > 0) and the lit penalty (λ_lit > 0) need pin_x (the first-pass means of a "
                             "and b): fixed absolute targets / levels are otherwise met by the near-free global offset")
        self.pin = None if pin_x is None else torch.as_tensor(np.asarray(pin_x, np.float64).reshape(2), dtype=dtype, device=dev)
        # the lift floor
        self.floor = (self.c_hat * torch.sqrt(self.Nr)[:, None]) if (floor and self.lift_on) else None
        self.normK4 = self.k4_norm2()
        self.normK2_base = self.normK2
        if self.lam_link > 0 and self.T:
            self.normK2 = self.normK2 + self.normK4

    def k4_norm2(self):
        """λ_max(K₄ᵀK₄) on c̃, float64 (dense R × R; R < R_PAD)."""
        if not self.T:
            return 0.0
        A = np.zeros((self.R, self.R))
        gi, hj = self.gi_np, self.hj_np
        np.add.at(A, (gi, gi), 1.0)
        if self.form == "sym":
            np.add.at(A, (hj, hj), 1.0)
            np.add.at(A, (gi, hj), -1.0)
            np.add.at(A, (hj, gi), -1.0)
        s = 1.0 / np.sqrt(self.Nr_long.cpu().numpy().astype(np.float64))
        return float(np.linalg.eigvalsh(s[:, None] * A * s[None]).max()) * (1 + 1e-12)

    def sigma_lit(self, tau, sigma):
        """The lit block's dual step: half of Condat–Vũ's 1 % margin, τ(L_f/2 + ‖K‖²σ + σ₅‖B‖²) ≤ 1 − 0.005."""
        return 0.005 * (self.L_f / 2 + self.normK2 * sigma) / self.b2_basis

    @property
    def b2_basis(self):
        return self.basis_norm2()

    # ---- the link block ----
    def K4(self, ct):
        c = ct * self.isq[:, None]
        if self.form == "sym":
            return (c[self.gi] - c[self.hj]).T                    # (3, T)
        return c[self.gi].T

    def net_link(self, y4):
        """ℓ (R, 3): the link duals summed on each region; K₄ᵀy₄ = ℓ/√N_g."""
        z = torch.zeros((self.R, self.C), dtype=y4.dtype, device=y4.device)
        z.index_add_(0, self.gi, y4.T)
        if self.form == "sym":
            z.index_add_(0, self.hj, -y4.T)
        return z

    def K4T(self, y4):
        return self.net_link(y4) * self.isq[:, None]

    def link_arg(self, ct):
        """The argument of ρ per term (3, T): c_g − c_h (symmetric) or max(t − c_g, 0) (lift-only)."""
        z = self.K4(ct)
        return z if self.form == "sym" else torch.clamp(self.tgt - z, min=0)

    def link_terms(self, ct):
        return torch.sqrt(self.link_arg(ct).pow(2).sum(0) + EPS ** 2) - EPS

    def link_pen(self, ct):
        """Σ w ρ over the terms (original units, before λ_link)."""
        return (torch.as_tensor(self.w_np, dtype=ct.dtype, device=ct.device) * self.link_terms(ct)).sum()

    # ---- the lit block ----
    def lit_terms(self, x):
        """ρ⁺(log L − u) per pixel and channel (exactly 0 where log L ≤ u)."""
        v = self.Lmap(x) - self.lit_u[:, None, None]
        return torch.where(v > 0, torch.sqrt(v * v + EPS ** 2) - EPS, torch.zeros_like(v))

    def lit_pen(self, x):
        """(1/N) Σ ρ⁺ (original units, before λ_lit)."""
        return self.lit_terms(x).sum() / self.N if self.lit_on else torch.zeros((), dtype=x.dtype, device=x.device)

    # ---- values ----
    def h_val(self, x, ct):
        h = super().h_val(x, ct) + (self.alpha * self.link_terms(ct)).sum()
        if self.lit_on:
            h = h + self.lam_lit * self.lit_terms(x).sum()
        return h

    def objective(self, x, ct):
        o = super().objective(x, ct)
        Lk, Lt = float(self.link_pen(ct)), float(self.lit_pen(x))
        NP = o["NP"] + self.N * self.lam_link * Lk + self.N * self.lam_lit * Lt
        o.update(NP=float(NP), total=float(NP) / self.N, Lk=Lk, lam_link=self.lam_link, form=self.form, Lit=Lt, lam_lit=self.lam_lit)
        return o

    def prox4(self, v, sigma):
        if self.form == "sym":
            return _prox_sym_conj(v, self.alpha, sigma)
        return _prox_lift_conj(v, self.tgt, self.alpha, sigma)

    # ---- the float64 reference iteration (unpadded; tests) ----
    def step(self, x, ct, yx, yy, y2, y3, y4, y5, tau, sigma, lo, hi, sig5=None):
        gx2, gc = self.K2T(y2)
        gc = gc + self.K4T(y4)
        gx = self.f_grad(x) + self.K1T(yx, yy) + gx2
        if self.lit_on:
            gx = gx + self.LT(y5)
        x_new = (x - tau * gx) * self.free_mask
        if self.pin is not None:
            x_new = x_new + (self.pin - x_new.mean((1, 2)))[:, None, None]
        ct_new = ct - tau * gc
        if self.floor is not None:
            ct_new = torch.maximum(ct_new, self.floor)
        if self.ceil is not None:
            ct_new = torch.minimum(ct_new, self.ceil)
        xb, cb = 2 * x_new - x, 2 * ct_new - ct
        zx, zy = self.K1(xb)
        yx = _prox_charb_conj(yx + sigma * zx, self.ax, sigma)
        yy = _prox_charb_conj(yy + sigma * zy, self.ay, sigma)
        y2 = torch.clamp(y2 + sigma * self.K2(xb, cb) - sigma * self.b, lo, hi)
        y4 = self.prox4(y4 + sigma * self.K4(cb), sigma)
        if self.lit_on:
            y5 = _prox_lit_conj(y5 + sig5 * self.Lmap(xb), self.lit_u[:, None, None], self.lam_lit, sig5)
        return x_new, ct_new, yx, yy, y2, y3, y4, y5

    # ---- certificate ----
    def repair_y2_to(self, y2, ell):
        """ParamProblem.repair_y2 with the target region sum −ℓ_g instead of 0 (identical at ℓ = 0)."""
        lo, hi = -self.lam * self.q, self.lam * (1 - self.q)
        s = torch.zeros((self.R, self.C), dtype=y2.dtype, device=y2.device).index_add_(0, self.lab, y2) + ell
        sp = s[self.lab]
        slack = torch.where(sp > 0, y2 - lo, hi - y2)
        tot = torch.zeros_like(s).index_add_(0, self.lab, slack)
        frac = torch.clamp(s.abs() / tot.clamp_min(1e-30), max=1.0)
        return y2 - torch.sign(sp) * slack * frac[self.lab]

    def repair_target(self, y2, ct, ell):
        """ℓ' for the y₂ repair (region sums moved to −ℓ'): ℓ; with the floor, a group at its floor may keep a downward
        excess (s_g + ℓ_g > 0: the floor's multiplier)."""
        if self.floor is None:
            return ell
        s = torch.zeros((self.R, self.C), dtype=y2.dtype, device=y2.device).index_add_(0, self.lab, y2) + ell
        at = ct <= self.floor + BOUND_TOL * (1 + self.floor.abs())     # float32 iterates: rounding of c̃ ≈ c·√N_g
        if self.ceil is None:
            return ell - torch.where(at, torch.clamp(s, min=0), torch.zeros_like(s))
        atc = ct >= self.ceil - BOUND_TOL * (1 + self.ceil.abs())  # at the ceiling: an upward excess (s + ℓ < 0) may stay
        keep = torch.where(at & atc, s,                         # floor = ceiling (a fixed anchor): any excess may stay
                           torch.where(at, torch.clamp(s, min=0), torch.where(atc, torch.clamp(s, max=0), torch.zeros_like(s))))
        return ell - keep

    def h4_star(self, y4):
        c1 = self.c1(y4, self.alpha)
        return c1 if self.form == "sym" else c1 + (y4 * self.tgt).sum()

    def gap_tight(self, x, ct, yx, yy, y2, y3=None, y4=None, y5=None):
        y4 = torch.zeros((self.C, self.T), dtype=x.dtype, device=x.device) if y4 is None else y4
        if self.form == "lift":
            y4 = torch.clamp(y4, max=0)                            # dom h₄* (rounding only)
        y2r = self.repair_y2_to(y2, self.repair_target(y2, ct, self.net_link(y4)))
        zx, zy = self.K1(x)
        v = self.K2(x, ct)
        fv, _ = self.f_val(x)
        hv = self.h_val(x, ct)
        inner = (zx * yx).sum() + (zy * yy).sum() + (v * y2r).sum() + (self.K4(ct) * y4).sum()
        gx2, gc = self.K2T(y2r)
        gc = gc + self.K4T(y4)
        gx = self.f_grad(x) + self.K1T(yx, yy) + gx2
        h4s = self.h4_star(y4)
        if self.lit_on:                                         # h₅*(y) = Σ u·y + λ ε (1 − √(1 − (y/λ)²)), 0 ≤ y ≤ λ
            y5 = torch.clamp(y5, 0.0, self.lam_lit)
            inner = inner + (self.Lmap(x) * y5).sum()
            gx = gx + self.LT(y5)
            r = (y5 / self.lam_lit).pow(2)
            h4s = h4s + (self.lit_u[:, None, None] * y5).sum() + (self.lam_lit * EPS * (1 - torch.sqrt((1 - r).clamp_min(0)))).sum()
        fy = float(hv + self.hstar_val(yx, yy, y2r) + h4s - inner)
        gx = gx * self.free_mask
        mu_ = self.ke

        def mins(g, z, A, m):
            lo, hi = -A - z, A - z
            if m > 0:
                d = torch.clamp(-g / m, lo, hi)
                return g * d + 0.5 * m * d * d
            return torch.minimum(g * lo, g * hi)

        if self.pin is not None:                                # min over {Σ_p d_p = 0 per coefficient} ∩ box
            mx = float(sum(min_sum_zero(gx[k], x[k], BOX, mu_) for k in range(2)))
        else:
            mx = float((mins(gx, x, BOX, mu_) * self.free_mask).sum())
        if self.floor is not None:                              # min over box ∩ {floor ≤ c̃ (≤ ceiling)}
            A = BOX * torch.sqrt(self.Nr)[:, None]
            lo_, hi_ = torch.maximum(-A - ct, self.floor - ct), A - ct
            if self.ceil is not None:
                hi_ = torch.minimum(hi_, self.ceil - ct)
            mc = float(torch.minimum(gc * lo_, gc * hi_).sum())
        else:
            mc = float(mins(gc, ct, BOX * torch.sqrt(self.Nr)[:, None], 0.0).sum())
        NP = float(fv + hv)
        G = fy - mx - mc
        return dict(G=G, rel=G / max(abs(NP), 1e-30), fenchel_young=fy, x_term=-mx, c_term=-mc, NP=NP)

    def link_stats(self, ct):
        """Diagnostics of a solution: anchor distances (symmetric) or remaining deficits (lift-only), and the anchor
        change against c_hat when given (groups lowered / lifted by more than 1e-3 in some channel)."""
        out = dict(form=self.form, n_pairs=self.n_pairs, dropped=self.dropped, n_terms=self.T, lam_link=self.lam_link)
        if not self.T:
            return out
        c = ct * self.isq[:, None]
        out["pen"] = float(self.link_pen(ct))
        a = torch.sqrt(self.link_arg(ct).pow(2).sum(0))
        key = "dist" if self.form == "sym" else "deficit"
        out |= {f"{key}_median": float(a.median()), f"{key}_max": float(a.max()), f"{key}_mean": float(a.mean()),
                f"{key}_le_1e-3": int((a <= 1e-3).sum())}
        if self.c_hat is not None:
            d = c - self.c_hat
            out |= dict(anchor_change_min=float(d.min()), anchor_change_max=float(d.max()),
                        n_lowered_1e3=int((d.min(1).values < -1e-3).sum()), n_lifted_1e3=int((d.max(1).values > 1e-3).sum()),
                        n_groups=self.R)
        return out

    def lit_stats(self, x):
        if not self.lit_on:
            return None
        v = self.Lmap(x) - self.lit_u[:, None, None]
        return dict(lam_lit=self.lam_lit, lit_u=self.lit_u.tolist(), pen=float(self.lit_pen(x)), max_excess=float(v.max()),
                    share_above=float((v > 1e-3).any(0).float().mean()), share_above_0p05=float((v > 0.05).any(0).float().mean()))


def _prox_lit_conj(v, u, al, sigma):
    """prox_{σ h*} for h(z) = α ρ⁺(z − u), elementwise (scalar hinge): y = σ·a⁺(1 − scale), a = v/σ − u (Moreau, as
    _prox_lift_conj with the sign of the argument flipped); exactly 0 where a ≤ 0 or α = 0."""
    ap = torch.clamp(v / sigma - u, min=0)
    return sigma * ap * (1 - _charb_scale(ap, al / sigma))


def min_sum_zero(g, x, box, m, iters=200):
    """min Σ_p g_p d_p + ½ m d_p² over Σ_p d_p = 0, |x_p + d_p| ≤ box (m > 0): d_p = clip(−(g_p + μ)/m) with μ found by
    bisection (Σ d is non-increasing in μ)."""
    g, x = g.reshape(-1), x.reshape(-1)
    lo, hi = -box - x, box - x
    a, b = float((-g - m * hi).min()), float((-g - m * lo).max())
    d_of = lambda mu: torch.minimum(torch.maximum(-(g + mu) / m, lo), hi)
    for _ in range(iters):
        mid = 0.5 * (a + b)
        if float(d_of(mid).sum()) > 0:
            a = mid
        else:
            b = mid
    d = d_of(0.5 * (a + b))
    return float((g * d + 0.5 * m * d * d).sum())


# ---- the padded an_bg step with the link and lit blocks ----
def _step_impl(x, ct, yx, yy, y2, y4, y5, n, g3, ne, ge, idx, lab, isq, b, ax, ay, wx, wy, sc, labk, pg, ph, alp, tgt, cmask, pinv, npx,
               cfl, litu, lital, sig5, lift, pin, flo, lit):
    """pd_fast._step_bg, operation for operation, plus: K₄ᵀy₄ in c̃'s gradient, the x pin, the floor, LT(y₅) in x's
    gradient (lit), and the y₄ / y₅ updates (after y₂)."""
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
    gc = torch.zeros((R_ * PF.PD.REP, C_), dtype=ct.dtype, device=ct.device).index_add_(0, labk, y2).view(R_, PF.PD.REP, C_).sum(1) * isq[:, None]
    gl = torch.zeros((R_, C_), dtype=ct.dtype, device=ct.device).index_add_(0, pg, y4.T)
    if not lift:
        gl = gl.index_add_(0, ph, -y4.T)
    gc = gc + gl * isq[:, None]
    zx, zy = D(Lmap(x))
    fg = kq * LT(DT(wx * zx, wy * zy)) + ke * x
    if lit:
        x_new = x - tau * (fg + LT(DT(yx, yy)) + ga + LT(y5))
    else:
        x_new = x - tau * (fg + LT(DT(yx, yy)) + ga)
    if pin:
        cm = cmask.to(x_new.dtype)
        x_new = x_new + (pinv - (x_new * cm).sum((1, 2)) / npx)[:, None, None] * cm
    ct_new = ct - tau * gc
    if flo:
        ct_new = torch.minimum(torch.maximum(ct_new, cfl[0]), cfl[1])
    xb, cb = 2 * x_new - x, 2 * ct_new - ct
    zx, zy = D(Lmap(xb))
    yx = PF.PD._prox_charb_conj(yx + sigma * zx, ax, sigma)
    yy = PF.PD._prox_charb_conj(yy + sigma * zy, ay, sigma)
    Lb3 = Lmap(xb)
    Lb = Lb3.reshape(3, -1)
    v = torch.cat([Lb, Lb.new_zeros(3, 1)], 1)[:, idx].T + (cb * isq[:, None])[lab]
    y2 = torch.minimum(torch.maximum(y2 + sigma * v - sigma * b, lo), hi)
    cs = cb * isq[:, None]
    if lift:
        y4 = _prox_lift_conj(y4 + sigma * cs[pg].T, tgt, alp, sigma)
    else:
        y4 = _prox_sym_conj(y4 + sigma * (cs[pg] - cs[ph]).T, alp, sigma)
    if lit:
        y5 = _prox_lit_conj(y5 + sig5 * Lb3, litu[:, None, None], lital, sig5)
    return x_new, ct_new, yx, yy, y2, y4, y5


def _make_step(lift, pin, flo, lit):
    def f(x, ct, yx, yy, y2, y4, y5, n, g3, ne, ge, idx, lab, isq, b, ax, ay, wx, wy, sc, labk, pg, ph, alp, tgt, cmask, pinv, npx,
          cfl, litu, lital, sig5):
        return _step_impl(x, ct, yx, yy, y2, y4, y5, n, g3, ne, ge, idx, lab, isq, b, ax, ay, wx, wy, sc, labk, pg, ph, alp, tgt,
                          cmask, pinv, npx, cfl, litu, lital, sig5, lift, pin, flo, lit)
    return f


_STEPS = {}
_COMPILED = {}


def step_fn(form, compile_step=True, pin=False, flo=False, lit=False):
    key = (form == "lift", bool(pin), bool(flo), bool(lit))
    if key not in _STEPS:
        _STEPS[key] = _make_step(*key)
    if not compile_step:
        return _STEPS[key]
    if key not in _COMPILED:
        _COMPILED[key] = torch.compile(_STEPS[key], fullgraph=True, dynamic=False)
    return _COMPILED[key]


def padded_links(P: LinkProblem, dtype):
    """Terms padded to a multiple of PAIR_PAD; padded terms point at the sink region (R_PAD − 1, isq 0) with α = 0 and
    target 0, so their duals stay 0 (both proxes return 0 at α = 0)."""
    Tp = max(PAIR_PAD, -(-P.T // PAIR_PAD) * PAIR_PAD)
    dev = P.n.device
    pg = torch.full((Tp,), R_PAD - 1, dtype=torch.int64, device=dev)
    ph = torch.full((Tp,), R_PAD - 1, dtype=torch.int64, device=dev)
    alp = torch.zeros(Tp, dtype=dtype, device=dev)
    tgt = torch.zeros((3, Tp), dtype=dtype, device=dev)
    pg[:P.T], ph[:P.T], alp[:P.T], tgt[:, :P.T] = P.gi, P.hj, P.alpha.to(dtype), P.tgt.to(dtype)
    pad4 = lambda y4: torch.nn.functional.pad(y4.to(dtype), (0, Tp - y4.shape[1]))
    crop4 = lambda y4: y4[:, :P.T]
    return (pg, ph, alp, tgt), pad4, crop4


def padded_extra(P: LinkProblem, n_padded, dtype, sig5):
    """The pin / floor / lit step data: the mask of real pixels (padding is never shifted; its x stays 0), the pin's
    means (2,), the real pixel count, the floor and ceiling (2, R_PAD, 3; ∓1e30 = none), u (3,), the per-pixel λ_lit map (0 on padding,
    so padded duals stay 0) and σ₅."""
    Hp, Wp = n_padded.shape[1:]
    dev = n_padded.device
    cmask = torch.zeros((Hp, Wp), dtype=torch.bool, device=dev)
    cmask[:P.H, :P.W] = True
    pinv = (P.pin if P.pin is not None else torch.zeros(2, device=dev)).to(dtype)
    npx = torch.tensor(float(P.H * P.W), dtype=dtype, device=dev)
    cfl = torch.stack([torch.full((R_PAD, 3), -1e30, dtype=dtype, device=dev), torch.full((R_PAD, 3), 1e30, dtype=dtype, device=dev)])
    if P.floor is not None:
        cfl[0, :P.R] = P.floor.to(dtype)
    if P.ceil is not None:
        cfl[1, :P.R] = P.ceil.to(dtype)
    litu = (P.lit_u if P.lit_u is not None else torch.zeros(3, device=dev)).to(dtype)
    lital = cmask.to(dtype) * (P.lam_lit if P.lit_on else 0.0)
    return cmask, pinv, npx, cfl, litu, lital, torch.tensor(float(sig5), dtype=dtype, device=dev)


def _sync(dev):
    if torch.device(dev).type == "cuda":
        torch.cuda.synchronize()


def solve(Pf: LinkProblem, Pg: LinkProblem, s=0.25, tol=PF.PD.TOL, cap=PF.PD.CAP, check_every=1000, snap=None,
          compile_step=True):
    """pd_fast.solve("an_bg", Pf, Pg, Pg, ..., alt_every=None) with the link / lit blocks: x = 0, c̃ = Pg's warm start,
    duals 0; gap (float64, Pg) every check_every; stop at tol or cap. snap(it, x64, c64) at pd_fast.SNAPS."""
    for k in ("form", "T", "lift_on", "lit_on"):
        if getattr(Pf, k) != getattr(Pg, k):
            raise ValueError(f"Pf and Pg differ in {k}")
    if (Pf.pin is None) != (Pg.pin is None) or (Pf.floor is None) != (Pg.floor is None) or (Pf.ceil is None) != (Pg.ceil is None):
        raise ValueError("Pf and Pg differ in the pin or the floor")
    sigma = s / math.sqrt(Pf.normK2)
    tau = 0.99 / (Pf.L_f / 2 + Pf.normK2 * sigma)
    sig5 = Pf.sigma_lit(tau, sigma)
    lo, hi = -Pf.lam * Pf.q, Pf.lam * (1 - Pf.q)
    dev = Pf.n.device
    x = torch.zeros((2, Pf.H, Pf.W), dtype=Pf.dt, device=dev)
    ct = Pg.warm_c().to(Pf.dt)
    yx = torch.zeros((3, Pf.H, Pf.W - 1), dtype=Pf.dt, device=dev)
    yy = torch.zeros((3, Pf.H - 1, Pf.W), dtype=Pf.dt, device=dev)
    y2 = torch.zeros((Pf.N, 3), dtype=Pf.dt, device=dev)
    y4 = torch.zeros((3, Pf.T), dtype=Pf.dt, device=dev)
    data, pad, crop = PF.padded_bg(Pf, tau, sigma, lo, hi)
    ldata, pad4, crop4 = padded_links(Pf, Pf.dt)
    edata = padded_extra(Pf, data[0], Pf.dt, sig5)
    Hp, Wp = data[0].shape[1:]
    y5 = torch.zeros((3, Hp, Wp), dtype=Pf.dt, device=dev)
    f = step_fn(Pf.form, compile_step, pin=Pf.pin is not None, flo=Pf.floor is not None, lit=Pf.lit_on)
    step = lambda st: f(*st, *data, *ldata, *edata)
    st = pad(x, ct, yx, yy, y2) + (pad4(y4), y5)
    tc = time.time()
    step(tuple(t.clone() for t in st))
    _sync(dev)
    compile_s = time.time() - tc
    d64 = lambda t: t.to(torch.float64)

    def cropall(st):
        return crop(*st[:5]) + (crop4(st[5]), st[6][:, :Pf.H, :Pf.W])

    def gap_of(st):
        xc, ctc, yxc, yyc, y2c, y4c, y5c = cropall(st)
        return Pg.gap_tight(d64(xc), d64(ctc), d64(yxc), d64(yyc), d64(y2c), None, d64(y4c), d64(y5c))

    t0 = time.time()
    it, G, hist = 0, None, []
    while it < cap:
        st = step(st)
        it += 1
        if snap is not None and it in PF.SNAPS:
            xc, ctc, *_ = cropall(st)
            snap(it, d64(xc), d64(ctc) * Pg.isq[:, None])
        if it % check_every == 0 or it == cap:
            G = gap_of(st)
            G.update(it=it, seconds=time.time() - t0)
            hist.append(dict(it=it, rel=G["rel"], NP=G["NP"]))
            if G["rel"] <= tol:
                break
    _sync(dev)
    xc, ctc, yxc, yyc, y2c, y4c, y5c = cropall(st)
    x64, ct64 = d64(xc), d64(ctc)
    return dict(x=x64, ct=ct64, y4=d64(y4c), it=it, seconds=time.time() - t0, compile_seconds=compile_s, gap=G, hist=hist,
                converged=bool(G is not None and G["rel"] <= tol), offsets=[], tau=tau, sigma=sigma, sigma_lit=sig5,
                link=Pg.link_stats(ct64) | dict(normK2=Pf.normK2, normK2_base=Pf.normK2_base, normK4=Pf.normK4),
                lit=Pg.lit_stats(x64))
