"""Three-layer prototype (branch three-layer; code and CPU tests only, nothing adopted): I = R·L + S.

    R  body reflectance, L illumination (log L = a·n + b·g, configuration 3 / arm d), S ≥ 0 reflection / gloss.

Model (per image; I linear, as the grader loads it: ℓI = log max(I, 1), so ε = 1 in I's own units):
  - log L and the smoothness term exactly as arm d: kind "an_bg", Charbonnier on 4-neighbour differences of log L with
    the bundle's weight w, plus δQ + ηE, solved by the existing padded Condat–Vũ step (pd_fast._step_bg).
  - S ≥ 0 per pixel and channel, colour free, non-zero only inside a mask M (zero elsewhere), with an L1 penalty
    λ_S Σ S.
  - M is a parameter: an int component map comp (H, W), 0 outside M (label_components). Automatic setting (default):
    the DMS46 per-pixel classes Glass, Metal, Mirror; 8-connected components of each class with ≥ 200 px; each grown
    by 2 px (pixels of no component take the largest component label within a 5×5 ellipse; a component's own pixels
    never change). User-assisted setting: the same rule on the owner's selected SAM 2.1 segments (one class each).
  - Material term: regions with ≥ 70 % of their pixels in one component are relabelled into one group per component
    (link_groups). Outside the groups, the material term is as now (q = 0.95, all eligible pixels).

Amendment 2 (owner, 2026-12-13; registered before re-testing):
  - Body anchor of a group: c_body = the median (per channel) of log R = ℓI′ − log L over the group's eligible pixels
    whose Σ_ch S is ≤ the group's 50th percentile ("≤": with S mostly zero the zero-S pixels are kept; with S = 0,
    every pixel). Used in the S step, and in the material term from round 2 on: the group's pixels in the material term
    are those same small-S pixels, with pinball quantile 0.5 (QParamProblem), so the group's level at the optimum is
    their median. Regions outside groups keep q = 0.95 and their solve level.
  - Round 1, two options (round1=):
      "A": the masked pixels (M) are left out of round 1's material term;
      "B": round 1's smoothness weight × 10 on links with both ends in M whose arm-d link weight min(w_p, w_q) is
           ≥ 0.5 (not relaxed); relaxed links unchanged; W = Σ w keeps arm d's value (stiffen_links);
      "none": round 1 as arm d (the registered model; with M empty every option is arm d exactly).
    Rounds ≥ 2 use arm d's weight and all eligible pixels (the groups restricted as above) under either option.

Algorithm (decompose), alternating, K rounds (default 4), S₀ = 0:
  round k: (1) given S_{k−1}, run the existing solver on I′ = max(I − S_{k−1}, 1) (round 1 per the option; rounds ≥ 2
           with the body-anchor groups), warm-started from round k − 1 (x, c by label with the groups' c_body, duals
           by pixel); cold in round 1, exactly as pd_fast.solve.
           (2) S_k = max(0, I − exp(c)·L − λ_S) inside M (per channel), 0 elsewhere; c = c_body in a group, else the
           region's solve level. The solve's own log R is the residual ℓI′ − log L (R·L ≡ I′), so the anchor stands
           for the model's body reflectance. Pixels with no anchor (no eligible pixel in their region or group): S = 0.
  stop after round k if ‖S_k − S_{k−1}‖₁ ≤ 1 % of ‖S_{k−1}‖₁ (both zero counts as no change), or at k = K.
Outputs: the last solve's L, R = I′ / L with the S it was solved on (so I = R·L + S wherever I − S ≥ 1), that S, and the
next update S_k (information), plus one record per round:
  - the solver's objective on I′ (total, S, M, Q, E; per eligible pixel), gap, iterations;
  - the S step's objective over M, ½ Σ (I − R̂L − S)² + λ_S Σ S (S_k minimises it exactly given R̂L);
  - J = total + λ_S Σ S / N (N eligible pixels), the per-round objective. The alternation is not a descent method on J
    (step 2 is a soft threshold, not a minimisation of J), so J is reported, never used to stop.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import loss as LS
from . import pd_fast as PF
from . import pd_param as PP
from . import pd_solver as PD

FLAG = {18: "Glass", 22: "Metal", 23: "Mirror"}     # DMS46 model label k → taxonomy name (reflection_sizing.DMS_SET)
MIN_COMP = 200
DILATE = 2
LINK_FRAC = 0.70
S_PCT = 50.0
K_ROUNDS = 4
STOP_REL = 0.01
EPS_I = 1.0                                          # the grader's floor: ℓI = log max(I, 1)
Q_BODY = 0.5                                         # amendment 2: the groups' body anchor is the median
STIFF = 10.0                                         # option B: × 10 inside M
W_RELAXED = 0.5                                      # option B: a link is relaxed when min(w_p, w_q) < 0.5
ROUND1 = ("none", "A", "B")
G3 = np.ones(3) / np.sqrt(3)


# ---------------------------------------------------------------- the mask M and the groups
def label_components(label, classes=tuple(FLAG), min_px=MIN_COMP, dilate=DILATE):
    """Component map (H, W) int32, 0 outside M: per class (label value), 8-connected components with ≥ min_px pixels,
    numbered 1..n in class order then component order; then each grown by `dilate` px into pixels of no component
    (largest label in a (2·dilate + 1)² ellipse wins ties). Two settings use it:
      automatic: label = the DMS46 per-pixel map, classes = FLAG (Glass, Metal, Mirror);
      user-assisted: label = the SAM 2.1 map (phase8i), classes = the owner's selected segment ids (the drawn mask is
      exactly their union), so each selected segment is its own surface and touching surfaces are never merged."""
    label = np.asarray(label)
    comp = np.zeros(label.shape, np.int32)
    nxt = 1
    for k in classes:
        n, cc, st, _ = cv2.connectedComponentsWithStats((label == k).astype(np.uint8), connectivity=8)
        for c in range(1, n):
            if st[c, cv2.CC_STAT_AREA] >= min_px:
                comp[cc == c] = nxt
                nxt += 1
    if dilate and nxt > 1:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1))
        grown = cv2.dilate(comp.astype(np.float32), ker).astype(np.int32)      # labels < 2^24: exact in float32
        comp = np.where(comp > 0, comp, grown)
    return comp


def link_groups(regions, comp, frac=LINK_FRAC):
    """Regions with ≥ frac of their pixels in one component are relabelled to one group label per component
    (regions.max() + component id); other regions keep their label. Returns (groups (H, W) int64, {region: component},
    {group label: component})."""
    regions = np.asarray(regions, np.int64)
    comp = np.asarray(comp)
    groups = regions.copy()
    if not (comp > 0).any():
        return groups, {}, {}
    labs, inv, area = np.unique(regions.ravel(), return_inverse=True, return_counts=True)
    off = int(labs.max()) + 1
    cf = comp.ravel().astype(np.int64)
    inside = cf > 0
    pair = inv[inside] * (int(cf.max()) + 1) + cf[inside]
    u, cnt = np.unique(pair, return_counts=True)
    ri, ci = u // (int(cf.max()) + 1), u % (int(cf.max()) + 1)
    assign = {}
    best = {}
    for r_, c_, n_ in zip(ri, ci, cnt):
        if n_ > best.get(r_, (0, 0))[0]:
            best[r_] = (n_, c_)
    lut = labs.copy()
    for r_, (n_, c_) in best.items():
        if n_ >= frac * area[r_]:
            assign[int(labs[r_])] = int(c_)
            lut[r_] = off + int(c_)
    groups = lut[inv].reshape(regions.shape)
    gcomp = {off + c: c for c in set(assign.values())}
    return groups, assign, gcomp


def group_eligible(eligible, groups, gcomp, S, pct=S_PCT):
    """The base eligibility, with each linked group restricted to its pixels whose Σ_ch S is ≤ the group's pct-th
    percentile of Σ_ch S (over the group's eligible pixels). Unlinked regions are unchanged."""
    el = np.asarray(eligible, bool).copy()
    if not gcomp or S is None:
        return el
    s = np.asarray(S, np.float64).sum(-1)
    for g in gcomp:
        m = el & (groups == g)
        if not m.any():
            continue
        thr = np.percentile(s[m], pct)
        el[m & (s > thr)] = False
    return el


def anchor_map(groups, uniq, c):
    """Per pixel, exp-free anchor log R̂ = c of its region / group (H, W, 3), and a mask of pixels that have one."""
    uniq = np.asarray(uniq, np.int64)
    g = np.asarray(groups, np.int64)
    pos = np.searchsorted(uniq, g)
    pos_c = np.clip(pos, 0, len(uniq) - 1)
    has = (pos < len(uniq)) & (uniq[pos_c] == g)
    A = np.asarray(c, np.float64)[pos_c]
    A[~has] = 0.0
    return A, has


def s_update(I, logL, logRhat, has, M, lam_S):
    """S = max(0, I − R̂·L − λ_S) per channel inside M where an anchor exists; 0 elsewhere. All (H, W, 3) but masks."""
    pred = np.exp(np.asarray(logRhat, np.float64) + np.asarray(logL, np.float64))
    S = np.maximum(0.0, np.asarray(I, np.float64) - pred - float(lam_S))
    S[~(np.asarray(M, bool) & np.asarray(has, bool))] = 0.0
    return S


def rel_change(S_new, S_old):
    a = float(np.abs(S_new - S_old).sum())
    b = float(np.abs(S_old).sum())
    if a == 0.0:
        return 0.0
    return a / b if b > 0 else math.inf


# ---------------------------------------------------------------- the solver round (pd_fast.solve's an_bg path, warm-startable)
def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


class QParamProblem(PP.ParamProblem):
    """PP.ParamProblem (kind an_bg) with a per-pixel pinball quantile: Q_BODY on the eligible pixels of body_labels (the
    groups), q elsewhere. Objective, warm start (region order statistic at each region's own q), dual box and the gap's
    dual repair follow; with no body label it is the parent exactly."""

    def __init__(self, *args, body_labels=(), q_body=Q_BODY, **kw):
        super().__init__(*args, **kw)
        bl = torch.as_tensor(sorted(int(v) for v in body_labels), dtype=self.uniq.dtype, device=self.uniq.device)
        self.isb = torch.isin(self.uniq, bl) if bl.numel() else torch.zeros_like(self.uniq, dtype=torch.bool)
        self.q_body = float(q_body)
        self.rq = torch.where(self.isb, torch.as_tensor(self.q_body, dtype=self.dt), torch.as_tensor(self.q, dtype=self.dt)).to(self.dt)
        self.qv = self.rq[self.lab][:, None]
        self.lo_v = -self.lam * self.qv
        self.hi_v = self.lam * (1 - self.qv)

    def pinball_sum(self, v):
        u = self.b - v
        return torch.where(u >= 0, self.qv * u, (self.qv - 1.0) * u).sum()

    def warm_c(self):
        c = LS.region_order_stat(self.b, self.lab, self.R, self.q)
        if bool(self.isb.any()):
            cb = LS.region_order_stat(self.b, self.lab, self.R, self.q_body)
            c = torch.where(self.isb[:, None], cb, c)
        return c * torch.sqrt(self.Nr)[:, None]

    def repair_y2(self, y2):
        lo, hi = self.lo_v, self.hi_v
        s_ = torch.zeros((self.R, self.C), dtype=y2.dtype, device=y2.device).index_add_(0, self.lab, y2)
        sp = s_[self.lab]
        slack = torch.where(sp > 0, y2 - lo, hi - y2)
        tot = torch.zeros_like(s_).index_add_(0, self.lab, slack)
        frac = torch.clamp(s_.abs() / tot.clamp_min(1e-30), max=1.0)
        return y2 - torch.sign(sp) * slack * frac[self.lab]


def stiffen_links(P, M, factor=STIFF, w_relaxed=W_RELAXED):
    """Option B, in place: links with both ends in M and link weight ≥ w_relaxed get weight × factor (Charbonnier α and
    the δQ weight); relaxed links unchanged; W (P.Wsum) keeps arm d's value, so links elsewhere keep their strength.
    Returns the number of links changed."""
    Mt = torch.as_tensor(np.asarray(M, bool), device=P.n.device)
    mx = Mt[:, 1:] & Mt[:, :-1] & (P.wx >= w_relaxed)
    my = Mt[1:, :] & Mt[:-1, :] & (P.wy >= w_relaxed)
    P.wx = torch.where(mx, P.wx * factor, P.wx)
    P.wy = torch.where(my, P.wy * factor, P.wy)
    P.ax = P.N * P.wx / P.Wsum
    P.ay = P.N * P.wy / P.Wsum
    wmax = float(torch.maximum(P.wx.max(), P.wy.max()).item()) if P.wx.numel() else 0.0
    b2 = P.basis_norm2()
    P.L_f = P.kq * wmax * 8 * b2 + P.ke * (1.0 if P.eta_on == "coef" else max(b2, 1.0))
    return int(mx.sum()) + int(my.sum())


def body_anchor(lIp, logL, eligible, groups, gcomp, S, pct=S_PCT):
    """{group label: c_body (3,)}: the per-channel median of ℓI′ − log L over the group's eligible pixels with
    Σ_ch S ≤ the group's pct-th percentile (all of them when S is None or zero). Groups with no eligible pixel: none."""
    lR = np.asarray(lIp, np.float64) - np.asarray(logL, np.float64)
    el = group_eligible(eligible, groups, gcomp, S, pct)
    out = {}
    for g in gcomp:
        m = el & (groups == g)
        if m.any():
            out[g] = np.median(lR[m], axis=0)
    return out


def _step_bg_q(x, ct, yx, yy, y2, n, g3, ne, ge, idx, lab, isq, b, ax, ay, wx, wy, sc, labk, lo_p, hi_p):
    """pd_fast._step_bg with a per-entry dual box: run with sc's box at ±inf, then clip y₂ to [lo_p, hi_p] (y₂ is the
    step's last update, so nothing else sees the difference). With constant bounds it equals _step_bg."""
    x, ct, yx, yy, y2 = PF._step_bg(x, ct, yx, yy, y2, n, g3, ne, ge, idx, lab, isq, b, ax, ay, wx, wy, sc, labk)
    return x, ct, yx, yy, torch.minimum(torch.maximum(y2, lo_p), hi_p)


_BGQ = None


def compiled_bg_q():
    global _BGQ
    if _BGQ is None:
        _BGQ = torch.compile(_step_bg_q, fullgraph=True, dynamic=False)
    return _BGQ


def solve_bg(Pf, Pg, s=0.25, tol=PD.TOL, cap=20000, check_every=1000, warm=None, compile_step=True):
    """pd_fast.solve("an_bg", Pf, Pg, Pg, ...) with alt_every=None and no snapshots, operation for operation, except that
    the start may be warm: warm = dict(x (2, H, W), uniq, c (R, 3), yx, yy, y2_full (H·W, 3)); c is mapped by label
    (labels not in warm keep Pg.warm_c()), y₂ by pixel (pixels not eligible before start at 0). warm=None: x = 0,
    ct = Pg.warm_c(), y = 0, exactly as pd_fast.solve. compile_step=False runs the step uncompiled (CPU). A
    QParamProblem with body labels runs _step_bg_q (per-pixel dual box); otherwise pd_fast._step_bg itself."""
    sigma = s / math.sqrt(Pf.normK2)
    tau = 0.99 / (Pf.L_f / 2 + Pf.normK2 * sigma)
    perpix = isinstance(Pf, QParamProblem) and bool(Pf.isb.any())
    lo, hi = (-math.inf, math.inf) if perpix else (-Pf.lam * Pf.q, Pf.lam * (1 - Pf.q))
    dev = Pf.n.device
    x = torch.zeros((2, Pf.H, Pf.W), dtype=Pf.dt, device=dev)
    ct = Pg.warm_c().to(Pf.dt)
    yx = torch.zeros((3, Pf.H, Pf.W - 1), dtype=Pf.dt, device=dev)
    yy = torch.zeros((3, Pf.H - 1, Pf.W), dtype=Pf.dt, device=dev)
    y2 = torch.zeros((Pf.N, 3), dtype=Pf.dt, device=dev)
    if warm is not None:
        x = torch.as_tensor(warm["x"], dtype=Pf.dt, device=dev).clone()
        yx = torch.as_tensor(warm["yx"], dtype=Pf.dt, device=dev).clone()
        yy = torch.as_tensor(warm["yy"], dtype=Pf.dt, device=dev).clone()
        y2 = torch.as_tensor(warm["y2_full"], dtype=Pf.dt, device=dev)[Pf.idx].clone()
        if perpix:
            y2 = torch.minimum(torch.maximum(y2, Pf.lo_v), Pf.hi_v)
        else:
            y2 = torch.clamp(y2, lo, hi)
        wu = np.asarray(warm["uniq"], np.int64)
        nu = Pg.uniq.cpu().numpy()
        pos = np.searchsorted(wu, nu)
        pos_c = np.clip(pos, 0, len(wu) - 1)
        hit = (pos < len(wu)) & (wu[pos_c] == nu)
        c0 = Pg.c_from_ct(Pg.warm_c()).cpu().numpy()
        c0[hit] = np.asarray(warm["c"], np.float64)[pos_c[hit]]
        ct = (torch.as_tensor(c0, dtype=torch.float64, device=dev) * torch.sqrt(Pg.Nr)[:, None]).to(Pf.dt)
    data, pad, crop = PF.padded_bg(Pf, tau, sigma, lo, hi)
    if perpix:
        Np = data[2].shape[0]
        lo_p = torch.zeros((Np, 1), dtype=Pf.dt, device=dev)
        hi_p = torch.zeros((Np, 1), dtype=Pf.dt, device=dev)
        lo_p[:Pf.N], hi_p[:Pf.N] = Pf.lo_v, Pf.hi_v
        data = data + (lo_p, hi_p)
        f = compiled_bg_q() if compile_step else _step_bg_q
    else:
        f = PF.compiled_bg() if compile_step else PF._step_bg
    step = lambda st: f(*st, *data)
    st = pad(x, ct, yx, yy, y2)
    tc = time.time()
    step(tuple(t.clone() for t in st))
    _sync(dev)
    compile_s = time.time() - tc
    d64 = lambda t: t.to(torch.float64)

    def gap_of(st):
        xc, ctc, yxc, yyc, y2c = crop(*st)
        y3 = torch.zeros((3, Pg.H, Pg.W), dtype=torch.float64, device=dev)
        return Pg.gap_tight(d64(xc), d64(ctc), d64(yxc), d64(yyc), d64(y2c), y3)

    t0 = time.time()
    it, G, hist = 0, None, []
    while it < cap:
        st = step(st)
        it += 1
        if it % check_every == 0 or it == cap:
            G = gap_of(st)
            G.update(it=it, seconds=time.time() - t0)
            hist.append(dict(it=it, rel=G["rel"], NP=G["NP"]))
            if G["rel"] <= tol:
                break
    _sync(dev)
    xc, ctc, yxc, yyc, y2c = crop(*st)
    return dict(x=d64(xc), ct=d64(ctc), yx=yxc, yy=yyc, y2=y2c, it=it, seconds=time.time() - t0, compile_seconds=compile_s,
                gap=G, hist=hist, converged=bool(G is not None and G["rel"] <= tol), tau=tau, sigma=sigma)


# ---------------------------------------------------------------- the alternation
def decompose(lI, n, w, regions, eligible, comp, lam_S, *, q, lam, delta, eta, round1="none", s=0.25, tol=PD.TOL, cap=20000,
              K=K_ROUNDS, stop_rel=STOP_REL, device="cpu", compile_step=None, check_every=1000, log=None):
    """lI, n: (H, W, 3); w (H, W); regions (H, W) int; eligible (H, W) bool; comp (H, W) int (0 = outside M);
    round1 in ROUND1. lam_S: one value → one result dict(log_R, log_L, S (the S of the last solve), S_next, log_R_hat,
    groups, rounds, ...). A sequence → {λ_S: result} plus "round1": round 1 (S = 0) does not depend on λ_S, so it is
    solved once and each λ_S branches from it."""
    if round1 not in ROUND1:
        raise ValueError(f"round1 {round1!r} not in {ROUND1}")
    dev = torch.device(device)
    compile_step = (dev.type == "cuda") if compile_step is None else compile_step
    lI = np.asarray(lI, np.float64)
    I = np.exp(lI)                                           # = max(I, 1) as loaded
    comp = np.asarray(comp)
    M = comp > 0
    eligible = np.asarray(eligible, bool)
    groups, assign, gcomp = link_groups(regions, comp)
    nT = np.asarray(n).transpose(2, 0, 1)
    n64 = np.asarray(n, np.float64)

    def solve_round(S, warm, first):
        lIp = np.log(np.maximum(I - S, EPS_I))
        if first:
            el = eligible & ~M if round1 == "A" else eligible.copy()
            body = ()
        else:
            el = group_eligible(eligible, groups, gcomp, S)
            body = tuple(gcomp)
        args = (lIp.transpose(2, 0, 1), nT, w, groups, el, q, lam, delta, eta)
        cls = (lambda *a_, **k_: QParamProblem(*a_, body_labels=body, **k_)) if body else PP.ParamProblem
        Pf = cls(*args, kind="an_bg", device=dev, dtype=torch.float32)
        Pg = cls(*args, kind="an_bg", device=dev)
        n_stiff = None
        if first and round1 == "B":
            n_stiff = stiffen_links(Pf, M)
            stiffen_links(Pg, M)
        r = solve_bg(Pf, Pg, s=s, tol=tol, cap=cap, check_every=check_every, warm=warm, compile_step=compile_step)
        ob = Pg.objective(r["x"], r["ct"])
        x64 = r["x"].cpu().numpy()
        logL = x64[0][..., None] * n64 + x64[1][..., None] * G3
        uniq = Pg.uniq.cpu().numpy()
        c = Pg.c_from_ct(r["ct"]).cpu().numpy()
        cb = body_anchor(lIp, logL, eligible, groups, gcomp, None if first else S)
        lab_all = np.array(sorted(set(uniq.tolist()) | set(cb)), np.int64)
        c_all = np.zeros((len(lab_all), 3))
        c_all[np.searchsorted(lab_all, uniq)] = c
        for g, v in cb.items():
            c_all[np.searchsorted(lab_all, g)] = v
        Rhat, has = anchor_map(groups, lab_all, c_all)
        y2f = torch.zeros((Pg.H * Pg.W, 3), dtype=r["y2"].dtype, device=dev)
        y2f[Pg.idx] = r["y2"]
        return dict(S=S, lIp=lIp, el=el, logL=logL, x64=x64, uniq=uniq, c=c, c_body={int(g): v.tolist() for g, v in cb.items()},
                    Rhat=Rhat, has=has, ob=ob, N=Pg.N, R=Pg.R, n_stiff=n_stiff, n_masked_out=int((eligible & M & ~el).sum()) if first else None,
                    solve={k_: r[k_] for k_ in ("it", "converged", "seconds", "compile_seconds")} | dict(gap_rel=r["gap"]["rel"]),
                    warm=dict(x=r["x"], uniq=lab_all, c=c_all, yx=r["yx"], yy=r["yy"], y2_full=y2f), was_warm=warm is not None)

    def finish(sr, k, lam_S):
        S = sr["S"]
        S_new = s_update(I, sr["logL"], sr["Rhat"], sr["has"], M, lam_S)
        ch = rel_change(S_new, S)
        resid = (I - np.exp(sr["Rhat"] + sr["logL"]) - S_new)[M & sr["has"]]
        ob = sr["ob"]
        rec = dict(round=k, warm=sr["was_warm"], **sr["solve"], N=sr["N"], R=sr["R"], round1=round1 if k == 1 else None,
                   n_links_stiffened=sr["n_stiff"], n_masked_px_left_out=sr["n_masked_out"],
                   solver=dict(total=ob["total"], S=ob["S"], M=ob["M"], Q=ob["Q"], E=ob["E"]), c_body=sr["c_body"],
                   S_l1_used=float(S.sum()), J=ob["total"] + float(lam_S) * float(S.sum()) / sr["N"],
                   S_step_objective=0.5 * float((resid ** 2).sum()) + float(lam_S) * float(S_new.sum()),
                   S_l1_next=float(S_new.sum()), S_px_next=int((S_new.sum(-1) > 0).sum()), S_rel_change=ch)
        out = dict(log_L=sr["logL"], log_R=sr["lIp"] - sr["logL"], S=S, S_next=S_new, log_R_hat=sr["Rhat"], has_anchor=sr["has"],
                   eligible=sr["el"], x=sr["x64"], c=sr["c"], uniq=sr["uniq"])
        return S_new, ch, rec, out

    def common(out, rounds, lam_S):
        out.update(groups=groups, assign=assign, group_comp=gcomp, M=M, rounds=rounds, lam_S=float(lam_S), round1=round1,
                   stopped="S change" if rounds[-1]["S_rel_change"] <= stop_rel else "K")
        return out

    grid = np.ndim(lam_S) > 0
    lams = [float(v) for v in (lam_S if grid else [lam_S])]
    sr1 = solve_round(np.zeros_like(I), None, True)
    results = {}
    for lv in lams:
        sr, rounds, k = sr1, [], 1
        while True:
            S_new, ch, rec, out = finish(sr, k, lv)
            rounds.append(rec)
            if log:
                log(f"λ_S {lv:g} round {k}: it {rec['it']} gap {rec['gap_rel']:.2e} J {rec['J']:.6f} |S| {rec['S_l1_next']:.4g} change {ch:.3g}")
            if ch <= stop_rel or k == K:
                break
            k += 1
            sr = solve_round(S_new, sr["warm"], False)
        results[lv] = common(out, rounds, lv)
    if not grid:
        return results[lams[0]]
    r1 = finish(sr1, 1, lams[0])[3]
    r1["S_next"] = None
    results["round1"] = common(r1, [dict(round=1, round1=round1, **sr1["solve"], N=sr1["N"], R=sr1["R"], n_links_stiffened=sr1["n_stiff"],
                                         n_masked_px_left_out=sr1["n_masked_out"], S_rel_change=0.0)], 0.0)
    return results


# ---------------------------------------------------------------- noise level (for the λ_S grid)
NOISE_KER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)      # Immerkær (1996); Σ k² = 36


def noise_sigma(I, mask=None):
    """Robust per-channel noise σ of linear I: 1.4826 · median |I ∗ N| / 6 over interior pixels (and mask, if given).
    The median keeps edges and texture out; correlated noise (demosaicing, compression) makes it an underestimate."""
    I = np.asarray(I, np.float64)
    out = []
    m = np.ones(I.shape[:2], bool) if mask is None else np.asarray(mask, bool).copy()
    m[[0, -1], :] = False
    m[:, [0, -1]] = False
    for ch in range(I.shape[2]):
        r = cv2.filter2D(I[..., ch], cv2.CV_64F, NOISE_KER, borderType=cv2.BORDER_REFLECT)
        out.append(1.4826 * float(np.median(np.abs(r[m]))) / 6.0 if m.any() else float("nan"))
    return np.array(out)


def write_outputs(d: Path, stem: str, res: dict):
    """<stem>_three_layer.npz (log_R, log_L, S, S_next, log_R_hat, groups, comp-derived M) and R / L / S float32 TIFFs
    (BGR, as pipeline_study writes R and L)."""
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{stem}_three_layer.npz", log_R=res["log_R"].astype(np.float32), log_L=res["log_L"].astype(np.float32),
                        S=res["S"].astype(np.float32), S_next=(np.zeros(0, np.float32) if res["S_next"] is None else res["S_next"].astype(np.float32)),
                        log_R_hat=res["log_R_hat"].astype(np.float32), groups=res["groups"].astype(np.int64), M=res["M"],
                        eligible=res["eligible"], x=res["x"].astype(np.float32))
    for nm, v in (("R", np.exp(res["log_R"])), ("L", np.exp(res["log_L"])), ("S", res["S"])):
        cv2.imwrite(str(d / f"{stem}_{nm}.tiff"), np.ascontiguousarray(v.astype(np.float32)[..., ::-1]))
