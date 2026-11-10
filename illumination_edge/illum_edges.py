#!/usr/bin/env python3
"""Phase 4: direct pixel-level illumination-edge detector from the image and its per-pixel ISD map.

    illumination_edge/run.sh illum_edges.py detect IMAGE_OR_DIR [--isd-dir D] [--params P.json] [--out DIR]
    illumination_edge/run.sh illum_edges.py features [--workers 8]     # candidate caches: originals + benchmark
    illumination_edge/run.sh illum_edges.py tune     [--workers 8]     # synthetic base set (delta > 0) only
    illumination_edge/run.sh illum_edges.py apply    [--params P.json] [--tag p4]   # caches -> outputs/det/<tag>

Model: I_c = R_c (L_A,c + gamma L_D,c). In log RGB p, a shadow step is Delta = p_lit - p_shadow = s n, n = ISD.

Statistics. At each pixel, for 8 orientations, two half-disks (guard band around the dividing line) give
noise-weighted log-RGB means and covariances, from 11 moment images convolved with half-disk kernels (the
half_disk_kernels / conv / _side / _inplane_trace pieces of log_chromaticity/material_edges.py are imported, not
copied). Noise model: common.estimate_noise_robust (Phase 1 decision), not ME.estimate_noise. With Delta = m_L - m_R:
  dpar  = n . Delta                          step along the ISD
  dperp = |Delta - dpar n|                    in-plane (chromatic) step
  sig_par = sqrt(floor^2 + (n'S_L n + n'S_R n) / 2)   along-ISD spread of each side (texture + noise)
  de1, de2  in-plane step split on e1 = the in-plane direction from n toward neutral g, and e2 = n x e1
  se1, se2  standard errors of de1, de2 (sqrt(e'S_L e / N_L + e'S_R e / N_R))
  E     = |dpar| / sig_par                     illumination score (orientation of max E is kept)
  dpar_g, dperp_g, se_g                      the same with n replaced by neutral g = (1,1,1)/sqrt 3
  rho   = |log((V_L + phi + f_g^2) / (V_R + phi + f_g^2))|   V = mean noise-corrected squared TANGENTIAL
          log-luminance gradient per side; tangential to the local direction of L smoothed at sigma 3 px, which
          follows curved edges, so the edge's own penumbra ramp contributes (almost) nothing;
          phi = the noisier side's mean gradient-noise variance (texture below the noise can't be compared);
          f_g = 0.005
  chi2  = chi-square distance of the two sides' histograms of that corrected tangential gradient magnitude (6 bins;
          bins below 2 sqrt(phi) merged into one)
  D     = material_edges' boundary strength (alpha 0.06, floor 0.03), the material score, from the same sums.
Scales: fine (full resolution, radius 4), coarse (1/2, radius 6), coarser (1/4, radius 6). Per pixel the scale with
the largest E supplies E, the orientation and the colour features; texture features come from that scale or the
coarse one if it was the fine (more samples). Material edges from D exactly as material_edges.detect builds them
(coarse D decides existence, fine D localizes within 3 px; lo 2, hi 4, min length 10), with the robust noise model.

Signatures and classes, at non-maximum-suppressed pixels of E (hysteresis lo / hi on E, minimum length):
  sig1     |de2| <= alpha |dpar| + k se2  and  |de1| <= alpha_pen |dpar| + k se1
                                                    step consistent with the ISD. Inside a penumbra the log step
                                                    between two partly lit levels, log(1+g1 r) - log(1+g2 r), r =
                                                    exp(s n) - 1, is not parallel to n: its tangent sweeps from r to
                                                    r/(1+r), about +-5 deg at s = 3, within the n-g plane. alpha_pen
                                                    is that allowance; alpha stays the strict ISD tolerance.
  neutral  dperp_g <= alpha |dpar_g| + k se_g       step also consistent with a lightness-only (albedo-scaling)
                                                    change, which lies exactly along g
  power    max(V_L, V_R) > tau_pow                  enough texture for the texture test to say anything
  texdiff  (power and rho > tau_rho) or chi2 > tau_chi
  material   if not sig1 or texdiff
  ambiguous  elif neutral and not power             colour cannot decide and texture has no power
  illum      otherwise
On images whose ISD lies within the alpha cone of neutral (070, 079, 082: 2.5-3.5 deg) nearly every shadow step is
`neutral`, so there the ambiguity comes from the texture test only (Phase 0 decision) - by the per-pixel rule, not by
a per-image switch. Material output = the D edges (material score = existing D). E-edges failing the gates are not
called illumination; they are saved as `rejected` (diagnostic) but are not material detections.
Soft map: prob = s(E - lo) s(sig1 margin) s((tau_rho - rho)/(tau_rho/4)) s((tau_chi - chi2)/(tau_chi/4)), s = logistic, sig1 margin in units of its standard error; 0 off the candidates.
Tuning: max recall subject to material confusion <= the reference's (0.0353) and FA <= the reference's (184.6 /
1k centreline px), base set only, 2-fold cross-validation by image. Parameters (alpha, alpha_pen, k, tau_rho, tau_chi, tau_pow, lo, hi, min_len) are tuned on the synthetic base set (delta > 0)
only; never on d0 twins, _sv variants or real pairs. Outputs: npz with bool illum / material / ambiguous / rejected,
float16 prob, uint8 scale.
"""

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C

ME = C.ME
FLOOR = 0.03
ALPHA_D = 0.06
G_NEUTRAL = np.ones(3, np.float32) / np.sqrt(3)
TEX_EDGES = np.array([0.005, 0.015, 0.03, 0.06, 0.12], np.float32)      # 6 bins of corrected |dL/dt|
SCALES = [dict(name="fine", factor=1, radius=4.0, guard=1.5),
          dict(name="coarse", factor=2, radius=6.0, guard=1.0),
          dict(name="coarser", factor=4, radius=6.0, guard=1.0)]
COLOUR = ["E", "theta", "dpar", "de1", "de2", "se1", "se2", "dpar_g", "dperp_g", "se_g"]
TEXTURE = ["rho", "chi2", "VL", "VR"]
FEATS = COLOUR + TEXTURE + ["D", "scale"]
DEFAULTS = dict(alpha=0.06, alpha_pen=0.12, k=2.0, tau_rho=1.0, tau_chi=0.3, tau_pow=4e-4, lo=2.0, hi=4.0,
                min_len=10)
TANGENT_SIGMA = 3.0                         # px at each scale: smoothing for the local edge direction
GFLOOR2 = 0.005 ** 2                        # floor of the tangential gradient energy (log units / px)^2
E_MIN = 1.0                                 # candidates kept in the cache (below any lo in the tuning grid)
BENCH = C.OUT / "benchmark"
P4 = C.OUT / "p4"
DET_ROOT = C.OUT / "det"


def configure(bench_tag=""):
    """Benchmark version: "" = v1 (outputs/benchmark, p4/, det/), "v2" = outputs/benchmark_v2, p4_v2/, det_v2/."""
    global BENCH, P4, DET_ROOT
    sfx = f"_{bench_tag}" if bench_tag else ""
    BENCH, P4, DET_ROOT = C.OUT / f"benchmark{sfx}", C.OUT / f"p4{sfx}", C.OUT / f"det{sfx}"


# ---------------------------------------------------------------- per-scale statistics
def _deriv_kernels(sigma=1.0):
    r = int(np.ceil(3 * sigma))
    x = np.arange(-r, r + 1, dtype=np.float64)
    g = np.exp(-x ** 2 / (2 * sigma ** 2))
    g /= g.sum()
    d = x * g / np.sum(x * x * g)            # correlation with d gives slope 1 on a unit ramp
    return d.astype(np.float32), g.astype(np.float32), float(np.sum(d ** 2) * np.sum(g ** 2))


def _quad(S, u):
    return sum(u[..., a] * u[..., b] * S[(min(a, b), max(a, b))] for a in range(3) for b in range(3))


def _quad_g(S):
    return (S[0, 0] + S[1, 1] + S[2, 2] + 2 * (S[0, 1] + S[0, 2] + S[1, 2])) / 3


def scale_stats(img, isd, valid, noise, radius, guard, texture, n_orient=8):
    """Per-pixel best-orientation features at one scale (arrays at this scale's resolution)."""
    I = img.astype(np.float64)
    p = np.log(np.maximum(I, 1.0))
    p -= p[valid].mean(axis=0)
    var_c = np.stack([(g * I[..., c] + r2) / np.maximum(I[..., c], 1.0) ** 2 for c, (g, r2) in enumerate(noise)], -1)
    inv = np.where(valid, 1.0 / var_c.mean(-1), 0.0)
    kn = inv[valid].mean()
    w = inv / kn
    u = isd.astype(np.float32)
    e1 = G_NEUTRAL - (u @ G_NEUTRAL)[..., None] * u              # in-plane direction from n toward neutral
    nrm = np.linalg.norm(e1, axis=-1, keepdims=True)
    alt = np.cross(u, np.array([1, 0, 0], np.float32))            # n ~ neutral: any in-plane direction will do
    e1 = np.where(nrm > 1e-4, e1 / np.maximum(nrm, 1e-12), alt / np.maximum(np.linalg.norm(alt, axis=-1, keepdims=True), 1e-12))
    e2 = np.cross(u, e1)
    chans = [w] + [w * p[..., c] for c in range(3)] + [w * p[..., a] * p[..., b] for a, b in zip(*ME.IU)] + \
            [valid.astype(np.float64)]
    chans = [c.astype(np.float32) for c in chans]
    if texture:
        d, g, G2 = _deriv_kernels(1.0)
        L = p.mean(-1).astype(np.float32)
        Lx = cv2.sepFilter2D(L, cv2.CV_32F, d, g, borderType=cv2.BORDER_REFLECT)
        Ly = cv2.sepFilter2D(L, cv2.CV_32F, g, d, borderType=cv2.BORDER_REFLECT)
        var_grad = (var_c.sum(-1) / 9 * G2).astype(np.float32)
        vf = valid.astype(np.float32)
        # tangent of the local large-scale edge direction (gradient of L smoothed at TANGENT_SIGMA): it follows a
        # curved shadow edge, so the edge's own ramp leaves (almost) no tangential gradient; on pure texture the
        # smoothed direction is arbitrary, which is harmless
        Ls = cv2.GaussianBlur(L, (0, 0), TANGENT_SIGMA)
        sx = cv2.Sobel(Ls, cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(Ls, cv2.CV_32F, 0, 1, ksize=3)
        sm = np.maximum(np.hypot(sx, sy), 1e-12)
        gt = np.abs((-sy * Lx + sx * Ly) / sm)
        gc2 = np.maximum(gt * gt - var_grad, 0) * vf
        tex_bins = [((np.digitize(np.sqrt(gc2), TEX_EDGES) == b) * vf).astype(np.float32)
                    for b in range(len(TEX_EDGES) + 1)]
        vgf = var_grad * vf
    pairs, thetas = ME.half_disk_kernels(radius, n_orient, guard)
    H, W = valid.shape
    best = {k: np.zeros((H, W), np.float32) for k in COLOUR + (TEXTURE if texture else [])}
    best["E"][:] = -1
    bestD, bestDt = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    f2 = FLOOR ** 2
    for t, (kL, kR) in zip(thetas, pairs):
        mL, SL, wL, nL = ME._side([ME.conv(f, kL) for f in chans])
        mR, SR, wR, nR = ME._side([ME.conv(f, kR) for f in chans])
        dm = [a - b for a, b in zip(mL, mR)]
        d2 = sum(x * x for x in dm)
        dpar = sum(u[..., c] * dm[c] for c in range(3))
        dparg = sum(dm) / np.sqrt(3)
        dperp = np.sqrt(np.maximum(d2 - dpar ** 2, 0))
        de1 = sum(e1[..., c] * dm[c] for c in range(3))
        de2 = sum(e2[..., c] * dm[c] for c in range(3))
        dperpg = np.sqrt(np.maximum(d2 - dparg ** 2, 0))
        trL, trR = SL[0, 0] + SL[1, 1] + SL[2, 2], SR[0, 0] + SR[1, 1] + SR[2, 2]
        nSnL, nSnR = _quad(SL, u), _quad(SR, u)
        gSgL, gSgR = _quad_g(SL), _quad_g(SR)
        NL, NR = np.maximum(nL, 1), np.maximum(nR, 1)
        eL, eR = nL / (kn * np.maximum(wL, 1e-9)), nR / (kn * np.maximum(wR, 1e-9))   # per-dim noise variance
        E = np.abs(dpar) / np.sqrt(f2 + (np.maximum(nSnL, 0) + np.maximum(nSnR, 0)) / 2)
        se1 = np.sqrt(np.maximum(_quad(SL, e1), 0) / NL + np.maximum(_quad(SR, e1), 0) / NR)
        se2 = np.sqrt(np.maximum(_quad(SL, e2), 0) / NL + np.maximum(_quad(SR, e2), 0) / NR)
        se_g = np.sqrt(np.maximum(trL - gSgL, 0) / NL + np.maximum(trR - gSgR, 0) / NR)
        # material_edges' D (same formula, same alpha / floor), from the same sums
        TL, TR = np.maximum(trL - nSnL - 2 * eL, 0), np.maximum(trR - nSnR - 2 * eR, 0)
        Dmu = np.maximum(dperp - ALPHA_D * np.abs(dpar), 0) / np.sqrt(f2 + (TL + TR) / 4)
        Dtex = 0.5 * np.abs(np.log((TL / 2 + f2) / (TR / 2 + f2)))
        D = np.hypot(Dmu, Dtex)
        upd = E > best["E"]
        new = dict(E=E, theta=np.full_like(E, t), dpar=dpar, de1=de1, de2=de2, se1=se1, se2=se2, dpar_g=dparg,
                   dperp_g=dperpg, se_g=se_g)
        if texture:
            # texture = noise-corrected TANGENTIAL log-luminance gradient (the edge's own ramp has none)
            hL = [ME.conv(b, kL) for b in tex_bins]
            hR = [ME.conv(b, kR) for b in tex_bins]
            sL, sR = np.maximum(sum(hL), 1e-6), np.maximum(sum(hR), 1e-6)
            VL, VR = ME.conv(gc2, kL) / sL, ME.conv(gc2, kR) / sR
            # texture below the noisier side's gradient-noise level can't be compared: add that level to both sides
            phi = np.maximum(ME.conv(vgf, kL) / sL, ME.conv(vgf, kR) / sR)
            new.update(rho=np.abs(np.log((VL + phi + GFLOOR2) / (VR + phi + GFLOOR2))), VL=VL, VR=VR)
            # and merge the histogram bins below 2 noise sigma of the noisier side into one
            low = TEX_EDGES[None, None, :] <= 2 * np.sqrt(np.maximum(phi, 0))[..., None]   # bin upper edge is low
            aL, aR = [h / sL for h in hL], [h / sR for h in hR]
            mL = sum(np.where(low[..., b], aL[b], 0) for b in range(len(TEX_EDGES)))
            mR = sum(np.where(low[..., b], aR[b], 0) for b in range(len(TEX_EDGES)))
            chi = 0.5 * (mL - mR) ** 2 / (mL + mR + 1e-9)
            for b in range(len(TEX_EDGES) + 1):
                keep = ~low[..., b] if b < len(TEX_EDGES) else True
                chi = chi + np.where(keep, 0.5 * (aL[b] - aR[b]) ** 2 / (aL[b] + aR[b] + 1e-9), 0)
            new["chi2"] = chi
        for k_, v in new.items():
            best[k_][upd] = v[upd]
        updD = D > bestD
        bestD[updD], bestDt[updD] = D[updD], t
    for v in best.values():
        v[~valid] = 0
    bestD[~valid] = 0
    best["E"] = np.maximum(best["E"], 0)
    return best, bestD, bestDt


def _down(x, f, interp=cv2.INTER_AREA):
    H, W = x.shape[:2]
    return cv2.resize(x, (W // f, H // f), interpolation=interp) if f > 1 else x


def _up(x, shape):
    return x if x.shape == tuple(shape) else cv2.resize(x, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def _up_theta(t, shape):
    if t.shape == tuple(shape):
        return t
    return (np.arctan2(_up(np.sin(2 * t), shape), _up(np.cos(2 * t), shape)) / 2) % np.pi


def features(img, isd, noise=None):
    """Full-resolution feature maps (dict of float32 (H, W)) + D orientation + noise params + valid."""
    H, W = img.shape[:2]
    noise = noise or C.estimate_noise_robust(img)
    valid_full = C.valid_mask(img)
    isd = C.unit(isd.astype(np.float64)).astype(np.float32)
    per = []
    for sc in SCALES:
        f = sc["factor"]
        im = _down(img.astype(np.float32), f)
        vs = _down(valid_full.astype(np.float32), f) > 0.999
        ns = [(g / f ** 2, r2 / f ** 2) for g, r2 in noise]
        us = C.unit(_down(isd, f).astype(np.float64)).astype(np.float32)
        best, D, Dt = scale_stats(im, us, vs, ns, sc["radius"], sc["guard"], texture=f > 1)
        per.append((best, D, Dt))
    shp = (H, W)
    E = np.stack([_up(b["E"], shp) for b, _, _ in per])
    sel = np.argmax(E, 0).astype(np.uint8)
    out = {"E": np.take_along_axis(E, sel[None], 0)[0], "scale": sel.astype(np.float32)}
    for k in COLOUR[1:]:
        st = np.stack([(_up_theta if k == "theta" else _up)(b[k], shp) for b, _, _ in per])
        out[k] = np.take_along_axis(st, sel[None], 0)[0]
    tsel = np.maximum(sel, 1) - 1                      # texture from the selected scale, or coarse for fine
    for k in TEXTURE:
        st = np.stack([_up(b[k], shp) for b, _, _ in per[1:]])
        out[k] = np.take_along_axis(st, tsel[None], 0)[0]
    Dedges, out["D"] = material_edges(per[0][1], per[0][2], _up(per[1][1], shp), _up_theta(per[1][2], shp))
    for v in out.values():
        v[~valid_full] = 0
    return out, Dedges, noise, valid_full


def material_edges(Df, Tf, Dc, Tc, lo=2.0, hi=4.0, snap=3, min_len=10):
    """material_edges.detect's edge logic, verbatim in effect: the coarse D decides where boundaries exist
    (thin edges, hysteresis lo / hi, min_len), the fine D localizes them within `snap` px of a coarse edge."""
    coarse_edges = ME.thin_edges(Dc, Tc, lo, hi, min_len)
    support = cv2.dilate(coarse_edges.astype(np.uint8), np.ones((2 * snap + 1,) * 2, np.uint8)) > 0
    edges = ME.thin_edges(Df, Tf, lo, lo, 0) & support
    lab, n = ndi.label(edges, structure=np.ones((3, 3)))
    if n:
        edges &= (np.bincount(lab.ravel(), minlength=n + 1) >= min_len)[lab] & (lab > 0)
    return edges, np.where(support, Df, 0).astype(np.float32)


def nms(strength, theta):
    H, W = strength.shape
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float32)
    dy, dx = np.sin(theta), np.cos(theta)
    a = ndi.map_coordinates(strength, [rr + dy, cc + dx], order=1, mode="nearest")
    b = ndi.map_coordinates(strength, [rr - dy, cc - dx], order=1, mode="nearest")
    return (strength >= a) & (strength >= b) & (strength > 0)


# ---------------------------------------------------------------- classification
def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def sig1_margin(F, P):
    """min over the two in-plane axes of (allowance - |deviation|) / se; >= 0 passes signature 1."""
    a = np.abs(F["dpar"])
    m2 = (P["alpha"] * a + P["k"] * F["se2"] - np.abs(F["de2"])) / np.maximum(F["se2"], 1e-4)
    m1 = (P["alpha_pen"] * a + P["k"] * F["se1"] - np.abs(F["de1"])) / np.maximum(F["se1"], 1e-4)
    return np.minimum(m1, m2)


def gate_angles(F):
    """(angle(m, n), angle(m, g)) in degrees for the measured unit step m, oriented so that m . n >= 0."""
    a = np.abs(F["dpar"])
    nrm = np.sqrt(F["dpar"] ** 2 + F["de1"] ** 2 + F["de2"] ** 2) + 1e-12
    ang_n = np.degrees(np.arctan2(np.hypot(F["de1"], F["de2"]), a))
    sgn = np.where(F["dpar"] < 0, -1.0, 1.0)
    ang_g = np.degrees(np.arccos(np.clip(sgn * F["dpar_g"] / nrm, -1, 1)))
    return ang_n, ang_g


def labels(F, P):
    """Per-candidate class: 0 material, 1 ambiguous, 2 illum. F: dict of 1-D feature arrays.
    With P["gate_c"] set (Phase 4.5 diagnostic), signature 1 and the neutral/ambiguous rule are replaced by the
    two-hypothesis direction gate: angle(m, n) <= gate_c and angle(m, g) - angle(m, n) >= gate_margin."""
    if P.get("gate_c") is not None:
        ang_n, ang_g = gate_angles(F)
        sig1 = (ang_n <= P["gate_c"]) & (ang_g - ang_n >= P.get("gate_margin", 0.0))
        neutral = np.zeros(len(sig1), bool)
    else:
        sig1 = sig1_margin(F, P) >= 0
        neutral = F["dperp_g"] <= P["alpha"] * np.abs(F["dpar_g"]) + P["k"] * F["se_g"]
    power = np.maximum(F["VL"], F["VR"]) > P["tau_pow"]
    texdiff = (power & (F["rho"] > P["tau_rho"])) | (F["chi2"] > P["tau_chi"])
    lab = np.full(len(F["E"]), 2, np.uint8)
    lab[neutral & ~power] = 1
    lab[~sig1 | texdiff] = 0
    return lab


def soft_prob(F, P):
    return (_sig(F["E"] - P["lo"]) * _sig(sig1_margin(F, P)) * _sig((P["tau_rho"] - F["rho"]) / (P["tau_rho"] / 4)) *
            _sig((P["tau_chi"] - F["chi2"]) / (P["tau_chi"] / 4)))


def classify(shape, idx, F, Dedges, P):
    """Candidates (flat idx, features F) -> illum / ambiguous / material masks + prob map."""
    H, W = shape
    keep = F["E"] >= P["lo"]
    m = np.zeros(H * W, bool)
    m[idx[keep]] = True
    lab_img, n = ndi.label(m.reshape(H, W), structure=np.ones((3, 3)))
    if n:
        comp = lab_img.ravel()[idx]
        top = np.zeros(n + 1)
        np.maximum.at(top, comp, np.where(keep, F["E"], 0))
        size = np.bincount(lab_img.ravel(), minlength=n + 1)
        ok = (top >= P["hi"]) & (size >= P["min_len"])
        ok[0] = False
        kept = ok[comp] & keep
    else:
        kept = np.zeros(len(idx), bool)
    lab = labels(F, P)
    out = {}
    for name, code in (("illum", 2), ("ambiguous", 1), ("rejected", 0)):
        a = np.zeros(H * W, bool)
        a[idx[kept & (lab == code)]] = True
        out[name] = a.reshape(H, W)
    out["material"] = Dedges.copy()            # material score = D (material_edges' edges, robust noise)
    prob = np.zeros(H * W, np.float32)
    prob[idx] = soft_prob(F, P)
    out["prob"] = prob.reshape(H, W).astype(np.float16)
    return out


def candidates(img, isd):
    t0 = time.time()
    F, Dedges, noise, valid = features(img, isd)
    cand = nms(F["E"], F["theta"]) & (F["E"] >= E_MIN)
    idx = np.flatnonzero(cand).astype(np.int32)
    feats = {k: F[k].ravel()[idx].astype(np.float32) for k in FEATS}
    return idx, feats, Dedges, F, time.time() - t0


def detect(img, isd, P=None):
    P = dict(DEFAULTS, **(P or {}))
    idx, feats, Dedges, F, dt = candidates(img, isd)
    out = classify(img.shape[:2], idx, feats, Dedges, P)
    out["scale"] = F["scale"].astype(np.uint8)
    return out, dt


# ---------------------------------------------------------------- batch: caches, tuning, apply
def items():
    out = [(p.stem, p, C.ISD_DIR / f"{p.stem}_isd.tiff", p.stem) for p in C.list_images()]
    with open(BENCH / "manifest.csv") as f:
        for r in csv.DictReader(f):
            out.append((r["id"], BENCH / "images" / f"{r['id']}.tif", Path(r["isd"]), r["stem"]))
    return out


def _cache_one(job):
    cv2.setNumThreads(1)
    name, img_path, isd_path = job
    out = P4 / "cache" / f"{name}.npz"
    if out.exists():
        return name, None
    img = C.load_rgb(img_path)
    isd = cv2.imread(str(isd_path), cv2.IMREAD_UNCHANGED)
    idx, feats, Dedges, _, dt = candidates(img, isd)
    np.savez_compressed(out, shape=np.array(img.shape[:2]), idx=idx, Dedges=np.packbits(Dedges.ravel()),
                        runtime_s=dt, **feats)
    return name, dt


def load_cache(name, cache_dir=None):
    z = np.load(Path(cache_dir or P4 / "cache") / f"{name}.npz")
    shape = tuple(int(x) for x in z["shape"])
    D = np.unpackbits(z["Dedges"])[:shape[0] * shape[1]].reshape(shape).astype(bool)
    return shape, z["idx"], {k: z[k] for k in FEATS}, D, float(z["runtime_s"])


def run_features(args):
    (P4 / "cache").mkdir(parents=True, exist_ok=True)
    jobs = [(n, p, i) for n, p, i, _ in items()]
    t = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        dts = [dt for _, dt in ex.map(_cache_one, jobs) if dt is not None]
    print(f"features: {len(jobs)} images ({len(dts)} computed; median {np.median(dts) if dts else 0:.2f} s per image "
          f"with {args.workers} parallel workers), {time.time() - t:.0f} s wall")


def run_apply(args):
    P = dict(DEFAULTS, **(json.loads(Path(args.params).read_text()) if args.params else {}))
    d = DET_ROOT / args.tag
    d.mkdir(parents=True, exist_ok=True)
    for name, _, _, _ in items():
        shape, idx, F, D, _ = load_cache(name)
        o = classify(shape, idx, F, D, P)
        np.savez_compressed(d / f"{name}.npz", illum=o["illum"], material=o["material"], ambiguous=o["ambiguous"],
                            rejected=o["rejected"],
                            prob=o["prob"])
    (d / "params.json").write_text(json.dumps(P, indent=1))
    print(f"apply: {d} with {P}")


# tuning: a lean scorer (recall, confusion, FA) on cached candidates, base set (delta > 0) only
_T = {}


def _tune_init(var_rows):
    import bench_score as BS  # noqa: F401  (same definitions; the lean version below is checked against it)
    _T["rows"] = var_rows
    _T["cache"] = {}
    _T["gt"] = {}
    for r in var_rows:
        for nm in (r["stem"], r["id"]):
            if nm not in _T["cache"]:
                _T["cache"][nm] = load_cache(nm)
        gt = np.load(BENCH / r["gt"])
        w = float(r["w"])
        t = max(2.0, w / 2)
        sv = gt["score_valid"].astype(bool)
        Cl = gt["centerline"].astype(bool) & sv
        dc = gt["gate_edge"].astype(bool)
        far_ok = sv & (C.dist_to(Cl) > t) & (C.dist_to(dc) > t)
        _T["gt"][r["id"]] = (Cl, t, far_ok)


def _tune_eval(P):
    res = []
    origs = {}
    for r in _T["rows"]:
        if r["stem"] not in origs:
            sh, idx, F, D, _ = _T["cache"][r["stem"]]
            o = classify(sh, idx, F, D, P)
            origs[r["stem"]] = (C.dist_to(o["illum"]) > 2, C.dist_to(o["material"]) > 2)
        sh, idx, F, D, _ = _T["cache"][r["id"]]
        o = classify(sh, idx, F, D, P)
        Cl, t, far_ok = _T["gt"][r["id"]]
        new_ill, new_mat = origs[r["stem"]]
        n = int(Cl.sum())
        hit = int((C.dist_to(o["illum"])[Cl] <= t).sum())
        conf = int((C.dist_to(o["material"] & new_mat)[Cl] <= t).sum())
        amb = int(((C.dist_to(o["ambiguous"])[Cl] <= t) & (C.dist_to(o["illum"])[Cl] > t)).sum())
        fa = int((o["illum"] & new_ill & far_ok).sum())
        res.append((r["stem"], n, hit, conf, amb, fa))
    return res


def _pooled(res, stems):
    sel = [x for x in res if x[0] in stems]
    n = sum(x[1] for x in sel)
    return dict(recall=sum(x[2] for x in sel) / n, confusion=sum(x[3] for x in sel) / n,
                ambiguous=sum(x[4] for x in sel) / n, fa_per_1k=1000 * sum(x[5] for x in sel) / n)


def _tune_job(P):
    return P, _tune_eval(P)


GRID = dict(alpha=[0.04, 0.06, 0.09, 0.13], alpha_pen=[0.06, 0.1, 0.15, 0.22, 0.32], k=[1.0, 2.0, 3.0, 4.0, 6.0],
            tau_rho=[1.0, 2.0, 4.0, 99.0], tau_chi=[0.2, 0.4, 0.8, 99.0], tau_pow=[1e-4, 4e-4, 1.6e-3],
            lo=[1.5, 2.0, 3.0, 4.0, 5.0], hi=[3.0, 4.0, 6.0, 8.0, 11.0], min_len=[5, 10, 20, 40])


def run_tune(args):
    with open(BENCH / "manifest.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["set"] == "base"]           # delta > 0 only
    rng = np.random.default_rng(args.seed)
    cfgs = [dict(DEFAULTS)]
    while len(cfgs) < args.n_configs:
        P = {k: v[rng.integers(len(v))] for k, v in GRID.items()}
        if P["hi"] < P["lo"]:
            continue
        cfgs.append(P)
    t = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_tune_init, initargs=(rows,)) as ex:
        results = list(ex.map(_tune_job, cfgs, chunksize=4))
    stems = sorted({r["stem"] for r in rows})
    folds = [set(stems[0::2]), set(stems[1::2])]
    target, fa_cap = args.max_confusion, args.max_fa
    table = []
    for P, res in results:
        row = dict(P)
        row.update({f"all_{k}": round(v, 4) for k, v in _pooled(res, set(stems)).items()})
        for fi, fs in enumerate(folds):
            row.update({f"f{fi}_{k}": round(v, 4) for k, v in _pooled(res, fs).items()})
        table.append(row)
    P4.mkdir(parents=True, exist_ok=True)
    with open(P4 / "tune.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(table[0]))
        wr.writeheader()
        wr.writerows(table)

    def pick(fold_prefix):
        """max recall at confusion <= target and FA <= fa_cap; if none qualifies, the min-confusion one (flagged)."""
        ok = [r for r in table if r[f"{fold_prefix}_confusion"] <= target and r[f"{fold_prefix}_fa_per_1k"] <= fa_cap]
        if ok:
            return max(ok, key=lambda r: (r[f"{fold_prefix}_recall"], -r[f"{fold_prefix}_fa_per_1k"]))
        print(f"WARNING: no config reaches confusion <= {target} on {fold_prefix}; taking the minimum-confusion one")
        return min(table, key=lambda r: r[f"{fold_prefix}_confusion"])

    cv = []
    for fi in (0, 1):
        b = pick(f"f{fi}")                      # chosen on fold fi, evaluated on the other fold
        o = 1 - fi
        cv.append(dict(train_fold=fi, params={k: b[k] for k in GRID}, test_recall=b[f"f{o}_recall"],
                       test_confusion=b[f"f{o}_confusion"], test_fa_per_1k=b[f"f{o}_fa_per_1k"],
                       test_ambiguous=b[f"f{o}_ambiguous"], train_recall=b[f"f{fi}_recall"]))
    best = pick("all")
    summary = dict(n_configs=len(cfgs), seed=args.seed, max_confusion=target, max_fa_per_1k=fa_cap, folds=[sorted(f) for f in folds],
                   cross_validation=cv, chosen={k: best[k] for k in GRID},
                   chosen_in_sample={k: best[f"all_{k}"] for k in ("recall", "confusion", "ambiguous", "fa_per_1k")},
                   runtime_s=round(time.time() - t))
    (P4 / "tune_summary.json").write_text(json.dumps(summary, indent=1))
    (P4 / "params.json").write_text(json.dumps({k: best[k] for k in GRID}, indent=1))
    print(json.dumps(summary, indent=1))


def run_detect(args):
    P = dict(DEFAULTS, **(json.loads(Path(args.params).read_text()) if args.params else {}))
    src = Path(args.input)
    paths = [src] if src.is_file() else C.list_images(src)
    args.out.mkdir(parents=True, exist_ok=True)
    for p in paths:
        img = C.load_rgb(p)
        isd = cv2.imread(str(Path(args.isd_dir) / f"{p.stem}_isd.tiff"), cv2.IMREAD_UNCHANGED)
        t = time.time()
        o, _ = detect(img, isd, P)
        dt = time.time() - t
        np.savez_compressed(args.out / f"{p.stem}.npz", **o)
        print(f"{p.stem}: {dt:.2f} s  illum {o['illum'].sum()} ambiguous {o['ambiguous'].sum()} "
              f"material {o['material'].sum()} px")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("detect", help="run on an image or folder")
    d.add_argument("input")
    d.add_argument("--isd-dir", default=str(C.ISD_DIR))
    d.add_argument("--params")
    d.add_argument("--out", type=Path, default=C.OUT / "det" / "p4_detect")
    f = sub.add_parser("features", help="candidate caches for originals + benchmark")
    f.add_argument("--workers", type=int, default=8)
    t = sub.add_parser("tune", help="random search on the synthetic base set (delta > 0)")
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--n-configs", type=int, default=300)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--max-confusion", type=float, default=0.0353,
                   help="material confusion to match: the reference ref_w0.5 on the base set (default 0.0353)")
    t.add_argument("--max-fa", type=float, default=184.6,
                   help="false alarms / 1k centreline px not to exceed: ref_w0.5 on the base set (default 184.6)")
    a = sub.add_parser("apply", help="classify the caches with given params -> outputs/det/<tag>")
    a.add_argument("--params")
    a.add_argument("--tag", default="p4")
    for sp in (f, t, a):
        sp.add_argument("--bench-tag", default="", help='"" = benchmark v1, "v2" = outputs/benchmark_v2')
    args = ap.parse_args()
    configure(getattr(args, "bench_tag", ""))
    dict(detect=run_detect, features=run_features, tune=run_tune, apply=run_apply)[args.cmd](args)


if __name__ == "__main__":
    main()
