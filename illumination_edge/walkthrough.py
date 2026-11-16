#!/usr/bin/env python3
"""Failure walkthrough of step - material (descriptive only: no detector change, no label edit, no tuning).

    illumination_edge/run.sh walkthrough.py cache          # material-detector internals per image (both sets)
    illumination_edge/run.sh walkthrough.py desc           # per-pair descriptors + taxonomy (both sets)
    (cache / components / suppress / desc take --sets dev heldout glossy glossy_confirm; default dev heldout)
    illumination_edge/run.sh walkthrough.py step1          # QUEUE.md A-C tables, E diagnostics, check set F1-F24
    illumination_edge/run.sh walkthrough.py notes CSV      # import exported failure_review notes; tags vs classes
Needs the step probe first (outputs/walkthrough/cache/step/<stem>_step.npz; see step_probe.py, run in ../edges).

Sets: dev = the 10 original dev images with the v2 frozen snapshot (sky rule on), the frozen-identical dev detections
(outputs/det/diag_mat) and dev geom_v1_1; heldout = the 15 scored held-out images (frozen snapshot, outputs/heldout).
Definitions are in walkthrough/QUEUE.md (items 1-32) and the taxonomy in walkthrough/TAXONOMY.md.
Outputs: outputs/walkthrough/desc_<set>.json (per pair), walkthrough/step1/ (report.md, fig/).
"""

import argparse
import csv
import json
import math
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.special import erf

import common as C

OUT = C.OUT / "walkthrough"
CACHE = OUT / "cache"
DOC = C.ROOT / "walkthrough"
SAT_V = 65000
LO, HI, ALPHA, FLOOR = 2.0, 4.0, 0.06, 0.03          # material_edges.detect defaults
R_STEP, R_LO, R_HI = 1.4, 1.25, 1.5                  # StepConfig defaults
SIGMA_STAR = 4.0
THIN_W = 2 * SIGMA_STAR                              # band width < 2 sigma* = thin
TAGS = ["LOWCON", "SOFT", "OFFSET", "TEXT", "DAPPLE", "GLOSS", "COINC", "DARK", "THIN", "LIGHT", "JOINT", "PAINT",
        "CREASE", "SHADE", "LABEL?", "NOT-MAJOR", "FAR", "SAT"]
R_ORDER = ["R-SAT", "R-ADD", "R-THIN", "R-OFFSET", "R-COINC", "R-ISD", "R-WEAK"]   # R-SAT first (approved 2026-11-11)
P_ORDER = ["P-SAT", "P-PATCH", "P-REMOTE", "P-FAR", "P-SEAM", "P-COLOURBLIND", "P-DARK", "P-GATING", "P-SCALE?", "P-OFFSET", "P-PARALLEL"]   # adopted 2026-11-11
P_ORDER_V0 = ["P-COLOURBLIND", "P-DARK", "P-GATING", "P-OFFSET", "P-SAT", "P-SEAM", "P-PATCH", "P-FAR"]     # as first given
UNCL = "unclassified / needs review"


def set_config(name):
    import failure_review as FR
    return FR.set_config(name)


# ---------------------------------------------------------------- cache: material detector internals
def _cache_one(job):
    cv2.setNumThreads(1)
    stem, img_path, isd_path, det_path, out = job
    img = C.load_rgb(img_path)
    isd = cv2.imread(str(isd_path), cv2.IMREAD_UNCHANGED)            # as candidates.run_one: RGB uint16 + raw map
    r = C.ME.detect(img, isd)
    support = cv2.dilate(r["coarse_edges"].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0     # snap 3
    saved = np.load(det_path)["material"].astype(bool)
    np.savez_compressed(out / f"{stem}_me.npz", fine=r["fine_strength"].astype(np.float16),
                        coarse=r["coarse_strength"].astype(np.float16), coarse_edges=r["coarse_edges"],
                        support=support, edges=r["edges"], valid=r["valid"])
    return stem, bool(np.array_equal(r["edges"].astype(bool), saved)), int((r["edges"].astype(bool) ^ saved).sum())


def strength_components(img, isd, radius, n_orient, alpha, floor, guard, noise):
    """material_edges.boundary_strength, mirrored (log_chromaticity is read-only), keeping the chroma-gap term D_mu and
    the texture term D_tex at the winning orientation. D = hypot(D_mu, D_tex) must equal the detector's strength."""
    ME = C.ME
    H, W_, _ = img.shape
    I = img.astype(np.float64)
    valid = np.all((I > 0) & (I < 65000), axis=-1)
    p = np.log(np.maximum(I, 1.0))
    p -= p[valid].mean(axis=0)
    var_log = np.stack([(g * I[..., c] + r2) / np.maximum(I[..., c], 1.0) ** 2 for c, (g, r2) in enumerate(noise)], -1).mean(-1)
    inv = np.where(valid, 1.0 / var_log, 0.0)
    k = inv[valid].mean()
    w = inv / k
    u = isd.astype(np.float64)
    u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
    chans = [w] + [w * p[..., c] for c in range(3)] + [w * p[..., a] * p[..., b] for a, b in zip(*ME.IU)] + [valid.astype(np.float64)]
    chans = [c.astype(np.float32) for c in chans]
    u = u.astype(np.float32)
    pairs, thetas = ME.half_disk_kernels(radius, n_orient, guard)
    best, bmu, btex, bt = (np.zeros((H, W_), np.float32) for _ in range(4))
    for t, (kL, kR) in zip(thetas, pairs):
        mL, SL, wL, nL = ME._side([ME.conv(f, kL) for f in chans])
        mR, SR, wR, nR = ME._side([ME.conv(f, kR) for f in chans])
        dm = [a - b for a, b in zip(mL, mR)]
        dpar = sum(u[..., c] * dm[c] for c in range(3))
        dmu = np.sqrt(np.maximum(sum(x * x for x in dm) - dpar ** 2, 0))
        TL = np.maximum(ME._inplane_trace(SL, u) - 2 * nL / (k * wL), 0)
        TR = np.maximum(ME._inplane_trace(SR, u) - 2 * nR / (k * wR), 0)
        gap = np.maximum(dmu - alpha * np.abs(dpar), 0)
        Dmu = gap / np.sqrt(floor ** 2 + (TL + TR) / 4)
        Dtex = 0.5 * np.abs(np.log((TL / 2 + floor ** 2) / (TR / 2 + floor ** 2)))
        D = np.hypot(Dmu, Dtex)
        upd = D > best
        best[upd], bmu[upd], btex[upd], bt[upd] = D[upd], Dmu[upd], Dtex[upd], t
    best[~valid] = 0
    bmu[~valid] = 0
    btex[~valid] = 0
    return best, bmu, btex, bt


def _comp_one(job):
    cv2.setNumThreads(1)
    stem, img_path, isd_path, out = job
    img = C.load_rgb(img_path)
    isd = cv2.imread(str(isd_path), cv2.IMREAD_UNCHANGED)
    H, W_ = img.shape[:2]
    noise = C.ME.estimate_noise(img)
    fD, fmu, ftex, _ = strength_components(img, isd, 4.0, 8, ALPHA, FLOOR, 1.5, noise)
    small = cv2.resize(img.astype(np.float32), (W_ // 2, H // 2), interpolation=cv2.INTER_AREA)
    small_isd = cv2.resize(isd.astype(np.float32), (W_ // 2, H // 2), interpolation=cv2.INTER_AREA)
    cD, cmu, ctex, _ = strength_components(small, small_isd, 6.0, 8, ALPHA, FLOOR, 1.0, [(g / 4, r2 / 4) for g, r2 in noise])
    up = lambda x: cv2.resize(x.astype(np.float32), (W_, H), interpolation=cv2.INTER_LINEAR)
    me = np.load(out / f"{stem}_me.npz")
    err_f = float(np.abs(fD.astype(np.float16).astype(np.float32) - me["fine"].astype(np.float32)).max())
    err_c = float(np.abs(up(cD).astype(np.float16).astype(np.float32) - me["coarse"].astype(np.float32)).max())
    np.savez_compressed(out / f"{stem}_comp.npz", fine_mu=fmu.astype(np.float16), fine_tex=ftex.astype(np.float16),
                        coarse_mu=up(cmu).astype(np.float16), coarse_tex=up(ctex).astype(np.float16))
    return stem, err_f, err_c


def _nms(strength, theta):
    """Non-maximum suppression along the edge normal, exactly as material_edges.thin_edges."""
    H, W_ = strength.shape
    rr, cc = np.mgrid[0:H, 0:W_].astype(np.float32)
    dy, dx = np.sin(theta), np.cos(theta)
    a = ndi.map_coordinates(strength, [rr + dy, cc + dx], order=1, mode="nearest")
    b = ndi.map_coordinates(strength, [rr - dy, cc - dx], order=1, mode="nearest")
    return strength * ((strength >= a) & (strength >= b))


def _supp_one(job):
    """The material detector's stages (material_edges.detect at its defaults), rebuilt mask by mask for the
    suppression descriptor (2026-11-11): fine NMS candidates (> lo), coarse candidates, coarse hysteresis (component
    reaches hi), coarse min length, support, fine pieces within support and their length. Verified: final edges and
    coarse edges equal the detector's."""
    cv2.setNumThreads(1)
    stem, img_path, isd_path, out = job
    img = C.load_rgb(img_path)
    isd = cv2.imread(str(isd_path), cv2.IMREAD_UNCHANGED)
    H, W_ = img.shape[:2]
    noise = C.ME.estimate_noise(img)
    fD, _, _, fT = strength_components(img, isd, 4.0, 8, ALPHA, FLOOR, 1.5, noise)
    small = cv2.resize(img.astype(np.float32), (W_ // 2, H // 2), interpolation=cv2.INTER_AREA)
    small_isd = cv2.resize(isd.astype(np.float32), (W_ // 2, H // 2), interpolation=cv2.INTER_AREA)
    cD, _, _, cT = strength_components(small, small_isd, 6.0, 8, ALPHA, FLOOR, 1.0, [(g / 4, r2 / 4) for g, r2 in noise])
    up = lambda x: cv2.resize(x.astype(np.float32), (W_, H), interpolation=cv2.INTER_LINEAR)
    Sc = up(cD)
    Tc = (np.arctan2(up(np.sin(2 * cT)), up(np.cos(2 * cT))) / 2) % np.pi
    st = np.ones((3, 3))
    cn = _nms(Sc, Tc)
    clab, n = ndi.label(cn > LO, structure=st)
    reach_hi = np.zeros(n + 1, bool)
    reach_hi[np.unique(clab[cn > HI])] = True
    clen = np.bincount(clab.ravel(), minlength=n + 1)
    reach_hi[0] = False
    long_ = clen >= 10
    long_[0] = False
    coarse_edges = (reach_hi & long_)[clab]
    k7 = np.ones((7, 7), np.uint8)
    support = cv2.dilate(coarse_edges.astype(np.uint8), k7) > 0
    support_nohyst = cv2.dilate((long_[clab] & (clab > 0)).astype(np.uint8), k7) > 0        # if coarse hysteresis were off
    support_nolen = cv2.dilate((reach_hi[clab] & (clab > 0)).astype(np.uint8), k7) > 0      # if coarse min length were off
    fn = _nms(fD, fT)
    fcand = fn > LO
    fpre = fcand & support
    flab, m = ndi.label(fpre, structure=st)
    flen = np.bincount(flab.ravel(), minlength=m + 1)
    flen[0] = 0                                           # background is not a piece
    final = fpre & (flen >= 10)[flab] & (flab > 0)
    me = np.load(out / f"{stem}_me.npz")
    ok_f = bool(np.array_equal(final, me["edges"].astype(bool)))
    ok_c = bool(np.array_equal(coarse_edges, me["coarse_edges"].astype(bool)))
    np.savez_compressed(out / f"{stem}_supp.npz", fcand=fcand, support=support, support_nohyst=support_nohyst,
                        support_nolen=support_nolen, ccand=cn > LO, flen=flen[flab].astype(np.int32), final=final)
    return stem, ok_f, ok_c


def cmd_suppress(args):
    jobs = []
    for name in getattr(args, "sets", None) or ("dev", "heldout"):
        cfg = set_config(name)
        jobs += [(s, cfg["img"][s], cfg["isd"][s], CACHE / "me") for s in cfg["stems"]]
    with ProcessPoolExecutor(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        res = list(ex.map(_supp_one, jobs))
    for s, a, b in res:
        print(s, "final edges equal detector:", a, "| coarse edges equal:", b)
    if not all(a and b for _, a, b in res):
        raise SystemExit("rebuilt stages do not reproduce the detector")


def cmd_components(args):
    jobs = []
    for name in getattr(args, "sets", None) or ("dev", "heldout"):
        cfg = set_config(name)
        jobs += [(s, cfg["img"][s], cfg["isd"][s], CACHE / "me") for s in cfg["stems"]]
    with ProcessPoolExecutor(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        res = list(ex.map(_comp_one, jobs))
    for s, ef, ec in res:
        print(s, f"max |hypot(D_mu, D_tex) - detector strength|: fine {ef:.3g}, coarse {ec:.3g}")
    if max(max(ef, ec) for _, ef, ec in res) > 1e-2:
        raise SystemExit("components do not reproduce the detector's strength")


def cmd_cache(args):
    (CACHE / "me").mkdir(parents=True, exist_ok=True)
    jobs = []
    for name in getattr(args, "sets", None) or ("dev", "heldout"):
        cfg = set_config(name)
        jobs += [(s, cfg["img"][s], cfg["isd"][s], cfg["det"] / f"{s}.npz", CACHE / "me") for s in cfg["stems"]]
    with ProcessPoolExecutor(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        res = list(ex.map(_cache_one, jobs))
    for s, eq, nd in res:
        print(s, "material edges bit-identical to the saved masks" if eq else f"DIFF {nd} px")
    if not all(eq for _, eq, _ in res):
        raise SystemExit("material-detector cache does not reproduce the saved masks")


# ---------------------------------------------------------------- helpers
def unpack(z, k, shape):
    return np.unpackbits(z[k])[:shape[0] * shape[1]].reshape(shape).astype(bool)


def load_probe(stem, shape):
    z = np.load(CACHE / "step" / f"{stem}_step.npz")
    P = dict(L=z["L"], valid=unpack(z, "valid", shape))
    for s in (2, 4, 8, 16):
        for k in ("canny", "acc"):
            P[f"{k}_{s}"] = unpack(z, f"{k}_{s}", shape)
        for k in ("mag", "test", "Sa", "ori"):
            P[f"{k}_{s}"] = z[f"{k}_{s}"].astype(np.float32)
        P[f"k_{s}"] = float(z[f"k_{s}"])
    return P


def geo(q):
    a = np.array([float(q["a_row"]), float(q["a_col"])])
    b = np.array([float(q["b_row"]), float(q["b_col"])])
    L = float(np.linalg.norm(b - a))
    u = (b - a) / max(L, 1e-9)
    return a, b, L, u


def line_samples(q, ext, step=0.5):
    a, b, L, u = geo(q)
    t = np.arange(-ext, L + ext + 1e-9, step)
    return t, a[0] + t * u[0], a[1] + t * u[1]


def samp(img, rr, cc, order=1):
    return ndi.map_coordinates(img, [rr, cc], order=order, mode="nearest")


def band_pixels(q, shape, tol=1.0, ext=0.0):
    """Pixels within tol px of the A-B segment (optionally extended by ext px at both ends) and their position t."""
    a, b, L, u = geo(q)
    a2, b2 = a - ext * u, b + ext * u
    H, W = shape
    r0, r1 = int(max(np.floor(min(a2[0], b2[0]) - tol), 0)), int(min(np.ceil(max(a2[0], b2[0]) + tol), H - 1))
    c0, c1 = int(max(np.floor(min(a2[1], b2[1]) - tol), 0)), int(min(np.ceil(max(a2[1], b2[1]) + tol), W - 1))
    rr, cc = np.mgrid[r0:r1 + 1, c0:c1 + 1]
    rr, cc = rr.ravel(), cc.ravel()
    t = (rr - a[0]) * u[0] + (cc - a[1]) * u[1]
    tc = np.clip(t, -ext, L + ext)
    d = np.hypot(rr - a[0] - tc * u[0], cc - a[1] - tc * u[1])
    ok = d <= tol + 1e-9
    return rr[ok], cc[ok], t[ok], d[ok]


def seg_dist_window(q, shape, rad):
    """(rr, cc, dist to the segment) for all pixels within rad px of the segment."""
    rr, cc, t, d = band_pixels(q, shape, tol=rad)
    return rr, cc, d


def orient_map(mask, sigma=1.0, rho=2.0):
    """Normal orientation (radians, mod pi) of a thin binary edge mask from the structure tensor."""
    f = ndi.gaussian_filter(mask.astype(np.float32), sigma)
    gy, gx = np.gradient(f)
    Jxx, Jyy, Jxy = (ndi.gaussian_filter(x, rho) for x in (gx * gx, gy * gy, gx * gy))
    return (0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)) % np.pi


def fit_band_width(s_abs, S_full):
    """w minimizing sum_sigma (|s(sigma)| - S_full erf(w / (2 sqrt 2 sigma)))^2 over sigma 2/4/8; None if no step."""
    if not np.isfinite(S_full) or S_full < 0.02:
        return None
    ws = np.geomspace(0.25, 256, 3000)
    sig = np.array([2.0, 4.0, 8.0])
    pred = S_full * erf(ws[:, None] / (2 * np.sqrt(2) * sig[None]))
    err = ((pred - np.array(s_abs)[None]) ** 2).sum(1)
    return float(ws[int(np.argmin(err))])


# ---------------------------------------------------------------- per-image descriptors
def _desc_one(job):
    cv2.setNumThreads(1)
    import candidates as CA
    import importance as IM
    import major_diag as MD
    import mconf_decomp as MCD
    import m_confusion as MC
    import pairs_score as PS
    from scipy.spatial import cKDTree
    setname, stem, cfg = job
    D = MCD.load_image_set(cfg["img"][stem], cfg["isd"][stem], cfg["det"] / f"{stem}.npz", cfg["geom"], stem)
    img, il, gw = D["img"], D["il"], D["gw"]
    H, W = il.shape
    zdet = np.load(cfg["det"] / f"{stem}.npz")
    mat = zdet["material"].astype(bool)
    amb = zdet["ambiguous"].astype(bool) if "ambiguous" in zdet.files else np.zeros_like(il)
    raw = np.load(cfg["raw"] / f"{stem}.npz")["illum"].astype(bool)
    me = np.load(CACHE / "me" / f"{stem}_me.npz")
    fine, coarse, support = me["fine"].astype(np.float32), me["coarse"].astype(np.float32), me["support"].astype(bool)
    sp_ = np.load(CACHE / "me" / f"{stem}_supp.npz")
    supp = {k: sp_[k] for k in sp_.files}
    edt_final = C.dist_to(supp["final"].astype(bool))
    cmp_ = np.load(CACHE / "me" / f"{stem}_comp.npz")
    comp = {k: cmp_[k].astype(np.float32) for k in ("fine_mu", "fine_tex", "coarse_mu", "coarse_tex")}
    pr = load_probe(stem, (H, W))
    zg = np.load(Path(cfg["geom"]) / f"{stem}.npz")
    sky = CA.load_geom(cfg["geom"], stem, (H, W))[1]
    up = lambda a: cv2.resize(a.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    lap_key = "laplacian_w_fallback" if "laplacian_w_fallback" in zg.files else "laplacian_w_net"
    ch = {"depth": up(zg["depth_w_net"]), "fold": up(zg["fold_w_net"]), "laplacian": up(zg[lap_key])}
    w_nl = np.minimum(ch["depth"], ch["fold"])            # geometric weight if Laplacian relaxation were restricted
    dem = zg["depth_edge_mask"].astype(bool)
    nvalid = zg["normal_valid"].astype(bool)
    Dn = zg["D"].astype(np.float64)
    Hn, Wn = Dn.shape
    sky_n = zg["sky_mask"].astype(bool)
    dvals = np.sort(Dn[np.isfinite(Dn) & ~sky_n].ravel())
    nhat = zg["n_hat"].astype(np.float32)
    sat = (img >= SAT_V).any(-1)
    soft = CA.soft_map(il, amb)
    w_illum = 1 - (1 - CA.OUTPUT["w_min"]) * soft
    edt_mat, edt_raw, edt_sat = C.dist_to(mat), C.dist_to(raw), C.dist_to(sat)
    edt_il = C.dist_to(il)
    Lsig = {sg: IM.smooth(IM.lum(img), sg) for sg in (2.0, 4.0, 8.0)}
    L2 = Lsig[2.0]
    g2r, g2c = np.gradient(L2)
    # orientation-aware subtraction (item 8): raw pixels within 4 px of a material edge pixel whose normal is < 20 deg
    # from the raw pixel's normal
    om, osr = orient_map(mat), orient_map(raw)
    # orientation-aware: drop raw pixels within k px of a material edge pixel whose normal is < 20 deg from theirs
    # (k = 4 as first queued; 6 and 8 added 2026-11-11)
    mp = np.argwhere(mat)
    tree = cKDTree(mp) if len(mp) else None
    par = {k: np.zeros_like(raw) for k in (4, 6, 8)}
    near8 = raw & (edt_mat <= 8)
    if tree is not None and near8.any():
        rp = np.argwhere(near8)
        for (r, c), idx in zip(rp, tree.query_ball_point(rp, 8.0)):
            if idx:
                idx = np.array(idx)
                dth = np.degrees(np.abs(((om[mp[idx, 0], mp[idx, 1]] - osr[r, c]) + np.pi / 2) % np.pi - np.pi / 2))
                dd = np.hypot(mp[idx, 0] - r, mp[idx, 1] - c)
                for k in (4, 6, 8):
                    par[k][r, c] = bool(((dth < 20) & (dd <= k)).any())
    variants = {"r2": raw & ~(edt_mat <= 2), "r3": raw & ~(edt_mat <= 3), "r4": raw & ~(edt_mat <= 4)}
    variants["orient"] = variants["r2"] & ~par[4]
    variants["orient6"] = variants["r2"] & ~par[6]
    variants["orient8"] = variants["r2"] & ~par[8]
    assert np.array_equal(variants["r2"], il), f"{stem}: raw & ~(dist <= 2) != step - material"
    vlab = {k: ndi.label(v, structure=np.ones((3, 3)))[0] for k, v in variants.items()}
    vsoft = {k: 1 - (1 - CA.OUTPUT["w_min"]) * CA.soft_map(v, np.zeros_like(v)) for k, v in variants.items()}
    pairs = [q for q in cfg["pairs"] if q["image"] == stem]
    i_pairs = [q for q in pairs if q["type"] == "i"]
    # image references for LABEL? (oracle from i pairs)
    s_img = float(np.median([abs(float(q["dpar"])) for q in i_pairs])) if i_pairs else float("nan")
    Iref = []
    for q in i_pairs:
        A = MD.patch(img, int(q["a_row"]), int(q["a_col"]), int(q["half_a"]))
        B = MD.patch(img, int(q["b_row"]), int(q["b_col"]), int(q["half_b"]))
        if A is not None and B is not None:
            Iref.append((A.mean(), B.mean()))
    lit_ref = float(np.median([x[0] for x in Iref])) if Iref else float("nan")
    sh_ref = float(np.median([x[1] for x in Iref])) if Iref else float("nan")
    recs = []
    for q in pairs:
        a, b, L, u = geo(q)
        ha, hb = int(q["half_a"]), int(q["half_b"])
        s_ = {sg: IM.pair_s(Lsig[sg], q, sg) for sg in (2.0, 4.0, 8.0)}
        dp = np.array([float(q[k]) for k in ("dp_R", "dp_G", "dp_B")])
        S_full = abs(float(dp.mean()))
        r = dict(set=setname, image=stem, t=str(q["t"]), type=q["type"], w2=abs(s_[2.0][0]), w4=abs(s_[4.0][0]),
                 w8=abs(s_[8.0][0]), S_full=S_full, patch_ok=str(q.get("patch_ok", "")) == "True",
                 angle_folded=float(q["isd_angle_folded"]), dpar=float(q["dpar"]), dperp=float(q["dperp"]),
                 hit=bool(PS.near_segment(q, il)), hit_raw=bool(PS.near_segment(q, raw)))
        r["angle_nan"] = not np.isfinite(r["angle_folded"])
        # ---- located edge: i/b max |grad L_4| (importance), m the m_confusion boundary
        if q["type"] == "m":
            mr = MCD.m_record(q, img, D["p"], D["noise"], D["isd"], il, D["lab"], gw, D["Ls"])
            r.update({k: mr[k] for k in ("called", "at_boundary", "cat", "geom_cover", "harmful", "harmful_strict",
                                         "n_boundary_px", "n_boundary_px_uncovered", "sigma_dark", "boundary_from")})
            r["ds"] = mr.get("ds")
            te = mr["s_boundary"]
        else:
            IA, sA = MC.side_stats(img, D["noise"], int(q["a_row"]), int(q["a_col"]), ha)
            IB, sB = MC.side_stats(img, D["noise"], int(q["b_row"]), int(q["b_col"]), hb)
            r["sigma_dark"] = float(sA if IA < IB else sB)
            te = s_[4.0][1]
        r["edge_pos"] = float(te)
        er, ec = a[0] + te * u[0], a[1] + te * u[1]
        # ---- thin band (item 2)
        r["ratio82"] = r["w8"] / max(r["w2"], 1e-9)
        r["band_w_fit"] = fit_band_width([r["w2"], r["w4"], r["w8"]], S_full)
        tt, lr, lc = line_samples(q, 24.0)
        prof = samp(L2, lr, lc)
        LA = float(np.median(prof[np.abs(tt) <= max(ha, 1)]))
        LB = float(np.median(prof[np.abs(tt - L) <= max(hb, 1)]))
        far_a = float(np.median(prof[tt <= -2])) if (tt <= -2).any() else LA
        far_b = float(np.median(prof[tt >= L + 2])) if (tt >= L + 2).any() else LB
        step_ab = LB - LA
        band_side = None
        if abs(step_ab) > 1e-6:
            if abs(far_b - LA) < 0.5 * abs(step_ab):
                band_side = "B"
            elif abs(far_a - LB) < 0.5 * abs(step_ab):
                band_side = "A"
        if band_side == "B":
            r["polarity"] = "dark band" if LB < LA else "bright band"
        elif band_side == "A":
            r["polarity"] = "dark band" if LA < LB else "bright band"
        else:
            r["polarity"] = "step"
        r["band_side"] = band_side
        # ---- raw-step crossings along the segment extended by 8 px: paired opposite-polarity edges within 8 px
        rr_, cc_, t_, d_ = band_pixels(q, (H, W), tol=1.0, ext=8.0)
        on = raw[rr_, cc_]
        cr = []
        if on.any():
            ts = np.sort(t_[on])
            groups = np.split(ts, np.flatnonzero(np.diff(ts) > 2) + 1)
            for g in groups:
                tm = float(np.mean(g))
                pr_, pc_ = a[0] + tm * u[0], a[1] + tm * u[1]
                gu = float(samp(g2r, [pr_], [pc_])[0] * u[0] + samp(g2c, [pr_], [pc_])[0] * u[1])
                cr.append((tm, np.sign(gu)))
        pairs_x = [(x[0], y[0]) for i_, x in enumerate(cr) for y in cr[i_ + 1:] if x[1] * y[1] < 0 and abs(x[0] - y[0]) <= 8]
        r["paired_edge"] = bool(pairs_x)
        if pairs_x:
            best = min(pairs_x, key=lambda p_: min(abs(p_[0] - te), abs(p_[1] - te)))
            r["seam_width"] = float(abs(best[0] - best[1]))
        else:
            r["seam_width"] = None
        r["raw_crossings"] = [round(x[0], 1) for x in cr]
        # ---- dark dip near the located edge in the unsmoothed log luma (seam / joint / groove)
        t1, r1, c1 = line_samples(q, 8.0, step=0.5)
        pl = samp(pr["L"].astype(np.float64), r1, c1)
        win = np.abs(t1 - te) <= 6
        r.update(dip_depth=0.0, dip_width=None, dip_pos=None)
        best_dip = None
        for j in np.flatnonzero(win):
            if j < 2 or j > len(pl) - 3 or pl[j] > pl[j - 2:j + 3].min():
                continue                                   # true local minimum (within +-1 px) only
            tm, m0 = float(t1[j]), float(pl[j])
            lf = pl[(t1 >= tm - 8) & (t1 <= tm - 2)]
            rf = pl[(t1 >= tm + 2) & (t1 <= tm + 8)]
            if not len(lf) or not len(rf):
                continue
            depth = float(min(lf.max(), rf.max()) - m0)
            if best_dip is None or depth > best_dip[0]:
                best_dip = (depth, j, tm, m0)
        if best_dip is not None:
            depth, j, tm, m0 = best_dip
            half = m0 + depth / 2
            k0 = j
            while k0 > 0 and pl[k0 - 1] < half:
                k0 -= 1
            k1 = j
            while k1 < len(pl) - 1 and pl[k1 + 1] < half:
                k1 += 1
            r.update(dip_depth=depth, dip_width=float(t1[k1] - t1[k0] + 0.5), dip_pos=tm, dip_edges=(float(t1[k0]), float(t1[k1])))
            # continuity (approved 2026-11-11): the same dip in profiles offset +-3 px along the boundary
            tv = np.array([-u[1], u[0]])
            cont = []
            for off in (-3.0, 3.0):
                pls = samp(pr["L"].astype(np.float64), r1 + off * tv[0], c1 + off * tv[1])
                ns = np.abs(t1 - tm) <= 1
                js = int(np.flatnonzero(ns)[np.argmin(pls[ns])])
                lfs = pls[(t1 >= t1[js] - 8) & (t1 <= t1[js] - 2)]
                rfs = pls[(t1 >= t1[js] + 2) & (t1 <= t1[js] + 8)]
                cont.append(float(min(lfs.max(), rfs.max()) - pls[js]) if len(lfs) and len(rfs) else 0.0)
            r["dip_cont_depths"] = cont
            r["dip_cont"] = bool(min(cont) >= 0.5 * depth)
            flank = np.concatenate([pl[(t1 >= tm - 8) & (t1 <= tm - 2)], pl[(t1 >= tm + 2) & (t1 <= tm + 8)]])
            r["dip_rough"] = float(1.4826 * np.median(np.abs(np.diff(flank)))) if len(flank) > 2 else float("nan")
            lA = float(np.median(pl[np.abs(t1) <= max(ha, 1)]))
            lB = float(np.median(pl[np.abs(t1 - L) <= max(hb, 1)]))
            r["dip_below_sides"] = float(min(lA, lB) - m0)
            rr_, cc_, t_, _ = band_pixels(q, (H, W), tol=1.0, ext=8.0)
            ts_ = np.sort(t_[il[rr_, cc_]])
            sm_x = [float(np.mean(g)) for g in np.split(ts_, np.flatnonzero(np.diff(ts_) > 2) + 1)] if len(ts_) else []
            r["smm_dip_edge_dist"] = min((min(abs(x - r["dip_edges"][0]), abs(x - r["dip_edges"][1])) for x in sm_x), default=None)
            r["smm_on_dip_edge"] = r["smm_dip_edge_dist"] is not None and r["smm_dip_edge_dist"] <= 3
        r.setdefault("dip_cont", False)
        r["dark_dip"] = bool(r["dip_width"] is not None and r["dip_width"] <= 6 and r.get("dip_below_sides", 0) >= 0.3
                             and r["dip_depth"] >= max(0.3, 4 * r.get("dip_rough", np.inf)) and r.get("smm_on_dip_edge", False))
        # ---- distances, offsets
        rp_ = np.stack([a[0] + np.arange(0, L + 1e-9, 0.5) * u[0], a[1] + np.arange(0, L + 1e-9, 0.5) * u[1]])
        r["d_raw"] = float(samp(edt_raw, rp_[0], rp_[1]).min())
        r["d_mat"] = float(samp(edt_mat, rp_[0], rp_[1]).min())
        r["raw_within3"] = r["d_raw"] <= 3
        segpx = MC.seg_hits(q, il, tol=3.0)
        r["smm_within3"] = bool(len(segpx))
        segraw3 = MC.seg_hits(q, raw, tol=3.0)
        r["sub_near"] = bool((r["hit_raw"] and not r["hit"]) or (len(segraw3) and not len(segpx)))
        # surviving step pixels at the boundary (within 1 px of segment, within 2 px of the located edge)
        det_px = MC.seg_hits(q, il)
        bnd_px = np.zeros((0, 2), int)
        if len(det_px):
            tp = (det_px[:, 0] - a[0]) * u[0] + (det_px[:, 1] - a[1]) * u[1]
            bnd_px = det_px[np.abs(tp - te) <= 2]
            bpx = det_px[np.abs(tp - te) <= 2] if q["type"] == "m" and r.get("at_boundary") else det_px
            r["mat_offset"] = float(edt_mat[bpx[:, 0], bpx[:, 1]].min()) if len(bpx) else None
        else:
            r["mat_offset"] = None
        # ---- per-channel edge positions (log R, G, B) within +-4 px of the located edge: CA fringe check (2026-11-11)
        tc_, rc_, cc_ = line_samples(q, 8.0, step=0.25)
        nb = np.abs(tc_ - te) <= 4
        pos_ = []
        for k in range(3):
            g_ = np.abs(np.gradient(samp(D["p"][..., k], rc_, cc_), 0.25))
            pos_.append(float(tc_[nb][np.argmax(g_[nb])]) if nb.any() else float("nan"))
        r["chan_edge_pos"] = pos_
        r["chan_edge_spread"] = float(np.nanmax(pos_) - np.nanmin(pos_)) if nb.any() else None
        # ---- step across the surviving detection (P-PARALLEL physical test, 2026-11-11): log-RGB medians over two
        #      windows 2-5 px on either side of the nearest detection along the segment (3 parallel lines 1 px apart),
        #      split along the map ISD (midpoint) and in-plane, as the pair statistics (D = chroma gap / floor)
        r.update(det_step_par=None, det_step_D=None)
        if q["type"] == "m" and r.get("ds") is not None:
            td = te + r["ds"]
            tvec = np.array([-u[1], u[0]])
            side = []
            for lo_, hi_ in ((-5, -2), (2, 5)):
                ts_ = np.arange(td + lo_, td + hi_ + 1e-9, 0.5)
                vals = []
                for off in (-1.0, 0.0, 1.0):
                    rr_s, cc_s = a[0] + ts_ * u[0] + off * tvec[0], a[1] + ts_ * u[1] + off * tvec[1]
                    vals.append(np.stack([samp(D["p"][..., k], rr_s, cc_s) for k in range(3)], 1))
                side.append(np.median(np.concatenate(vals, 0), 0))
            mr2, mc2 = int(round((a[0] + b[0]) / 2)), int(round((a[1] + b[1]) / 2))
            nv = D["isd"][mr2, mc2] / max(np.linalg.norm(D["isd"][mr2, mc2]), 1e-12)
            dd = side[1] - side[0]
            par = float(dd @ nv)
            perp = float(np.sqrt(max(dd @ dd - par ** 2, 0)))
            r.update(det_step_par=par, det_step_D=max(0.0, perp - ALPHA * abs(par)) / FLOOR)
        # ---- parallel double edge (P-PARALLEL, 2026-11-11): material edge at the located edge, step line parallel to it
        r["mat_at_edge"] = bool(float(samp(edt_mat, [er], [ec])[0]) <= 2)
        r["par_angle_deg"] = None
        if len(det_px) and tree is not None:
            k_ = int(np.argmin(np.abs(tp - te)))
            sp_r, sp_c = det_px[k_]
            dm_, im_ = tree.query([er, ec])
            mr_, mc_ = mp[im_]
            r["par_angle_deg"] = float(np.degrees(abs(((om[mr_, mc_] - osr[sp_r, sp_c]) + np.pi / 2) % np.pi - np.pi / 2)))
        # ---- zone around the located edge: segment band within 2 px along it
        zr, zc, zt, _ = band_pixels(q, (H, W), tol=1.0)
        zsel = np.abs(zt - te) <= 2
        zr, zc = zr[zsel], zc[zsel]
        if len(zr):
            r["fine_D"] = float(fine[zr, zc].max())
            r["coarse_D"] = float(coarse[zr, zc].max())
            jf, jc = int(np.argmax(fine[zr, zc])), int(np.argmax(coarse[zr, zc]))
            r.update(fine_Dmu=float(comp["fine_mu"][zr[jf], zc[jf]]), fine_Dtex=float(comp["fine_tex"][zr[jf], zc[jf]]),
                     coarse_Dmu=float(comp["coarse_mu"][zr[jc], zc[jc]]), coarse_Dtex=float(comp["coarse_tex"][zr[jc], zc[jc]]))
            r["support"] = bool(support[zr, zc].any())
            r["geom_zone"] = bool((gw[zr, zc] < 0.5).any())
            r["geom_channels"] = [k for k, v in ch.items() if (v[zr, zc] < 0.5).any()]
            r["w_illum_min"] = float(w_illum[zr, zc].min())
            r["harm_weight"] = bool(((w_illum[zr, zc] < 0.5) & (gw[zr, zc] >= 0.5)).any())
            r["w_illum_lt05"] = bool((w_illum[zr, zc] < 0.5).any())
            r["dist_bnd_to_det"] = float(samp(edt_il, [er], [ec])[0])   # located boundary point -> nearest step - material pixel (H33 input)
            # material-edge suppression stage at the boundary (2026-11-11)
            zm = np.zeros((H, W), bool)
            zm[zr, zc] = True
            zd = cv2.dilate(zm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            fc = supp["fcand"].astype(bool) & zd
            if float(edt_final[zr, zc].min()) <= 2:
                stage = "kept: material edge at the boundary"
            elif not fc.any():
                stage = "fine NMS: no peak above lo"
            elif not (fc & supp["support"].astype(bool)).any():
                stage = ("coarse hysteresis" if (fc & supp["support_nohyst"].astype(bool)).any() else
                         "coarse min length" if (fc & supp["support_nolen"].astype(bool)).any() else "no coarse candidate")
            else:
                stage = "fine min length"
            r["supp_stage"] = stage
            fcs = fc & supp["support"].astype(bool)
            r["supp_fine_len"] = int(supp["flen"][fcs].max()) if fcs.any() else 0     # longest piece within support
            r["supp_fine_peak"] = bool(fc.any())
            r["supp_support"] = bool((fc & supp["support"].astype(bool)).any())
            # if Laplacian relaxation were restricted (geometry = depth and fold only)
            r["geom_zone_nolap"] = bool((w_nl[zr, zc] < 0.5).any())
            r["harm_weight_nolap"] = bool(((w_illum[zr, zc] < 0.5) & (w_nl[zr, zc] >= 0.5)).any())
        else:
            r.update(fine_Dmu=0.0, fine_Dtex=0.0, coarse_Dmu=0.0, coarse_Dtex=0.0)
            r.update(fine_D=0.0, coarse_D=0.0, support=False, geom_zone=False, geom_channels=[], w_illum_min=1.0,
                     harm_weight=False, w_illum_lt05=False, geom_zone_nolap=False, harm_weight_nolap=False, dist_bnd_to_det=None,
                     supp_stage=None, supp_fine_len=0, supp_fine_peak=False, supp_support=False)
        if q["type"] == "m":
            bnd = bool(r["called"] and r["at_boundary"])
            r["harm_nolap"] = bnd and not r["geom_zone_nolap"]
            r["harm_nolap_strict"] = bnd and bool(len(bnd_px) and (w_nl[bnd_px[:, 0], bnd_px[:, 1]] >= 0.5).any())
        # ---- is the geometric cover real? depth edge near the located edge, normal change across it (net res)
        rn_, cn_ = int(min(er * Hn / H, Hn - 1)), int(min(ec * Wn / W, Wn - 1))
        r["depth_edge_near"] = bool(dem[max(rn_ - 3, 0):rn_ + 4, max(cn_ - 3, 0):cn_ + 4].any())
        pa_, pb_ = (er - 6 * u[0], ec - 6 * u[1]), (er + 6 * u[0], ec + 6 * u[1])
        nn = []
        for pr_r, pr_c in (pa_, pb_):
            i_, j_ = int(np.clip(pr_r * Hn / H, 0, Hn - 1)), int(np.clip(pr_c * Wn / W, 0, Wn - 1))
            nn.append((nhat[i_, j_].astype(np.float64), bool(nvalid[i_, j_])))
        if nn[0][1] and nn[1][1]:
            n0, n1 = nn[0][0] / max(np.linalg.norm(nn[0][0]), 1e-9), nn[1][0] / max(np.linalg.norm(nn[1][0]), 1e-9)
            r["normal_change_deg"] = float(np.degrees(np.arccos(np.clip(n0 @ n1, -1, 1))))
        else:
            r["normal_change_deg"] = None
        # ---- thin-band misses: which band edge did the raw step fire on? (approved 2026-11-11)
        if q["type"] != "m":
            t3, r3, c3 = line_samples(q, 16.0, step=0.25)
            p3 = samp(pr["L"].astype(np.float64), r3, c3)
            g3 = np.gradient(p3, 0.25)
            nr_ = np.abs(t3 - te) <= 3
            j3 = int(np.flatnonzero(nr_)[np.argmax(np.abs(g3[nr_]))])
            sg3 = np.sign(g3[j3])
            far_ = (np.abs(t3 - t3[j3]) >= 2) & (np.abs(t3 - t3[j3]) <= 14) & (np.sign(g3) == -sg3)
            r["near_edge_pos"] = float(t3[j3])
            r["far_edge_pos"] = float(t3[int(np.flatnonzero(far_)[np.argmax(np.abs(g3[far_]))])]) if far_.any() else None
            rr4, cc4, t4, _ = band_pixels(q, (H, W), tol=1.0, ext=16.0)
            ts4 = np.sort(t4[raw[rr4, cc4]])
            x4 = [float(np.mean(g)) for g in np.split(ts4, np.flatnonzero(np.diff(ts4) > 2) + 1)] if len(ts4) else []
            if any(abs(x - r["near_edge_pos"]) <= 2 for x in x4):
                r["raw_edge"] = "near"
            elif r["far_edge_pos"] is not None and any(abs(x - r["far_edge_pos"]) <= 2 for x in x4):
                r["raw_edge"] = "far"
            else:
                r["raw_edge"] = "neither (parallel run)" if (not x4 and r["d_raw"] <= 3) else "neither"
            r["raw_crossings_ext16"] = [round(x, 1) for x in x4]
        # ---- chroma gap (item 6), pair-based, relative to the floor
        gap = max(0.0, r["dperp"] - ALPHA * abs(r["dpar"]))
        r["chroma_gap"] = gap
        r["D_pair"] = gap / FLOOR
        r["det_class"] = "no chroma evidence" if r["D_pair"] < LO else "evidence present" if r["D_pair"] >= HI else "weak evidence"
        r["det_class_fine"] = "no chroma evidence" if r["fine_D"] < LO else "evidence present" if r["fine_D"] >= HI else "weak evidence"
        r["angle_class"] = ("dark/noisy" if r["sigma_dark"] >= MC.NOISY else "lightness-like" if r["angle_folded"] <= 15
                            else "chromatic")
        # ---- saturation (item 12)
        def frac(rc, h):
            sl = (slice(max(rc[0] - h, 0), rc[0] + h + 1), slice(max(rc[1] - h, 0), rc[1] + h + 1))
            return float(sat[sl].mean())
        r["sat_A"] = frac((int(q["a_row"]), int(q["a_col"])), ha)
        r["sat_B"] = frac((int(q["b_row"]), int(q["b_col"])), hb)
        yy, xx = np.mgrid[max(int(er) - 12, 0):min(int(er) + 13, H), max(int(ec) - 12, 0):min(int(ec) + 13, W)]
        disk = np.hypot(yy - er, xx - ec) <= 12
        r["sat_zone"] = float(sat[yy[disk], xx[disk]].mean()) if disk.any() else 0.0
        r["max_zone"] = int(img[yy[disk], xx[disk]].max()) if disk.any() else 0
        r["sat_touch"] = r["sat_A"] > 0 or r["sat_B"] > 0 or r["sat_zone"] > 0
        # valid (0 < I < 65000, all channels) fraction in the material test's half-disks at the located edge, normal = u
        for rad, guard, nm in ((4.0, 1.5, "fine"), (12.0, 2.0, "coarse")):
            yy2, xx2 = np.mgrid[max(int(er - rad) - 1, 0):min(int(er + rad) + 2, H), max(int(ec - rad) - 1, 0):min(int(ec + rad) + 2, W)]
            dd = np.hypot(yy2 - er, xx2 - ec) <= rad
            sp_ = (yy2 - er) * u[0] + (xx2 - ec) * u[1]
            ok_ = np.all((img[yy2, xx2] > 0) & (img[yy2, xx2] < SAT_V), -1)
            fr = [float(ok_[dd & (sp_ < -guard)].mean()) if (dd & (sp_ < -guard)).any() else 1.0,
                  float(ok_[dd & (sp_ > guard)].mean()) if (dd & (sp_ > guard)).any() else 1.0]
            r[f"valid_{nm}"] = min(fr)
        r["sat_invalid"] = r["valid_fine"] < 0.5 or r["valid_coarse"] < 0.5
        # ---- clutter (item 10): raw-step density 2-10 px from the segment
        wr, wc, wd = seg_dist_window(q, (H, W), 10.0)
        ann = (wd > 2) & (wd <= 10)
        r["clutter"] = float(raw[wr[ann], wc[ann]].mean()) if ann.any() else 0.0
        # ---- far field (item 11): depth percentile at the segment midpoint
        mr_, mc_ = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        dn = float(Dn[min(int(mr_ * Hn / H), Hn - 1), min(int(mc_ * Wn / W), Wn - 1)])
        r["depth"] = dn
        r["depth_pct"] = float(100 * np.searchsorted(dvals, dn) / max(len(dvals), 1)) if np.isfinite(dn) else None
        # ---- step-detector response near the located edge (probe), per sigma
        resp = {}
        for sg in (2, 4, 8, 16):
            k = pr[f"k_{sg}"]
            rr2, cc2, t2, _ = band_pixels(q, (H, W), tol=1.0)
            near = np.abs(t2 - te) <= 3
            if near.any():
                resp[sg] = dict(mag_over_k=float(pr[f"mag_{sg}"][rr2[near], cc2[near]].max() / k),
                                test=float(pr[f"test_{sg}"][rr2[near], cc2[near]].max()),
                                canny=bool(pr[f"canny_{sg}"][rr2[near], cc2[near]].any()),
                                acc=bool(pr[f"acc_{sg}"][rr2[near], cc2[near]].any()))
        r["step_resp"] = resp
        r["canny_any"] = any(v["canny"] for v in resp.values())
        r["test_max"] = max((v["test"] for v in resp.values()), default=0.0)
        r["mag_over_k_max"] = max((v["mag_over_k"] for v in resp.values()), default=0.0)
        # ---- best neutral S (i/b)
        if q["type"] in ("i", "b"):
            A = MD.patch(img, int(q["a_row"]), int(q["a_col"]), ha)
            B = MD.patch(img, int(q["b_row"]), int(q["b_col"]), hb)
            if A is not None and B is not None:
                S, a0, aS, _ = MD.best_S(A, B, MD.mid_n(D["isd"], q))
                r.update(S=float(S), angle0=round(a0, 2), angle_S=round(aS, 2), S_used=bool(S >= MD.S_MIN_USED and a0 - aS >= MD.ANG_GAIN_USED))
            else:
                r.update(S=None, angle0=None, angle_S=None, S_used=None)
        # ---- LABEL? inputs (m)
        if q["type"] == "m":
            A = MD.patch(img, int(q["a_row"]), int(q["a_col"]), ha)
            B = MD.patch(img, int(q["b_row"]), int(q["b_col"]), hb)
            if A is not None and B is not None:
                hi_, lo_ = max(A.mean(), B.mean()), min(A.mean(), B.mean())
                r.update(I_bright=float(hi_), I_dark=float(lo_))
            else:
                r.update(I_bright=None, I_dark=None)
            r.update(s_img=s_img, lit_ref=lit_ref, shadow_ref=sh_ref)
        # ---- variants (item 8) and item-9 three ways
        r["var"] = {}
        for k, v in variants.items():
            hv = bool(PS.near_segment(q, v))
            e = dict(hit=hv)
            if q["type"] == "m":
                mv = MCD.m_record(q, img, D["p"], D["noise"], D["isd"], v, vlab[k], gw, D["Ls"])
                hw = bool(len(zr) and ((vsoft[k][zr, zc] < 0.5) & (gw[zr, zc] >= 0.5)).any())
                e.update(at_boundary=bool(mv["called"] and mv["at_boundary"]), harmful=mv["harmful"],
                         harmful_strict=mv["harmful_strict"], harm_weight=hw)
            r["var"][k] = e
        if q["type"] == "m":
            ilx = il.copy()
            for (rc, h) in (((int(q["a_row"]), int(q["a_col"])), ha), ((int(q["b_row"]), int(q["b_col"])), hb)):
                ilx[max(rc[0] - h, 0):rc[0] + h + 1, max(rc[1] - h, 0):rc[1] + h + 1] = False
            mx = MCD.m_record(q, img, D["p"], D["noise"], D["isd"], ilx, D["lab"], gw, D["Ls"])
            r["nopatch"] = dict(called=mx["called"], at_boundary=bool(mx["called"] and mx["at_boundary"]),
                                harmful=mx["harmful"], harmful_strict=mx["harmful_strict"])
        recs.append(r)
    sat_share = float((il & (edt_sat <= 2)).sum() / max(il.sum(), 1))
    return dict(stem=stem, recs=recs, sat_share=sat_share, n_il=int(il.sum()), n_sat=int(sat.sum()))


# ---------------------------------------------------------------- taxonomy
# thresholds I set (walkthrough/TAXONOMY.md); the sensitivity analysis varies each by +-25%
PARAMS = dict(dip_depth=0.3, dip_rough_k=4.0, dip_wmax=6.0, dip_edge_tol=3.0, dip_below=0.3, sat_valid=0.5,
              thin_guard=0.6, label_band=1.5, near_max=4.0, dip_noise_k=4.0)
CASE_NOTES = DOC / "case_notes.json"


def thin_of(r, P=PARAMS):
    """Thin band: |s(8)|/|s(2)| < 0.4, or a fitted band width < 2 sigma* where |s| does attenuate (ratio < guard)."""
    return r["ratio82"] < 0.4 or (r["band_w_fit"] is not None and r["band_w_fit"] < THIN_W and r["ratio82"] < P["thin_guard"])


def dark_dip(r, P=PARAMS):
    if r.get("dip_width") is None or r.get("smm_dip_edge_dist") is None:
        return False
    return bool(r["dip_width"] <= P["dip_wmax"] and r.get("dip_below_sides", 0) >= P["dip_below"]
                and r["dip_depth"] >= max(P["dip_depth"], P["dip_rough_k"] * r.get("dip_rough", np.inf))
                and r["dip_depth"] >= P["dip_noise_k"] * r["sigma_dark"]            # noise guard (approved 2026-11-11)
                and r["smm_dip_edge_dist"] <= P["dip_edge_tol"])


def classify(r, order=None, P=PARAMS, note=None):
    """(primary class, flags) for a failure; (None, []) for non-failures. Rules: walkthrough/TAXONOMY.md."""
    fl = []
    if r["type"] in ("i", "b"):
        if r["hit"]:
            return None, []
        thin = thin_of(r, P)
        additive = bool(r.get("S_used")) and r.get("angle_S") is not None and r["angle_S"] <= 3.4
        if (r["sub_near"] or r["d_mat"] <= 2) and additive and r["type"] != "b":
            fl.append("R-ADD")
        if not r["hit_raw"] and thin:
            fl.append("R-THIN")
        far_edge = r.get("raw_edge") == "far" and thin          # far-edge label only for thin bands (approved 2026-11-11)
        if not r["hit_raw"] and 1 < r["d_raw"] <= 3 and not far_edge:
            fl.append("R-OFFSET")
        if not r["hit_raw"] and far_edge:
            fl.append("R-FAREDGE")                       # info flag: the raw step fired on the band's far edge
        if not r["hit_raw"] and (r["valid_fine"] < 0.5 or max(r["sat_A"], r["sat_B"]) >= 0.5):
            fl.append("R-SAT")                           # approved 2026-11-11: saturated input removed before Canny
        if r["sub_near"] and r["geom_zone"]:
            fl.append("R-COINC")
        if r["sub_near"] and not additive and r["type"] != "b" and r.get("angle0") is not None and r["angle0"] > 3.4:
            fl.append("R-ISD")
        if not r["hit_raw"] and not thin and (r["S_full"] < math.log(R_STEP) or not r["canny_any"] or r["test_max"] < math.log(R_STEP)):
            fl.append("R-WEAK")
        if ("R-ISD" in fl and r.get("angle0") is not None and r.get("angle_S") is not None
                and r["angle0"] - r["angle_S"] >= 2 and r["angle_S"] > 3.4):
            fl.append("R-ADD-PARTIAL")                   # approved 2026-11-11: additive term explains part of the ISD error
        prim = next((c for c in (order or R_ORDER) if c in fl), UNCL)
        if r["geom_zone"]:
            fl += latent_flags(r, "R")
        return prim, fl
    if not r["called"]:
        return None, []
    sat_inv = r["valid_fine"] < P["sat_valid"] or r["valid_coarse"] < P["sat_valid"]
    valid = not sat_inv
    # near the boundary (approved 2026-11-11): at the boundary, or the nearest detection 2-4 px off it (not in-patch)
    near = r["at_boundary"] or (r["cat"] != "2a" and r.get("ds") is not None and abs(r["ds"]) <= P["near_max"])
    thin_struct = thin_of(r, P) or (r["seam_width"] is not None and r["seam_width"] <= THIN_W)
    if near and valid and r["sigma_dark"] < 0.04 and r["det_class"] == "no chroma evidence" and r["fine_D"] < HI:
        fl.append("P-COLOURBLIND")
    elif near and valid and r["sigma_dark"] < 0.04 and r["det_class"] == "weak evidence" and r["fine_D"] < HI:
        fl += ["P-COLOURBLIND", "P-COLOURBLIND-WEAK"]      # provisional sub-flag (2026-11-11): lo <= pair chroma < hi
    if near and valid and r["sigma_dark"] >= 0.04:
        fl.append("P-DARK")
    if near and valid and r["fine_D"] >= HI and (not r["support"] or (thin_struct and (r["mat_offset"] is None or r["mat_offset"] > 5))):
        fl.append("P-GATING")
    elif (valid and not near and r["cat"] != "2a" and r.get("ds") is not None and abs(r["ds"]) <= 8
          and r.get("fine_Dmu", 0) >= HI and not r["support"]):
        fl += ["P-GATING", "P-GATING-OFFSET"]            # approved 2026-11-11: fine chroma term >= hi, no coarse support, step <= 8 px
    if near and valid and r["D_pair"] >= HI and r["fine_D"] < HI:
        fl.append("P-SCALE?")                            # provisional (2026-11-11): patch chroma, the fine pass is weak
    if near and valid and r["mat_offset"] is not None and 2 < r["mat_offset"] <= 5:
        fl.append("P-OFFSET")
    ds_ = abs(r["ds"]) if r.get("ds") is not None else None
    shadow_like = (r.get("det_step_D") is not None and r["det_step_D"] < LO and abs(r["det_step_par"]) >= math.log(R_STEP))
    if (valid and r["cat"] != "2a" and ds_ is not None and 2 < ds_ <= 12 and r.get("mat_at_edge")
            and r.get("par_angle_deg") is not None and r["par_angle_deg"] < 20 and shadow_like):
        fl.append("P-PARALLEL")                          # physical test (2026-11-11): a shadow-like parallel step within 12 px
    if sat_inv:
        fl.append("P-SAT")
    if dark_dip(r, P):
        fl.append("P-SEAM")
        if r.get("dip_rough") is not None and r["dip_rough"] > 0.1:
            fl.append("P-SEAM-TEX?")                      # soft flag (2026-11-11): textured flanks; the dip may be texture
    if r["cat"] == "2a":
        fl.append("P-PATCH")
    if r["cat"] != "2a" and r.get("ds") is not None and abs(r["ds"]) > 12:
        fl.append("P-REMOTE")                            # approved 2026-11-11: the segment crosses another edge far from the boundary
    if r["depth_pct"] is not None and r["depth_pct"] >= 90:
        fl.append("P-FAR")
    prim = next((c for c in (order or P_ORDER) if c in fl), UNCL)
    if r["geom_cover"]:
        fl.append("P-LATENT")
        fl += latent_flags(r)
    if label_flag(r, P) or (note or {}).get("label_verdict"):
        fl.append("P-LABEL?")
    if fold_shading(r):
        fl.append("P-FOLD-SHADING?")
    return prim, fl


def fold_shading(r):
    """P-FOLD-SHADING? (approved 2026-11-11; label semantics): an m pair with no or weak chroma evidence (pair D < hi),
    covered by the fold channel, with a normal change > 30 deg across the boundary: the lightness step may be
    orientation shading, an illumination change, so relaxing it is physically correct."""
    return bool(r["type"] == "m" and r["D_pair"] < HI and "fold" in r["geom_channels"]
                and r.get("normal_change_deg") is not None and r["normal_change_deg"] > 30)


def latent_flags(r, pre="P"):
    """Split of the geometric cover by channel (approved 2026-11-11): P-LATENT-LAP (Laplacian only) or P-LATENT-GEO
    (depth or fold), and LAP-FP? = Laplacian-only cover with no depth edge within 3 net px and a normal change < 10 deg."""
    lap_only = "depth" not in r["geom_channels"] and "fold" not in r["geom_channels"]
    out = [f"{pre}-LATENT-LAP" if lap_only else f"{pre}-LATENT-GEO"]
    if lap_only and not r.get("depth_edge_near") and r.get("normal_change_deg") is not None and r["normal_change_deg"] < 10:
        out.append("LAP-FP?")
    return out


def label_flag(r, P=PARAMS):
    """Possible label error (m pair): it looks like an i pair (no chroma evidence, |dpar| within 0.7-1.3 x the image's
    median i-pair |dpar|) or like a b pair (|dpar| >= 0.7 x that median, with chroma evidence), and in both cases its
    darker side is within x/÷1.5 of the image's shadow reference and its brighter side within x/÷1.5 of the lit one."""
    if r["type"] != "m" or r.get("I_dark") is None or not np.isfinite(r.get("s_img", float("nan"))) or not np.isfinite(r["dpar"]):
        return False
    near = lambda x, ref: ref > 0 and 1 / P["label_band"] <= x / ref <= P["label_band"]
    sides = near(r["I_dark"], r["shadow_ref"]) and near(r["I_bright"], r["lit_ref"])
    k = abs(r["dpar"]) / r["s_img"]
    i_like = r["det_class"] == "no chroma evidence" and 0.7 <= k <= 1.3
    b_like = r["det_class"] != "no chroma evidence" and k >= 0.7
    return bool(sides and (i_like or b_like))


def cmd_desc(args):
    OUT.mkdir(parents=True, exist_ok=True)
    notes_cases = json.loads(CASE_NOTES.read_text()) if CASE_NOTES.exists() else {}
    for name in getattr(args, "sets", None) or ("dev", "heldout"):
        cfg = set_config(name)
        jobs = [(name, s, cfg) for s in cfg["stems"]]
        with ProcessPoolExecutor(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
            res = list(ex.map(_desc_one, jobs))
        recs = [r for x in res for r in x["recs"]]
        # clutter decile per set
        cut = float(np.percentile([r["clutter"] for r in recs], 90))
        for r in recs:
            r["cluttered"] = r["clutter"] >= cut and r["clutter"] > 0
            r["far90"] = r["depth_pct"] is not None and r["depth_pct"] >= 90
            r["far80"] = r["depth_pct"] is not None and r["depth_pct"] >= 80
            r["failure"] = ("recall" if r["type"] != "m" and not r["hit"] else "precision" if r["type"] == "m" and r["called"] else "")
            note = notes_cases.get(r["t"])
            r["dark_dip"] = dark_dip(r)
            prim, fl = classify(r, note=note)
            r["class"], r["flags"] = prim, fl
            r["class_proposed"] = prim                      # the adopted order (kept for the review tool's field name)
            r["class_v0"] = classify(r, P_ORDER_V0 if r["type"] == "m" else None, note=note)[0]
            if note:
                r["case_note"] = note
            if r["type"] != "m" and not r["hit"]:
                r["miss_split"] = ("removed by material subtraction" if r["hit_raw"] else
                                   "fired nearby, gap or offset (1-3 px)" if r["d_raw"] <= 3 else "did not fire (> 3 px)")
        (OUT / f"desc_{name}.json").write_text(json.dumps(dict(recs=recs, clutter_cut=cut,
                                                              images=[dict(stem=x["stem"], sat_share=x["sat_share"], n_il=x["n_il"], n_sat=x["n_sat"]) for x in res]),
                                                         default=float))
        print(name, len(recs), "pairs; clutter cut", round(cut, 4))


# ---------------------------------------------------------------- review-tool fields and class sentences
def _f(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


CLASS_SENT = {
    "R-SAT": lambda d: f"R-SAT: the step detector's input is saturated at the edge (patches {d['sat_A']:.0%} / {d['sat_B']:.0%} saturated, test window {d['valid_fine']:.0%} valid), so its validity mask removes the edge before Canny.",
    "R-ADD": lambda d: f"R-ADD: a neutral additive term (best S {_f(d.get('S'), 0)} counts; angle {_f(d.get('angle0'), 1)} -> {_f(d.get('angle_S'), 1)} deg) explains the off-ISD step that produced the material edge here.",
    "R-THIN": lambda d: f"R-THIN: a {d['polarity']} about {_f(d['band_w_fit'])} px wide (|s(8)|/|s(2)| = {d['ratio82']:.2f}) is narrower than the step test's 12 px reach, so its far sample lands back on the surround.",
    "R-OFFSET": lambda d: f"R-OFFSET: the raw step fired {_f(d['d_raw'])} px off the segment.",
    "R-COINC": lambda d: f"R-COINC: depth, illumination and material change together; subtraction removed it but geometry ({', '.join(d['geom_channels'])}) relaxes it anyway.",
    "R-ISD": lambda d: f"R-ISD: the step is {_f(d.get('angle0'))} deg from the map ISD (> 3.4) and no additive term explains it.",
    "R-WEAK": lambda d: f"R-WEAK: the step is below the detector's thresholds (eq. 3 step {d['S_full']:.2f} log, best two-sided test {d['test_max']:.2f} vs ln 1.4 = 0.34).",
    "P-COLOURBLIND": lambda d: f"P-COLOURBLIND: {'weak' if d['D_pair'] >= LO else 'no'} chroma evidence (chroma gap {d['chroma_gap']:.3f}, pair D {d['D_pair']:.1f}; detector fine D {d['fine_D']:.1f} < 4).",
    "P-DARK": lambda d: f"P-DARK: the darker side's log noise ({d['sigma_dark']:.3f} >= 0.04) swamps the chroma test.",
    "P-GATING": lambda d: f"P-GATING: fine D {d['fine_D']:.1f} >= 4 but no coarse support where it matters (coarse D {d['coarse_D']:.1f}; structure about {_f(d['band_w_fit'])} px).",
    "P-OFFSET": lambda d: f"P-OFFSET: a material edge lies {_f(d['mat_offset'])} px from the surviving step pixels, outside the 2 px subtraction radius.",
    "P-SAT": lambda d: f"P-SAT: saturation leaves the material test {d['valid_fine']:.0%} / {d['valid_coarse']:.0%} valid pixels (fine / coarse half-disks).",
    "P-SEAM": lambda d: f"P-SEAM: a {_f(d['dip_width'])} px dark groove ({_f(d['dip_depth'], 2)} log deep) lies at the boundary and the step detector fires on its edge.",
    "P-PATCH": lambda d: "P-PATCH: the detections lie only inside a patch (texture or clutter under the patch).",
    "P-FAR": lambda d: f"P-FAR: far field (depth percentile {_f(d['depth_pct'], 0)}).",
    "P-SCALE?": lambda d: f"P-SCALE? (provisional): the patches show chroma (pair D {d['D_pair']:.1f} >= 4) but the detector's fine pass at the boundary is weak (fine D {d['fine_D']:.1f}; D_mu {_f(d.get('fine_Dmu'))}, D_tex {_f(d.get('fine_Dtex'))}).",
    "P-REMOTE": lambda d: f"P-REMOTE: the nearest detection on the segment is {_f(abs(d['ds']) if d.get('ds') is not None else None)} px from the material boundary; the long segment crosses another edge, and the boundary itself is not relaxed.",
    "P-PARALLEL": lambda d: f"P-PARALLEL: a material edge sits at the boundary and the surviving detection lies {_f(abs(d['ds']) if d.get('ds') is not None else None)} px off on a parallel ({_f(d.get('par_angle_deg'), 0)} deg), shadow-like step (along-ISD {_f(d.get('det_step_par'), 2)}, in-plane D {_f(d.get('det_step_D'), 1)} < 2): an adjacent illumination feature.",
}


def class_sentence(d):
    if not d.get("class"):
        return ""
    c, cp = d["class"], d.get("class_proposed") or d["class"]
    s = CLASS_SENT[c](d) if c in CLASS_SENT else "Unclassified: no taxonomy rule matched; needs review."
    n = d.get("case_note") or {}
    if n.get("label_verdict"):
        s += f" Owner's label verdict: {n['label_verdict']} ({n.get('reason', '')}); v2 not edited."
    if n.get("geom_note"):
        s += f" Geometry: {n['geom_note']}."
    extra = [f for f in d.get("flags", []) if f not in (c, cp)]
    if "P-LATENT" in extra:
        s += " Latent: geometry covers it today."
    if "P-LABEL?" in extra:
        s += " Possible label error (P-LABEL?, soft flag)."
    if "P-SEAM-TEX?" in extra or (c == "P-SEAM" and "P-SEAM-TEX?" in d.get("flags", [])):
        s += f" The flanks are textured (roughness {_f(d.get('dip_rough'), 3)} > 0.1 log): the dip may be texture (P-SEAM-TEX?, soft)."
    if "P-GATING-OFFSET" in extra:
        s += f" The surviving step pixel is {_f(abs(d['ds']) if d.get('ds') is not None else None)} px off (P-GATING-OFFSET)."
    if "R-ADD-PARTIAL" in extra:
        s += f" A neutral additive term explains part of the angle ({_f(d.get('angle0'))} -> {_f(d.get('angle_S'))} deg; R-ADD-PARTIAL)."
    if "P-FOLD-SHADING?" in extra:
        s += " Lightness-only across a real fold: possibly orientation shading (P-FOLD-SHADING?, label semantics)."
    if "P-COLOURBLIND-WEAK" in extra:
        s += " Weak chroma evidence (lo <= pair chroma < hi; provisional sub-flag)."
    if "P-PARALLEL" in extra:
        s += " Parallel double edge (P-PARALLEL flag)."
    if "LAP-FP?" in extra:
        s += " The cover is Laplacian-only on smooth depth (LAP-FP?)."
    if "R-FAREDGE" in extra:
        s += " The raw step fired on the band's far edge."
    other = [f for f in extra if f not in ("P-LATENT", "P-LABEL?", "LAP-FP?", "R-FAREDGE", "P-LATENT-LAP", "P-LATENT-GEO", "R-LATENT-LAP", "R-LATENT-GEO", "P-COLOURBLIND-WEAK", "P-PARALLEL", "P-GATING-OFFSET", "R-ADD-PARTIAL", "P-FOLD-SHADING?", "P-SEAM-TEX?")]
    if other:
        s += " Also: " + ", ".join(other) + "."
    return s


WT_FIELDS = ["class", "class_proposed", "class_v0", "case_note", "flags", "miss_split", "ratio82", "band_w_fit", "polarity", "paired_edge", "seam_width",
             "dip_depth", "dip_width", "dip_rough", "dark_dip", "S_full", "D_pair", "chroma_gap", "det_class", "det_class_fine", "angle_class",
             "fine_D", "coarse_D", "support", "mat_offset", "geom_zone", "geom_channels", "w_illum_min", "harm_weight",
             "sat_A", "sat_B", "sat_zone", "max_zone", "sat_touch", "valid_fine", "valid_coarse", "depth_pct", "far90", "clutter",
             "cluttered", "test_max", "mag_over_k_max", "canny_any", "d_raw", "d_mat", "raw_edge", "near_edge_pos", "far_edge_pos",
             "mat_at_edge", "par_angle_deg", "det_step_par", "det_step_D", "dist_bnd_to_det", "supp_stage", "supp_fine_len", "dip_cont", "chan_edge_spread", "fine_Dmu", "fine_Dtex", "coarse_Dmu", "coarse_Dtex", "geom_zone_nolap", "harm_nolap", "harm_nolap_strict", "harm_weight_nolap", "depth_edge_near", "normal_change_deg"]


def wt_fields(d):
    out = {k: d.get(k) for k in WT_FIELDS}
    out["sentence"] = class_sentence(d)
    return out


# ---------------------------------------------------------------- metrics
def metrics(R, mask_key=None):
    """Recall and precision metrics on a list of records (unweighted / |s(4)|-weighted)."""
    ib = [r for r in R if r["type"] in ("i", "b")]
    m = [r for r in R if r["type"] == "m"]
    get = (lambda r, k: r[k]) if mask_key is None else (lambda r, k: r["var"][mask_key][k] if k in r["var"][mask_key] else r[k])

    def rate(X, f):
        if not X:
            return (float("nan"), float("nan"))
        w = sum(r["w4"] for r in X)
        return (sum(bool(f(r)) for r in X) / len(X), sum(r["w4"] for r in X if f(r)) / max(w, 1e-12))
    if mask_key is None:
        return dict(n_ib=len(ib), n_m=len(m), recall=rate(ib, lambda r: r["hit"]), conf=rate(m, lambda r: r["called"]),
                    bnd=rate(m, lambda r: r["called"] and r["at_boundary"]), harm=rate(m, lambda r: r["harmful"]),
                    harm_s=rate(m, lambda r: r["harmful_strict"]), harm_w=rate(m, lambda r: r["harm_weight"]))
    v = lambda r: r["var"][mask_key]
    return dict(n_ib=len(ib), n_m=len(m), recall=rate(ib, lambda r: v(r)["hit"]), conf=rate(m, lambda r: v(r)["hit"]),
                bnd=rate(m, lambda r: v(r)["at_boundary"]), harm=rate(m, lambda r: v(r)["harmful"]),
                harm_s=rate(m, lambda r: v(r)["harmful_strict"]), harm_w=rate(m, lambda r: v(r)["harm_weight"]))


def fm(x):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.3f}"


def mrow(label, M):
    p = lambda k: f"{fm(M[k][0])} / {fm(M[k][1])}"
    return (f"| {label} | {M['n_ib']} | {p('recall')} | {M['n_m']} | {p('conf')} | {p('bnd')} | {p('harm')} | "
            f"{p('harm_s')} | {p('harm_w')} |")


MHDR = ["| subset | i/b | i+b recall | m | any-m confusion | boundary confusion | harmful zone | harmful strict | harmful weight |",
        "|---|---|---|---|---|---|---|---|---|"]


def scopes(name, R):
    out = [(f"{name}: all", R)]
    if name == "dev":
        out.append((f"{name}: without 084", [r for r in R if r["image"] != "taiwei_cui_084"]))
    return out


# ---------------------------------------------------------------- small cv2 plotting
def plot(series, path, title, xlabel, vlines=(), hlines=(), size=(900, 360), ylim=None):
    """series: list of (label, x, y, (b, g, r)); vlines: (x, label, colour); hlines: (y, label, colour)."""
    Wp, Hp = size
    m = dict(l=60, r=170, t=30, b=40)
    im = np.full((Hp, Wp, 3), 255, np.uint8)
    xs = np.concatenate([np.asarray(s[1], float) for s in series])
    ys = np.concatenate([np.asarray(s[2], float) for s in series] + [np.array([h[0] for h in hlines], float)])
    ys = ys[np.isfinite(ys)]
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = (float(ys.min()), float(ys.max())) if ylim is None else ylim
    if y1 - y0 < 1e-9:
        y1 = y0 + 1
    pad = 0.05 * (y1 - y0)
    y0, y1 = y0 - pad, y1 + pad
    X = lambda x: int(m["l"] + (x - x0) / max(x1 - x0, 1e-9) * (Wp - m["l"] - m["r"]))
    Y = lambda y: int(Hp - m["b"] - (y - y0) / (y1 - y0) * (Hp - m["t"] - m["b"]))
    cv2.rectangle(im, (m["l"], m["t"]), (Wp - m["r"], Hp - m["b"]), (0, 0, 0), 1)
    for k in range(6):
        yv = y0 + k * (y1 - y0) / 5
        cv2.putText(im, f"{yv:.2f}", (4, Y(yv) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (60, 60, 60), 1, cv2.LINE_AA)
        xv = x0 + k * (x1 - x0) / 5
        cv2.putText(im, f"{xv:.0f}", (X(xv) - 10, Hp - m["b"] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (60, 60, 60), 1, cv2.LINE_AA)
    for yv, lab, col in hlines:
        if y0 <= yv <= y1:
            cv2.line(im, (m["l"], Y(yv)), (Wp - m["r"], Y(yv)), col, 1, cv2.LINE_4)
            cv2.putText(im, lab, (Wp - m["r"] + 4, Y(yv) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)
    for xv, lab, col in vlines:
        if x0 <= xv <= x1:
            cv2.line(im, (X(xv), m["t"]), (X(xv), Hp - m["b"]), col, 1)
            cv2.putText(im, lab, (X(xv) + 2, m["t"] + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)
    for j, (lab, x, y, col) in enumerate(series):
        pts = [(X(a), Y(b)) for a, b in zip(x, y) if np.isfinite(b)]
        for p_, q_ in zip(pts[:-1], pts[1:]):
            cv2.line(im, p_, q_, col, 2, cv2.LINE_AA)
        cv2.putText(im, lab, (Wp - m["r"] + 4, m["t"] + 40 + 14 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
    cv2.putText(im, title, (m["l"], 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(im, xlabel, (m["l"], Hp - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), im)


# ---------------------------------------------------------------- crops
def crop(name, q, rec, path, pad=28, zoom=5):
    """Crop around a pair: image (tonemapped), step - material (orange), raw step (yellow), material edges (cyan),
    geom w < 0.5 (blue tint), saturation (red), segment (white), A (green) / B (magenta) patches, located edge tick."""
    cfg = set_config(name)
    st = q["image"]
    img = C.load_rgb(cfg["img"][st])
    H, W = img.shape[:2]
    il = np.load(cfg["det"] / f"{st}.npz")["illum"].astype(bool)
    mat = np.load(cfg["det"] / f"{st}.npz")["material"].astype(bool)
    raw = np.load(cfg["raw"] / f"{st}.npz")["illum"].astype(bool)
    gw = np.load(Path(cfg["geom"]) / f"{st}.npz")["w"].astype(np.float32)
    sat = (img >= SAT_V).any(-1)
    a, b, L, u = geo(q)
    r0, r1 = int(max(min(a[0], b[0]) - pad, 0)), int(min(max(a[0], b[0]) + pad, H - 1))
    c0, c1 = int(max(min(a[1], b[1]) - pad, 0)), int(min(max(a[1], b[1]) + pad, W - 1))
    sl = (slice(r0, r1 + 1), slice(c0, c1 + 1))
    base = C.tone(img)[sl].astype(np.float32)
    x = base.copy()
    x[gw[sl] < 0.5] = 0.65 * x[gw[sl] < 0.5] + 0.35 * np.array([60, 110, 255])
    x[sat[sl]] = 0.4 * x[sat[sl]] + 0.6 * np.array([255, 0, 0])
    big = cv2.resize(np.clip(x, 0, 255).astype(np.uint8), None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    big = np.ascontiguousarray(big)
    for m_, col, off in ((raw, (255, 235, 0), -1), (mat, (0, 220, 255), 1), (il, (255, 140, 0), 0)):
        ys, xs = np.nonzero(m_[sl])
        for yy, xx in zip(ys, xs):
            cx, cy = xx * zoom + zoom // 2 + off, yy * zoom + zoom // 2 + off
            cv2.rectangle(big, (cx - 1, cy - 1), (cx + 1, cy + 1), col, -1)
    P = lambda rc: (int((rc[1] - c0) * zoom + zoom / 2), int((rc[0] - r0) * zoom + zoom / 2))
    cv2.line(big, P(a), P(b), (255, 255, 255), 1, cv2.LINE_AA)
    for rc, h, col in ((a, int(q["half_a"]), (60, 220, 60)), (b, int(q["half_b"]), (255, 60, 255))):
        p0 = (int((rc[1] - h - c0) * zoom), int((rc[0] - h - r0) * zoom))
        p1 = (int((rc[1] + h + 1 - c0) * zoom), int((rc[0] + h + 1 - r0) * zoom))
        cv2.rectangle(big, p0, p1, col, 1)
    te = rec["edge_pos"]
    e = a + te * u
    n = np.array([-u[1], u[0]])
    cv2.line(big, P(e - 3 * n), P(e + 3 * n), (255, 255, 255), 2)
    bar = np.full((34, big.shape[1], 3), 20, np.uint8)
    cv2.putText(bar, f"{st} t={q['t']} {q['type']}  {rec.get('class') or ''}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(bar, f"|s4| {rec['w4']:.2f}  " + ", ".join(rec.get("flags", [])), (4, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1, cv2.LINE_AA)
    out = np.vstack([bar, big])
    cv2.imwrite(str(path), out[..., ::-1])
    return path


# ---------------------------------------------------------------- notes importer (item 14)
def read_notes(path):
    rows = list(csv.DictReader(open(path, newline="")))
    out = {}
    for r in rows:
        tags = set(re.findall(r"\b(?:CUE:[A-Za-z0-9_-]+|LABEL\?|NOT-MAJOR|[A-Z]{3,9})", r.get("note", "")))
        out[str(r["t"])] = dict(set=r.get("set", ""), image=r.get("image", ""), tags=sorted(t for t in tags if t in TAGS or t.startswith("CUE:")),
                                note=r.get("note", ""))
    return out


def cmd_notes(args):
    N = read_notes(args.csv)
    recs = {}
    for name in getattr(args, "sets", None) or ("dev", "heldout"):
        for r in json.loads((OUT / f"desc_{name}.json").read_text())["recs"]:
            recs[(name, r["t"])] = r
    L = ["# Review notes vs computed classes", "", f"Notes file: `{args.csv}` ({len(N)} notes).", "",
         "| set | image | t | type | computed class | flags | your tags | note |", "|---|---|---|---|---|---|---|---|"]
    tab = defaultdict(Counter)
    for t, n in N.items():
        r = recs.get((n["set"], t)) or next((v for (s, tt), v in recs.items() if tt == t), None)
        cls = r["class"] if r else "(pair not found)"
        for tg in n["tags"] or ["(no tag)"]:
            tab[tg][cls] += 1
        L.append(f"| {n['set']} | {n['image']} | {t} | {r['type'] if r else ''} | {cls} | {', '.join(r['flags']) if r else ''} | "
                 f"{', '.join(n['tags'])} | {n['note'].replace('|', '/')[:120]} |")
    L += ["", "## Tags x computed primary class", "", "| tag | " + " | ".join(R_ORDER + P_ORDER + [UNCL]) + " |",
          "|---|" + "---|" * (len(R_ORDER) + len(P_ORDER) + 1)]
    for tg, c in sorted(tab.items()):
        L.append(f"| {tg} | " + " | ".join(str(c.get(k, 0)) for k in R_ORDER + P_ORDER + [UNCL]) + " |")
    (DOC / "notes_vs_classes.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("cache", "components", "suppress", "desc", "step1"):
        s = sub.add_parser(nm)
        s.add_argument("--workers", type=int, default=8)
        s.add_argument("--sets", nargs="+", choices=["dev", "heldout", "glossy", "glossy_confirm"], help="sets to process (default: dev heldout)")
    n = sub.add_parser("notes")
    n.add_argument("csv")
    args = ap.parse_args()
    cv2.setNumThreads(1)                 # before any cv2 call in this process (the dev sky rule) and any fork
    if args.cmd == "step1":
        import walkthrough_step1 as W1
        W1.run(args)
    else:
        dict(cache=cmd_cache, components=cmd_components, suppress=cmd_suppress, desc=cmd_desc, notes=cmd_notes)[args.cmd](args)


if __name__ == "__main__":
    main()
