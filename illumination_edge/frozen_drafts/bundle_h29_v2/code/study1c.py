#!/usr/bin/env python3
"""Study 1c: shadow-step calibration, extended continuation, texture retest and a structured colour-blind rule
(descriptive, not frozen). Development data: dev v2 + the 15. Existing code and packages only.

    illumination_edge/run.sh study1c.py compute [--workers 6]   # -> outputs/study1c/data.json
    illumination_edge/run.sh study1c.py report                  # -> walkthrough/study1c/report.md

Shared definitions (as study1b_cues.py): population i vs P-COLOURBLIND (with / without WEAK), sat_touch excluded for the
cue AUCs; scopes dev, the 15, pooled; image-bootstrap CIs 2000 draws seed 0.

Contour features (no labels). A contour = an 8-connected component of a detection mask (frozen step - material = SM,
or the H29 mask = candidate 1's detections). Per contour pixel: the log-RGB side means 2-5 px along the L_2 gradient
normal (bright minus dark) and the pixel ISD. Contour v = per-channel median of the pixel vectors, u = normalised
median ISD; p and z as Study 1b (a), sigma from 1.4826 MAD / sqrt(n) per channel and the 1.8 deg ISD error (200
Monte Carlo draws, seeded by the contour's first pixel). |dpar|_c = median per-pixel |along-ISD step|.
Continuation (seeded at the contour pixel nearest its centroid, BFS through the raw step mask up to 200 px):
  type M   a transverse crossing of a frozen material edge (Study 1b (c));
  type R   a transverse crossing of another strong raw step edge: a raw step pixel within 2 px whose gradient
           direction differs from the contour's by >= 30 deg and whose log-luma contrast (L_2, +-3 px) >= ln 1.25.
  Both need depth >= 16 before the crossing, >= 16 px beyond it, and |median after / median before - 1| <= 0.2 of
  the per-pixel along-ISD step. Before / after pixels must have the contour's orientation (within 30 deg) and lie > 3
  px from the crossing feature.
1. Calibration: SM contours >= 16 px with type-M continuation, or with z <= -2 and |dpar|_c >= 2. s_cal = median
   per-pixel |along-ISD step| over their pixels. Oracle = median pair |dpar| of the image's i pairs (labels; for
   agreement only). H27 / H28 recomputed with s_cal (images without calibration contours: undefined).
2. Extended (c), per pair: Study 1b's seed and BFS, crossings of type M or R; rates i / P-COLOURBLIND / b.
3. Texture on bands: pixels 4-20 px from the located edge on each side along the A-B direction, within 6 px across;
   valid pixels; >= 20 per side. b1 / b2 on log luminance (noise-compensated as Study 1b), and the chroma variant
   (in-plane log chroma, pair ISD): b1c = variance-ratio of the chroma total variance (noise-compensated),
   b2c = chi2 of the chroma gradient magnitude (noise-equalised). Dropped if the pooled AUC < 0.6.
4. Structured rule (weight form; all pairs, as the validation metric): each contour of the base mask gets
   m = 1 if it continues (shadow veto), else sigmoid(-(z - t) / w); the soft map becomes soft x m(nearest detection),
   w_illum = 1 - 0.95 soft. (t, w) chosen per left-out image by leave-one-image-out over the 25 images, maximising the
   pooled weight-form D(0.25) of the rule vs its own base on the other 24 (grid t in {-1, -0.5, 0, 0.5, 1, 1.5, 2, 3,
   4}, w in {0.25, 0.5, 1, 2}). Variants: veto by type M only; and x the one-sided H27 factor (1 if |dpar|_c >= s_cal,
   else exp(-ln(|dpar|_c / s_cal)^2 / 0.5)) where the image has >= 3 calibration contours.
   Bases: SM (soft 2 / 1) and H29-only (candidate-1 detections, soft 2 / 1).
"""

import argparse
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import distance_transform_edt

import common as C
import walkthrough as W
import study1b_cues as S1

HERE = Path(__file__).resolve().parent
OUT = C.OUT / "study1c"
DOC = HERE / "walkthrough" / "study1c"
DET = {"dev": C.OUT / "validation" / "dev_dryrun" / "det", "heldout": C.OUT / "validation" / "heldout" / "det"}
NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
T_GRID = [-1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4]
W_GRID = [0.25, 0.5, 1, 2]
RELAX = 0.5 / 0.95


def angdiff(a, b):
    d = np.abs((a - b + np.pi / 2) % np.pi - np.pi / 2)
    return d


def bfs(seed, raw, limit=200):
    H, Wd = raw.shape
    depth, parent = {seed: 0}, {seed: None}
    dq = deque([seed])
    while dq:
        p = dq.popleft()
        if depth[p] >= limit:
            continue
        for dr, dc in NB8:
            q = (p[0] + dr, p[1] + dc)
            if 0 <= q[0] < H and 0 <= q[1] < Wd and raw[q] and q not in depth:
                depth[q] = depth[p] + 1
                parent[q] = p
                dq.append(q)
    return depth, parent


def continuation(seed, ctx):
    """(type M, type R) continuation flags from a seed raw-step pixel."""
    if seed in ctx["cont_cache"]:
        return ctx["cont_cache"][seed]
    raw, mat, matd, step_px, theta, strong, junc = ctx["raw"], ctx["mat"], ctx["matd"], ctx["step"], ctx["theta"], ctx["strong"], ctx["junc"]
    depth, parent = bfs(seed, raw)
    res = {"M": False, "R": False}
    pts = [(x, dx) for x, dx in depth.items() if dx >= 16 and (matd[x] <= 1.5 or junc[x])]
    for x, dx in pts:
        if res["M"] and res["R"]:
            break
        # contour direction: circular mean of the gradient orientation along the path before x
        path, p = [], x
        while p is not None and depth[p] >= dx - 18:
            if depth[p] <= dx - 3:
                path.append(p)
            p = parent[p]
        if len(path) < 5:
            continue
        th = np.array([theta[q] for q in path])
        thc = 0.5 * np.arctan2(np.sin(2 * th).mean(), np.cos(2 * th).mean())
        kinds = []
        if not res["M"] and matd[x] <= 1.5:
            r0, c0 = max(x[0] - 4, 0), max(x[1] - 4, 0)
            mm = np.argwhere(mat[r0:x[0] + 5, c0:x[1] + 5])
            if len(mm) >= 3:
                X = mm - mm.mean(0)
                d_m = np.linalg.eigh(X.T @ X)[1][:, -1]             # material-edge tangent (row, col)
                n_m = np.array([-d_m[1], d_m[0]])                   # material-edge normal (row, col)
                th_m = np.arctan2(n_m[0], n_m[1])
                if angdiff(th_m, thc) >= np.radians(30):
                    kinds.append(("M", lambda q: matd[q] > 3))
        if not res["R"] and junc[x]:
            r0, c0 = max(x[0] - 2, 0), max(x[1] - 2, 0)
            win = np.argwhere(strong[r0:x[0] + 3, c0:x[1] + 3]) + [r0, c0]
            Tset = [tuple(y) for y in win if angdiff(theta[tuple(y)], thc) >= np.radians(30)]
            if Tset:
                Ta = np.array(Tset)
                kinds.append(("R", lambda q, Ta=Ta: np.min(np.hypot(Ta[:, 0] - q[0], Ta[:, 1] - q[1])) > 3))
        for kind, far_ok in kinds:
            ok_dir = lambda q: angdiff(theta[q], thc) <= np.radians(30)
            before = [q for q in path if ok_dir(q) and far_ok(q) and np.isfinite(step_px[q])]
            d2 = {x: 0}
            dq2 = deque([x])
            while dq2:
                p = dq2.popleft()
                if d2[p] >= 19:
                    continue
                for dr, dc in NB8:
                    q = (p[0] + dr, p[1] + dc)
                    if q in depth and depth[q] > dx and q not in d2 and ok_dir(q):
                        d2[q] = d2[p] + 1
                        dq2.append(q)
            if max(d2.values()) < 16:
                continue
            after = [q for q, d in d2.items() if 4 <= d <= 19 and far_ok(q) and np.isfinite(step_px[q])]
            if len(before) < 5 or len(after) < 5:
                continue
            mb, ma = np.median([step_px[q] for q in before]), np.median([step_px[q] for q in after])
            if mb > 1e-6 and abs(ma / mb - 1) <= 0.2:
                res[kind] = True
    ctx["cont_cache"][seed] = (res["M"], res["R"])
    return res["M"], res["R"]


def contour_features(mask, ids, ctx, rng_seed=0):
    """Per selected component of mask: n, z, p, |dpar|_c, continuation M / R."""
    lab = ctx["lab_cache"].setdefault(id(mask), ndi.label(mask, structure=np.ones((3, 3)))[0])
    out = {}
    objs = ndi.find_objects(lab)
    for k in ids:
        sl = objs[k - 1]
        rr, cc = np.nonzero(lab[sl] == k)
        rr, cc = rr + sl[0].start, cc + sl[1].start
        V = ctx["sidev"][rr, cc]
        U = ctx["isd"][rr, cc]
        ok = np.isfinite(V).all(1)
        if ok.sum() < 3:
            out[k] = None
            continue
        V, U = V[ok], U[ok]
        v = np.median(V, 0)
        u = np.median(U, 0)
        u /= max(np.linalg.norm(u), 1e-12)
        sv = 1.4826 * np.median(np.abs(V - v), 0) / np.sqrt(len(V))
        n = S1.NEUTRAL if u @ S1.NEUTRAL > 0 else -S1.NEUTRAL
        th = np.arccos(np.clip(u @ n, -1, 1))
        if th < np.radians(0.05):
            z = p = None
        else:
            def pos(vv, uu):
                e = n - (n @ uu) * uu
                e /= max(np.linalg.norm(e), 1e-12)
                return np.arctan2(vv @ e, vv @ uu) / max(np.arccos(np.clip(uu @ n, -1, 1)), 1e-9)
            p = float(pos(v, u))
            rng = np.random.default_rng([rng_seed, int(rr[0]), int(cc[0])])
            ps = []
            for _ in range(200):
                t = rng.normal(size=3)
                t -= (t @ u) * u
                t /= max(np.linalg.norm(t), 1e-12)
                d = rng.normal(0, S1.ISD_ERR)
                ps.append(pos(v + rng.normal(0, sv + 1e-9), np.cos(d) * u + np.sin(d) * t))
            z = (p - 0.5) / max(float(np.std(ps)), 1e-6)
        dpar = float(np.median(ctx["step"][rr, cc][np.isfinite(ctx["step"][rr, cc])])) if np.isfinite(ctx["step"][rr, cc]).any() else None
        cy, cx = rr.mean(), cc.mean()
        j = int(np.argmin(np.hypot(rr - cy, cc - cx)))
        seed = (int(rr[j]), int(cc[j]))
        cM, cR = continuation(seed, ctx) if ctx["raw"][seed] else (False, False)
        out[k] = dict(n=int(len(rr)), z=z, p=p, dpar=dpar, cM=bool(cM), cR=bool(cR),
                      v=[float(x) for x in v], u=[float(x) for x in u], sv=[float(x) for x in sv])
    return out, lab


def band_texture(q, edge_pos, ctx, rng):
    a = np.array([float(q["a_row"]), float(q["a_col"])])
    b = np.array([float(q["b_row"]), float(q["b_col"])])
    u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    v = np.array([-u[1], u[0]])
    e = a + edge_pos * u
    H, Wd = ctx["L"].shape
    r0, r1 = int(max(np.floor(e[0] - 22), 0)), int(min(np.ceil(e[0] + 22), H - 1))
    c0, c1 = int(max(np.floor(e[1] - 22), 0)), int(min(np.ceil(e[1] + 22), Wd - 1))
    rr, cc = np.mgrid[r0:r1 + 1, c0:c1 + 1]
    t = (rr - e[0]) * u[0] + (cc - e[1]) * u[1]
    s = (rr - e[0]) * v[0] + (cc - e[1]) * v[1]
    valid = ctx["valid"][r0:r1 + 1, c0:c1 + 1]
    A = (t >= -20) & (t <= -4) & (np.abs(s) <= 6) & valid
    B = (t >= 4) & (t <= 20) & (np.abs(s) <= 6) & valid
    if A.sum() < 20 or B.sum() < 20:
        return dict(b1=None, b2=None, b1c=None, b2c=None)
    L = ctx["L"][r0:r1 + 1, c0:c1 + 1].astype(np.float64)
    nv = ctx["nv"][r0:r1 + 1, c0:c1 + 1]
    out = {}
    vA, vB = max(L[A].var() - nv[A].mean(), 0), max(L[B].var() - nv[B].mean(), 0)
    out["b1"] = float(abs(np.log((vA + 0.03 ** 2) / (vB + 0.03 ** 2))))
    xA, xB = max(nv[B].mean() - nv[A].mean(), 0), max(nv[A].mean() - nv[B].mean(), 0)
    sideA = t < 0

    def chi(G):
        gA, gB = G[A], G[B]
        edges = np.unique(np.quantile(np.concatenate([gA, gB]), np.linspace(0, 1, 13)))
        if len(edges) < 3:
            return 0.0
        hA, hB = np.histogram(gA, edges)[0] / len(gA), np.histogram(gB, edges)[0] / len(gB)
        den = hA + hB
        return float(0.5 * np.sum(np.where(den > 0, (hA - hB) ** 2 / np.maximum(den, 1e-12), 0)))

    out["b2"] = float(np.mean([chi(np.hypot(*np.gradient(L + rng.normal(0, 1, L.shape) * np.sqrt(np.where(sideA, xA, xB))))) for _ in range(5)]))
    # chroma variant (pair ISD at the edge point)
    lp = ctx["lp"][r0:r1 + 1, c0:c1 + 1]
    uu = ctx["isd"][int(round(e[0])), int(round(e[1]))]
    uu = uu / max(np.linalg.norm(uu), 1e-12)
    vc = ctx["varc"][r0:r1 + 1, c0:c1 + 1]                                    # per-channel log noise var
    nchrom = vc.sum(-1) - (vc * uu[None, None] ** 2).sum(-1)                 # in-plane noise var
    proj = lambda X: X - (X @ uu)[..., None] * uu
    Cc = proj(lp)
    tv = lambda M_: float(np.trace(np.cov(Cc[M_].T)))
    cA, cB = max(tv(A) - nchrom[A].mean(), 0), max(tv(B) - nchrom[B].mean(), 0)
    out["b1c"] = float(abs(np.log((cA + 0.03 ** 2) / (cB + 0.03 ** 2))))
    exA = np.maximum(vc[B].mean(0) - vc[A].mean(0), 0)
    exB = np.maximum(vc[A].mean(0) - vc[B].mean(0), 0)
    vals = []
    for _ in range(5):
        noise = rng.normal(0, 1, lp.shape) * np.sqrt(np.where(sideA[..., None], exA[None, None], exB[None, None]))
        C2 = proj(lp + noise)
        G = np.sqrt(sum(np.hypot(*np.gradient(C2[..., k])) ** 2 for k in range(3)))
        vals.append(chi(G))
    out["b2c"] = float(np.mean(vals))
    return out


def _one(job):
    cv2.setNumThreads(1)
    import importance as IM
    import major_edges as MJ
    import validation as V
    import candidates_v2 as CV
    setname, stem, cfg, recs, c1b = job
    img = C.load_rgb(cfg["img"][stem])
    I = img.astype(np.float64)
    H, Wd = img.shape[:2]
    lp = C.log_rgb(img).astype(np.float64)
    isd = C.unit(cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED).astype(np.float64))
    noise = C.ME.estimate_noise(img)
    raw = np.load(cfg["raw"] / f"{stem}.npz")["illum"].astype(bool)
    mat = np.load(cfg["det"] / f"{stem}.npz")["material"].astype(bool)
    sm = np.load(DET[setname] / "baseline" / f"{stem}.npz")["illum"].astype(bool)
    h29 = np.load(DET[setname] / "candidate1" / f"{stem}.npz")["illum"].astype(bool)
    L2 = IM.smooth(IM.lum(img), 2.0).astype(np.float64)
    Lraw = W.load_probe(stem, (H, Wd))["L"].astype(np.float64)
    gy, gx = np.gradient(L2)
    theta = np.arctan2(gy, gx)
    gmag = np.hypot(gy, gx) + 1e-12
    ny, nx = gy / gmag, gx / gmag
    # side vectors and along-ISD step on raw pixels (superset of all masks)
    rr, cc = np.nonzero(raw)
    side = {}
    for sgn in (1, -1):
        acc = 0
        for d in (2, 3, 4, 5):
            acc = acc + np.stack([ndi.map_coordinates(lp[..., k], [rr + sgn * d * ny[rr, cc], cc + sgn * d * nx[rr, cc]], order=1, mode="nearest") for k in range(3)], 1)
        side[sgn] = acc / 4
    sidev = np.full((H, Wd, 3), np.nan)
    sidev[rr, cc] = side[1] - side[-1]
    step = np.full((H, Wd), np.nan)
    step[rr, cc] = np.abs(((side[1] - side[-1]) * isd[rr, cc]).sum(1))
    con = np.abs(ndi.map_coordinates(L2, [rr + 3 * ny[rr, cc], cc + 3 * nx[rr, cc]], order=1, mode="nearest") -
                 ndi.map_coordinates(L2, [rr - 3 * ny[rr, cc], cc - 3 * nx[rr, cc]], order=1, mode="nearest"))
    strong = np.zeros((H, Wd), bool)
    strong[rr[con >= np.log(1.25)], cc[con >= np.log(1.25)]] = True
    junc = np.zeros((H, Wd), bool)
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            if dr == 0 and dc == 0:
                continue
            sh_s = np.zeros((H, Wd), bool)
            sh_t = np.zeros((H, Wd))
            ys, yd = slice(max(dr, 0), H + min(dr, 0)), slice(max(-dr, 0), H + min(-dr, 0))
            xs, xd = slice(max(dc, 0), Wd + min(dc, 0)), slice(max(-dc, 0), Wd + min(-dc, 0))
            sh_s[yd, xd] = strong[ys, xs]
            sh_t[yd, xd] = theta[ys, xs]
            junc |= raw & sh_s & (angdiff(sh_t, theta) >= np.radians(30))
    varc = np.stack([(g * np.maximum(I[..., c], 1) + r2) / np.maximum(I[..., c], 1) ** 2 for c, (g, r2) in enumerate(noise)], -1)
    ctx = dict(raw=raw, mat=mat, matd=C.dist_to(mat), step=step, theta=theta, strong=strong, sidev=sidev, isd=isd,
               L=IM.lum(img).astype(np.float64), nv=varc.sum(-1) / 9, varc=varc, lp=lp, valid=np.all((I > 0) & (I < 65000), -1), lab_cache={}, junc=junc, cont_cache={})
    pairs = {q["t"]: q for q in cfg["pairs"] if q["image"] == stem}
    # ---- base arms: soft maps (2 / 1), nearest-detection contour ids, zones
    zg = np.load(cfg["geom"] / f"{stem}.npz")
    gw = zg["w"].astype(np.float32)
    arms = {}
    for name, mask in (("SM", sm), ("H29", h29)):
        wi = CV.w_illum(mask, 2.0, 1.0)
        soft = (1 - wi) / 0.95
        lab, nlab = ndi.label(mask, structure=np.ones((3, 3)))
        lg = MJ.long_only(mask, 16)
        _, (ir, ic) = distance_transform_edt(~mask, return_indices=True)
        cid, nl = lab[ir, ic], lg[ir, ic]
        zones = {}
        used = set()
        for r in recs:
            q = pairs[r["t"]]
            zr, zc, _, _ = V.band(q, mask.shape, r["edge_pos"])
            zones[r["t"]] = dict(wi=wi[zr, zc].astype(float).tolist(), cid=cid[zr, zc].tolist(), nl=nl[zr, zc].tolist(), gh=(gw[zr, zc] >= 0.5).tolist())
            used |= set(int(k) for k, w_ in zip(cid[zr, zc], wi[zr, zc]) if w_ < 0.5)
        ids = set(used)
        if name == "SM":
            szs = np.bincount(lab.ravel())
            ids |= set(int(k) for k in np.flatnonzero(szs >= 16) if k > 0)
        feats, _ = contour_features(mask, sorted(ids), ctx)
        arms[name] = dict(zones=zones, feats={str(k): v for k, v in feats.items()})
    # ---- 1. calibration from SM contours >= 16 px
    lab_sm = ctx["lab_cache"][id(sm)]
    cal_px = []
    ncal = dict(M=0, z=0, both=0)
    szs = np.bincount(lab_sm.ravel())
    for k, f in arms["SM"]["feats"].items():
        if f is None or szs[int(k)] < 16:
            continue
        a_ = f["cM"]
        b_ = f["z"] is not None and f["z"] <= -2 and f["dpar"] is not None and f["dpar"] >= 2
        if a_ or b_:
            ncal["M"] += a_ and not b_
            ncal["z"] += b_ and not a_
            ncal["both"] += a_ and b_
            v_ = step[lab_sm == int(k)]
            cal_px.append(v_[np.isfinite(v_)])
    s_cal = float(np.median(np.concatenate(cal_px))) if cal_px else None
    i_dpar = [abs(r["dpar"]) for r in recs if r["type"] == "i" and np.isfinite(r["dpar"])]
    oracle = float(np.median(i_dpar)) if i_dpar else None
    s75 = c1b["s75"].get(stem)
    # H28 grid with s_cal
    valid = ctx["valid"].astype(np.float32)
    vfrac = cv2.blur(valid, (7, 7))
    mean = np.stack([cv2.blur(lp[..., c].astype(np.float32), (7, 7)) for c in range(3)], -1)
    Lm = cv2.blur(Lraw.astype(np.float32), (7, 7))
    tex = np.sqrt(np.maximum(cv2.blur((Lraw ** 2).astype(np.float32), (7, 7)) - Lm ** 2, 0))
    gr, gc = np.mgrid[3:H - 3:6, 3:Wd - 3:6]
    gr, gc = gr.ravel(), gc.ravel()
    ok = vfrac[gr, gc] >= 0.999
    gr, gc = gr[ok], gc[ok]
    G, Gt = mean[gr, gc].astype(np.float64), tex[gr, gc].astype(np.float64)
    # ---- per-pair cues
    P = []
    for r in recs:
        q = pairs[r["t"]]
        rng = np.random.default_rng(int(str(r["t"])[-9:]))
        e = dict(t=str(r["t"]))
        dpar = abs(r["dpar"]) if np.isfinite(r["dpar"]) else None
        e["h27cal"] = abs(dpar - s_cal) / s_cal if (s_cal and dpar is not None) else None
        e["h28cal"] = None
        if s_cal and len(G):
            ha, hb = int(q["half_a"]), int(q["half_b"])
            pa = S1.patch(lp, int(q["a_row"]), int(q["a_col"]), ha).reshape(-1, 3).mean(0)
            pb = S1.patch(lp, int(q["b_row"]), int(q["b_col"]), hb).reshape(-1, 3).mean(0)
            dark, (drow, dcol, dh) = (pa, (int(q["a_row"]), int(q["a_col"]), ha)) if pa.mean() < pb.mean() else (pb, (int(q["b_row"]), int(q["b_col"]), hb))
            mr, mc = int(round((int(q["a_row"]) + int(q["b_row"])) / 2)), int(round((int(q["a_col"]) + int(q["b_col"])) / 2))
            u = isd[mr, mc] / max(np.linalg.norm(isd[mr, mc]), 1e-12)
            tex_d = float(S1.patch(Lraw, drow, dcol, dh).std())
            Dv = G - dark
            al = Dv @ u
            inpl = np.linalg.norm(Dv - al[:, None] * u[None], axis=1)
            far_ = (np.hypot(gr - int(q["a_row"]), gc - int(q["a_col"])) >= 20) & (np.hypot(gr - int(q["b_row"]), gc - int(q["b_col"])) >= 20)
            tr = Gt / max(tex_d, 1e-3)
            okr = far_ & (inpl < 0.05) & (al >= 0.7 * s_cal) & (al <= 1.3 * s_cal) & (tr >= 1 / 1.5) & (tr <= 1.5)
            e["h28cal"] = 0 if okr.any() else 1
        # 2. extended continuation from the Study-1b seed
        a = np.array([float(q["a_row"]), float(q["a_col"])])
        bpt = np.array([float(q["b_row"]), float(q["b_col"])])
        Lseg = float(np.linalg.norm(bpt - a))
        uu = (bpt - a) / max(Lseg, 1e-9)
        ep = a + r["edge_pos"] * uu
        r0, c0 = int(round(ep[0])), int(round(ep[1]))
        wr, wc = np.nonzero(raw[max(r0 - 3, 0):r0 + 4, max(c0 - 3, 0):c0 + 4])
        e["cM"] = e["cR"] = None
        if len(wr):
            wr, wc = wr + max(r0 - 3, 0), wc + max(c0 - 3, 0)
            tt = (wr - a[0]) * uu[0] + (wc - a[1]) * uu[1]
            tc = np.clip(tt, 0, Lseg)
            okk = (np.hypot(wr - a[0] - tc * uu[0], wc - a[1] - tc * uu[1]) <= 1 + 1e-9) & (np.abs(tt - r["edge_pos"]) <= 2)
            if okk.any():
                j = np.argmin(np.hypot(wr[okk] - ep[0], wc[okk] - ep[1]))
                e["cM"], e["cR"] = continuation((int(wr[okk][j]), int(wc[okk][j])), ctx)
        # 3. band texture
        e.update(band_texture(q, r["edge_pos"], ctx, rng))
        P.append(e)
    return setname, stem, dict(pairs=P, arms=arms, s_cal=s_cal, ncal=ncal, oracle=oracle, s75=s75)


def cmd_compute(a):
    OUT.mkdir(parents=True, exist_ok=True)
    c1b = json.loads((C.OUT / "study1b" / "cues.json").read_text())
    jobs = []
    for setname in ("dev", "heldout"):
        cfg = W.set_config(setname)
        D = json.loads(S1.DESC[setname].read_text())["recs"]
        jobs += [(setname, s, cfg, [r for r in D if r["image"] == s], c1b) for s in cfg["stems"]]
    with ProcessPoolExecutor(a.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        res = list(ex.map(_one, jobs))
    (OUT / "data.json").write_text(json.dumps({f"{s}|{st}": d for s, st, d in res}, default=float))
    print("images", len(res))


# ---------------------------------------------------------------- report
def rule_eval(img_data, base, desc, params, s_cal_ok):
    """Per pair (t -> dict wrel, wconf_long, harm) for one image under the rule params (None = base, m = 1)."""
    A = img_data["arms"][base]
    feats = A["feats"]
    m_of = {}
    for k, f in feats.items():
        if params is None or f is None:
            m_of[int(k)] = 1.0
            continue
        veto = f["cM"] or (params["veto"] == "MR" and f["cR"])
        if veto:
            m_of[int(k)] = 1.0
            continue
        m = 1.0 / (1.0 + np.exp((f["z"] - params["t"]) / params["w"])) if f["z"] is not None else 1.0
        if params.get("h27") and s_cal_ok and f["dpar"] is not None and img_data["s_cal"] and f["dpar"] < img_data["s_cal"]:
            m *= float(np.exp(-np.log(max(f["dpar"], 1e-3) / img_data["s_cal"]) ** 2 / 0.5))
        m_of[int(k)] = m
    out = {}
    for t, z in A["zones"].items():
        s_ = np.array(z["wi"], dtype=np.float32)
        mm = np.array([m_of.get(int(c), 1.0) for c in z["cid"]]) if len(s_) else np.zeros(0)
        rel = np.where(mm >= 1.0, s_, 1.0 - (1.0 - s_.astype(np.float64)) * mm) < 0.5
        out[t] = dict(wrel=bool(rel.any()), wrel_long=bool((rel & np.array(z["nl"], bool)).any()) if len(s_) else False,
                      harm=bool((rel & np.array(z["gh"], bool)).any()) if len(s_) else False)
    return out


def stats(R, cells_a, cells_r, stems, reps=2000):
    si = {s: i for i, s in enumerate(stems)}
    arr = {}
    for nm, cl in (("a", cells_a), ("r", cells_r)):
        rec = np.zeros((len(stems), 2))
        con = np.zeros((len(stems), 2))
        for r in R:
            c = cl[r["t"]]
            if r["type"] != "m":
                rec[si[r["image"]]] += (r["w4"] * c["wrel"], r["w4"])
            else:
                con[si[r["image"]]] += (r["w4"] * c["wrel_long"], r["w4"])
        arr[nm] = (rec, con)
    idx = np.random.default_rng(0).integers(0, len(stems), (reps, len(stems)))
    rat = lambda a: a[:, 0].sum() / max(a[:, 1].sum(), 1e-12)
    bs = lambda a: a[idx, 0].sum(1) / np.maximum(a[idx, 1].sum(1), 1e-12)
    dr = rat(arr["a"][0]) - rat(arr["r"][0])
    dc = rat(arr["a"][1]) - rat(arr["r"][1])
    drb = bs(arr["a"][0]) - bs(arr["r"][0])
    dcb = bs(arr["a"][1]) - bs(arr["r"][1])
    o = dict(dr=dr, dc=dc)
    for lam in (0.25, 0.5):
        o[lam] = (dr - lam * dc, *np.percentile(drb - lam * dcb, [2.5, 97.5]))
    return o


def cmd_report(a):
    DOC.mkdir(parents=True, exist_ok=True)
    Z = json.loads((OUT / "data.json").read_text())
    c1b = json.loads((C.OUT / "study1b" / "cues.json").read_text())
    E = {e["t"]: dict(e) for e in c1b["pairs"]}
    for key, d in Z.items():
        for p in d["pairs"]:
            E[p["t"]].update(p)
    EL = list(E.values())
    desc = {}
    for setname in ("dev", "heldout"):
        for r in json.loads(S1.DESC[setname].read_text())["recs"]:
            desc[str(r["t"])] = r
    L = ["# Study 1c: calibration, extended continuation, texture retest, structured rule (development data; descriptive)", "",
         "Dev v2 + the 15. Definitions: `study1c.py` docstring. Cue AUCs: i vs P-COLOURBLIND, sat_touch excluded, image-bootstrap CI.", ""]
    # ---- 1. calibration
    L += ["## 1. Shadow-step calibration (per image)", "",
          "| image | set | calibration contours: M only / z only / both | s_cal | oracle (i pairs) | s_cal / oracle | s75 / oracle |", "|---|---|---|---|---|---|---|"]
    ratios, r75 = [], []
    for key, d in Z.items():
        s_, st = key.split("|")
        rc = d["s_cal"] / d["oracle"] if d["s_cal"] and d["oracle"] else None
        r7 = d["s75"] / d["oracle"] if d["s75"] and d["oracle"] else None
        if rc:
            ratios.append(rc)
        if r7:
            r75.append(r7)
        L.append(f"| {st} | {'dev' if s_ == 'dev' else '15'} | {d['ncal']['M']} / {d['ncal']['z']} / {d['ncal']['both']} | "
                 f"{d['s_cal'] if d['s_cal'] is None else round(d['s_cal'], 2)} | {d['oracle'] if d['oracle'] is None else round(d['oracle'], 2)} | "
                 f"{'–' if rc is None else f'{rc:.2f}'} | {'–' if r7 is None else f'{r7:.2f}'} |")
    L += ["", f"Ratio to the oracle, median [min, max]: s_cal {np.median(ratios):.2f} [{min(ratios):.2f}, {max(ratios):.2f}] (n {len(ratios)}); "
          f"s75 {np.median(r75):.2f} [{min(r75):.2f}, {max(r75):.2f}] (n {len(r75)}).", "",
          "| cue | dev | the 15 | pooled | missing (i / CB) |", "|---|---|---|---|---|"]
    for nm, f in (("H27 with s75 (Study 1b)", lambda e: e["h27"]), ("H27 with s_cal", lambda e: e.get("h27cal")),
                  ("H28 with s75 (Study 1b)", lambda e: e["h28"]), ("H28 with s_cal", lambda e: e.get("h28cal"))):
        cells = [S1.fmt(S1.boot([e for e in EL if sf(e)], f, S1.IS_CB, S1.IS_I)) for _, sf in S1.SCOPES]
        mi = lambda g: sum(f(e) is None for e in EL if g(e))
        L.append(f"| {nm} | " + " | ".join(cells) + f" | {mi(S1.IS_I)} / {mi(S1.IS_CB)} |")
    # ---- 2. extended continuation
    L += ["", "## 2. Extended continuation (crossing a frozen material edge M, or another strong raw step edge R)", "",
          "| scope | group | Study 1b (c) | type M (this study) | type R | M or R | defined |", "|---|---|---|---|---|---|---|"]
    for sc, sf in S1.SCOPES:
        for gn, g in (("i", S1.IS_I), ("P-COLOURBLIND", S1.IS_CB), ("P-COLOURBLIND without WEAK", S1.IS_CBS), ("b", S1.IS_B)):
            X = [e for e in EL if sf(e) and g(e) and e.get("cM") is not None]
            Xall = [e for e in EL if sf(e) and g(e)]
            r1b = [e for e in Xall if e["c"] is not None]
            rate = lambda V, k: f"{sum(V) / max(len(V), 1):.2f} ({sum(V)})"
            L.append(f"| {sc} | {gn} | {sum(e['c'] == 0 for e in r1b) / max(len(r1b), 1):.2f} ({sum(e['c'] == 0 for e in r1b)}) | "
                     f"{rate([e['cM'] for e in X], 'M')} | {rate([e['cR'] for e in X], 'R')} | {rate([e['cM'] or e['cR'] for e in X], 'MR')} | {len(X)} / {len(Xall)} |")
    for e in EL:
        e["cext_no"] = None if e.get("cM") is None else int(not (e["cM"] or e["cR"]))
    L += ["", "AUC of 'no extended continuation' (i vs CB): " + " | ".join(f"{sc} {S1.fmt(S1.boot([e for e in EL if sf(e)], lambda e: e['cext_no'], S1.IS_CB, S1.IS_I))}" for sc, sf in S1.SCOPES), ""]
    # ---- 3. texture retest
    L += ["## 3. Texture on bands 4–20 px from the edge (drop if pooled AUC < 0.6)", "",
          "| cue | dev | the 15 | pooled | missing (i / CB / b) | keep? |", "|---|---|---|---|---|---|"]
    for nm, k in (("b1 variance ratio (log luminance)", "b1"), ("b2 gradient chi2 (log luminance)", "b2"),
                  ("b1c chroma variance ratio", "b1c"), ("b2c chroma gradient chi2", "b2c")):
        f = (lambda kk: (lambda e: e.get(kk) if "b1c" in e else None))(k)
        f = (lambda kk: (lambda e: e.get(kk)))(k)
        res = [S1.boot([e for e in EL if sf(e) and "b1c" in e], f, S1.IS_CB, S1.IS_I) for _, sf in S1.SCOPES]
        mi = lambda g: sum(f(e) is None for e in EL if g(e))
        L.append(f"| {nm} | " + " | ".join(S1.fmt(x) for x in res) + f" | {mi(S1.IS_I)} / {mi(S1.IS_CB)} / {mi(S1.IS_B)} | {'yes' if res[2][0] >= 0.6 else 'no (drop)'} |")
    # ---- 4. structured rule
    stems_all = sorted(Z)
    R_all = [dict(t=str(r["t"]), image=f"{'dev' if r.get('set', 'dev') == 'dev' else 'heldout'}|{r['image']}", type=r["type"], w4=float(r["w4"])) for r in desc.values()]
    key_of = {}
    for key, d in Z.items():
        for t in d["arms"]["SM"]["zones"]:
            key_of[t] = key
    for r in R_all:
        r["image"] = key_of[r["t"]]
    by_img = {k: [r for r in R_all if r["image"] == k] for k in stems_all}
    base_cells = {b: {} for b in ("SM", "H29")}
    for k in stems_all:
        for b in ("SM", "H29"):
            base_cells[b].update(rule_eval(Z[k], b, desc, None, False))
    # check: base SM cells reproduce the validation cells (weight form)
    chk = {}
    for setname, path in (("dev", C.OUT / "validation" / "dev_dryrun" / "cells.json"), ("heldout", C.OUT / "validation" / "heldout" / "cells.json")):
        vc = json.loads(path.read_text())["cells"]["baseline"]
        chk[setname] = sum((vc[t]["wrel"] != base_cells["SM"][t]["wrel"]) or (vc[t]["wrel_long"] != base_cells["SM"][t]["wrel_long"]) for t in vc)
    L += ["## 4. Structured rule: m = 1 if the contour continues (veto), else sigmoid(−(z − t) / w); weight form", "",
          f"Check: the rule's base (m = 1) reproduces the validation weight-form cells of step − material: mismatches dev {chk['dev']}, the 15 {chk['heldout']}.", ""]
    variants = [("rule (veto M or R)", dict(veto="MR")), ("rule (veto M only)", dict(veto="M")), ("rule (veto M or R) × H27 where ≥ 3 calibration contours", dict(veto="MR", h27=True))]

    def pooled_D(keys, cells_a, cells_r):
        R = [r for k in keys for r in by_img[k]]
        return stats(R, cells_a, cells_r, keys, reps=1)[0.25][0] if R else 0.0

    def rule_cells(k, b, prm):
        return rule_eval(Z[k], b, desc, prm, Z[k]["ncal"]["M"] + Z[k]["ncal"]["z"] + Z[k]["ncal"]["both"] >= 3)

    cache = {}
    for vname, vp in variants:
        for b in ("SM", "H29"):
            grid_cells = {(t, w): {} for t in T_GRID for w in W_GRID}
            for (t, w) in grid_cells:
                prm = dict(vp, t=t, w=w)
                for k in stems_all:
                    grid_cells[(t, w)][k] = rule_cells(k, b, prm)
            # LOIO: per left-out image, the (t, w) maximising pooled D(0.25) on the other 24
            oof, chosen = {}, {}
            per_img_rec = {}
            for k_out in stems_all:
                keys = [k for k in stems_all if k != k_out]
                best, bk = -1e9, None
                for tw, cl in grid_cells.items():
                    merged = {}
                    for k in keys:
                        merged.update(cl[k])
                    dval = pooled_D(keys, merged, base_cells[b])
                    if dval > best:
                        best, bk = dval, tw
                chosen[k_out] = bk
                oof.update(grid_cells[bk][k_out])
            cache[(vname, b)] = (oof, chosen)
    L += ["(t, w) chosen by leave-one-image-out; the out-of-fold rule is scored. D(λ) [95% image-bootstrap CI].", ""]
    refs = {"SM": base_cells["SM"], "H29-only": base_cells["H29"]}
    scope_keys = (("dev", [k for k in stems_all if k.startswith("dev|")]), ("the 15", [k for k in stems_all if k.startswith("heldout|")]), ("pooled", stems_all))
    fm = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]{' ✓' if t[1] > 0 else ''}"
    L += ["| comparison | scope | Δrecall | Δconf_long | D(0.25) | D(0.5) |", "|---|---|---|---|---|---|"]
    rows = [("H29-only vs SM", base_cells["H29"], base_cells["SM"])]
    for vname, _ in variants:
        rows += [(f"SM + {vname} vs SM", cache[(vname, "SM")][0], base_cells["SM"]),
                 (f"H29 + {vname} vs SM", cache[(vname, "H29")][0], base_cells["SM"]),
                 (f"H29 + {vname} vs H29-only", cache[(vname, "H29")][0], base_cells["H29"])]
    for nm, ca, cr in rows:
        for sc, keys in scope_keys:
            R = [r for k in keys for r in by_img[k]]
            o = stats(R, ca, cr, keys)
            L.append(f"| {nm} | {sc} | {o['dr']:+.4f} | {o['dc']:+.4f} | {fm(o[0.25])} | {fm(o[0.5])} |")
    # chosen parameters
    L += ["", "Chosen (t, w) per left-out image (rule, veto M or R): SM base " +
          ", ".join(f"{k.split('|')[1][-6:]} {cache[('rule (veto M or R)', 'SM')][1][k]}" for k in stems_all), ""]
    # recall cost by |dpar| bin and colour-blind harm removed (primary variant)
    DB = S1.DBINS
    L += ["### Recall cost by |dpar| bin and colour-blind harm removed (rule with veto M or R; weight form)", "",
          "Recall cost = |s|-weighted share of the bin's i+b pairs relaxed by the reference but not by the arm. CB harm removed = |s|-weighted share of "
          "P-COLOURBLIND pairs harmful (weight rule) under the reference that are not harmful under the arm; all-m harm before → after.", "",
          "| arm vs reference | scope | " + " | ".join(f"\\|dpar\\| {lo}–{hi if hi < 99 else '∞'}" for lo, hi in DB) + " | i+b cost total | CB harm removed | all-m weight harm |",
          "|---|---|" + "---|" * len(DB) + "---|---|---|"]
    for nm, ca, cr in (("SM + rule vs SM", cache[("rule (veto M or R)", "SM")][0], base_cells["SM"]),
                       ("H29 + rule vs SM", cache[("rule (veto M or R)", "H29")][0], base_cells["SM"]),
                       ("H29 + rule vs H29-only", cache[("rule (veto M or R)", "H29")][0], base_cells["H29"])):
        for sc, keys in scope_keys:
            R = [r for k in keys for r in by_img[k]]
            IB = [r for r in R if r["type"] != "m"]
            cells_ = []
            for lo, hi in DB:
                Y = [r for r in IB if np.isfinite(desc[r["t"]]["dpar"]) and lo <= abs(desc[r["t"]]["dpar"]) < hi]
                cells_.append(f"{sum(r['w4'] for r in Y if cr[r['t']]['wrel'] and not ca[r['t']]['wrel']) / max(sum(r['w4'] for r in Y), 1e-12):.3f}")
            tot = sum(r["w4"] for r in IB if cr[r["t"]]["wrel"] and not ca[r["t"]]["wrel"]) / max(sum(r["w4"] for r in IB), 1e-12)
            CB = [r for r in R if r["type"] == "m" and desc[r["t"]].get("failure") == "precision" and desc[r["t"]].get("class") == "P-COLOURBLIND"]
            hb = [r for r in CB if cr[r["t"]]["harm"]]
            rem = sum(r["w4"] for r in hb if not ca[r["t"]]["harm"]) / max(sum(r["w4"] for r in hb), 1e-12)
            M_ = [r for r in R if r["type"] == "m"]
            wm = sum(r["w4"] for r in M_)
            hm = lambda cl: sum(r["w4"] for r in M_ if cl[r["t"]]["harm"]) / max(wm, 1e-12)
            L.append(f"| {nm} | {sc} | " + " | ".join(cells_) + f" | {tot:.3f} | {rem:.2f} ({len(hb)} harmful) | {hm(cr):.3f} → {hm(ca):.3f} |")
    # per-image breakdown (primary variant)
    L += ["", "### Per image (rule with veto M or R): contribution to the pooled Δ (share of all i+b / all m |s|), pairs lost / un-relaxed", "",
          "| image | SM + rule vs SM: Δrecall / Δconf_long | i+b lost / m un-relaxed | H29 + rule vs H29-only: Δrecall / Δconf_long | i+b lost / m un-relaxed | ISD-to-neutral angle (median) |",
          "|---|---|---|---|---|---|"]
    Rp = [r for k in stems_all for r in by_img[k]]
    wib = sum(r["w4"] for r in Rp if r["type"] != "m")
    wm = sum(r["w4"] for r in Rp if r["type"] == "m")
    for k in stems_all:
        X = by_img[k]
        cells_ = []
        for ca, cr in ((cache[("rule (veto M or R)", "SM")][0], base_cells["SM"]), (cache[("rule (veto M or R)", "H29")][0], base_cells["H29"])):
            dr = sum(r["w4"] * (int(ca[r["t"]]["wrel"]) - int(cr[r["t"]]["wrel"])) for r in X if r["type"] != "m") / wib
            dc = sum(r["w4"] * (int(ca[r["t"]]["wrel_long"]) - int(cr[r["t"]]["wrel_long"])) for r in X if r["type"] == "m") / wm
            lost = sum(cr[r["t"]]["wrel"] and not ca[r["t"]]["wrel"] for r in X if r["type"] != "m")
            unr = sum(cr[r["t"]]["wrel"] and not ca[r["t"]]["wrel"] for r in X if r["type"] == "m")
            cells_ += [f"{dr:+.4f} / {dc:+.4f}", f"{lost} / {unr}"]
        ang = np.median([E[r["t"]]["angle_neutral"] for r in X if r["t"] in E])
        L.append(f"| {k.split('|')[1]} | " + " | ".join(cells_) + f" | {ang:.1f} |")
    rd = DOC / "report.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["compute", "report"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    {"compute": cmd_compute, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
