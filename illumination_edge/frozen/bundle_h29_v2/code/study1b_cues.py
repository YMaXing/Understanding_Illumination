#!/usr/bin/env python3
"""Study 1b: photometric cues for P-COLOURBLIND (feasibility; no rule). Development data: dev v2 and the 15 former
held-out images. Existing code and packages only.

    illumination_edge/run.sh study1b_cues.py compute [--workers 6]   # per-pair cues -> outputs/study1b/cues.json
    illumination_edge/run.sh study1b_cues.py report                  # -> walkthrough/study1b/report.md

Population: i pairs (negative) vs m pairs whose frozen-detector primary class is P-COLOURBLIND (positive; desc_dev /
heldout_frozen/desc_heldout.json), with and without the P-COLOURBLIND-WEAK sub-flag; saturation-touching pairs
(sat_touch) excluded throughout, as in the Step-3 cue study. b pairs reported separately. Scopes: dev, the 15, pooled.
All cues are oriented so that larger = more material-like (more colour-blind-m-like).

Harness: AUC (P(pos > neg) + 0.5 ties) with an image-bootstrap 95% CI (2000 draws, seed 0, images resampled, pairs
pooled); per |dpar| bin (0-1, 1-2, 2-3, 3-4, > 4) and per ISD-to-neutral angle bin (< 3, 3-6, > 6 deg; angle between
the pair-midpoint ISD and (1,1,1)): AUC and the i-pair flag rate at t50 (the threshold flagging half of the pooled
colour-blind pairs); missing rate per group; runtime per image (ms per cue).

(a) Neutral-vs-ISD position. v = log-RGB patch mean of the brighter patch minus the darker one; u = midpoint ISD,
    n = (1,1,1)/sqrt 3, e = the unit direction from u toward n in their plane, theta = angle(u, n).
    p = atan2(v.e, v.u) / theta: 0 on the ISD, 1 on neutral (signed; < 0 beyond the ISD, > 1 beyond neutral).
    sigma_p by Monte Carlo (400 draws, seeded per pair): per-channel patch-mean log noise from the noise model
    (var log I = (g I + r2) / I^2 per pixel, / n pixels; both patches) and an ISD error of 1.8 deg (random tangent
    direction, angle ~ N(0, 1.8 deg)). Cues: p, and z = (p - 0.5) / sigma_p. Undefined if theta < 0.05 deg.
(b) Texture equality on the two patches, log luminance L = mean of log channels (unsmoothed), noise var of L per pixel
    = (1/9) sum_c (g I_c + r2) / I_c^2:
    b1 variance ratio  |ln((vA + f^2) / (vB + f^2))|, v = max(var L - mean noise var, 0), f = 0.03;
    b2 gradient chi2   the less noisy side gets added Gaussian noise to equal the noisier side's mean noise variance
                       (5 seeded draws, averaged); central-difference gradient magnitude inside each patch; 12 bins
                       on the pooled quantiles; chi2 = 0.5 sum (hA - hB)^2 / (hA + hB). Undefined if a patch half < 2.
(c) Contour continuation. Seed: the raw step pixel nearest the located edge point within the edge zone (1 px of the
    segment, 2 px of edge_pos). Geodesic BFS (8-conn.) through the raw step mask up to 200 px. A crossing is a contour
    pixel at depth d >= 16 within 1.5 px of a frozen material-edge pixel, transverse (angle between contour and
    material-edge directions >= 30 deg, PCA within 6 / 4 px). Before = the BFS path pixels at depths d-18..d-3; after =
    pixels reached by a BFS from the crossing through deeper contour pixels, depth 4..19 beyond it (and the contour
    must continue >= 16 px beyond). Per-pixel |along-ISD step| (means 2-5 px either side along the L_2 normal, pixel
    ISD), excluding pixels within 3 px of material edges. Continues if |median after / median before - 1| <= 0.2.
    Cue = no continuation (1) vs continuation (0). Undefined: no seed.
H27 magnitude: x = | |dpar| - s75 | / s75, s75 = 75th pct of the per-pixel along-ISD step over long (>= 16 px) frozen
    step - material contours (walkthrough_cues; automatic, no labels).
H28 reference: for the darker patch, no 7x7 reference window >= 20 px away with in-plane chroma within 0.05, texture
    within x/÷1.5 and brighter along the ISD by 0.7-1.3 s75 (walkthrough_cues, with the automatic s75 instead of the
    oracle). Cue = no reference (1).
(d) Combination (report): L2-regularised logistic regression (scipy; lambda 0.01 on standardised features; missing
    values imputed with the training median) on p, b1, b2, c, H27, H28; leave-one-image-out over the 25 images.
"""

import argparse
import json
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C
import walkthrough as W

HERE = Path(__file__).resolve().parent
OUT = C.OUT / "study1b"
DOC = HERE / "walkthrough" / "study1b"
DESC = {"dev": HERE / "walkthrough" / "desc_dev_frozen.json", "heldout": HERE / "heldout_frozen" / "desc_heldout.json"}
ISD_ERR = np.radians(1.8)
NEUTRAL = np.ones(3) / np.sqrt(3)


def patch(a, r, c, h):
    return a[max(r - h, 0):r + h + 1, max(c - h, 0):c + h + 1]


def cue_a(q, lp, I, noise, u, rng):
    pa = patch(lp, int(q["a_row"]), int(q["a_col"]), int(q["half_a"])).reshape(-1, 3)
    pb = patch(lp, int(q["b_row"]), int(q["b_col"]), int(q["half_b"])).reshape(-1, 3)
    Ia = patch(I, int(q["a_row"]), int(q["a_col"]), int(q["half_a"])).reshape(-1, 3)
    Ib = patch(I, int(q["b_row"]), int(q["b_col"]), int(q["half_b"])).reshape(-1, 3)
    sig = lambda X: np.sqrt(np.array([((g * np.maximum(X[:, c], 1) + r2) / np.maximum(X[:, c], 1) ** 2).mean() / len(X) for c, (g, r2) in enumerate(noise)]))
    ma, mb = pa.mean(0), pb.mean(0)
    v = mb - ma if mb.mean() >= ma.mean() else ma - mb
    s2 = sig(Ia) ** 2 + sig(Ib) ** 2
    theta = float(np.arccos(np.clip(abs(u @ NEUTRAL), -1, 1)))
    if theta < np.radians(0.05):
        return None, None, theta
    n = NEUTRAL if u @ NEUTRAL > 0 else -NEUTRAL

    def pos(vv, uu):
        nn = n
        e = nn - (nn @ uu) * uu
        e /= max(np.linalg.norm(e), 1e-12)
        th = np.arccos(np.clip(uu @ nn, -1, 1))
        return np.arctan2(vv @ e, vv @ uu) / max(th, 1e-9)

    p = float(pos(v, u))
    ps = []
    for _ in range(400):
        vv = v + rng.normal(0, np.sqrt(s2))
        t = rng.normal(size=3)
        t -= (t @ u) * u
        t /= max(np.linalg.norm(t), 1e-12)
        d = rng.normal(0, ISD_ERR)
        uu = np.cos(d) * u + np.sin(d) * t
        ps.append(pos(vv, uu))
    return p, float(np.std(ps)), theta


def cue_b(q, L, nv, rng):
    ha, hb = int(q["half_a"]), int(q["half_b"])
    A = patch(L, int(q["a_row"]), int(q["a_col"]), ha).astype(np.float64)
    B = patch(L, int(q["b_row"]), int(q["b_col"]), hb).astype(np.float64)
    NA = patch(nv, int(q["a_row"]), int(q["a_col"]), ha).astype(np.float64)
    NB = patch(nv, int(q["b_row"]), int(q["b_col"]), hb).astype(np.float64)
    vA, vB = max(A.var() - NA.mean(), 0), max(B.var() - NB.mean(), 0)
    b1 = float(abs(np.log((vA + 0.03 ** 2) / (vB + 0.03 ** 2))))
    if min(ha, hb) < 2 or min(A.shape) < 5 or min(B.shape) < 5:
        return b1, None
    extra_A, extra_B = max(NB.mean() - NA.mean(), 0), max(NA.mean() - NB.mean(), 0)
    chis = []
    for _ in range(5):
        A2 = A + rng.normal(0, np.sqrt(extra_A), A.shape)
        B2 = B + rng.normal(0, np.sqrt(extra_B), B.shape)
        gA = np.hypot(*np.gradient(A2))[1:-1, 1:-1].ravel()
        gB = np.hypot(*np.gradient(B2))[1:-1, 1:-1].ravel()
        edges = np.unique(np.quantile(np.concatenate([gA, gB]), np.linspace(0, 1, 13)))
        if len(edges) < 3:
            chis.append(0.0)
            continue
        hA = np.histogram(gA, edges)[0] / len(gA)
        hB = np.histogram(gB, edges)[0] / len(gB)
        den = hA + hB
        chis.append(float(0.5 * np.sum(np.where(den > 0, (hA - hB) ** 2 / np.maximum(den, 1e-12), 0))))
    return b1, float(np.mean(chis))


def pca_dir(pts):
    if len(pts) < 3:
        return None
    X = pts - pts.mean(0)
    w, V = np.linalg.eigh(X.T @ X)
    return V[:, -1]


def cue_c(q, edge_pos, raw, mat, matd, step_px, lp_dir):
    a = np.array([float(q["a_row"]), float(q["a_col"])])
    b = np.array([float(q["b_row"]), float(q["b_col"])])
    L = float(np.linalg.norm(b - a))
    u = (b - a) / max(L, 1e-9)
    H, Wd = raw.shape
    ep = a + edge_pos * u
    r0, c0 = int(round(ep[0])), int(round(ep[1]))
    win = raw[max(r0 - 3, 0):r0 + 4, max(c0 - 3, 0):c0 + 4]
    rr, cc = np.nonzero(win)
    if not len(rr):
        return None, {}
    rr, cc = rr + max(r0 - 3, 0), cc + max(c0 - 3, 0)
    t = (rr - a[0]) * u[0] + (cc - a[1]) * u[1]
    tc = np.clip(t, 0, L)
    dseg = np.hypot(rr - a[0] - tc * u[0], cc - a[1] - tc * u[1])
    ok = (dseg <= 1.0 + 1e-9) & (np.abs(t - edge_pos) <= 2)
    if not ok.any():
        return None, {}
    k = np.argmin(np.hypot(rr[ok] - ep[0], cc[ok] - ep[1]))
    seed = (int(rr[ok][k]), int(cc[ok][k]))
    depth = {seed: 0}
    parent = {seed: None}
    dq = deque([seed])
    nb8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    while dq:
        p = dq.popleft()
        if depth[p] >= 200:
            continue
        for dr, dc in nb8:
            nq = (p[0] + dr, p[1] + dc)
            if 0 <= nq[0] < H and 0 <= nq[1] < Wd and raw[nq] and nq not in depth:
                depth[nq] = depth[p] + 1
                parent[nq] = p
                dq.append(nq)
    pts = np.array(list(depth.keys()))
    dep = np.array(list(depth.values()))
    cand = [tuple(x) for x, d in zip(pts, dep) if d >= 16 and matd[x[0], x[1]] <= 1.5]
    info = dict(n_contour=len(pts), n_cross=0)
    for x in cand:
        dx = depth[x]
        # transverse test
        near_c = pts[np.hypot(pts[:, 0] - x[0], pts[:, 1] - x[1]) <= 6]
        mr0, mc0 = max(x[0] - 4, 0), max(x[1] - 4, 0)
        mm = np.argwhere(mat[mr0:x[0] + 5, mc0:x[1] + 5]) + [mr0, mc0]
        dc_, dm_ = pca_dir(near_c.astype(float)), pca_dir(mm.astype(float))
        if dc_ is None or dm_ is None or np.degrees(np.arccos(min(abs(dc_ @ dm_), 1.0))) < 30:
            continue
        info["n_cross"] += 1
        # before: path pixels at depths dx-18 .. dx-3
        path, p = [], x
        while p is not None and depth[p] >= dx - 18:
            if depth[p] <= dx - 3:
                path.append(p)
            p = parent[p]
        # after: BFS from x through deeper pixels
        d2 = {x: 0}
        dq2 = deque([x])
        while dq2:
            p = dq2.popleft()
            if d2[p] >= 19:
                continue
            for dr, dc in nb8:
                nq = (p[0] + dr, p[1] + dc)
                if nq in depth and depth[nq] > dx and nq not in d2:
                    d2[nq] = d2[p] + 1
                    dq2.append(nq)
        if max(d2.values()) < 16:
            continue
        after = [p for p, d in d2.items() if 4 <= d <= 19]
        sb = [step_px[p] for p in path if matd[p] > 3 and np.isfinite(step_px[p])]
        sa = [step_px[p] for p in after if matd[p] > 3 and np.isfinite(step_px[p])]
        if len(sb) < 5 or len(sa) < 5:
            continue
        mb, ma = float(np.median(sb)), float(np.median(sa))
        if mb > 1e-6 and abs(ma / mb - 1) <= 0.2:
            info["ratio"] = ma / mb
            return 0, info
    return 1, info


def _one(job):
    cv2.setNumThreads(1)
    import importance as IM
    import major_edges as MJ
    setname, stem, cfg, recs = job
    t0 = time.perf_counter()
    img = C.load_rgb(cfg["img"][stem])
    I = img.astype(np.float64)
    H, Wd = img.shape[:2]
    lp = C.log_rgb(img).astype(np.float64)
    isd = C.unit(cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED).astype(np.float64))
    noise = C.ME.estimate_noise(img)
    z = np.load(cfg["det"] / f"{stem}.npz")
    il, mat = z["illum"].astype(bool), z["material"].astype(bool)
    raw = np.load(cfg["raw"] / f"{stem}.npz")["illum"].astype(bool)
    Lraw = W.load_probe(stem, (H, Wd))["L"].astype(np.float64)
    Lum = IM.lum(img).astype(np.float64)
    L2 = IM.smooth(IM.lum(img), 2.0)
    nv = sum((g * np.maximum(I[..., c], 1) + r2) / np.maximum(I[..., c], 1) ** 2 for c, (g, r2) in enumerate(noise)) / 9
    t_load = time.perf_counter() - t0
    # per-pixel along-ISD step on raw step pixels (for c) and long step - material contours (for H27 / H28)
    t0 = time.perf_counter()
    gy, gx = np.gradient(L2)

    def along(mask):
        rr, cc = np.nonzero(mask)
        g = np.hypot(gy[rr, cc], gx[rr, cc]) + 1e-12
        ny, nx = gy[rr, cc] / g, gx[rr, cc] / g
        side = {}
        for sgn in (1, -1):
            acc = 0
            for d in (2, 3, 4, 5):
                acc = acc + np.stack([ndi.map_coordinates(lp[..., k], [rr + sgn * d * ny, cc + sgn * d * nx], order=1, mode="nearest") for k in range(3)], 1)
            side[sgn] = acc / 4
        return rr, cc, np.abs(((side[1] - side[-1]) * isd[rr, cc]).sum(1))

    lr, lc, ls = along(MJ.long_only(il, 16))
    s75 = float(np.percentile(ls, 75)) if len(ls) else float("nan")
    t_h27 = time.perf_counter() - t0
    t0 = time.perf_counter()
    rr, cc, rs = along(raw)
    step_px = np.full((H, Wd), np.nan)
    step_px[rr, cc] = rs
    matd = C.dist_to(mat)
    t_cprep = time.perf_counter() - t0
    # H28 grid (automatic s75)
    t0 = time.perf_counter()
    valid = np.all((img > 0) & (img < W.SAT_V), -1).astype(np.float32)
    vfrac = cv2.blur(valid, (7, 7))
    mean = np.stack([cv2.blur(lp[..., c].astype(np.float32), (7, 7)) for c in range(3)], -1)
    Lm = cv2.blur(Lraw.astype(np.float32), (7, 7))
    tex = np.sqrt(np.maximum(cv2.blur((Lraw ** 2).astype(np.float32), (7, 7)) - Lm ** 2, 0))
    gr, gc = np.mgrid[3:H - 3:6, 3:Wd - 3:6]
    gr, gc = gr.ravel(), gc.ravel()
    ok = vfrac[gr, gc] >= 0.999
    gr, gc = gr[ok], gc[ok]
    G, Gt = mean[gr, gc].astype(np.float64), tex[gr, gc].astype(np.float64)
    t_h28 = time.perf_counter() - t0
    pairs = {q["t"]: q for q in cfg["pairs"] if q["image"] == stem}
    T = dict(a=0.0, b=0.0, c=0.0, h28=0.0)
    out = []
    for r in recs:
        q = pairs[r["t"]]
        rng = np.random.default_rng(int(str(r["t"])[-9:]))
        mr, mc = int(round((int(q["a_row"]) + int(q["b_row"])) / 2)), int(round((int(q["a_col"]) + int(q["b_col"])) / 2))
        u = isd[mr, mc] / max(np.linalg.norm(isd[mr, mc]), 1e-12)
        e = dict(t=str(r["t"]), image=stem, set=setname, type=r["type"], cls=r["class"] if r.get("failure") else None,
                 failure=r.get("failure"), weak="P-COLOURBLIND-WEAK" in (r.get("flags") or []), sat=bool(r.get("sat_touch")),
                 w4=float(r["w4"]), dpar=abs(r["dpar"]) if np.isfinite(r["dpar"]) else None,
                 harm_weight=bool(r.get("harm_weight")), relaxed=bool(r.get("w_illum_lt05")))
        t1 = time.perf_counter()
        e["p"], e["sigma_p"], th = cue_a(q, lp, I, noise, u, rng)
        e["angle_neutral"] = float(np.degrees(th))
        e["z"] = (e["p"] - 0.5) / max(e["sigma_p"], 1e-6) if e["p"] is not None else None
        T["a"] += time.perf_counter() - t1
        t1 = time.perf_counter()
        e["b1"], e["b2"] = cue_b(q, Lum, nv, rng)
        T["b"] += time.perf_counter() - t1
        t1 = time.perf_counter()
        e["c"], e["c_info"] = cue_c(q, r["edge_pos"], raw, mat, matd, step_px, None)
        T["c"] += time.perf_counter() - t1
        e["h27"] = abs(e["dpar"] - s75) / s75 if e["dpar"] is not None and np.isfinite(s75) and s75 > 0 else None
        t1 = time.perf_counter()
        e["h28"] = None
        if np.isfinite(s75) and len(G):
            ha, hb = int(q["half_a"]), int(q["half_b"])
            pa = patch(lp, int(q["a_row"]), int(q["a_col"]), ha).reshape(-1, 3).mean(0)
            pb = patch(lp, int(q["b_row"]), int(q["b_col"]), hb).reshape(-1, 3).mean(0)
            dark, (drow, dcol, dh) = (pa, (int(q["a_row"]), int(q["a_col"]), ha)) if pa.mean() < pb.mean() else (pb, (int(q["b_row"]), int(q["b_col"]), hb))
            tex_d = float(patch(Lraw, drow, dcol, dh).std())
            Dv = G - dark
            al = Dv @ u
            inpl = np.linalg.norm(Dv - al[:, None] * u[None], axis=1)
            far_ = (np.hypot(gr - int(q["a_row"]), gc - int(q["a_col"])) >= 20) & (np.hypot(gr - int(q["b_row"]), gc - int(q["b_col"])) >= 20)
            tr = Gt / max(tex_d, 1e-3)
            okr = far_ & (inpl < 0.05) & (al >= 0.7 * s75) & (al <= 1.3 * s75) & (tr >= 1 / 1.5) & (tr <= 1.5)
            e["h28"] = 0 if okr.any() else 1
        T["h28"] += time.perf_counter() - t1
        out.append(e)
    rt = dict(load=t_load, a=T["a"], b=T["b"], c=T["c"] + t_cprep, h27=t_h27, h28=T["h28"] + t_h28, n_pairs=len(recs))
    return setname, stem, out, rt, s75


def cmd_compute(a):
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for setname in ("dev", "heldout"):
        cfg = W.set_config(setname)
        D = json.loads(DESC[setname].read_text())["recs"]
        jobs += [(setname, s, cfg, [r for r in D if r["image"] == s]) for s in cfg["stems"]]
    with ProcessPoolExecutor(a.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        res = list(ex.map(_one, jobs))
    E = [e for _, _, o, _, _ in res for e in o]
    RT = {f"{s}:{st}": rt for s, st, _, rt, _ in res}
    S75 = {st: s for _, st, _, _, s in res}
    (OUT / "cues.json").write_text(json.dumps(dict(pairs=E, runtime=RT, s75=S75), default=float))
    print(f"{len(E)} pairs on {len(res)} images")


# ---------------------------------------------------------------- report
def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    order = np.argsort(allv, kind="mergesort")
    r = np.empty(len(allv))
    r[order] = np.arange(1, len(allv) + 1)
    r = (np.bincount(inv, weights=r) / cnt)[inv]
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def boot(E, f, pos, neg, reps=2000):
    E = [e for e in E if f(e) is not None and np.isfinite(f(e))]
    imgs = sorted({e["image"] for e in E})
    by = {s: [e for e in E if e["image"] == s] for s in imgs}
    pt = auc([f(e) for e in E if pos(e)], [f(e) for e in E if neg(e)])
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(reps):
        X = [e for k in rng.integers(0, len(imgs), len(imgs)) for e in by[imgs[k]]]
        bs.append(auc([f(e) for e in X if pos(e)], [f(e) for e in X if neg(e)]))
    bs = np.array(bs)
    bs = bs[np.isfinite(bs)]
    lo, hi = np.percentile(bs, [2.5, 97.5]) if len(bs) else (np.nan, np.nan)
    return pt, lo, hi, sum(1 for e in E if pos(e)), sum(1 for e in E if neg(e))


IS_I = lambda e: e["type"] == "i" and not e["sat"]
IS_CB = lambda e: e["type"] == "m" and e["failure"] == "precision" and e["cls"] == "P-COLOURBLIND" and not e["sat"]
IS_CBS = lambda e: IS_CB(e) and not e["weak"]
IS_B = lambda e: e["type"] == "b" and not e["sat"]
SCOPES = (("dev", lambda e: e["set"] == "dev"), ("the 15", lambda e: e["set"] == "heldout"), ("pooled", lambda e: True))
DBINS = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 99)]
ABINS = [(0, 3), (3, 6), (6, 180)]
CUES = {"(a) p (0 ISD, 1 neutral)": lambda e: e["p"], "(a) z = (p - 0.5) / sigma_p": lambda e: e["z"],
        "(b1) variance ratio": lambda e: e["b1"], "(b2) gradient chi2": lambda e: e["b2"],
        "(c) no continuation": lambda e: e["c"], "H27 magnitude |dpar - s75| / s75": lambda e: e["h27"],
        "H28 no reference": lambda e: e["h28"]}


def fmt(t):
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}] ({t[3]} / {t[4]})" if np.isfinite(t[0]) else "–"


def logistic_fit(X, y, lam=0.01):
    from scipy.optimize import minimize
    n, k = X.shape

    def f(wb):
        w, b = wb[:k], wb[k]
        zz = X @ w + b
        ll = np.logaddexp(0, zz) - y * zz
        return ll.mean() + lam * (w @ w), np.concatenate([X.T @ (1 / (1 + np.exp(-zz)) - y) / n + 2 * lam * w, [np.mean(1 / (1 + np.exp(-zz)) - y)]])

    r = minimize(f, np.zeros(k + 1), jac=True, method="L-BFGS-B")
    return r.x[:k], r.x[k]


FEATS = ["p", "b1", "b2", "c", "h27", "h28"]


def design(E, feats, med=None, mu=None, sd=None):
    X = np.array([[np.nan if e[f] is None else float(e[f]) for f in feats] for e in E])
    if med is None:
        med = np.nanmedian(X, 0)
    X = np.where(np.isnan(X), med[None], X)
    if mu is None:
        mu, sd = X.mean(0), X.std(0) + 1e-9
    return (X - mu) / sd, med, mu, sd


def loio(E, feats):
    train_pop = [e for e in E if IS_I(e) or IS_CB(e)]
    score = {}
    for s in sorted({e["image"] for e in E}):
        tr = [e for e in train_pop if e["image"] != s]
        Xt, med, mu, sd = design(tr, feats)
        w, b = logistic_fit(Xt, np.array([1.0 if IS_CB(e) else 0.0 for e in tr]))
        te = [e for e in E if e["image"] == s]
        Xe, _, _, _ = design(te, feats, med, mu, sd)
        for e, v in zip(te, Xe @ w + b):
            score[e["t"]] = float(v)
    return score


def cmd_report(a):
    DOC.mkdir(parents=True, exist_ok=True)
    Z = json.loads((OUT / "cues.json").read_text())
    E, RT = Z["pairs"], Z["runtime"]
    L = ["# Study 1b: photometric cues for P-COLOURBLIND (feasibility; no rule)", "",
         "Development data: dev v2 (10 images) and the 15 former held-out images. Definitions: `study1b_cues.py` docstring. "
         "Positive = P-COLOURBLIND m confusions (frozen-detector class), negative = i pairs; saturation-touching pairs excluded. "
         "AUC [image-bootstrap 95% CI] (n positive / n negative); larger cue = more colour-blind-m-like.", ""]
    for sc, sf in SCOPES:
        X = [e for e in E if sf(e)]
        L.append(f"- {sc}: i {sum(IS_I(e) for e in X)}, P-COLOURBLIND {sum(IS_CB(e) for e in X)} (without WEAK {sum(IS_CBS(e) for e in X)}), b {sum(IS_B(e) for e in X)}; excluded as saturated: {sum(e['sat'] for e in X)}")
    L += ["", "## AUC per cue (i vs P-COLOURBLIND)", "",
          "| cue | " + " | ".join(f"{sc}: with WEAK | {sc}: without WEAK" for sc, _ in SCOPES) + " |", "|---|" + "---|" * 6]
    for nm, f in CUES.items():
        cells = []
        for sc, sf in SCOPES:
            X = [e for e in E if sf(e)]
            cells += [fmt(boot(X, f, IS_CB, IS_I)), fmt(boot(X, f, IS_CBS, IS_I))]
        L.append(f"| {nm} | " + " | ".join(cells) + " |")
    # missing rates
    L += ["", "## Undefined / missing rate per cue (pooled)", "", "| cue | i | P-COLOURBLIND | b |", "|---|---|---|---|"]
    for nm, f in CUES.items():
        mr = lambda g: (lambda X: f"{sum(f(e) is None for e in X) / max(len(X), 1):.2f} ({sum(f(e) is None for e in X)} / {len(X)})")([e for e in E if g(e)])
        L.append(f"| {nm} | {mr(IS_I)} | {mr(IS_CB)} | {mr(IS_B)} |")
    # bins
    for bname, key, bins in (("|dpar|", "dpar", DBINS), ("ISD-to-neutral angle (deg)", "angle_neutral", ABINS)):
        L += ["", f"## By {bname} bin (pooled; with WEAK): AUC, and the i-pair / b-pair flag rate at t50", "",
              "t50 = the cue value that flags half of the pooled P-COLOURBLIND pairs (flag = cue >= t50).", ""]
        hdr = [f"{lo}–{hi if hi < 99 else '∞'}" if hi < 180 else f"> {lo}" for lo, hi in bins]
        L += ["| cue | " + " | ".join(f"{h}: AUC (n+/n−) / i flag / b flag" for h in hdr) + " |", "|---|" + "---|" * len(bins)]
        for nm, f in CUES.items():
            cbv = [f(e) for e in E if IS_CB(e) and f(e) is not None]
            t50 = float(np.median(cbv)) if cbv else np.nan
            cells = []
            for lo, hi in bins:
                inb = lambda e: e[key] is not None and lo <= e[key] < hi
                X = [e for e in E if inb(e) and f(e) is not None]
                ap = auc([f(e) for e in X if IS_CB(e)], [f(e) for e in X if IS_I(e)])
                Ii, Bb = [e for e in X if IS_I(e)], [e for e in X if IS_B(e)]
                fi = sum(f(e) >= t50 for e in Ii) / max(len(Ii), 1)
                fb = sum(f(e) >= t50 for e in Bb) / max(len(Bb), 1)
                cells.append(f"{ap:.2f} ({sum(IS_CB(e) for e in X)}/{len(Ii)}) / {fi:.2f} / {fb:.2f}" if np.isfinite(ap) else f"– ({sum(IS_CB(e) for e in X)}/{len(Ii)}) / {fi:.2f} / {fb:.2f}")
            L.append(f"| {nm} | " + " | ".join(cells) + " |")
    # b pairs and (c) rates
    L += ["", "## b pairs: median cue (i / P-COLOURBLIND / b), pooled", "", "| cue | i | P-COLOURBLIND | b |", "|---|---|---|---|"]
    for nm, f in CUES.items():
        md = lambda g: (lambda v: f"{np.median(v):.3f}" if v else "–")([f(e) for e in E if g(e) and f(e) is not None])
        L.append(f"| {nm} | {md(IS_I)} | {md(IS_CB)} | {md(IS_B)} |")
    L += ["", "## (c) Contour continuation rates (share with a constant-step continuation across a material boundary)", "",
          "| scope | i | P-COLOURBLIND | P-COLOURBLIND without WEAK | b | defined share (i / CB / b) |", "|---|---|---|---|---|---|"]
    for sc, sf in SCOPES:
        X = [e for e in E if sf(e)]
        rate = lambda g: (lambda V: f"{sum(v == 0 for v in V) / max(len(V), 1):.2f} ({sum(v == 0 for v in V)} / {len(V)})")([e["c"] for e in X if g(e) and e["c"] is not None])
        dfn = lambda g: (lambda V: f"{sum(e['c'] is not None for e in V) / max(len(V), 1):.2f}")([e for e in X if g(e)])
        L.append(f"| {sc} | {rate(IS_I)} | {rate(IS_CB)} | {rate(IS_CBS)} | {rate(IS_B)} | {dfn(IS_I)} / {dfn(IS_CB)} / {dfn(IS_B)} |")
    # runtime
    tot = {k: np.mean([v[k] for v in RT.values()]) * 1000 for k in ("load", "a", "b", "c", "h27", "h28")}
    L += ["", "## Runtime per image (mean ms over 25 images; CPU, 1 thread per process)", "",
          "| load | (a) | (b) | (c) | H27 | H28 |", "|---|---|---|---|---|---|",
          "| " + " | ".join(f"{tot[k]:.0f}" for k in ("load", "a", "b", "c", "h27", "h28")) + " |"]
    # (d) combination
    sc_full = loio(E, FEATS)
    for e in E:
        e["score"] = sc_full[e["t"]]
    L += ["", "## (d) Combination: logistic regression, leave-one-image-out over the 25 images", "",
          "Features standardised; missing values imputed with the training median. Out-of-fold scores.", "",
          "| scope | AUC with WEAK | AUC without WEAK |", "|---|---|---|"]
    for sc, sf in SCOPES:
        X = [e for e in E if sf(e)]
        L.append(f"| {sc} | {fmt(boot(X, lambda e: e['score'], IS_CB, IS_I))} | {fmt(boot(X, lambda e: e['score'], IS_CBS, IS_I))} |")
    pop = [e for e in E if IS_I(e) or IS_CB(e)]
    Xa, med, mu, sd = design(pop, FEATS)
    w, b = logistic_fit(Xa, np.array([1.0 if IS_CB(e) else 0.0 for e in pop]))
    base_auc = auc([e["score"] for e in E if IS_CB(e)], [e["score"] for e in E if IS_I(e)])
    L += ["", "| feature | coefficient (standardised, fit on all 25) | drop-one: pooled LOIO AUC | change |", "|---|---|---|---|"]
    for j, f in enumerate(FEATS):
        s2 = loio(E, [g for g in FEATS if g != f])
        a2 = auc([s2[e["t"]] for e in E if IS_CB(e)], [s2[e["t"]] for e in E if IS_I(e)])
        L.append(f"| {f} | {w[j]:+.3f} | {a2:.3f} | {a2 - base_auc:+.3f} |")
    L += ["", f"Pooled LOIO AUC with all features: {base_auc:.3f}.", ""]
    # operating point: remove half the colour-blind harm (weight rule), pooled
    def op_table(sf_, label):
        harm = sorted([e for e in E if IS_CB(e) and e["harm_weight"] and sf_(e) is not None], key=lambda e: -sf_(e))
        tot_h = sum(e["w4"] for e in harm)
        acc, t_op = 0.0, None
        for e in harm:
            acc += e["w4"]
            if acc >= 0.5 * tot_h:
                t_op = sf_(e)
                break
        out = [f"### Operating point, {label}: the threshold that removes half the |s|-weighted P-COLOURBLIND weight-rule harm (pooled): t = {t_op:.3f}", "",
               "Recall cost = |s(4)|-weighted share of all i+b pairs (not saturated) that are currently weight-relaxed (frozen step - material) and would be flagged (score >= t).", "",
               "| scope | CB harm removed | i+b recall cost | " + " | ".join(f"\\|dpar\\| {lo}–{hi if hi < 99 else '∞'}" for lo, hi in DBINS) + " | i+b pairs flagged (any) |",
               "|---|---|---|" + "---|" * len(DBINS) + "---|"]
        for sc, sf in SCOPES:
            X = [e for e in E if sf(e)]
            H_ = [e for e in X if IS_CB(e) and e["harm_weight"]]
            fl = lambda e: sf_(e) is not None and sf_(e) >= t_op
            hr = sum(e["w4"] for e in H_ if fl(e)) / max(sum(e["w4"] for e in H_), 1e-12)
            IB = [e for e in X if (IS_I(e) or IS_B(e))]
            wib = sum(e["w4"] for e in IB)
            cost = sum(e["w4"] for e in IB if e["relaxed"] and fl(e)) / max(wib, 1e-12)
            bins_ = []
            for lo, hi in DBINS:
                Y = [e for e in IB if e["dpar"] is not None and lo <= e["dpar"] < hi]
                bins_.append(f"{sum(e['w4'] for e in Y if e['relaxed'] and fl(e)) / max(sum(e['w4'] for e in Y), 1e-12):.3f} (n {len(Y)})")
            out.append(f"| {sc} | {hr:.2f} | {cost:.3f} | " + " | ".join(bins_) + f" | {sum(fl(e) for e in IB)} / {len(IB)} |")
        return out + [""]

    L += op_table(lambda e: e["score"], "combined model (out-of-fold)")
    L += op_table(lambda e: e["z"], "reference: (a) z alone")
    L += ["Note: for the binary cues ((c), H28) the t50 flag rates in the bin tables are not meaningful when the "
          "colour-blind median is the cue's lower value (H28: median 0, so every pair 'flags').", ""]
    rd = DOC / "report.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "report.md").write_text("\n".join(L) + "\n")
    (OUT / "scores.json").write_text(json.dumps({e["t"]: e["score"] for e in E}))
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
