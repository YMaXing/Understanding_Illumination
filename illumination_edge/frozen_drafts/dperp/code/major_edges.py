#!/usr/bin/env python3
"""Major illumination boundaries: step - material plus (a) offset-tolerant material test, (b) protected illumination
contours, (c) importance filter. New variants; the frozen candidates are untouched. Tuned on synthetic data only.

    illumination_edge/run.sh major_edges.py glossy   [--workers 8]   # build the glossy stress set (+ step / material)
    illumination_edge/run.sh major_edges.py cache    [--workers 8]   # per-image caches (synthetic sets + dev originals)
    illumination_edge/run.sh major_edges.py tune     [--workers 8]   # per sigma*: (a), then (b) on (a), then (c)
    PAIRS_SNAPSHOT=v2 illumination_edge/run.sh major_edges.py real   # real v2 evaluation -> outputs/major/report.md
    illumination_edge/run.sh major_edges.py paired                   # + paired differences vs step - material
    illumination_edge/run.sh major_edges.py freeze                   # frozen/major/MANIFEST.json (once)
    illumination_edge/run.sh major_edges.py run IMAGES --isd-dir D --out O [--variants ...]   # new images

Base = the frozen step_minus_material: step pixels within 2 px of a material_edges edge are removed.
(a) Offset-tolerant ISD test. For every material-edge pixel, the fine-scale half-disk statistics of material_edges at
    the pixel's strongest orientation (its own code: half_disk_kernels, _side, _inplane_trace; radius 4, guard 1.5,
    its own noise model) give the log-mean step dm, the in-plane texture variances T_L, T_R and the linear side means
    A, B. A neutral additive S (0 <= S < 0.95 x the smallest channel of both sides) changes the step to
    dm + log((A - S)/(B - S)) - log(A/B); D_mu(S) as material_edges computes it (alpha 0.06, floor 0.03); D(S) =
    hypot(D_mu(S), D_tex). Per pixel S_px = argmin D_mu over 40 values; per material contour (8-connected) S varies
    smoothly: S = median of S_px over the contour's pixels within R_S px. A pixel is shadow-consistent ("released")
    if S > 0 and D(S) < tau_S. Released pixels are dropped from the material edges (then fragments < 10 px, the
    detector's min length); the step pixels are subtracted as before.
(b) Protected contours. Step contours (8-connected components of the step edges) with length >= L_p px, median
    along-ISD step |dpar| >= s_p, direction spread (median angle of the per-pixel step direction (dpar, de1, de2) to
    the contour mean) <= spread_p, magnitude CV (std / mean of |step|) <= cv_p and texture-equal (median Phase 4 rho
    = |log| noise-corrected tangential gradient-energy ratio <= log r_p) skip material subtraction. Per-pixel steps
    are Phase 4's features (illum_edges.features, at the pixel's best scale / orientation).
(c) Importance filter. Output contours (8-connected) with importance sum(|s(sigma*)|^2) < theta are dropped
    (importance.pixel_s, image only).
Tuning, per sigma* in {2, 4, 8}, synthetic only (benchmark v2 base + glossy set; corrected lightness-only, coincident
albedo-only and partial albedo edges for confusion). Weights w = s(sigma*)^2 from the synthetic GT (exact).
  (a), (b): maximize weighted recall subject to weighted confusion <= base + 0.02 and long-contour FA (contours >=
            4 sigma*, new and > t from the shadow, per 1k centreline px) <= 1.05 x base  [flag: budgets].
  (c):      the largest theta that keeps weighted recall >= 0.99 x that of (a) + (b)  [flag].
"""

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

import common as C
import importance as IM

ME = C.ME
OUT = C.OUT / "major"
CACHE = OUT / "cache"
GLOSSY = OUT / "glossy"
BASE = C.OUT / "baseline"
SIGMAS = IM.SIGMAS
NS = 40
GRID_A = dict(tau_S=[1.0, 1.5, 2.0, 3.0], R_S=[5.0, 10.0, 20.0])
GRID_B = dict(L_p=[16, 32, 64, 128], s_p=[0.15, 0.3, 0.5, 0.8], spread_p=[3.0, 5.0, 8.0, 12.0], cv_p=[0.25, 0.4, 0.6],
              r_p=[1.5, 2.0, 3.0, 1e9])
CONF_BUDGET, FA_BUDGET, RECALL_KEEP = 0.02, 1.05, 0.99


# ---------------------------------------------------------------- set definitions
def set_items(setname):
    """[(name, image path, isd path, step npz, material npz or None, extra)]"""
    out = []
    if setname == "orig":
        for p in C.list_images():
            out.append((p.stem, p, C.ISD_DIR / f"{p.stem}_isd.tiff", BASE / "step" / "orig" / f"{p.stem}.npz",
                        BASE / "material" / f"{p.stem}.npz", dict(stem=p.stem)))
    elif setname == "v2":
        with open(C.OUT / "benchmark_v2" / "manifest.csv") as f:
            for r in csv.DictReader(f):
                if r["set"] == "base":
                    out.append((r["id"], C.OUT / "benchmark_v2" / "images" / f"{r['id']}.tif", Path(r["isd"]),
                                BASE / "step" / "bench_v2" / f"{r['id']}.npz", BASE / "material_v2" / f"{r['id']}.npz",
                                dict(stem=r["stem"], gt=str(C.OUT / "benchmark_v2" / r["gt"]), w=float(r["w"]))))
    elif setname == "glossy":
        with open(GLOSSY / "manifest.csv") as f:
            for r in csv.DictReader(f):
                for nm in (r["id"], r["id"] + "__orig"):
                    out.append((nm, GLOSSY / "images" / f"{nm}.tif", Path(r["isd"]), GLOSSY / "step" / f"{nm}.npz",
                                GLOSSY / "material" / f"{nm}.npz",
                                dict(stem=r["stem"], gt=r["gt"], w=float(r["w"]), is_orig=nm.endswith("__orig"), base=r["id"])))
    else:
        root = C.OUT / {"lightness": "stress_lightness", "coincident": "stress_coincident", "partial": "stress_partial"}[setname]
        sub = root.name
        with open(root / "manifest.csv") as f:
            for r in csv.DictReader(f):
                inj = r.get("injected", "0") == "1"
                src = C.OUT / "benchmark_v2" / "images" / f"{r['src']}.tif" if inj else C.IMAGE_DIR / f"{r['stem']}.tif"
                out.append((r["id"], root / "images" / f"{r['id']}.tif", Path(r["isd"]), BASE / "step" / sub / f"{r['id']}.npz",
                            BASE / "material" / f"{r['id']}.npz", dict(stem=r["stem"], gt=str(root / "gt" / f"{r['id']}.npz"), src=str(src))))
    return out


SYN_SETS = ("v2", "glossy", "lightness", "coincident", "partial")


# ---------------------------------------------------------------- glossy set
def _glossy_one(job):
    cv2.setNumThreads(1)
    import make_benchmark as MB
    i, r = job
    rng = np.random.default_rng([0, i, 23])
    gt = np.load(C.OUT / "benchmark_v2" / r["gt"])
    img = C.load_rgb(C.OUT / "benchmark_v2" / "images" / f"{r['id']}.tif").astype(np.float64)
    orig = C.load_rgb(C.IMAGE_DIR / f"{r['stem']}.tif").astype(np.float64)
    H, W = img.shape[:2]
    w, _ = C.load_geom(r["stem"], (H, W))
    regions = MB.geom_regions(w)
    cl = gt["centerline"].astype(bool)
    ids, cnt = np.unique(regions[cl & (regions > 0)], return_counts=True)
    order = ids[np.argsort(-cnt)]
    chosen = [int(x) for x in order[:2] if cnt[list(ids).index(x)] >= 0.1 * cl.sum()] or [int(order[0])] if len(order) else []
    S_vals = {k: float(rng.uniform(100, 600)) for k in chosen}
    noise = [tuple(x) for x in gt["noise"]]
    outs = {}
    for nm, base in ((r["id"] + "_gl", img), (r["id"] + "_gl__orig", orig)):
        o = base.copy()
        for k, S in S_vals.items():
            m = regions == k
            for c, (g, _) in enumerate(noise):
                o[..., c][m] += S + rng.normal(0, np.sqrt(g * S), int(m.sum()))
        C.save_rgb(GLOSSY / "images" / f"{nm}.tif", np.clip(np.rint(o), 0, 65535).astype(np.uint16))
        outs[nm] = True
    return dict(id=r["id"] + "_gl", base=r["id"], stem=r["stem"], gt=str(C.OUT / "benchmark_v2" / r["gt"]), isd=r["isd"],
                w=r["w"], regions=json.dumps(chosen), S=json.dumps({str(k): round(v, 1) for k, v in S_vals.items()}),
                glossy_centerline_frac=round(float(np.isin(regions[cl], chosen).mean()) if chosen else 0.0, 3))


def _material_one(job):
    cv2.setNumThreads(1)
    img_path, isd_path, out = job
    if Path(out).exists():
        return
    img = C.load_rgb(img_path)
    isd = cv2.imread(str(isd_path), cv2.IMREAD_UNCHANGED)
    np.savez_compressed(out, edges=ME.detect(img, isd)["edges"].astype(bool))


def cmd_glossy(args):
    import baseline_ref as BR
    (GLOSSY / "images").mkdir(parents=True, exist_ok=True)
    (GLOSSY / "material").mkdir(parents=True, exist_ok=True)
    with open(C.OUT / "benchmark_v2" / "manifest.csv") as f:
        man = [r for r in csv.DictReader(f) if r["set"] == "base"]
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(_glossy_one, list(enumerate(man))))
    rows = [r for r in rows if r["regions"] != "[]"]
    with open(GLOSSY / "manifest.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    BR.step_batch(GLOSSY / "images", GLOSSY / "step", args.workers)
    jobs = [(str(p), str(isd), str(m)) for _, p, isd, _, m, _ in set_items("glossy")]
    with ProcessPoolExecutor(args.workers) as ex:
        list(ex.map(_material_one, jobs))
    print(f"glossy: {len(rows)} images (+ glossy originals); S per region U[100, 600]; "
          f"median share of the centreline on glossy regions {np.median([r['glossy_centerline_frac'] for r in rows]):.2f}")


# ---------------------------------------------------------------- per-image statistics
def me_stats(img, isd, edges, radius=4.0, guard=1.5, alpha=0.06, floor=0.03, n_orient=8):
    """material_edges' fine-scale statistics at its edge pixels (strongest orientation), plus linear side means."""
    H, W, _ = img.shape
    I = img.astype(np.float64)
    valid = np.all((I > 0) & (I < 65000), axis=-1)
    p = np.log(np.maximum(I, 1.0))
    p -= p[valid].mean(axis=0)
    noise = ME.estimate_noise(img)
    var_log = np.stack([(g * I[..., c] + r2) / np.maximum(I[..., c], 1.0) ** 2 for c, (g, r2) in enumerate(noise)], -1).mean(-1)
    inv = np.where(valid, 1.0 / var_log, 0.0)
    k = inv[valid].mean()
    w = inv / k
    u = isd.astype(np.float64)
    u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
    chans = [w] + [w * p[..., c] for c in range(3)] + [w * p[..., a] * p[..., b] for a, b in zip(*ME.IU)] + [valid.astype(np.float64)]
    chans = [c.astype(np.float32) for c in chans]
    lin = [(I[..., c] * valid).astype(np.float32) for c in range(3)]
    u32 = u.astype(np.float32)
    pairs_, thetas = ME.half_disk_kernels(radius, n_orient, guard)
    rr, cc = np.nonzero(edges)
    n = len(rr)
    best = np.full(n, -1.0)
    rec = dict(dm=np.zeros((n, 3), np.float32), TL=np.zeros(n, np.float32), TR=np.zeros(n, np.float32),
               A=np.zeros((n, 3), np.float32), B=np.zeros((n, 3), np.float32), Dtex=np.zeros(n, np.float32))
    for t, (kL, kR) in zip(thetas, pairs_):
        sL = [ME.conv(f, kL) for f in chans]
        sR = [ME.conv(f, kR) for f in chans]
        mL, SL, wL, nL = ME._side(sL)
        mR, SR, wR, nR = ME._side(sR)
        dm = np.stack([(a - b)[rr, cc] for a, b in zip(mL, mR)], 1)
        uu = u32[rr, cc]
        dpar = (uu * dm).sum(1)
        dmu = np.sqrt(np.maximum((dm * dm).sum(1) - dpar ** 2, 0))
        TL = np.maximum(ME._inplane_trace(SL, u32)[rr, cc] - 2 * nL[rr, cc] / (k * wL[rr, cc]), 0)
        TR = np.maximum(ME._inplane_trace(SR, u32)[rr, cc] - 2 * nR[rr, cc] / (k * wR[rr, cc]), 0)
        Dmu = np.maximum(dmu - alpha * np.abs(dpar), 0) / np.sqrt(floor ** 2 + (TL + TR) / 4)
        Dtex = 0.5 * np.abs(np.log((TL / 2 + floor ** 2) / (TR / 2 + floor ** 2)))
        D = np.hypot(Dmu, Dtex)
        upd = D > best
        if upd.any():
            cL, cR = ME.conv(valid.astype(np.float32), kL)[rr, cc], ME.conv(valid.astype(np.float32), kR)[rr, cc]
            A = np.stack([ME.conv(x, kL)[rr, cc] for x in lin], 1) / np.maximum(cL, 1e-6)[:, None]
            B = np.stack([ME.conv(x, kR)[rr, cc] for x in lin], 1) / np.maximum(cR, 1e-6)[:, None]
            best[upd] = D[upd]
            rec["dm"][upd], rec["TL"][upd], rec["TR"][upd], rec["Dtex"][upd] = dm[upd], TL[upd], TR[upd], Dtex[upd]
            rec["A"][upd], rec["B"][upd] = A[upd], B[upd]
    rec["u"] = u32[rr, cc]
    rec["D0"] = best.astype(np.float32)
    return rr, cc, rec


def step_load(path):
    z = np.load(path)
    H, W = (int(v) for v in z["shape"])
    m = np.zeros((H, W), bool)
    c = np.zeros((H, W), np.float32)
    if len(z["coords"]):
        m[z["coords"][:, 0], z["coords"][:, 1]] = True
        c[z["coords"][:, 0], z["coords"][:, 1]] = z["step_contrast"]
    return m, c


def build_cache(img, isd, step, mat, extra=None):
    """Everything a variant needs for one image (in memory; cache_one saves it)."""
    import illum_edges as IE
    H, W = step.shape
    out = dict(shape=np.array([H, W]))
    out["step_pk"] = np.packbits(step.ravel())
    out["mat_pk"] = np.packbits(mat.ravel())
    mr, mc, rec = me_stats(img, isd, mat)
    out.update(me_r=mr.astype(np.int16), me_c=mc.astype(np.int16), **{f"me_{k}": v for k, v in rec.items()})
    lab, _ = ndi.label(mat, structure=np.ones((3, 3)))
    out["me_lab"] = lab[mr, mc].astype(np.int32)
    F, _, _, _ = IE.features(img, isd)
    sr, sc = np.nonzero(step)
    out.update(st_r=sr.astype(np.int16), st_c=sc.astype(np.int16))
    for k in ("dpar", "de1", "de2", "rho", "chi2", "E"):
        out[f"st_{k}"] = F[k][sr, sc].astype(np.float32)
    slab, _ = ndi.label(step, structure=np.ones((3, 3)))
    out["st_lab"] = slab[sr, sc].astype(np.int32)
    L = IM.lum(img)
    for s in SIGMAS:
        out[f"st_s{s:g}"] = IM.pixel_s(IM.smooth(L, s), sr, sc, s)
    return out


def _cache_one(job):
    cv2.setNumThreads(1)
    setname, name, img_path, isd_path, step_path, mat_path, extra = job
    dst = CACHE / setname / f"{name}.npz"
    if dst.exists():
        return name
    img = C.load_rgb(img_path)
    isd = cv2.imread(str(isd_path), cv2.IMREAD_UNCHANGED)
    step, _ = step_load(step_path)
    mat = np.load(mat_path)["edges"].astype(bool)
    out = build_cache(img, isd, step, mat)
    gt_extra = gt_weights(setname, name, img, isd, extra)
    out.update(gt_extra)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **out)
    return name


def gt_weights(setname, name, img, isd, extra):
    """Synthetic GT pixels and their exact s(sigma*) weights."""
    out = {}
    if setname in ("v2", "glossy") and not extra.get("is_orig"):
        gt = np.load(extra["gt"])
        sv = gt["score_valid"].astype(bool)
        Cl = gt["centerline"].astype(bool) & sv
        t = max(2.0, extra["w"] / 2)
        far_ok = sv & (C.dist_to(Cl) > t) & (C.dist_to(gt["gate_edge"].astype(bool)) > t)
        D = IM.model_logchange(gt, cv2.imread(str(Path(gt["isd"].item())), cv2.IMREAD_UNCHANGED))
        r, c = np.nonzero(Cl)
        out.update(gt_r=r.astype(np.int16), gt_c=c.astype(np.int16), gt_t=np.float32(t), far_pk=np.packbits(far_ok.ravel()))
        for s in SIGMAS:
            out[f"gt_s{s:g}"] = IM.gt_s(D, r, c, s)
    elif setname in ("lightness", "coincident", "partial"):
        gt = np.load(extra["gt"])
        B = gt["boundary"].astype(bool)
        r, c = np.nonzero(B)
        kind = gt["kind"][r, c].astype(np.uint8) if "kind" in gt.files else np.full(len(r), 2, np.uint8)
        if setname == "lightness":
            kind = np.full(len(r), 2, np.uint8)          # lightness-only albedo edge
        t = np.maximum(2.0, gt["w"][r, c] / 2) if "w" in gt.files else np.full(len(r), 2.0)
        t = np.where(kind == 2, 2.0, t)
        src = C.load_rgb(extra["src"])
        D = IM.lum(img) - IM.lum(src)
        out.update(gt_r=r.astype(np.int16), gt_c=c.astype(np.int16), gt_kind=kind, gt_tp=t.astype(np.float32))
        for s in SIGMAS:
            out[f"gt_s{s:g}"] = IM.gt_s(D, r, c, s)
    return out


def cmd_cache(args):
    jobs = []
    for s in ("orig",) + SYN_SETS:
        for name, p, isd, step, mat, extra in set_items(s):
            jobs.append((s, name, str(p), str(isd), str(step), str(mat), extra))
    t0 = time.time()
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        list(ex.map(_cache_one, jobs, chunksize=2))
    print(f"cache: {len(jobs)} images, {time.time() - t0:.0f} s")


def load_cache(setname, name):
    z = np.load(CACHE / setname / f"{name}.npz")
    d = {k: z[k] for k in z.files}
    H, W = (int(v) for v in d["shape"])
    d["H"], d["W"] = H, W
    d["step"] = np.unpackbits(d["step_pk"])[:H * W].reshape(H, W).astype(bool)
    d["mat"] = np.unpackbits(d["mat_pk"])[:H * W].reshape(H, W).astype(bool)
    if "far_pk" in d:
        d["far_ok"] = np.unpackbits(d["far_pk"])[:H * W].reshape(H, W).astype(bool)
    return d


# ---------------------------------------------------------------- variants
def S_scan(d):
    """Per material pixel: the S grid, D_mu(S) and the argmin (cached per image dict)."""
    if "_Sx" in d:
        return d["_Sx"]
    A, B = d["me_A"].astype(np.float64), d["me_B"].astype(np.float64)
    hi = 0.95 * np.minimum(A.min(1), B.min(1))
    fr = np.linspace(0, 1, NS, endpoint=False)
    S = np.maximum(hi, 0)[:, None] * fr[None]                                   # (n, NS)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.log(np.maximum(A[:, None] - S[..., None], 1e-6)) - np.log(np.maximum(B[:, None] - S[..., None], 1e-6)) - \
               (np.log(np.maximum(A, 1e-6)) - np.log(np.maximum(B, 1e-6)))[:, None]
    dm = d["me_dm"].astype(np.float64)[:, None] + corr                            # (n, NS, 3)
    Dmu = dmu_of(dm, d)
    k = np.argmin(Dmu, 1)
    d["_Sx"] = (None, None, S[np.arange(len(k)), k])                              # only the per-pixel argmin is kept
    return d["_Sx"]


def dmu_of(dm, d, alpha=0.06, floor=0.03):
    u = d["me_u"].astype(np.float64)
    u = u[:, None] if dm.ndim == 3 else u
    dpar = (u * dm).sum(-1)
    dmu = np.sqrt(np.maximum((dm * dm).sum(-1) - dpar ** 2, 0))
    den = np.sqrt(floor ** 2 + (d["me_TL"] + d["me_TR"]) / 4).astype(np.float64)
    den = den[:, None] if dm.ndim == 3 else den
    return np.maximum(dmu - alpha * np.abs(dpar), 0) / den


def released(d, P):
    """(a): material pixels that a smoothly varying neutral S along their contour makes shadow-consistent."""
    n = len(d["me_r"])
    if not n:
        return np.zeros(0, bool), np.zeros(0)
    Sg, Dmu, Spx = S_scan(d)
    key = ("_Ssm", P["R_S"])
    if key not in d:
        pts = np.stack([d["me_r"], d["me_c"]], 1).astype(np.float64)
        tree = cKDTree(pts)
        nb = tree.query_ball_point(pts, P["R_S"])
        lab = d["me_lab"]
        d[key] = np.array([np.median(Spx[[j for j in js if lab[j] == lab[i]]]) for i, js in enumerate(nb)])
    Ssm = d[key]
    A, B = d["me_A"].astype(np.float64), d["me_B"].astype(np.float64)
    corr = np.log(np.maximum(A - Ssm[:, None], 1e-6)) - np.log(np.maximum(B - Ssm[:, None], 1e-6)) - \
           (np.log(np.maximum(A, 1e-6)) - np.log(np.maximum(B, 1e-6)))
    Dm = dmu_of(d["me_dm"].astype(np.float64) + corr, d)
    D = np.hypot(Dm, d["me_Dtex"])
    return (Ssm > 0) & (D < P["tau_S"]), Ssm


def material_a(d, P):
    if not P.get("a"):
        return d["mat"]
    rel, _ = released(d, P)
    m = d["mat"].copy()
    m[d["me_r"][rel], d["me_c"][rel]] = False
    lab, nl = ndi.label(m, structure=np.ones((3, 3)))
    if nl:
        m &= (np.bincount(lab.ravel(), minlength=nl + 1) >= 10)[lab] & (lab > 0)
    return m


def protected(d, P):
    """(b): step pixels on protected contours (bool over step pixels)."""
    lab = d["st_lab"]
    if not P.get("b") or not len(lab):
        return np.zeros(len(lab), bool)
    dpar, de1, de2 = d["st_dpar"].astype(np.float64), d["st_de1"].astype(np.float64), d["st_de2"].astype(np.float64)
    sg = np.where(dpar >= 0, 1.0, -1.0)
    v = np.stack([dpar * sg, de1 * sg, de2 * sg], 1)
    mag = np.linalg.norm(v, axis=1)
    vu = v / np.maximum(mag, 1e-9)[:, None]
    n = lab.max() + 1
    cnt = np.bincount(lab, minlength=n)
    order = np.argsort(lab, kind="stable")
    starts = np.r_[0, np.cumsum(cnt)]
    ok = np.zeros(n, bool)
    for k in np.flatnonzero(cnt >= P["L_p"]):
        idx = order[starts[k]:starts[k + 1]]
        if np.median(np.abs(dpar[idx])) < P["s_p"]:
            continue
        mv = vu[idx].mean(0)
        mv /= max(np.linalg.norm(mv), 1e-9)
        spread = np.median(np.degrees(np.arccos(np.clip(vu[idx] @ mv, -1, 1))))
        cv = mag[idx].std() / max(mag[idx].mean(), 1e-9)
        if spread <= P["spread_p"] and cv <= P["cv_p"] and np.median(d["st_rho"][idx]) <= np.log(P["r_p"]):
            ok[k] = True
    return ok[lab]


def classify(d, P, sigma=None):
    """Variant output (illumination mask)."""
    step = d["step"]
    mat = material_a(d, P)
    near = C.dist_to(mat) <= 2.0
    prot = protected(d, P)
    sub = near.copy()
    if prot.any():
        sub[d["st_r"][prot], d["st_c"][prot]] = False
    ill = step & ~sub
    if P.get("c") and sigma is not None:
        ill = importance_filter(d, ill, sigma, P["theta"])
    return ill


def importance_filter(d, ill, sigma, theta):
    H, W = ill.shape
    smap = np.zeros((H, W), np.float32)
    smap[d["st_r"], d["st_c"]] = d[f"st_s{sigma:g}"]
    lab, n = ndi.label(ill, structure=np.ones((3, 3)))
    if not n:
        return ill
    imp = np.bincount(lab.ravel(), weights=(smap ** 2).ravel() * ill.ravel(), minlength=n + 1)
    keep = imp >= theta
    keep[0] = False
    return keep[lab]


def long_only(ill, Lmin):
    lab, n = ndi.label(ill, structure=np.ones((3, 3)))
    if not n:
        return ill
    return ((np.bincount(lab.ravel(), minlength=n + 1) >= Lmin)[lab]) & ill


# ---------------------------------------------------------------- synthetic evaluation and tuning
_T = {}


def _tinit():
    cv2.setNumThreads(1)
    _T["d"] = {}
    for s in ("orig",) + SYN_SETS:
        for name, *_ in set_items(s):
            _T["d"][(s, name)] = load_cache(s, name)


def syn_eval(P, sigma):
    """Pooled sums: weighted / unweighted recall (v2, glossy), weighted confusion (albedo kinds), long FA."""
    acc = {}
    add = lambda k, v: acc.__setitem__(k, acc.get(k, 0.0) + v)
    orig_ill = {}
    for (s, name), d in _T["d"].items():
        if s == "orig" or (s == "glossy" and name.endswith("__orig")):
            orig_ill[(s, name)] = classify(d, P, sigma)
    for (s, name), d in _T["d"].items():
        if s == "orig" or (s == "glossy" and name.endswith("__orig")):
            continue
        ill = classify(d, P, sigma)
        dist = C.dist_to(ill)
        w = d[f"gt_s{sigma:g}"].astype(np.float64) ** 2
        r, c = d["gt_r"].astype(int), d["gt_c"].astype(int)
        if s in ("v2", "glossy"):
            hit = dist[r, c] <= float(d["gt_t"])
            add(f"{s}|wsum", w.sum()); add(f"{s}|whit", (w * hit).sum())
            add(f"{s}|n", len(hit)); add(f"{s}|hit", hit.sum())
            o = orig_ill[("orig", name.split("__")[0])] if s == "v2" else orig_ill[("glossy", name + "__orig")]
            fa = long_only(ill, 4 * sigma) & d["far_ok"] & (C.dist_to(o) > 2)
            add(f"{s}|fa", fa.sum())
        else:
            hit = dist[r, c] <= d["gt_tp"]
            for kk, nm in ((1, "coinc"), (2, "albedo"), (3, "shadow"), (4, "albedo_in_shadow")):
                sel = d["gt_kind"] == kk
                if sel.any():
                    add(f"{s}:{nm}|wsum", w[sel].sum()); add(f"{s}:{nm}|whit", (w[sel] * hit[sel]).sum())
                    add(f"{s}:{nm}|n", sel.sum()); add(f"{s}:{nm}|hit", hit[sel].sum())
    return acc


def summarize(acc):
    g = lambda k: acc.get(k, 0.0)
    rec = (g("v2|whit") + g("glossy|whit")) / max(g("v2|wsum") + g("glossy|wsum"), 1e-12)
    conf_keys = ["lightness:albedo", "coincident:albedo", "partial:albedo"]
    conf = sum(g(k + "|whit") for k in conf_keys) / max(sum(g(k + "|wsum") for k in conf_keys), 1e-12)
    fa = 1000 * (g("v2|fa") + g("glossy|fa")) / max(g("v2|n") + g("glossy|n"), 1)
    out = dict(wrecall=rec, wconf=conf, fa_long=fa,
               v2_wrecall=g("v2|whit") / max(g("v2|wsum"), 1e-12), v2_recall=g("v2|hit") / max(g("v2|n"), 1),
               glossy_wrecall=g("glossy|whit") / max(g("glossy|wsum"), 1e-12), glossy_recall=g("glossy|hit") / max(g("glossy|n"), 1))
    for k in conf_keys + ["coincident:coinc", "partial:coinc", "partial:albedo_in_shadow"]:
        out[k.replace(":", "_") + "_w"] = g(k + "|whit") / max(g(k + "|wsum"), 1e-12)
        out[k.replace(":", "_")] = g(k + "|hit") / max(g(k + "|n"), 1)
    return {k: round(float(v), 4) for k, v in out.items()}


def _tjob(job):
    P, sigma = job
    return P, sigma, summarize(syn_eval(P, sigma))


def cmd_tune(args):
    rng = np.random.default_rng(0)
    cfg_a = [dict(a=1, tau_S=t, R_S=r) for t in GRID_A["tau_S"] for r in GRID_A["R_S"]]
    cfg_b = [{k: v[rng.integers(len(v))] for k, v in GRID_B.items()} for _ in range(args.n_b)]
    res = {}
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(args.workers, initializer=_tinit) as ex:
        base = {s: r for _, s, r in ex.map(_tjob, [(dict(), s) for s in SIGMAS])}
        for s in SIGMAS:
            res[s] = dict(base=base[s])
        # (a)
        out_a = list(ex.map(_tjob, [(P, s) for s in SIGMAS for P in cfg_a]))
        for s in SIGMAS:
            rows = [(P, r) for P, ss, r in out_a if ss == s]
            ok = [(P, r) for P, r in rows if r["wconf"] <= base[s]["wconf"] + CONF_BUDGET and r["fa_long"] <= FA_BUDGET * base[s]["fa_long"]]
            Pa, ra = max(ok, key=lambda x: x[1]["wrecall"]) if ok else (dict(), base[s])
            res[s].update(a=dict(params=Pa, res=ra, n_feasible=len(ok), table=[dict(**P, **r) for P, r in rows]))
        # (b) on the tuned (a)
        out_b = list(ex.map(_tjob, [({**res[s]["a"]["params"], "b": 1, **Pb}, s) for s in SIGMAS for Pb in cfg_b]))
        for s in SIGMAS:
            rows = [(P, r) for P, ss, r in out_b if ss == s]
            ok = [(P, r) for P, r in rows if r["wconf"] <= base[s]["wconf"] + CONF_BUDGET and r["fa_long"] <= FA_BUDGET * base[s]["fa_long"]]
            Pb, rb = max(ok, key=lambda x: (x[1]["wrecall"], -x[1]["wconf"])) if ok else (res[s]["a"]["params"], res[s]["a"]["res"])
            res[s].update(b=dict(params=Pb, res=rb, n_feasible=len(ok), n_configs=len(rows)))
        # (c) on (a) + (b): importance threshold
        thetas = {s: [0.0] + list(np.geomspace(1e-3, 30, 28)) for s in SIGMAS}
        out_c = list(ex.map(_tjob, [({**res[s]["b"]["params"], "c": 1, "theta": float(th)}, s) for s in SIGMAS for th in thetas[s]]))
        for s in SIGMAS:
            rows = sorted([(P, r) for P, ss, r in out_c if ss == s], key=lambda x: x[0]["theta"])
            ref = res[s]["b"]["res"]["wrecall"]
            ok = [(P, r) for P, r in rows if r["wrecall"] >= RECALL_KEEP * ref]
            Pc, rc = ok[-1] if ok else rows[0]
            res[s].update(c=dict(params=Pc, res=rc, curve=[dict(theta=P["theta"], **r) for P, r in rows]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tune.json").write_text(json.dumps({f"{s:g}": v for s, v in res.items()}, indent=1, default=float))
    for s in SIGMAS:
        for v in ("a", "b", "c"):
            p = {k: (float(x) if isinstance(x, (np.floating, float)) else int(x) if isinstance(x, (np.integer,)) else x)
                 for k, x in res[s][v]["params"].items()}
            (OUT / f"params_{v}_s{s:g}.json").write_text(json.dumps(p, indent=1))
    for s in SIGMAS:
        print(f"sigma* {s:g}: base {res[s]['base']}\n  a {res[s]['a']['params']} feasible {res[s]['a']['n_feasible']}: {res[s]['a']['res']}\n"
              f"  b {res[s]['b']['params']} feasible {res[s]['b']['n_feasible']}/{res[s]['b']['n_configs']}: {res[s]['b']['res']}\n"
              f"  c theta {res[s]['c']['params'].get('theta')}: {res[s]['c']['res']}")


A_FORCED = dict(a=1, tau_S=1.0, R_S=20.0)     # diagnostic: the (a) configuration with the least synthetic confusion


def variant_params(v, sigma):
    if v == "base":
        return dict()
    if v.startswith("af"):                      # diagnostic rows: (a) forced on, then the tuned (b) / (c) stages
        P = dict(A_FORCED)
        if "b" in v[2:]:
            P.update({k: x for k, x in variant_params("b", sigma).items() if k not in ("a", "tau_S", "R_S")})
        if "c" in v[2:]:
            P.update(c=1, theta=variant_params("c", sigma)["theta"])
        return P
    P = json.loads((OUT / f"params_{v}_s{sigma:g}.json").read_text())
    return P


# ---------------------------------------------------------------- real v2 evaluation
VARIANTS = (("base", "step - material"), ("a", "+ (a)"), ("b", "+ (a) + (b)"), ("c", "+ (a) + (b) + (c)"),
            ("af", "diag: (a) forced"), ("afb", "diag: (a) forced + (b)"), ("afbc", "diag: (a) forced + (b) + (c)"))
MAIN = VARIANTS[:4]


def _real_one(stem):
    cv2.setNumThreads(1)
    import m_confusion as MC
    import pairs_score as PS
    import split_metrics as SM
    d = load_cache("orig", stem)
    img = C.load_rgb(C.IMAGE_DIR / f"{stem}.tif")
    noise = C.estimate_noise_robust(img)
    L = IM.lum(img)
    P_all = [q for q in PS.read_pairs(PS.snapshot()[1]["csv"]) if q["image"] == stem]
    w_geom, _ = C.load_geom(stem, img.shape[:2])
    gnear = C.dist_to(w_geom < 0.5) <= 2
    _, patch, mb = SM.image_setup(stem)
    mbt = {q["t"]: (u, sb) for q, u, sb in mb}
    rows = []
    for sigma in SIGMAS:
        Ls = IM.smooth(L, sigma)
        img_s = cv2.GaussianBlur(img.astype(np.float32), (0, 0), sigma)
        pinfo = {}
        for q in P_all:
            s, te, se = IM.pair_s(Ls, q, sigma, img_s, noise)
            ar, ac, br, bc = (int(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
            Lseg = max(np.hypot(br - ar, bc - ac), 1e-9)
            pr, pc = int(round(ar + te * (br - ar) / Lseg)), int(round(ac + te * (bc - ac) / Lseg))
            pinfo[q["t"]] = (s, se, bool(gnear[min(max(pr, 0), d["H"] - 1), min(max(pc, 0), d["W"] - 1)]))
        for v, _ in VARIANTS:
            P = variant_params(v, sigma)
            ill = classify(d, P, sigma)
            ill_long = long_only(ill, 4 * sigma)
            for q in P_all:
                s, se, geo = pinfo[q["t"]]
                hit = bool(PS.near_segment(q, ill))
                hit_long = bool(PS.near_segment(q, ill_long))
                bnd = None
                if q["type"] == "m" and q["t"] in mbt:
                    u, sb = mbt[q["t"]]
                    pts = MC.seg_hits(q, ill)
                    if len(pts):
                        sp = (pts[:, 0] - int(q["a_row"])) * u[0] + (pts[:, 1] - int(q["a_col"])) * u[1]
                        bnd = bool((np.abs(sp - sb) <= 2).any())
                    else:
                        bnd = False
                rows.append(dict(kind="pair", stem=stem, sigma=sigma, v=v, t=q["t"], type=q["type"], s=s, se=se, geo=geo,
                                 hit=hit, hit_long=hit_long, bnd=bnd))
            rows.append(dict(kind="patch", stem=stem, sigma=sigma, v=v, hit=int((ill_long & patch).sum()), n=int(patch.sum()),
                             hit_all=int((ill & patch).sum())))
    # (a) usage on this image: released material pixels, and at i pairs
    for sigma in SIGMAS:
        P = A_FORCED                                # the tuned (a) is off; usage of the forced configuration
        rel, Ssm = released(d, P)
        rows.append(dict(kind="release", stem=stem, sigma=sigma, n_me=int(len(rel)), n_rel=int(rel.sum()),
                         S_med=float(np.median(Ssm[rel])) if rel.any() else float("nan")))
        if sigma == SIGMAS[0]:
            relmap = np.zeros((d["H"], d["W"]), np.int8)
            relmap[d["me_r"], d["me_c"]] = 1
            relmap[d["me_r"][rel], d["me_c"][rel]] = 2
            Smap = np.zeros((d["H"], d["W"]), np.float32)
            Smap[d["me_r"], d["me_c"]] = Ssm
            for q in P_all:
                if q["type"] != "i":
                    continue
                pts = MC.seg_hits(q, relmap > 0)
                if len(pts):
                    v_ = relmap[pts[:, 0], pts[:, 1]]
                    rows.append(dict(kind="pair_rel", stem=stem, t=q["t"], n_me=int(len(v_)), n_rel=int((v_ == 2).sum()),
                                     S=float(np.median(Smap[pts[:, 0], pts[:, 1]]))))
    return rows


def wsum(R, key="hit", wkey="w2"):
    num = sum(r[wkey] * r[key] for r in R)
    den = sum(r[wkey] for r in R)
    return num / den if den else float("nan")


def boot(R, fn, reps=2000):
    stems = sorted({r["stem"] for r in R})
    by = {s: [r for r in R if r["stem"] == s] for s in stems}
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(reps):
        pick = rng.integers(0, len(stems), len(stems))
        vals.append(fn([r for k in pick for r in by[stems[k]]]))
    vals = np.array(vals, float)
    vals = vals[np.isfinite(vals)]
    return [round(float(x), 3) for x in np.percentile(vals, [2.5, 97.5])] if len(vals) else None


def cmd_real(args):
    import pairs_score as PS
    if PS.snapshot()[0] != "v2":
        raise SystemExit("run with PAIRS_SNAPSHOT=v2")
    stems = [p.stem for p in C.list_images()]
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        rows = [r for res in ex.map(_real_one, stems) for r in res]
    tune = json.loads((OUT / "tune.json").read_text())
    pr = [r for r in rows if r["kind"] == "pair"]
    for r in pr:
        r["w2"], r["w1"] = r["s"] ** 2, abs(r["s"])
    L = ["# Major illumination boundaries: step - material and variants (a), (b), (c)", "",
         "Dev set: real v2 pairs (sky rule), 10 images; variants tuned on synthetic data only (`outputs/major/tune.json`). "
         "w = s(sigma*)^2 (|s| in brackets); hit = an illumination pixel within 1 px of the A-B segment. Image-bootstrap CIs "
         "(2000, seed 0).", ""]
    # s_min
    smin = {}
    L += ["## s(sigma*) and its noise floor", "", "| sigma* | median SE of s (i/b pairs) | s_min = 3 x median SE | i/b pairs with |s| >= s_min | m pairs with |s| >= s_min | median |s| i/b | median |s| m |", "|---|---|---|---|---|---|---|"]
    for sg in SIGMAS:
        R = [r for r in pr if r["sigma"] == sg and r["v"] == "base"]
        ib = [r for r in R if r["type"] in ("i", "b")]
        mm = [r for r in R if r["type"] == "m"]
        se = float(np.median([r["se"] for r in ib]))
        smin[sg] = 3 * se
        L.append(f"| {sg:g} | {se:.4f} | {3 * se:.4f} | {sum(abs(r['s']) >= 3 * se for r in ib)}/{len(ib)} | "
                 f"{sum(abs(r['s']) >= 3 * se for r in mm)}/{len(mm)} | {np.median([abs(r['s']) for r in ib]):.3f} | {np.median([abs(r['s']) for r in mm]):.3f} |")
    # synthetic summary
    L += ["", "## Synthetic (tuning sets; exact GT weights)", "",
          "| sigma* | variant | weighted recall v2 / glossy | unweighted recall v2 / glossy | weighted confusion (pooled albedo kinds) | lightness-only illum (w / unw) | coincident albedo-only illum (w / unw) | partial albedo (w / unw) | coincident: coinc recall | long-contour FA / 1k | params |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for sg in SIGMAS:
        T = tune[f"{sg:g}"]
        for v, nm in MAIN + (("af", "diag: (a) forced"),):
            if v == "af":
                r = next(x for x in T["a"]["table"] if x["tau_S"] == A_FORCED["tau_S"] and x["R_S"] == A_FORCED["R_S"])
                L.append(f"| {sg:g} | {nm} | {r['v2_wrecall']:.3f} / {r['glossy_wrecall']:.3f} | {r['v2_recall']:.3f} / {r['glossy_recall']:.3f} | "
                         f"{r['wconf']:.3f} | {r['lightness_albedo_w']:.3f} / {r['lightness_albedo']:.3f} | {r['coincident_albedo_w']:.3f} / {r['coincident_albedo']:.3f} | "
                         f"{r['partial_albedo_w']:.3f} / {r['partial_albedo']:.3f} | {r['coincident_coinc']:.3f} | {r['fa_long']:.1f} | infeasible (budget) |")
                continue
            r = T["base"] if v == "base" else T[v]["res"]
            P = {} if v == "base" else T[v]["params"]
            L.append(f"| {sg:g} | {nm} | {r['v2_wrecall']:.3f} / {r['glossy_wrecall']:.3f} | {r['v2_recall']:.3f} / {r['glossy_recall']:.3f} | "
                     f"{r['wconf']:.3f} | {r['lightness_albedo_w']:.3f} / {r['lightness_albedo']:.3f} | {r['coincident_albedo_w']:.3f} / {r['coincident_albedo']:.3f} | "
                     f"{r['partial_albedo_w']:.3f} / {r['partial_albedo']:.3f} | {r['coincident_coinc']:.3f} | {r['fa_long']:.1f} | "
                     f"{json.dumps({k: x for k, x in P.items() if k not in ('a', 'b', 'c')})} |")
    # real tables
    scopes = (("all", set(stems)), ("w/o 084", set(stems) - {"taiwei_cui_084"}))
    for sg in SIGMAS:
        L += ["", f"## Real v2, sigma* = {sg:g} px", "",
              "| variant | images | weighted recall i+b [CI] (|s|) | unweighted recall | recall |s| >= s_min | weighted any-m confusion [CI] (|s|) | weighted (a) boundary confusion | any-m confusion, contours >= 4 sigma* (unweighted) | patch FA, contours >= 4 sigma* | geometric cover of i+b (weighted) | detected or geometric (weighted) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for v, nm in VARIANTS:
            for sc, keep in scopes:
                R = [r for r in pr if r["sigma"] == sg and r["v"] == v and r["stem"] in keep]
                ib = [r for r in R if r["type"] in ("i", "b")]
                mm = [r for r in R if r["type"] == "m"]
                mb_ = [r for r in mm if r["bnd"] is not None]
                for r in mb_:
                    r["bndi"] = int(r["bnd"])
                for r in ib:
                    r["union"] = int(r["hit"] or r["geo"])
                big = [r for r in ib if abs(r["s"]) >= smin[sg]]
                pt = [r for r in rows if r["kind"] == "patch" and r["sigma"] == sg and r["v"] == v and r["stem"] in keep]
                L.append(f"| {nm} | {sc} | {wsum(ib):.3f} {boot(ib, wsum)} ({wsum(ib, wkey='w1'):.3f}) | {np.mean([r['hit'] for r in ib]):.3f} | "
                         f"{np.mean([r['hit'] for r in big]):.3f} ({len(big)}) | {wsum(mm):.3f} {boot(mm, wsum)} ({wsum(mm, wkey='w1'):.3f}) | "
                         f"{wsum(mb_, 'bndi'):.3f} | {np.mean([r['hit_long'] for r in mm]):.3f} | "
                         f"{sum(r['hit'] for r in pt) / max(sum(r['n'] for r in pt), 1):.4f} | {wsum(ib, 'geo'):.3f} | {wsum(ib, 'union'):.3f} |")
        # recall by s bin
        edges = [0, 0.05, 0.1, 0.2, 0.4, 0.8, 10]
        L += ["", f"Recall of i+b pairs by |s(sigma* = {sg:g})| (all images):", "",
              "| variant | " + " | ".join(f"[{a:g}, {b:g})" for a, b in zip(edges[:-1], edges[1:])) + " |", "|---|" + "---|" * (len(edges) - 1)]
        for v, nm in VARIANTS:
            ib = [r for r in pr if r["sigma"] == sg and r["v"] == v and r["type"] in ("i", "b")]
            cells = []
            for a, b in zip(edges[:-1], edges[1:]):
                Q = [r for r in ib if a <= abs(r["s"]) < b]
                cells.append(f"{np.mean([r['hit'] for r in Q]):.2f} ({len(Q)})" if Q else "-")
            L.append(f"| {nm} | " + " | ".join(cells) + " |")
    # (a) usage
    rel = [r for r in rows if r["kind"] == "release"]
    L += ["", "## How often (a) uses S > 0 (released material-edge pixels; the forced configuration, since the tuned (a) is off)", "",
          "| image | " + " | ".join(f"sigma* {s:g}: released / material px (median S)" for s in SIGMAS) + " |", "|---|" + "---|" * len(SIGMAS)]
    for st in stems:
        cells = []
        for sg in SIGMAS:
            r = next(x for x in rel if x["stem"] == st and x["sigma"] == sg)
            cells.append(f"{r['n_rel']} / {r['n_me']} ({r['n_rel'] / max(r['n_me'], 1):.1%}; S {r['S_med']:.0f})")
        L.append(f"| {st} | " + " | ".join(cells) + " |")
    cl = {}
    if (C.OUT / "major" / "diag" / "pairs_S.csv").exists():
        with open(C.OUT / "major" / "diag" / "pairs_S.csv") as f:
            cl = {r["t"]: r for r in csv.DictReader(f)}
    prl = [r for r in rows if r["kind"] == "pair_rel"]
    by = {}
    for r in prl:
        by.setdefault(cl.get(str(r["t"]), {}).get("cluster", r["stem"][-3:] + "/?"), []).append(r)
    L += ["", "By spatial cluster of i pairs (surface proxy; i pairs with a material edge within 1 px of the segment, "
          ">= 3 such pairs): pairs whose crossing material pixels are released / all, median S along them", "",
          "| cluster | centre (x, y) | pairs with a material edge | released (any crossing pixel) | median S | median best S from patches (major_diag) |",
          "|---|---|---|---|---|---|"]
    for k, R in sorted(by.items()):
        if len(R) < 3:
            continue
        P_ = [cl.get(str(r["t"]), {}) for r in R]
        cx = np.median([float(p_["col"]) for p_ in P_ if p_]) if any(P_) else float("nan")
        cy = np.median([float(p_["row"]) for p_ in P_ if p_]) if any(P_) else float("nan")
        L.append(f"| {k} | ({cx:.0f}, {cy:.0f}) | {len(R)} | {sum(r['n_rel'] > 0 for r in R)} | {np.median([r['S'] for r in R]):.0f} | "
                 f"{np.median([float(p_['S']) for p_ in P_ if p_]):.0f} |")
    # explicit checks
    L += ["", "## Explicit checks", ""]
    L += check_spots(rows, pr)
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    (OUT / "report.json").write_text(json.dumps(dict(rows=rows, s_min=smin), default=float))
    print("\n".join(L))


def cmd_paired(args):
    """Paired image-bootstrap differences vs step - material (weighted recall, weighted any-m confusion), appended to
    report.md from report.json."""
    rows = json.loads((OUT / "report.json").read_text())["rows"]
    pr = [r for r in rows if r["kind"] == "pair"]
    stems = sorted({r["stem"] for r in pr})
    idx = np.random.default_rng(0).integers(0, len(stems), (2000, len(stems)))
    L = ["", "## Paired differences vs step - material (image bootstrap, 2000, seed 0)", "",
         "| sigma* | variant | images | weighted recall diff [CI] | weighted any-m confusion diff [CI] | weighted (a) boundary confusion diff [CI] |",
         "|---|---|---|---|---|---|"]

    def per_image(R, key, types):
        a = np.zeros((len(stems), 2))
        for r in R:
            if r["type"] in types and r.get(key) is not None:
                w = r["s"] ** 2
                a[stems.index(r["stem"])] += (w * bool(r[key]), w)
        return a
    for sg in SIGMAS:
        base = [r for r in pr if r["sigma"] == sg and r["v"] == "base"]
        for v, nm in VARIANTS[1:]:
            R = [r for r in pr if r["sigma"] == sg and r["v"] == v]
            for sc, keep in (("all", stems), ("w/o 084", [x for x in stems if x != "taiwei_cui_084"])):
                ki = np.array([stems.index(x) for x in keep])
                cells = []
                for key, types in (("hit", ("i", "b")), ("hit", ("m",)), ("bnd", ("m",))):
                    A, B = per_image(R, key, types)[ki], per_image(base, key, types)[ki]
                    full = A[:, 0].sum() / A[:, 1].sum() - B[:, 0].sum() / B[:, 1].sum()
                    jj = np.random.default_rng(0).integers(0, len(ki), (2000, len(ki)))
                    bs = A[jj, 0].sum(1) / A[jj, 1].sum(1) - B[jj, 0].sum(1) / B[jj, 1].sum(1)
                    cells.append(f"{full:+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
                L.append(f"| {sg:g} | {nm} | {sc} | " + " | ".join(cells) + " |")
    with open(OUT / "report.md", "a") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


def check_spots(rows, pr):
    """084 wall edge (major_diag's located line) and the 090 cabinet (spatial cluster 090/5, S ~ 540)."""
    import major_diag as MD
    L = []
    diag = MD.OUT / "pairs_S.csv"
    cl = {}
    if diag.exists():
        with open(diag) as f:
            for r in csv.DictReader(f):
                cl[r["t"]] = r
    st = "taiwei_cui_084"
    img = C.load_rgb(C.IMAGE_DIR / f"{st}.tif")
    d = load_cache("orig", st)
    lum = cv2.GaussianBlur(C.log_rgb(img).mean(-1).astype(np.float32), (0, 0), 1.5)
    gy, gx = np.gradient(lum)
    (x0, y0), (x1, y1) = MD.WALL
    t = np.array([x1 - x0, y1 - y0], float); t /= np.linalg.norm(t)
    nrm = np.array([-t[1], t[0]])
    pts = []
    for k in range(int(np.hypot(x1 - x0, y1 - y0)) + 1):
        bx, by = x0 + k * t[0], y0 + k * t[1]
        offs = np.arange(-8, 8.5, 0.5)
        xs, ys = bx + offs * nrm[0], by + offs * nrm[1]
        g = np.abs(ndi.map_coordinates(gx, [ys, xs], order=1) * nrm[0] + ndi.map_coordinates(gy, [ys, xs], order=1) * nrm[1])
        j = int(np.argmax(g))
        pts.append((int(round(ys[j])), int(round(xs[j]))))
    pts = np.array(pts)
    L += ["**084 wall shadow edge** (located line, 174 points): share within 2 px of a detection", "",
          "| sigma* | " + " | ".join(nm for _, nm in VARIANTS) + " |", "|---|" + "---|" * len(VARIANTS)]
    for sg in SIGMAS:
        cells = []
        for v, _ in VARIANTS:
            ill = classify(d, variant_params(v, sg), sg)
            cells.append(f"{(C.dist_to(ill)[pts[:, 0], pts[:, 1]] <= 2).mean():.2f}")
        L.append(f"| {sg:g} | " + " | ".join(cells) + " |")
    cab = [t_ for t_, r in cl.items() if r.get("cluster") == "090/5"]
    L += ["", f"**090 cabinet** (spatial cluster 090/5 of major_diag, x ~ 165, y ~ 554, best S ~ 500-590; identified by "
          f"matching the reported S ~ 540 [flag]): {len(cab)} i pairs; hits", "",
          "| sigma* | " + " | ".join(nm for _, nm in VARIANTS) + " |", "|---|" + "---|" * len(VARIANTS)]
    for sg in SIGMAS:
        cells = []
        for v, _ in VARIANTS:
            R = [r for r in pr if r["sigma"] == sg and r["v"] == v and str(r["t"]) in cab]
            cells.append(f"{sum(r['hit'] for r in R)}/{len(R)}")
        L.append(f"| {sg:g} | " + " | ".join(cells) + " |")
    wall_ts = [r["t"] for r in pr if r["stem"] == st and r["sigma"] == 2.0 and r["v"] == "base" and cl.get(str(r["t"]), {}).get("cluster") in ("084/18", "084/10")]
    L += ["", f"084 wall-region i pairs (clusters 084/18 and 084/10, x ~ 850-970): {len(wall_ts)}; hits", "",
          "| sigma* | " + " | ".join(nm for _, nm in VARIANTS) + " |", "|---|" + "---|" * len(VARIANTS)]
    for sg in SIGMAS:
        cells = []
        for v, _ in VARIANTS:
            R = [r for r in pr if r["sigma"] == sg and r["v"] == v and r["t"] in wall_ts]
            cells.append(f"{sum(r['hit'] for r in R)}/{len(R)}")
        L.append(f"| {sg:g} | " + " | ".join(cells) + " |")
    return L


# ---------------------------------------------------------------- freeze and run on new images
FROZEN = C.ROOT / "frozen" / "major"
CODE = ["illumination_edge/major_edges.py", "illumination_edge/importance.py", "illumination_edge/common.py",
        "illumination_edge/illum_edges.py", "log_chromaticity/material_edges.py", "edges/step_edges.py",
        "edges/canny_edges.py", "edges/run_canny_batch.py", "log_chromaticity/uv.lock", "edges/uv.lock"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cmd_freeze(args):
    man = FROZEN / "MANIFEST.json"
    if man.exists():
        raise SystemExit(f"{man} exists: frozen. Never edit it.")
    FROZEN.mkdir(parents=True, exist_ok=True)
    M = dict(frozen_at=dt.datetime.now().isoformat(timespec="seconds"), variants={},
             code={rel: sha(C.CODEBASE / rel) for rel in CODE})
    for sg in SIGMAS:
        for v in ("a", "b", "c"):
            nm = f"{v}_s{sg:g}"
            dst = FROZEN / f"params_{nm}.json"
            dst.write_text((OUT / f"params_{v}_s{sg:g}.json").read_text())
            M["variants"][nm] = dict(params=dst.name, params_sha256=sha(dst), sigma=sg,
                                     stages={"a": "+ (a)", "b": "+ (a) + (b)", "c": "+ (a) + (b) + (c)"}[v])
    man.write_text(json.dumps(M, indent=1) + "\n")
    os.chmod(man, 0o444)
    print(f"froze {len(M['variants'])} variants -> {man}")


def check_frozen(allow=False):
    M = json.loads((FROZEN / "MANIFEST.json").read_text())
    bad = [rel for rel, h in M["code"].items() if sha(C.CODEBASE / rel) != h]
    bad += [v["params"] for v in M["variants"].values() if sha(FROZEN / v["params"]) != v["params_sha256"]]
    if bad and not allow:
        raise SystemExit("frozen major variants changed: " + ", ".join(bad))
    return M, bad


def run_one(job):
    cv2.setNumThreads(1)
    img_path, isd_path, step_npz, mat_npz, out, names = job
    img = C.load_rgb(img_path)
    isd = cv2.imread(str(isd_path), cv2.IMREAD_UNCHANGED)
    step, _ = step_load(step_npz)
    z = np.load(mat_npz)
    mat = (z["edges"] if "edges" in z.files else z["material"]).astype(bool)
    d = build_cache(img, isd, step, mat)
    H, W = step.shape
    d.update(H=H, W=W, step=step, mat=mat)
    stem = Path(img_path).stem
    for nm in names:
        v, sg = nm.split("_s")
        P = json.loads((FROZEN / f"params_{nm}.json").read_text())
        ill = classify(d, P, float(sg))
        Path(out, nm).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(out, nm, f"{stem}.npz"), illum=ill, ambiguous=np.zeros_like(ill), material=material_a(d, P))
    return stem


def run(paths, isd_dir, out, names, workers, allow=False, step_dir=None, mat_dir=None):
    """Frozen major variants on new images. Step edges and material edges are reused from step_dir / mat_dir
    (candidates.py's run writes them: <out>/_step/<stem>.npz and step_minus_material/<stem>.npz 'material')."""
    M, bad = check_frozen(allow)
    out = Path(out)
    jobs = [(str(p), str(Path(isd_dir) / f"{p.stem}_isd.tiff"), str(Path(step_dir) / f"{p.stem}.npz"),
             str(Path(mat_dir) / f"{p.stem}.npz"), str(out), tuple(names)) for p in paths]
    with ProcessPoolExecutor(workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        list(ex.map(run_one, jobs))
    rec = dict(ran_at=dt.datetime.now().isoformat(timespec="seconds"), names=list(names), modified=bad,
               manifest_sha256=sha(FROZEN / "MANIFEST.json"))
    (out / "major_run.json").write_text(json.dumps(rec, indent=1))
    return rec


def cmd_run(args):
    src = Path(args.input)
    paths = [src] if src.is_file() else C.list_images(src)
    names = args.variants or list(json.loads((FROZEN / "MANIFEST.json").read_text())["variants"])
    run(paths, args.isd_dir, args.out, names, args.workers, args.allow_modified, args.step_dir, args.material_dir)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("glossy", "cache", "tune", "real"):
        s = sub.add_parser(nm)
        s.add_argument("--workers", type=int, default=12)
        if nm == "tune":
            s.add_argument("--n-b", type=int, default=250)
    sub.add_parser("freeze")
    sub.add_parser("paired", help="append paired differences vs step - material to report.md")
    r = sub.add_parser("run", help="frozen major variants on new images (needs step and material npz from candidates.py run)")
    r.add_argument("input")
    r.add_argument("--isd-dir", required=True)
    r.add_argument("--step-dir", required=True, help="step npz folder (candidates.py run: <out>/_step)")
    r.add_argument("--material-dir", required=True, help="npz with 'edges' or 'material' per stem")
    r.add_argument("--out", required=True)
    r.add_argument("--variants", nargs="*")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--allow-modified", action="store_true")
    args = ap.parse_args()
    dict(glossy=cmd_glossy, cache=cmd_cache, tune=cmd_tune, real=cmd_real, freeze=cmd_freeze, run=cmd_run,
         paired=cmd_paired)[args.cmd](args)


if __name__ == "__main__":
    main()
