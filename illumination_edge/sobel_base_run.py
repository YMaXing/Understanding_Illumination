#!/usr/bin/env python3
"""Sobel base detector driver (METRICS.md "Sobel base detector", items 2-7). log_chromaticity env:

    illumination_edge/run.sh sobel_base_run.py synth                 # item 3 (label-free)
    illumination_edge/run.sh sobel_base_run.py build [--workers 16]  # item 2 parity + item 1 caches, the 80
    illumination_edge/run.sh sobel_base_run.py panels                # item 4 (label-free)
    illumination_edge/run.sh sobel_base_run.py pairs [--workers 16]  # items 5-7 (labelled)

build needs outputs/sobel_base/parity/tifffile_hashes.json (sobel_base_tiffhash.py, edges env). Image data is handled
with OpenCV and numpy only. Writes edge_pipeline/outputs/sobel_base/ (caches) and illumination_edge/outputs/sobel_base/.
"""

import argparse
import hashlib
import json
import multiprocessing
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import norm, spearmanr

import common as C

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "edge_pipeline"))
from edges import sobel_base as SB                  # noqa: E402
from edge_pipeline.adapters import isd_field        # noqa: E402
import m_confusion as MC                            # noqa: E402  (seg_hits: the centre-rule pixel set)
import pairs_score as PS                            # noqa: E402  (near_segment: the crossing check)

S6 = C.OUT / "cbase_p1" / "step6"
OUT = C.OUT / "sobel_base"
CACHE = ROOT / "edge_pipeline" / "outputs" / "sobel_base"
TAG = "annotations-v1.1"
SPLIT = ROOT / "metrics" / "splits" / "split100.json"
KS = SB.KS
PANEL_STEMS = ["taiwei_cui_070", "taiwei_cui_075", "taiwei_cui_084", "acharya_mrudula_072", "acharya_mrudula_094"]
TAUS = np.geomspace(0.005, 2.0, 40)
TAU_TAB = (0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5)
QS = (0, 5, 10, 25, 50, 75, 90, 95, 100)
LOGI_BINS = (-np.inf, 5, 6, 7, 8, 9, 10, np.inf)
SPOT = {"taiwei_cui_070": ["t=1794176887209"], "taiwei_cui_075": ["t=1794166422173", "t=1794166444532"]}
GROUPS_084 = ("upper rail line", "wall cast shadow")


def jobs():
    fg = json.loads((S6 / "frozen_gates.json").read_text())
    if not fg["ok"]:
        raise SystemExit("Phase 1 step 6 frozen-side gates did not pass")
    return [(j["set"], j["stem"]) for j in fg["jobs"]]


def split_map():
    d = json.loads(SPLIT.read_text())["images"]
    return {r["stem"]: r["split"] for r in d} if isinstance(d, list) else {k: v["split"] for k, v in d.items()}


def img_path(stem):
    return S6 / "inputs" / "img" / f"{stem}.tif"


def isd_path(stem):
    return S6 / "inputs" / "isd" / f"{stem}_isd.tiff"


def arr_hash(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(f"{a.dtype.str}|{a.shape}|".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def sha_file(p):
    return SB.file_sha256(p)


# ================================================================ item 3: synthetic
N_SYN = 256
N0 = np.array([0.45, 0.60, 0.66]) / np.linalg.norm([0.45, 0.60, 0.66])
BASE = np.array([7.0, 8.0, 9.0])


def plane(f2d, direction):
    return (BASE[None, None, :] + f2d[..., None] * direction[None, None, :]).astype(np.float32)


def fwhm(p):
    i0 = int(np.argmax(p))
    half = p[i0] / 2
    l = i0
    while l > 0 and p[l - 1] >= half:
        l -= 1
    r = i0
    while r < len(p) - 1 and p[r + 1] >= half:
        r += 1
    xl = l - 1 + (half - p[l - 1]) / (p[l] - p[l - 1]) if l > 0 else float(l)
    xr = r + (p[r] - half) / (p[r] - p[r + 1]) if r < len(p) - 1 else float(r)
    return float(xr - xl)


def render_step(w, angle_deg, ss=8, c=128.0):
    """Area-averaged (ss x ss supersampled) blurred step h = 1 across the line through (c, c) at angle_deg."""
    o = (np.arange(ss) + 0.5) / ss - 0.5
    yy, xx = np.mgrid[0:N_SYN, 0:N_SYN].astype(np.float64)
    a = np.deg2rad(angle_deg)
    acc = np.zeros((N_SYN, N_SYN))
    for dy in o:
        for dx in o:
            d = (xx + dx - c) * np.cos(a) + (yy + dy - c) * np.sin(a)
            acc += (d >= 0).astype(float) if w == 0 else norm.cdf(d / (w / 2.5631))
    return acc / (ss * ss)


def synth():
    res = dict(n0=N0.tolist(), base=BASE.tolist(), size=N_SYN, ramp=[], perp=[], blur=[], aniso=[])
    xx = np.mgrid[0:N_SYN, 0:N_SYN][1].astype(np.float64)
    for k in KS:
        sl = (slice(2 * k, -2 * k), slice(2 * k, -2 * k))
        for s in (0.01, 0.1, 0.5):
            m = SB.detect(plane(s * xx, N0), N0, k)
            res["ramp"].append(dict(k=k, s=s, max_rel_err_vmag=float(np.abs(m["vmag"][sl] / s - 1).max()),
                                    max_abs_cos_err=float(np.abs(m["cos"][sl] - 1).max()),
                                    max_dperp_over_s=float((m["dperp"][sl] / s).max())))
        u = np.cross(N0, [1.0, 0.0, 0.0])
        u /= np.linalg.norm(u)
        m = SB.detect(plane(0.5 * (xx >= 128), u), N0, k)
        edge = m["vmag"] >= 0.5 * m["vmag"].max()
        res["perp"].append(dict(k=k, n_edge_px=int(edge.sum()), max_cos=float(np.nanmax(m["cos"][edge])),
                                max_abs_dperp_minus_vmag=float(np.abs(m["dperp"][edge] - m["vmag"][edge]).max()),
                                n_nan_cos_whole_plane=int(np.isnan(m["cos"]).sum())))
        for w in (0, 2, 4, 8, 16):
            f = (xx >= 128).astype(float) if w == 0 else norm.cdf((xx - 127.5) / (w / 2.5631))
            m = SB.detect(plane(f, N0), N0, k)
            p = m["vmag"][N_SYN // 2].astype(np.float64)
            res["blur"].append(dict(k=k, w=w, peak=float(p.max()), fwhm=fwhm(p), sum=float(p.sum())))
        ramp_ref = None
        for ang in (0.0, 22.5, 45.0):
            a = np.deg2rad(ang)
            yy, xg = np.mgrid[0:N_SYN, 0:N_SYN].astype(np.float64)
            m = SB.detect(plane(0.1 * (xg * np.cos(a) + yy * np.sin(a)), N0), N0, k)
            row = dict(k=k, angle=ang, ramp_mean_vmag_over_s=float(m["vmag"][2 * k:-2 * k, 2 * k:-2 * k].mean() / 0.1))
            for w in (0, 2, 4):
                m = SB.detect(plane(render_step(w, ang), N0), N0, k)
                inner = m["vmag"][3 * k:-3 * k, 3 * k:-3 * k].astype(np.float64)
                row[f"step_w{w}_peak"] = float(inner.max())
                row[f"step_w{w}_median_rowmax"] = float(np.median(inner.max(1)))
            res["aniso"].append(row)
        for row in [r for r in res["aniso"] if r["k"] == k]:
            ref = next(r for r in res["aniso"] if r["k"] == k and r["angle"] == 0.0)
            for w in (0, 2, 4):
                row[f"step_w{w}_peak_ratio_to_0deg"] = row[f"step_w{w}_peak"] / ref[f"step_w{w}_peak"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "synth.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ================================================================ item 2 + item 1: parity and caches
def build_one(job):
    cv2.setNumThreads(1)
    setname, stem = job
    p = img_path(stem)
    a = SB.load_rgb(p)
    b = C.load_rgb(p)
    par = dict(common_equal=bool(a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)),
               sha=arr_hash(a), dtype=str(a.dtype), shape=list(a.shape))
    raw = cv2.imread(str(isd_path(stem)), cv2.IMREAD_UNCHANGED)
    n_sb = SB.load_isd(isd_path(stem), a.shape)
    n_ad = isd_field(raw)
    par["isd_equal"] = bool(n_sb.dtype == n_ad.dtype and np.array_equal(n_sb, n_ad))
    par["isd_mean"] = [float(x) for x in n_sb.reshape(-1, 3).mean(0)]
    logI = SB.log_image(a)
    par["log_equal_common"] = bool(np.array_equal(logI, C.log_rgb(b).astype(np.float32)))
    info = dict(set=setname, inputs=dict(image=sha_file(p), isd=sha_file(isd_path(stem))),
                input_paths=dict(image=str(p.resolve()), isd=str(isd_path(stem).resolve())), shape=list(a.shape[:2]))
    side = {}
    nan = {}
    for k in KS:
        m = SB.detect(logI, n_sb, k)
        nan[k] = int(np.isnan(m["cos"]).sum())
        side[k] = SB.write_cache(CACHE, stem, k, m, info)["npz_sha256"]
    return dict(stem=stem, set=setname, parity=par, npz_sha256=side, n_nan_cos=nan)


def build(workers):
    tf = json.loads((OUT / "parity" / "tifffile_hashes.json").read_text())
    J = jobs()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = list(ex.map(build_one, J))
    rep = dict(opencv=cv2.__version__, numpy=np.__version__, n=len(recs), images={})
    for r in recs:
        t = tf[r["stem"]]
        r["parity"]["tifffile_equal"] = bool(t["sha"] == r["parity"]["sha"] and t["dtype"] == r["parity"]["dtype"]
                                             and t["shape"] == r["parity"]["shape"])
        r["parity"]["orientation_tag"] = t["orientation_tag"]
        rep["images"][r["stem"]] = r
    keys = ("common_equal", "tifffile_equal", "isd_equal", "log_equal_common")
    rep["summary"] = {k: sum(r["parity"][k] for r in recs) for k in keys}
    rep["summary"]["n_nan_cos"] = {k: sum(r["n_nan_cos"][k] for r in recs) for k in KS}
    rep["ok"] = all(v == len(recs) for k, v in rep["summary"].items() if k in keys)
    (OUT / "parity").mkdir(parents=True, exist_ok=True)
    (OUT / "parity" / "build.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["summary"], indent=1), "ok" if rep["ok"] else "PARITY FAILED")
    if not rep["ok"]:
        raise SystemExit("loader / ISD parity failed")


# ================================================================ item 4: panels
CMAP = np.array([[0.267, 0.005, 0.329], [0.229, 0.322, 0.546], [0.128, 0.567, 0.551], [0.369, 0.789, 0.383],
                 [0.993, 0.906, 0.144]])          # viridis anchors (as cbase_p1)


def cmap(x):
    x = np.clip(np.nan_to_num(x, nan=0.0), 0, 1) * (len(CMAP) - 1)
    i = np.minimum(x.astype(int), len(CMAP) - 2)
    f = (x - i)[..., None]
    return (255 * (CMAP[i] * (1 - f) + CMAP[i + 1] * f) + 0.5).astype(np.uint8)


def label(tile_rgb, text):
    t = np.ascontiguousarray(tile_rgb[..., ::-1])
    cv2.rectangle(t, (0, 0), (t.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(t, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    return t                                              # BGR for cv2.imwrite


def panels():
    out = OUT / "panels"
    out.mkdir(parents=True, exist_ok=True)
    rec = {}
    for stem in PANEL_STEMS:
        img = SB.load_rgb(img_path(stem))
        logI = SB.log_image(img)
        M = {k: SB.read_cache(CACHE, stem, k)[0] for k in (7, 9)}
        tone = C.tone(img, pct=99.0)
        lm = logI.mean(-1)
        lo, hi = np.percentile(lm, [1, 99])
        g = np.clip((lm - lo) / (hi - lo), 0, 1)
        vmax = float(np.percentile(np.concatenate([M[7]["vmag"].ravel(), M[9]["vmag"].ravel()]), 99.5))
        tiles = [label(tone, f"{stem} (tone-mapped)"),
                 label(np.repeat((255 * g + 0.5).astype(np.uint8)[..., None], 3, -1),
                       f"log I channel mean [{lo:.2f}, {hi:.2f}]")]
        for k in (7, 9):
            tiles.append(label(cmap(M[k]["vmag"] / vmax), f"|v| k={k}  [0, {vmax:.3f}] log/px"))
        for k in (7, 9):
            c = cmap(M[k]["cos"])
            med = float(np.median(M[k]["vmag"]))
            c[~(M[k]["vmag"] > med)] = 96
            tiles.append(label(c, f"cos k={k} [0,1]; grey: |v| <= median {med:.4f}"))
        for k in (7, 9):
            tiles.append(label(cmap(M[k]["dperp"] / vmax), f"d_perp k={k}  [0, {vmax:.3f}] log/px"))
        il = np.load(S6 / "runner" / "h29_h35sb" / f"{stem}.npz")["illum"].astype(bool)
        dim = (0.35 * tone).astype(np.uint8)
        dim[il] = 255
        tiles.append(label(dim, "frozen default illum (h29_h35sb)"))
        rows = [np.concatenate(tiles[i:i + 3], 1) for i in (0, 3, 6)]
        grid = np.concatenate(rows, 0)
        p = out / f"{stem}.png"
        if not cv2.imwrite(str(p), grid):
            raise IOError(p)
        rec[stem] = dict(path=str(p), sha256=sha_file(p), vmax=vmax, median_vmag={k: float(np.median(M[k]["vmag"])) for k in (7, 9)})
    (out / "panels.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


# ================================================================ items 5-7: pairs, noise floor, spot checks
def kind_of(p):
    t = p["type"]
    if t in ("i", "m", "b"):
        return t
    if t == "s":
        return {"lit": "s_lit", "shadow": "s_shadow"}.get(p.get("lighting"), "s_other")
    if t == "d":
        return "d_same" if p.get("material") == "same" else None
    raise ValueError(f"{p['id']}: unknown pair type {t!r}")


def group_of(mx, my):
    """training/tools/check084_groups.py group_of, verbatim."""
    G = ("upper rail line", "lower rail band", "wall cast shadow", "steps")
    if my < 0.129 * mx + 55:
        return G[0]
    if my < 230:
        return G[1]
    if mx >= 700 and my < 360:
        return G[2]
    return G[3]


def pairs_one(job):
    cv2.setNumThreads(1)
    setname, stem = job
    txt = subprocess.run(["git", "show", f"{TAG}:metrics/annotations/{stem}.json"], cwd=ROOT, check=True,
                         capture_output=True, text=True).stdout
    ann = json.loads(txt)
    if ann.get("image") != stem:
        raise ValueError(f"{stem}: annotation names {ann.get('image')}")
    img = SB.load_rgb(img_path(stem))
    H, W = img.shape[:2]
    valid = C.valid_mask(img)
    lmean = C.log_rgb(img).mean(-1)
    n = SB.load_isd(isd_path(stem), img.shape).astype(np.float64)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    nrev = n[..., ::-1]
    raw = np.load(S6 / "inputs" / "raw" / f"{stem}.npz")["illum"].astype(bool)
    F = np.load(S6 / "runner" / "h29_h35sb" / f"{stem}.npz")["illum"].astype(bool)
    M = {k: SB.read_cache(CACHE, stem, k)[0] for k in KS}
    if raw.shape != (H, W) or F.shape != (H, W) or any(M[k]["vmag"].shape != (H, W) for k in KS):
        raise ValueError(f"{stem}: shape mismatch")
    ones = np.ones((H, W), bool)
    rows, excl, patches = [], {}, {}
    for p in ann["pairs"]:
        kd = kind_of(p)
        if kd is None:
            excl["d_not_same"] = excl.get("d_not_same", 0) + 1
            continue
        q = dict(a_row=p["A"]["y"], a_col=p["A"]["x"], b_row=p["B"]["y"], b_col=p["B"]["x"])
        px = MC.seg_hits(q, ones)
        r = dict(image=stem, set=setname, id=p["id"], kind=kd, n_px=int(len(px)), raw_cross=bool(PS.near_segment(q, raw)),
                 frozen_cross=bool(PS.near_segment(q, F)), mx=(p["A"]["x"] + p["B"]["x"]) / 2, my=(p["A"]["y"] + p["B"]["y"]) / 2)
        for k in KS:
            vals = M[k]["vmag"][px[:, 0], px[:, 1]]
            j = int(np.argmax(vals))
            y, x = int(px[j, 0]), int(px[j, 1])
            v = M[k]["v"][y, x].astype(np.float64)
            vn = float(np.linalg.norm(v))
            r[f"s{k}"] = float(vals[j])
            r[f"cos{k}"] = float(M[k]["cos"][y, x])
            r[f"dperp{k}"] = float(M[k]["dperp"][y, x])
            r[f"dpar{k}"] = float(M[k]["dpar"][y, x])
            r[f"at{k}"] = [y, x]
            r[f"cosrev{k}"] = float(abs(v @ nrev[y, x]) / vn) if vn > 0 else float("nan")
        rows.append(r)
        for e in ("A", "B"):
            key = (int(p[e]["x"]), int(p[e]["y"]), int(p[e]["r"]))
            patches.setdefault(key, set()).add(kd)
    prec = []
    for (x, y, rr), kinds in patches.items():
        y0, y1, x0, x1 = max(y - rr, 0), min(y + rr, H - 1), max(x - rr, 0), min(x + rr, W - 1)
        sl = (slice(y0, y1 + 1), slice(x0, x1 + 1))
        ok = valid[sl]
        if not ok.any():
            prec.append(dict(x=x, y=y, r=rr, kinds=sorted(kinds), n_valid=0))
            continue
        d = dict(x=x, y=y, r=rr, kinds=sorted(kinds), n_valid=int(ok.sum()), mean_logI=float(lmean[sl][ok].mean()))
        for k in KS:
            d[f"v{k}"] = M[k]["vmag"][sl][ok].astype(np.float64).tolist()
        prec.append(d)
    return dict(stem=stem, set=setname, rows=rows, excluded=excl, patches=prec,
                ann_sha256=hashlib.sha256(txt.encode()).hexdigest())


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return None
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):                                   # average ranks over ties
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def quant(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return {f"q{q}": float(np.percentile(v, q)) for q in QS} if len(v) else None


def tau_eq(cov, rate):
    """tau where C(tau) == rate, log-linear interpolation on the descending C."""
    c = np.asarray(cov)
    if rate > c[0] or rate < c[-1]:
        return None
    i = int(np.flatnonzero(c <= rate)[0])
    if i == 0 or c[i] == rate:
        return float(TAUS[i])
    t0, t1, c0, c1 = np.log(TAUS[i - 1]), np.log(TAUS[i]), c[i - 1], c[i]
    return float(np.exp(t0 + (rate - c0) / (c1 - c0) * (t1 - t0)))


def auc_block(rows, k, stems, idx, key, sign=1.0, rev=False):
    f = f"cosrev{k}" if rev else f"{key}{k}"
    I = [(r["image"], sign * r[f]) for r in rows if r["kind"] == "i"]
    Mm = [(r["image"], sign * r[f]) for r in rows if r["kind"] == "m"]
    nan_i = sum(not np.isfinite(v) for _, v in I)
    nan_m = sum(not np.isfinite(v) for _, v in Mm)
    I = [(s, v) for s, v in I if np.isfinite(v)]
    Mm = [(s, v) for s, v in Mm if np.isfinite(v)]
    point = auc([v for _, v in I], [v for _, v in Mm])
    out = dict(auc=point, n_i=len(I), n_m=len(Mm), n_nan_excluded=nan_i + nan_m)
    if idx is not None and point is not None:
        pi = {s: [v for t, v in I if t == s] for s in stems}
        pm = {s: [v for t, v in Mm if t == s] for s in stems}
        bs = []
        for b in idx:
            a = auc([v for j in b for v in pi[stems[j]]], [v for j in b for v in pm[stems[j]]])
            if a is not None:
                bs.append(a)
        out["ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    return out


def scope_table(stems, recs, boot=True):
    rows = [r for s in stems for r in recs[s]["rows"]]
    idx = np.random.default_rng(0).integers(0, len(stems), (2000, len(stems))) if boot else None
    out = dict(n_images=len(stems), kinds={})
    kinds = sorted({r["kind"] for r in rows})
    for kd in kinds:
        R = [r for r in rows if r["kind"] == kd]
        e = dict(n=len(R), raw_cross_rate=float(np.mean([r["raw_cross"] for r in R])),
                 frozen_cross_rate=float(np.mean([r["frozen_cross"] for r in R])), k={})
        for k in KS:
            s = np.array([r[f"s{k}"] for r in R])
            cov = [(s > t).mean() for t in TAUS]
            e["k"][k] = dict(s=quant(s), cos=quant([r[f"cos{k}"] for r in R]), dperp=quant([r[f"dperp{k}"] for r in R]),
                             coverage=[float(c) for c in cov], tau_eq_raw=tau_eq(cov, e["raw_cross_rate"]),
                             n_nan_cos=int(sum(not np.isfinite(r[f"cos{k}"]) for r in R)),
                             median_cos_rev=float(np.nanmedian([r[f"cosrev{k}"] for r in R])))
        out["kinds"][kd] = e
    out["auc"] = {k: dict(cos=auc_block(rows, k, stems, idx, "cos"), neg_dperp=auc_block(rows, k, stems, idx, "dperp", -1.0),
                          cos_isd_reversed=auc_block(rows, k, stems, None, "cos", rev=True)) for k in KS}
    return out


def noise_table(stems, recs, source):
    P = [p for s in stems for p in recs[s]["patches"] if p["n_valid"] > 0 and (source == "all" or any(x.startswith("s_") for x in p["kinds"]))]
    out = dict(n_patches=len(P), bins=[], spearman={})
    for lo, hi in zip(LOGI_BINS[:-1], LOGI_BINS[1:]):
        B = [p for p in P if lo <= p["mean_logI"] < hi]
        e = dict(lo=None if not np.isfinite(lo) else lo, hi=None if not np.isfinite(hi) else hi, n_patches=len(B),
                 n_px=int(sum(p["n_valid"] for p in B)))
        for k in KS:
            v = np.concatenate([p[f"v{k}"] for p in B]) if B else np.array([])
            e[f"k{k}"] = dict(median=float(np.median(v)), p90=float(np.percentile(v, 90))) if len(v) else None
        out["bins"].append(e)
    for k in KS:
        x = [p["mean_logI"] for p in P]
        y = [float(np.median(p[f"v{k}"])) for p in P]
        rho = spearmanr(x, y)
        pop = [b for b in out["bins"] if b["n_patches"] > 0]
        out["spearman"][k] = dict(rho=float(rho.statistic), p=float(rho.pvalue),
                                  darkest_median=pop[0][f"k{k}"]["median"], brightest_median=pop[-1][f"k{k}"]["median"])
    return out


def pairs(workers):
    J = jobs()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = {r["stem"]: r for r in ex.map(pairs_one, J)}
    split = split_map()
    s42 = [s for n, s in J if n != "draw54"]
    s38 = [s for n, s in J if n == "draw54"]
    allst = s42 + s38
    if len(s42) != 42 or len(s38) != 38 or any(split[s] not in ("train", "val") for s in allst):
        raise SystemExit("image sets are not the 42 + 38 train / val")
    val = [s for s in allst if split[s] == "val"]
    scopes = {"the42": s42, "the38": s38, "train": [s for s in allst if split[s] == "train"], "val": val,
              "val_without_084": [s for s in val if s != "taiwei_cui_084"], "all80": allst}
    res = dict(opencv=cv2.__version__, taus=TAUS.tolist(), scope_stems=scopes,
               scopes={k: scope_table(v, recs) for k, v in scopes.items()},
               noise={src: {sc: noise_table(scopes[sc], recs, src) for sc in ("the42", "the38", "all80")} for src in ("all", "s_only")},
               excluded={s: recs[s]["excluded"] for s in allst}, labels={s: recs[s]["ann_sha256"] for s in allst})
    # noise-floor reading (registered)
    rd = {}
    for src in ("all", "s_only"):
        for k in KS:
            conf = []
            for sc in ("the42", "the38"):
                sp = res["noise"][src][sc]["spearman"][k]
                conf.append(sp["rho"] < 0 and sp["darkest_median"] > sp["brightest_median"])
            rd[f"{src}_k{k}"] = "confirmed" if all(conf) else ("refuted" if not any(conf) else "mixed")
    res["noise_reading"] = rd
    # spot checks
    spot = []
    for stem, ids in SPOT.items():
        for r in recs[stem]["rows"]:
            if r["id"] in ids:
                spot.append(r)
    for stem, ids in SPOT.items():
        found = {r["id"] for r in spot if r["image"] == stem}
        if found != set(ids):
            raise SystemExit(f"spot-check pairs not found: {set(ids) - found}")
    r84 = []
    for r in recs["taiwei_cui_084"]["rows"]:
        if r["kind"] in ("i", "m", "b"):
            g = group_of(r["mx"], r["my"])
            if g in GROUPS_084:
                r84.append(dict(r, group=g))
    summ = {}
    for g in GROUPS_084:
        for kd in ("i", "b", "m"):
            R = [r for r in r84 if r["group"] == g and r["kind"] == kd]
            if R:
                summ[f"{g} / {kd}"] = dict(n=len(R), raw_cross=int(sum(r["raw_cross"] for r in R)),
                                           frozen_cross=int(sum(r["frozen_cross"] for r in R)),
                                           **{f"k{k}": dict(s=float(np.median([r[f"s{k}"] for r in R])),
                                                            cos=float(np.nanmedian([r[f"cos{k}"] for r in R])),
                                                            dperp=float(np.median([r[f"dperp{k}"] for r in R]))) for k in KS})
    res["spot"] = dict(named=spot, g084_summary=summ, g084_rows=r84)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "pairs.jsonl", "w") as f:
        for s in allst:
            for r in recs[s]["rows"]:
                f.write(json.dumps(r) + "\n")
    (OUT / "pairs_results.json").write_text(json.dumps(res, indent=1, default=float))
    print("written", OUT / "pairs_results.json")


# ================================================================ markdown tables (from the JSON outputs)
def f3(x):
    return "—" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))


def tables():
    L = []
    sy = json.loads((OUT / "synth.json").read_text())
    L += ["## Synthetic: blurred step (h = 1 along n), |v| profile across the edge", "",
          "| w (px) | " + " | ".join(f"k={k} peak | k={k} FWHM" for k in KS) + " |", "|---|" + "---|---|" * len(KS)]
    for w in (0, 2, 4, 8, 16):
        cells = []
        for k in KS:
            r = next(x for x in sy["blur"] if x["k"] == k and x["w"] == w)
            cells += [f"{r['peak']:.4f}", f"{r['fwhm']:.2f}"]
        L.append(f"| {w} | " + " | ".join(cells) + " |")
    L += ["", "## Synthetic: anisotropy (peak |v| ratio to 0°; ramp mean |v|/s)", "",
          "| k | angle | ramp | step w0 | step w2 | step w4 |", "|---|---|---|---|---|---|"]
    for r in sy["aniso"]:
        L.append(f"| {r['k']} | {r['angle']} | {r['ramp_mean_vmag_over_s']:.5f} | {r['step_w0_peak_ratio_to_0deg']:.4f} | "
                 f"{r['step_w2_peak_ratio_to_0deg']:.4f} | {r['step_w4_peak_ratio_to_0deg']:.4f} |")
    R = json.loads((OUT / "pairs_results.json").read_text())
    for sc in ("the42", "the38", "train", "val", "val_without_084", "all80"):
        T = R["scopes"][sc]
        L += ["", f"## Scope {sc} ({T['n_images']} images)", "",
              "| kind | n | raw cross | frozen cross | k | s q10 | s q25 | s q50 | s q75 | s q90 | τ_eq(raw) | cos q50 | d⊥ q50 | NaN cos |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for kd, e in T["kinds"].items():
            for k in KS:
                z = e["k"][str(k)] if str(k) in e["k"] else e["k"][k]
                L.append(f"| {kd} | {e['n']} | {e['raw_cross_rate']:.3f} | {e['frozen_cross_rate']:.3f} | {k} | "
                         + " | ".join(f3(z["s"][f"q{q}"]) for q in (10, 25, 50, 75, 90))
                         + f" | {f3(z['tau_eq_raw'])} | {f3(z['cos']['q50'])} | {f3(z['dperp']['q50'])} | {z['n_nan_cos']} |")
        L += ["", f"Coverage C(τ) = share with s > τ ({sc})", "",
              "| kind | k | " + " | ".join(str(t) for t in TAU_TAB) + " |", "|---|---|" + "---|" * len(TAU_TAB)]
        taus = np.array(R["taus"])
        for kd in ("i", "b", "m", "s_lit", "s_shadow", "d_same"):
            if kd not in T["kinds"]:
                continue
            for k in KS:
                z = T["kinds"][kd]["k"][str(k)]
                L.append(f"| {kd} | {k} | " + " | ".join(
                    f"{np.interp(np.log(t), np.log(taus), z['coverage']):.3f}" for t in TAU_TAB) + " |")
        L += ["", f"i vs m AUC ({sc}; CI: image bootstrap)", "", "| k | AUC cos | CI | AUC −d⊥ | CI | AUC cos, ISD reversed | n i / m | NaN excl |",
              "|---|---|---|---|---|---|---|---|"]
        for k in KS:
            a = T["auc"][str(k)]
            L.append(f"| {k} | {f3(a['cos']['auc'])} | {a['cos'].get('ci') and '[' + ', '.join(f'{x:.3f}' for x in a['cos']['ci']) + ']'} | "
                     f"{f3(a['neg_dperp']['auc'])} | {a['neg_dperp'].get('ci') and '[' + ', '.join(f'{x:.3f}' for x in a['neg_dperp']['ci']) + ']'} | "
                     f"{f3(a['cos_isd_reversed']['auc'])} | {a['cos']['n_i']} / {a['cos']['n_m']} | {a['cos']['n_nan_excluded']} |")
    for src in ("all", "s_only"):
        for sc in ("the42", "the38"):
            N = R["noise"][src][sc]
            L += ["", f"## Noise floor: patches {src}, {sc} ({N['n_patches']} patches); |v| median / p90", "",
                  "| mean log I bin | patches | px | " + " | ".join(f"k={k}" for k in KS) + " |", "|---|---|---|" + "---|" * len(KS)]
            for b in N["bins"]:
                L.append(f"| [{f3(b['lo'])}, {f3(b['hi'])}) | {b['n_patches']} | {b['n_px']} | " + " | ".join(
                    "—" if b[f"k{k}"] is None else f"{b[f'k{k}']['median']:.4f} / {b[f'k{k}']['p90']:.4f}" for k in KS) + " |")
            L.append("")
            L.append("Spearman ρ (patch mean log I vs patch median |v|): " + "; ".join(
                f"k={k} {N['spearman'][str(k)]['rho']:+.3f}" for k in KS))
    L += ["", f"Noise reading: {R['noise_reading']}", "", "## Spot checks", "",
          "| image | id | kind | k | s | cos | d⊥ | d∥ | at (row, col) | raw cross | frozen cross |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in R["spot"]["named"]:
        for k in KS:
            L.append(f"| {r['image']} | {r['id']} | {r['kind']} | {k} | {r[f's{k}']:.4f} | {r[f'cos{k}']:.3f} | {r[f'dperp{k}']:.4f} | "
                     f"{r[f'dpar{k}']:.4f} | {tuple(r[f'at{k}'])} | {r['raw_cross']} | {r['frozen_cross']} |")
    L += ["", "| 084 group / kind | n | raw cross | frozen cross | " + " | ".join(f"k={k} s / cos / d⊥ (medians)" for k in KS) + " |",
          "|---|---|---|---|" + "---|" * len(KS)]
    for g, e in R["spot"]["g084_summary"].items():
        L.append(f"| {g} | {e['n']} | {e['raw_cross']} | {e['frozen_cross']} | " + " | ".join(
            f"{e[f'k{k}']['s']:.4f} / {e[f'k{k}']['cos']:.3f} / {e[f'k{k}']['dperp']:.4f}" for k in KS) + " |")
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("written", OUT / "tables.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["synth", "build", "panels", "pairs", "tables"])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if a.cmd == "synth":
        synth()
    elif a.cmd == "build":
        build(a.workers)
    elif a.cmd == "panels":
        panels()
    elif a.cmd == "tables":
        tables()
    else:
        pairs(a.workers)


if __name__ == "__main__":
    main()
