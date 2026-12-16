#!/usr/bin/env python3
"""Oracle ISD correction on badly-mapped images, with tolerance 4 px and the texture cap; image-only trigger search
(METRICS.md, same title). log_chromaticity env:

    illumination_edge/run.sh isd_oracle.py masks [--workers 16]     # corrected TIFFs, arm b / d masks, manifest, configs
    illumination_edge/run.sh isd_oracle.py signals [--workers 16]   # label-free trigger signals T1-T5, all 80
    illumination_edge/run.sh isd_oracle.py eval [--workers 16]      # labelled: pair readouts, spot checks, AUCs, scatter
    illumination_edge/run.sh isd_oracle.py tables

ORACLE UPPER BOUND, NOT A METHOD: images are selected by their map-ISD error against the i-pair ISD (annotations). The
corrected ISDs come from the image alone (the stored non-selective recalibration, reused, not recomputed).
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

import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import common as C
import cone_sweep as CS
import material_trace as MT
import pairs_score as PS
import sobel_base_run as SBR

sys.path.insert(0, str(C.ROOT.parent))
from edges import isd_recal as IR   # noqa: E402
from edges import sobel_base as SB  # noqa: E402

OUT = C.OUT / "isd_oracle"
CFG_DIR = C.ROOT / "detector_configs" / "isd_oracle"
SRC = C.OUT / "isd_texture"
EMP = SRC / "isd_emp.json"
EMP_SHA = "cd9ea9d98846c06ca716aaa8ac0003b820e420a23abf7dcf28180377d48024d3"
RES_SHA = "9b81bf4956dcd8bb6efe3567467621625f8d2eb9aacbddcb134039f3db9133ae"
MV_MASKS = C.OUT / "material_variants" / "masks" / "tol4_cap"
SS, VS = (3, 4), ("global", "local")
SCALE = 65535.0
G = np.ones(3) / np.sqrt(3)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_sources():
    for p, h in ((EMP, EMP_SHA), (SRC / "results.json", RES_SHA)):
        if sha(p) != h:
            raise SystemExit(f"{p}: SHA-256 differs from the registered one")


def isd_table():
    return {r["stem"]: r for r in json.loads((SRC / "results.json").read_text())["isd_table"]}


def selected(s, T=None):
    T = T or isd_table()
    return sorted(k for k, r in T.items() if r.get("val") and r["val"]["ang_map_at_i"] > s)


def cfg_ids():
    return [f"{a}_{v}_s{s}" for a in ("b", "d") for v in VS for s in SS]


def corrected_path(v, stem):
    return OUT / "isd" / v / f"{stem}_isd.tiff"


# ---------------------------------------------------------------- label-free: corrected maps and masks
def corrected_map(E, shape, v):
    H, W = shape[:2]
    if v == "global":
        n = np.broadcast_to(IR.unit(np.array(E["n_emp"])), (H, W, 3))
    else:
        rr, cc = np.mgrid[0:H, 0:W]
        n = IR.local_at(np.array(E["tile_modes"]), np.array(E["cy"]), np.array(E["cx"]), rr.ravel(), cc.ravel()).reshape(H, W, 3)
    return np.ascontiguousarray(n * SCALE, dtype=np.float32)


def masks_one(job):
    cv2.setNumThreads(1)
    stem, E = job
    import glossy_h35sb as GH
    img, isd, raw, gw = CS.inputs(stem)
    ref = np.load(CS.S6 / "runner" / "h29_h35sb" / f"{stem}.npz")
    Pm = MT.pipeline(img, isd, raw, gw, MT.A_NOW)
    gate_map = bool(np.array_equal(Pm["m1"], ref["material"].astype(bool)) and np.array_equal(Pm["illum"], ref["illum"].astype(bool)))
    out = dict(stem=stem, gate_map=gate_map, v={})
    for v in VS:
        p = corrected_path(v, stem)
        p.parent.mkdir(parents=True, exist_ok=True)
        n = corrected_map(E, img.shape, v)
        if not cv2.imwrite(str(p), n):
            raise SystemExit(f"{p}: write failed")
        isd_c = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        rt = bool(isd_c is not None and isd_c.dtype == np.float32 and np.array_equal(isd_c, n))
        P0 = MT.pipeline(img, isd_c, raw, gw, MT.A_NOW)
        run = GH.run_image(img, isd_c, raw, gw)              # the frozen runner itself on the corrected ISD
        il_r, m_r, _ = run["h29_h35sb"]
        gate_b = bool(np.array_equal(P0["m1"], m_r) and np.array_equal(P0["illum"], il_r) and np.array_equal(P0["mat29"], run["h29"][1]))
        f0, c0 = P0["fine"], P0["coarse"]
        caps = (float(np.median(f0["N"][f0["valid"]])), float(np.median(c0["N"][c0["valid"]])))
        Pc = MT.pipeline(img, isd_c, raw, gw, MT.A_NOW, caps=caps)
        b = dict(m29=P0["mat29"], m1=P0["m1"], illum=raw & ~(C.dist_to(P0["m1"]) <= 2.0))
        d = dict(m29=Pc["mat29"], m1=Pc["m1"], illum=raw & ~(C.dist_to(Pc["m1"]) <= 4.0))
        np.savez_compressed(OUT / "work" / f"b_{v}_{stem}.npz", **b)
        np.savez_compressed(OUT / "work" / f"d_{v}_{stem}.npz", **d)
        out["v"][v] = dict(roundtrip=rt, gate_b_equals_runner=gate_b, caps=caps, tiff_sha256=sha(p),
                           m1_changed_px=int((P0["m1"] != ref["material"].astype(bool)).sum()))
    return out


def masks(workers):
    check_sources()
    E = json.loads(EMP.read_text())
    S3 = selected(3)
    (OUT / "work").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(masks_one, [(s, E[s]) for s in S3]))
    bad = [r["stem"] for r in res if not (r["gate_map"] and all(x["roundtrip"] and x["gate_b_equals_runner"] for x in r["v"].values()))]
    if bad:
        raise SystemExit(f"GATE FAILED on {bad}: {json.dumps(res, default=str)[:2000]}")
    stems = [s for _, s in SBR.jobs()]
    sel = {s: set(selected(s)) for s in SS}
    lines = []
    for cid in cfg_ids():
        arm, v, s = cid.split("_")
        s = int(s[1:])
        d = OUT / "masks" / cid
        d.mkdir(parents=True, exist_ok=True)
        for st in stems:
            if st in sel[s]:
                z = np.load(OUT / "work" / f"{arm}_{v}_{st}.npz")
                m = dict(m29=z["m29"], m1=z["m1"], illum=z["illum"])
            elif arm == "b":
                r29 = np.load(CS.S6 / "runner" / "h29" / f"{st}.npz")
                r = np.load(CS.S6 / "runner" / "h29_h35sb" / f"{st}.npz")
                m = dict(m29=r29["material"].astype(bool), m1=r["material"].astype(bool), illum=r["illum"].astype(bool))
            else:
                z = np.load(MV_MASKS / f"{st}.npz")
                m = dict(m29=z["m29"], m1=z["m1"], illum=z["illum"])
            np.savez_compressed(d / f"{st}.npz", **m)
            lines.append(f"{sha(d / f'{st}.npz')}  ./{cid}/{st}.npz")
    man = OUT / "masks_sha256.txt"
    man.write_text("\n".join(lines) + "\n")
    msha = sha(man)
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    for cid in cfg_ids():
        arm, v, s = cid.split("_")
        params = dict(alpha=0.06, isd=dict(kind=f"oracle_emp_{v}", selection=f"map ISD error > {s[1:]} deg (oracle)", source_sha256=EMP_SHA))
        if arm == "d":
            params.update(tex="cap", subtract=dict(kind="isotropic", tol=4))
        cfg = dict(id=f"isd_oracle_{cid}", params=params, selected=sorted(sel[int(s[1:])]),
                   reference=dict(kind="registered oracle-ISD masks", masks_dir=PP.portable(OUT / "masks" / cid), manifest=PP.portable(man), manifest_sha256=msha))
        (CFG_DIR / f"{cid}.json").write_text(json.dumps(cfg, indent=1) + "\n")
    (OUT / "masks_info.json").write_text(json.dumps(res, indent=1))
    print(f"gates ok on {len(res)} selected images (map rebuild = runner; corrected replica = runner on corrected ISD; TIFF round trip); "
          f"manifest {msha}; {len(cfg_ids())} configurations")


# ---------------------------------------------------------------- label-free: trigger signals
def signals_one(job):
    cv2.setNumThreads(1)
    stem, E = job
    img = SB.load_rgb(SBR.img_path(stem))
    nmap = SB.load_isd(SBR.isd_path(stem), img.shape).astype(np.float64)
    nmap /= np.linalg.norm(nmap, axis=-1, keepdims=True)
    H, W = nmap.shape[:2]
    rr, cc = np.mgrid[0:H:4, 0:W:4]
    nm = nmap[rr, cc].reshape(-1, 3)
    n_med = IR.unit(np.array(E["n_med"]))
    ang = lambda a, b: np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))
    T2 = float(np.median(ang(nm, n_med)))
    loc = IR.local_at(np.array(E["tile_modes"]), np.array(E["cy"]), np.array(E["cx"]), rr.ravel(), cc.ravel())
    T3 = float(np.median(ang(loc, nm)))
    v = SB.read_cache(SBR.CACHE, stem, 7)[0]["v"].astype(np.float64)
    vm = np.linalg.norm(v, axis=-1)
    fin = np.isfinite(vm)
    p90 = np.percentile(vm[fin], 90)
    r, c = np.nonzero(fin & (vm >= p90) & (vm > 0))
    vv, nn = v[r, c] / vm[r, c][:, None], nmap[r, c]
    T5 = float(np.mean(np.abs((vv * nn).sum(-1)) >= np.cos(np.deg2rad(1.0))))
    return stem, dict(T1=E["angle_emp_med"], T2=T2, T3=T3, T3b=E["max_tile_angle"], T4a=E["rel_density"],
                      T4b=E["alpha_emp"] / E["alpha_med"], T5=T5)


def signals(workers):
    check_sources()
    E = json.loads(EMP.read_text())
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(signals_one, [(s, E[s]) for _, s in SBR.jobs()]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "signals.json").write_text(json.dumps(res, indent=1))
    print(f"signals for {len(res)} images; sha {sha(OUT / 'signals.json')}")


# ---------------------------------------------------------------- labelled
def arm_keys():
    return ["c"] + [f"{a}_{v}_s{s}" for a in ("b", "d") for v in VS for s in SS]


def eval_one(stem):
    cv2.setNumThreads(1)
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    ann = json.loads(txt)
    ref = np.load(CS.S6 / "runner" / "h29_h35sb" / f"{stem}.npz")
    F = {"a": ref["illum"].astype(bool), "c": np.load(MV_MASKS / f"{stem}.npz")["illum"].astype(bool)}
    for k in arm_keys()[1:]:
        F[k] = np.load(OUT / "masks" / k / f"{stem}.npz")["illum"].astype(bool)
    rows = []
    for p in ann["pairs"]:
        if p["type"] not in ("i", "m", "b"):
            continue
        q = MT.qd(p)
        rows.append(dict(image=stem, id=p["id"], type=p["type"], mx=(p["A"]["x"] + p["B"]["x"]) / 2, my=(p["A"]["y"] + p["B"]["y"]) / 2,
                         F={k: bool(PS.near_segment(q, f)) for k, f in F.items()}))
    return stem, rows


def boot_idx(n):
    return np.random.default_rng(0).integers(0, n, (2000, n))


def block(recs, stems, X, Y="a"):
    """Δ i recall, Δ m false relaxation and net of arm X against arm Y over stems (paired image bootstrap)."""
    if not stems:
        return None
    cnt = lambda t, k: np.array([sum(r["F"][k] for r in recs[s] if r["type"] == t) for s in stems], float)
    n = {t: np.array([sum(r["type"] == t for r in recs[s]) for s in stems], float) for t in ("i", "m")}
    di, dm = cnt("i", X) - cnt("i", Y), cnt("m", X) - cnt("m", Y)
    idx = boot_idx(len(stems))
    with np.errstate(invalid="ignore", divide="ignore"):
        bi = di[idx].sum(1) / n["i"][idx].sum(1)
        bm = dm[idx].sum(1) / n["m"][idx].sum(1)
    ci = lambda b: [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]
    vi, vm = di.sum() / n["i"].sum(), dm.sum() / n["m"].sum()
    return dict(n_images=len(stems), n_i=int(n["i"].sum()), n_m=int(n["m"].sum()), d_recall=dict(v=float(vi), ci=ci(bi)),
                d_false_relax=dict(v=float(vm), ci=ci(bm)), net=dict(v=float(vi - vm), ci=ci(bi - bm)))


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return None
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def auc_ci(pos, neg):
    rng = np.random.default_rng(0)
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    b = [auc(pos[rng.integers(0, len(pos), len(pos))], neg[rng.integers(0, len(neg), len(neg))]) for _ in range(2000)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def youden(pos, neg, hi):
    """Threshold maximising sensitivity + specificity on (pos, neg); hi = True means 'selected if signal >= thr'."""
    best = None
    for t in np.unique(np.concatenate([pos, neg])):
        se = np.mean(pos >= t) if hi else np.mean(pos <= t)
        sp = np.mean(neg < t) if hi else np.mean(neg > t)
        if best is None or se + sp > best[0]:
            best = (se + sp, float(t))
    return best[1]


def scatter(points, path, xlab, ylab):
    Wd, Ht, l, r_, t_, b_ = 900, 640, 90, 40, 60, 80
    img = np.full((Ht, Wd, 3), 255, np.uint8)
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    x0, x1 = min(xs), max(xs)
    pad = (x1 - x0) * 0.05 or 1.0
    xr, yr = (x0 - pad, x1 + pad), (0.0, float(np.ceil(max(ys) + 0.5)))
    X0, X1, Y0, Y1 = l, Wd - r_, t_, Ht - b_
    fx = lambda v: int(round(X0 + (v - xr[0]) / (xr[1] - xr[0]) * (X1 - X0)))
    fy = lambda v: int(round(Y1 - (v - yr[0]) / (yr[1] - yr[0]) * (Y1 - Y0)))
    grey, ink = (225, 225, 225), (60, 60, 60)
    for k in range(6):
        v = xr[0] + (xr[1] - xr[0]) * k / 5
        cv2.line(img, (fx(v), Y0), (fx(v), Y1), grey, 1)
        cv2.putText(img, f"{v:.3g}", (fx(v) - 18, Y1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ink, 1, cv2.LINE_AA)
    for v in np.arange(0, yr[1] + 1e-9, 1.0):
        cv2.line(img, (X0, fy(v)), (X1, fy(v)), grey, 1)
        cv2.putText(img, f"{v:.0f}", (X0 - 30, fy(v) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ink, 1, cv2.LINE_AA)
    cv2.line(img, (X0, fy(3.0)), (X1, fy(3.0)), (80, 80, 200), 1, cv2.LINE_AA)
    cv2.putText(img, "s = 3 deg", (X1 - 80, fy(3.0) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 200), 1, cv2.LINE_AA)
    cv2.rectangle(img, (X0, Y0), (X1, Y1), ink, 1)
    for x, y, split, sel, name in points:
        col = (40, 40, 200) if sel else (150, 110, 60)
        c = (fx(x), fy(y))
        if split == "val":
            cv2.rectangle(img, (c[0] - 5, c[1] - 5), (c[0] + 5, c[1] + 5), col, -1 if sel else 2, cv2.LINE_AA)
        else:
            cv2.circle(img, c, 5, col, -1 if sel else 2, cv2.LINE_AA)
        if name == "taiwei_cui_084":
            cv2.putText(img, "084", (c[0] + 8, c[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ink, 1, cv2.LINE_AA)
    cv2.putText(img, xlab, (X0, Ht - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ink, 1, cv2.LINE_AA)
    cv2.putText(img, ylab, (X0, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ink, 1, cv2.LINE_AA)
    cv2.putText(img, "filled = selected (s 3); circle = train, square = val", (X0 + 250, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ink, 1, cv2.LINE_AA)
    cv2.imwrite(str(path), img)


SIG_NAMES = dict(T1="angle(map median, n_emp) deg", T2="map spread: median angle to map median, deg",
                 T3="local tile map vs map: median angle, deg", T3b="max tile-mode angle from n_emp, deg",
                 T4a="empirical mode prominence (rel. density)", T4b="alpha_emp / alpha_map", T5="share of strong edges within 1 deg of map")


def evaluate(workers):
    check_sources()
    T = isd_table()
    J = SBR.jobs()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = dict(ex.map(eval_one, [s for _, s in J]))
    split = SBR.split_map()
    s42 = [s for n, s in J if n != "draw54"]
    s38 = [s for n, s in J if n == "draw54"]
    allst = s42 + s38
    val = [s for s in allst if split[s] == "val"]
    base = {"train": [s for s in allst if split[s] == "train"], "val": val, "val_without_084": [s for s in val if s != "taiwei_cui_084"],
            "the42": s42, "the38": s38}
    res = dict(selection={}, arms={}, fix_share={}, spot={}, trigger={})
    for s in SS:
        S = selected(s, T)
        res["selection"][s] = [dict(stem=k, set=T[k]["set"], split=T[k]["split"], glossy=T[k]["glossy"], n_i=T[k]["val"]["n_i"],
                                    before=T[k]["val"]["ang_map_at_i"], after_global=T[k]["val"]["ang_emp"], after_local=T[k]["val"]["ang_local"],
                                    alpha_i=T[k]["val"]["alpha_i"]) for k in sorted(S, key=lambda k: -T[k]["val"]["ang_map_at_i"])]
        scopes = dict(base, selected=[x for x in allst if x in S], selected_val=[x for x in val if x in S], rest=[x for x in allst if x not in S])
        for v in VS:
            key = f"s{s}_{v}"
            arms = {"b": f"b_{v}_s{s}", "c": "c", "d": f"d_{v}_s{s}"}
            res["arms"][key] = {a: {sc: block(recs, st, k) for sc, st in scopes.items()} for a, k in arms.items()}
            res["arms"][key]["d_minus_c"] = {sc: block(recs, st, arms["d"], "c") for sc, st in scopes.items()}
            res["fix_share"][key] = {sc: (res["arms"][key]["b"][sc]["net"]["v"] / res["arms"][key]["d"][sc]["net"]["v"]
                                          if res["arms"][key]["d"][sc] and abs(res["arms"][key]["d"][sc]["net"]["v"]) > 1e-12 else None)
                                     for sc in ("train", "val", "val_without_084", "selected")}
            dv = res["arms"][key]["d"]["val"]["net"]
            res["arms"][key]["d_holds_on_val"] = bool(dv["v"] > 0 and dv["ci"][0] > 0)
    # spot checks
    keys = ["a"] + arm_keys()
    g = {}
    for grp in ("upper rail line", "wall cast shadow"):
        for ty in ("i", "m"):
            R = [r for r in recs["taiwei_cui_084"] if r["type"] == ty and SBR.group_of(r["mx"], r["my"]) == grp]
            if R:
                g[f"{grp} / {ty}"] = dict(n=len(R), **{k: float(np.mean([r["F"][k] for r in R])) for k in keys})
    res["spot"]["g084"] = g
    worst = {}
    for st in selected(3, T):
        if st == "taiwei_cui_084":
            continue
        I = [r for r in recs[st] if r["type"] == "i" and not r["F"]["c"]]
        I = [r for r in I if r["F"]["a"]] + [r for r in I if not r["F"]["a"]]
        worst[st] = [dict(id=r["id"], **{k: r["F"][k] for k in keys}) for r in I[:3]]
    res["spot"]["worst_i_under_c"] = worst
    # trigger signals
    sig = json.loads((OUT / "signals.json").read_text())
    S3 = set(selected(3, T))
    have = [s for s in allst if T[s].get("val")]
    (OUT / "scatter").mkdir(parents=True, exist_ok=True)
    for name in SIG_NAMES:
        e = {}
        for sc in ("train", "val", "all80"):
            st = [s for s in have if sc == "all80" or split[s] == sc]
            pos = np.array([sig[s][name] for s in st if s in S3])
            neg = np.array([sig[s][name] for s in st if s not in S3])
            a = auc(pos, neg)
            e[sc] = dict(n_sel=len(pos), n_rest=len(neg), auc=a, separation=max(a, 1 - a), direction="higher" if a >= 0.5 else "lower",
                         ci=auc_ci(pos, neg) if sc != "all80" else None)
        hi = e["train"]["auc"] >= 0.5
        tr_pos = np.array([sig[s][name] for s in have if split[s] == "train" and s in S3])
        tr_neg = np.array([sig[s][name] for s in have if split[s] == "train" and s not in S3])
        thr = youden(tr_pos, tr_neg, hi)
        vp = np.array([sig[s][name] for s in have if split[s] == "val" and s in S3])
        vn = np.array([sig[s][name] for s in have if split[s] == "val" and s not in S3])
        se = float(np.mean(vp >= thr) if hi else np.mean(vp <= thr))
        sp = float(np.mean(vn < thr) if hi else np.mean(vn > thr))
        sep_ci_low = e["train"]["ci"][0] if hi else 1 - e["train"]["ci"][1]
        ok = (e["train"]["separation"] >= 0.85 and e["val"]["separation"] >= 0.85 and e["train"]["direction"] == e["val"]["direction"]
              and sep_ci_low >= 0.70 and se >= 0.8 and sp >= 0.8)
        e["youden_train_threshold"] = thr
        e["val_at_threshold"] = dict(sensitivity=se, specificity=sp)
        e["train_separation_ci_low"] = sep_ci_low
        e["trigger_ok"] = bool(ok)
        e["spearman_with_E_map"] = float(np.corrcoef(np.argsort(np.argsort([sig[s][name] for s in have])),
                                                     np.argsort(np.argsort([T[s]["val"]["ang_map_at_i"] for s in have])))[0, 1])
        p = OUT / "scatter" / f"{name}.png"
        scatter([(sig[s][name], T[s]["val"]["ang_map_at_i"], split[s], s in S3, s) for s in have], p, SIG_NAMES[name], "map ISD error E_map (deg)")
        e["scatter"] = str(p)
        res["trigger"][name] = e
    res["any_trigger"] = [k for k, e in res["trigger"].items() if e["trigger_ok"]]
    with open(OUT / "pairs.jsonl", "w") as f:
        for s in allst:
            for r in recs[s]:
                f.write(json.dumps(r) + "\n")
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("d holds on val:", {k: v["d_holds_on_val"] for k, v in res["arms"].items()}, "| triggers:", res["any_trigger"])


# ---------------------------------------------------------------- tables
def pp(e):
    if e is None:
        return "–"
    return f"{100 * e['v']:+.1f} [{100 * e['ci'][0]:+.1f}, {100 * e['ci'][1]:+.1f}]"


def tables():
    R = json.loads((OUT / "results.json").read_text())
    L = ["ORACLE UPPER BOUND, NOT A METHOD: images selected by map-ISD error against the i-pair ISD (annotations); the corrected ISDs "
         "come from the image only.", ""]
    for s, rows in R["selection"].items():
        L += [f"## Selected images, s = {s}° ({len(rows)})", "", "| image | set | split | glossy | n i | E_map before | after global | after local | i-pair α |",
              "|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {r['stem']} | {r['set']} | {r['split']} | {'yes' if r['glossy'] else 'no'} | {r['n_i']} | {r['before']:.2f} | {r['after_global']:.2f} | "
              f"{r['after_local']:.2f} | {r['alpha_i']:.2f} |" for r in rows]
        L.append("")
    scs = ("train", "val", "val_without_084", "the42", "the38", "selected", "selected_val", "rest")
    for key, A in R["arms"].items():
        L += [f"## Arms against (a), {key.replace('_', ', ')} (pp; Δ i recall / Δ m false-relax / net)", "",
              "| scope | n img | (b) frozen, corrected ISD | (c) tol4 + cap, map | (d) tol4 + cap, corrected | (d) − (c) net |", "|---|---|---|---|---|---|"]
        for sc in scs:
            if A["b"][sc] is None:
                continue
            cell = lambda e: f"{pp(e['d_recall'])} / {pp(e['d_false_relax'])} / **{pp(e['net'])}**"
            L.append(f"| {sc} | {A['b'][sc]['n_images']} | {cell(A['b'][sc])} | {cell(A['c'][sc])} | {cell(A['d'][sc])} | {pp(A['d_minus_c'][sc]['net'])} |")
        fs = R["fix_share"][key]
        L += ["", f"(d) holds on val with 084: **{A['d_holds_on_val']}**. net(b) / net(d): " +
              ", ".join(f"{k} {v:.2f}" if v is not None else f"{k} –" for k, v in fs.items()), ""]
    L += ["## Spot checks: 084 groups (share still relaxed, i.e. crossed by the illumination edges)", ""]
    keys = list(next(iter(R["spot"]["g084"].values())).keys())[1:]
    L += ["| group | n | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    for gname, e in R["spot"]["g084"].items():
        L.append(f"| {gname} | {e['n']} | " + " | ".join(f"{e[k]:.2f}" for k in keys) + " |")
    L += ["", "## Spot checks: other selected images, three worst i pairs under (c) (1 = relaxed)", "",
          "| image | id | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    for st, rows in R["spot"]["worst_i_under_c"].items():
        for r in rows:
            L.append(f"| {st} | {r['id']} | " + " | ".join(str(int(r[k])) for k in keys) + " |")
        if not rows:
            L.append(f"| {st} | (no i pair missed under c) |" + " |" * len(keys))
    L += ["", "## Trigger signals (S_3 against the rest; AUC = P(selected > rest))", "",
          "| signal | train AUC [CI] | val AUC [CI] | all AUC | direction | train Youden thr | val sens / spec | Spearman vs E_map | trigger? | scatter |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, e in R["trigger"].items():
        t, v = e["train"], e["val"]
        L.append(f"| {k}: {SIG_NAMES[k]} | {t['auc']:.2f} [{t['ci'][0]:.2f}, {t['ci'][1]:.2f}] (n {t['n_sel']}/{t['n_rest']}) | "
                 f"{v['auc']:.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}] (n {v['n_sel']}/{v['n_rest']}) | {e['all80']['auc']:.2f} | {t['direction']} | "
                 f"{e['youden_train_threshold']:.3g} | {e['val_at_threshold']['sensitivity']:.2f} / {e['val_at_threshold']['specificity']:.2f} | "
                 f"{e['spearman_with_E_map']:+.2f} | {'yes' if e['trigger_ok'] else 'no'} | {Path(e['scatter']).name} |")
    L += ["", f"Signals meeting the registered trigger criterion: {R['any_trigger'] or 'none'}"]
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("masks", "signals", "eval", "tables"))
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    dict(masks=lambda: masks(a.workers), signals=lambda: signals(a.workers), eval=lambda: evaluate(a.workers), tables=tables)[a.cmd]()


if __name__ == "__main__":
    main()
