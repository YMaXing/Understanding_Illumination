#!/usr/bin/env python3
"""Contour on d, round 5: an illumination floor (c_floor) and the ceiling's groove fix (c_ceil2) (owner; METRICS.md
"Contour on d, round 5"). Train only for design and readouts; acharya_mrudula_039, baskar_akilan_004 and adke_neel_074
as development (counts); never the test split. log_chromaticity env:

    illumination_edge/run.sh floor_run.py run [--workers 4]

depth_q = P_{100-q}(opening(A)) - P_q(closing(A)), A = a * mean(n) from arm c's first solve (x[0] = a), not sky / saturated.
c_floor_q<q>_m<m>: k = 7 centres with c relaxation >= 0.5 whose flank step |med b[6, 12] - med b[-12, -6]| > depth_q + m
are un-relaxed (5 px exact attribution).
c_ceil2: setting C's dense calls + groove calls (dark band, W <= 4, flanks differ >= 0.1, step rule on the flanks),
re-voted (L 10, v 0.3); R_c = 0 where k(d(illum_cand)) > k(d(illum2)) (exact distances).
"""

import argparse
import json
import multiprocessing
import subprocess
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

import ceiling2_run as C2
import common as C
import contour_on_d as X
import m_confusion as MC
import material_trace as MT
import pipeline_weight_contour_d as PWC
from edges import ceiling as CE

CV = X.CV
PB, WE, SBR = X.PB, X.WE, X.SBR
OUT5 = X.OUT / "round5"
RUN = PB.SHARED / "runs" / "c_disc_conf.g_none.r_frozen"
CBUN = PB.SHARED / "bundles" / "c_disc_conf.g_none.r_frozen"
MAT = PB.SHARED / "bundles" / "ceiling_contour__material"
MAT_MAN = PB.SHARED / "manifests" / "ceiling_contour__all80.json"
MAT_MAN_SHA = "53112e2dc723ae278f5e6761b8dd67c4c7d3f712124b5b2c9434d3af613135d5"
RAW = C.OUT / "cbase_p1" / "step6" / "inputs" / "raw"
DEV = ("acharya_mrudula_039", "baskar_akilan_004", "adke_neel_074")
QS, MARGINS = (5, 2, 1), (0.1, 0.2)
SETTINGS = [f"q{q}_m{m}" for q in QS for m in MARGINS]
T = CE.T
WIN_P, WIN_M = (T >= 6) & (T <= 12), (T >= -12) & (T <= -6)
FL_P, FL_M = (T >= 8) & (T <= 12), (T >= -12) & (T <= -8)
KER = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))


def kern(d):
    return np.where(d <= 2.0, 1.0, np.where(d <= 5.0, np.exp(-(d - 2.0) ** 2 / 2.0), 0.0))


def exact_d(mask, rad):
    return np.sqrt(PWC._min_d2(mask, rad))                  # inf beyond rad


def depths(stem):
    z = np.load(RUN / stem / f"{stem}_optimum.npz")
    B = np.load(CBUN / f"{stem}.npz")
    a = z["x"][0].astype(np.float64)
    n = B["isd"].astype(np.float64)
    rec = float(np.abs(a[..., None] * n + z["x"][1][..., None] / np.sqrt(3) - z["log_L"]).max())
    A = (a * n.mean(-1)).astype(np.float32)
    valid = ~(B["region/mask/sky"].astype(bool) | B["region/mask/saturated"].astype(bool))
    hi = cv2.morphologyEx(A, cv2.MORPH_OPEN, KER)[valid].astype(np.float64)
    lo = cv2.morphologyEx(A, cv2.MORPH_CLOSE, KER)[valid].astype(np.float64)
    out = {q: float(np.percentile(hi, 100 - q) - np.percentile(lo, q)) for q in QS}
    lit = {q: float(np.percentile(-lo, 100 - q)) for q in QS}
    return out, dict(recon_max_abs=rec, literal=lit, valid_px=int(valid.sum()))


def flank_step(L):
    """|median b[6, 12] - median b[-12, -6]| per point; NaN when a window has < 3 valid samples."""
    b, ok = L["b"], L["ok"]
    out = np.full(len(b), np.nan)
    for i in range(len(b)):
        p, m = b[i][WIN_P & ok[i]], b[i][WIN_M & ok[i]]
        if len(p) >= 3 and len(m) >= 3:
            out[i] = abs(float(np.median(p)) - float(np.median(m)))
    return out


def unrelax_exact(R, r, c, zsel, rad=5.0):
    out = R.copy()
    if zsel.any():
        Zm, Km = np.zeros(R.shape, bool), np.zeros(R.shape, bool)
        Zm[r[zsel], c[zsel]] = True
        Km[r[~zsel], c[~zsel]] = True
        dz2, dk2 = PWC._min_d2(Zm, rad), PWC._min_d2(Km, rad)
        out[(dz2 <= rad * rad + 1e-9) & (dz2 < dk2)] = 0
    return out


def groove_calls(stem, D, dense, lab):
    """Setting C's step rule on the flanks of grooves (dark band, W <= 4, flanks differ >= 0.1) on contours >= 10."""
    rows, cols, ang = dense["rows"].astype(np.int64), dense["cols"].astype(np.int64), dense["ang"].astype(np.float64)
    L_ = np.bincount(lab)
    cand = (dense["cls"] == CE.CLS_DARK_BAND) & np.isfinite(dense["W"]) & (dense["W"] <= 4.0) & ~dense["W_cens"] & (L_[lab] >= 10)
    ix = np.nonzero(cand)[0]
    mat = np.zeros(len(rows), bool)
    info = dict(candidates=int(len(ix)), unequal=0, pooled=0, material=0, cls_mismatch=0)
    if not len(ix):
        return mat, info
    Lv = CE.point_levels(D["logI"], D["chi"], D["satf"], rows[ix], cols[ix], ang[ix])
    info["cls_mismatch"] = int((Lv["cls"] != CE.CLS_DARK_BAND).sum())
    Xc = CE.sample(D["chi"], rows[ix], cols[ix], ang[ix]).astype(np.float64)
    b, ok = Lv["b"], Lv["ok"]
    keep, ref75, hi, chi_ref = [], [], [], []
    for j in range(len(ix)):
        pm, mm = FL_P & ok[j], FL_M & ok[j]
        if not pm.any() or not mm.any():
            continue
        mp, mmed = float(np.median(b[j][pm])), float(np.median(b[j][mm]))
        if abs(mp - mmed) < 0.1:
            continue
        dk, br = (mm, pm) if mmed < mp else (pm, mm)
        keep.append(j)
        ref75.append(float(np.percentile(b[j][dk], 75)))
        hi.append(float(np.median(b[j][br])))
        chi_ref.append(Xc[j][dk].mean(0))
    info["unequal"] = len(keep)
    if not keep:
        return mat, info
    kj = np.array(keep)
    pools = CE.Pools(D["b"], D["chi"], D["sat"], rmax=80)
    E, NP = pools.ell(rows[ix[kj]], cols[ix[kj]], ang[ix[kj]], Lv["tl"][kj] - CE.CORRIDOR, Lv["tr"][kj] + CE.CORRIDOR,
                      np.array(chi_ref), 80, 0.10, (75, 95))
    r = D["r"][rows[ix[kj]], cols[ix[kj]]]
    ok_pool = (NP >= CE.MIN_POOL) & np.isfinite(E).all(1)
    with np.errstate(invalid="ignore"):
        m = ok_pool & (np.array(ref75) >= E[:, 0] - 0.2) & (np.array(hi) >= E[:, 1] + 0.1) & np.isfinite(r) & (r >= 1.3)
    mat[ix[kj[m]]] = True
    info.update(pooled=int(ok_pool.sum()), material=int(m.sum()))
    return mat, info


def _dense(stem, man):
    fd = X.DENSE / f"{stem}.npz"
    if man["dense"].get(fd.name) != X.sha(fd):
        raise SystemExit(f"{fd}: differs from dense_sha256.txt")
    dense = np.load(fd)
    lab = np.load(X.CONTOUR / "illumination_edge" / "outputs" / "ceiling_contour" / "contours" / f"{stem}.npz")["lab_w40_g0"]
    return dense, lab


def floor_map(stem, Rc, q, margin, man, D=None):
    """c_floor at (q, margin): the round 5 rule as a function (export path; same operations as one())."""
    D = D if D is not None else C2.image_data(stem)
    relax_c = 1.0 - WE.shape(Rc)[0].astype(np.float64)
    dep = depths(stem)[0][q]
    dense, _ = _dense(stem, man)
    rows, cols, ang = dense["rows"].astype(np.int64), dense["cols"].astype(np.int64), dense["ang"].astype(np.float64)
    nsel = relax_c[rows, cols] >= 0.5
    nr, nc_, na = rows[nsel], cols[nsel], ang[nsel]
    st = flank_step(CE.point_levels(D["logI"], D["chi"], D["satf"], nr, nc_, na))
    z = np.nan_to_num(st, nan=-1.0) > dep + margin
    return unrelax_exact(Rc, nr, nc_, z), dict(depth=dep, nodes=int(nsel.sum()), z=int(z.sum()))


def ceil2_map(stem, Rc, man, D=None):
    """c_ceil2: the round 5 groove fix on c + ceiling as a function (export path; same operations as one())."""
    D = D if D is not None else C2.image_data(stem)
    dense, lab = _dense(stem, man)
    rows, cols = dense["rows"].astype(np.int64), dense["cols"].astype(np.int64)
    called0 = dense["calls"][2] == CE.MATERIAL
    gm, ginfo = groove_calls(stem, D, dense, lab)
    v2, _ = CV.vote(lab, called0 | gm, 10, 0.3)
    shape = Rc.shape
    C2m = CV.to_mask(rows, cols, v2, shape)
    f = X.M1_DIR / f"{stem}.npz"
    if man["m1"].get(f"./veto_w8_stageA/{stem}.npz") != X.sha(f):
        raise SystemExit(f"{stem}: m1 not registered")
    tv = np.load(f)
    m1c, ill_c = tv["m1"].astype(bool), tv["illum"].astype(bool)
    raw = np.load(RAW / f"{stem}.npz")["illum"].astype(bool)
    ill_2 = raw & ~(PWC._min_d2(m1c | C2m, 4.0) <= 16 + 1e-9)
    M2 = kern(exact_d(ill_c, 5.0)) > kern(exact_d(ill_2, 5.0))
    return np.where(M2, np.float32(0), Rc).astype(Rc.dtype), dict(groove=ginfo, C2_px=int(C2m.sum()), M2_px=int(M2.sum()))


def one(job):
    stem, at7, man, cman = job
    cv2.setNumThreads(1)
    R = {}
    for a, mm in (("b_disc_cand", man["arms"]), ("f_cand_ceiling", man["arms"]), ("c_disc_conf", cman)):
        f = PB.OUTW / a / f"{stem}.npz"
        if mm[a][stem] != X.sha(f):
            raise SystemExit(f"{f}: not the registered R file")
        R[a] = np.load(f)["R"]
    Rc = R["c_disc_conf"]
    relax_c = 1.0 - WE.shape(Rc)[0].astype(np.float64)
    D = C2.image_data(stem)
    # ---- depth
    dep, dinfo = depths(stem)
    # ---- dense centres
    fd = X.DENSE / f"{stem}.npz"
    if man["dense"].get(fd.name) != X.sha(fd):
        raise SystemExit(f"{fd}: differs from dense_sha256.txt")
    dense = np.load(fd)
    lab = np.load(X.CONTOUR / "illumination_edge" / "outputs" / "ceiling_contour" / "contours" / f"{stem}.npz")["lab_w40_g0"]
    rows, cols, ang = dense["rows"].astype(np.int64), dense["cols"].astype(np.int64), dense["ang"].astype(np.float64)
    # ---- c_floor
    nsel = relax_c[rows, cols] >= 0.5
    nr, nc_, na = rows[nsel], cols[nsel], ang[nsel]
    Ln = CE.point_levels(D["logI"], D["chi"], D["satf"], nr, nc_, na)
    st = flank_step(Ln)
    maps = {}
    for q in QS:
        for mg in MARGINS:
            z = np.nan_to_num(st, nan=-1.0) > dep[q] + mg
            maps[f"q{q}_m{mg}"] = unrelax_exact(Rc, nr, nc_, z)
    # ---- c_ceil2
    mzip = np.load(MAT / f"{stem}.npz")
    called0 = dense["calls"][2] == CE.MATERIAL
    v0, _ = CV.vote(lab, called0, 10, 0.3)
    Cst = mzip["C"].astype(bool)
    gate_C = bool(np.array_equal(CV.to_mask(rows, cols, v0, Cst.shape), Cst))
    gm, ginfo = groove_calls(stem, D, dense, lab)
    v2, _ = CV.vote(lab, called0 | gm, 10, 0.3)
    C2m = CV.to_mask(rows, cols, v2, Cst.shape)
    tv = np.load(X.M1_DIR / f"{stem}.npz")
    if man["m1"].get(f"./veto_w8_stageA/{stem}.npz") != X.sha(X.M1_DIR / f"{stem}.npz"):
        raise SystemExit(f"{stem}: m1 not registered")
    m1c, ill_c = tv["m1"].astype(bool), tv["illum"].astype(bool)
    raw = np.load(RAW / f"{stem}.npz")["illum"].astype(bool)
    ill_f = raw & ~(PWC._min_d2(m1c | Cst, 4.0) <= 16 + 1e-9)
    gate_illum = bool(np.array_equal(ill_f, mzip["illum"].astype(bool)))
    kc = kern(exact_d(ill_c, 5.0))
    M_f = kc > kern(exact_d(ill_f, 5.0))
    M_round4 = (R["b_disc_cand"].astype(np.float64) - R["f_cand_ceiling"].astype(np.float64)) > 1e-6
    gate_M = bool(np.array_equal(M_f, M_round4))
    ill_2 = raw & ~(PWC._min_d2(m1c | C2m, 4.0) <= 16 + 1e-9)
    M2 = kc > kern(exact_d(ill_2, 5.0))
    maps["ceil2"] = np.where(M2, np.float32(0), Rc).astype(Rc.dtype)
    maps["ceil"] = np.where(M_f, np.float32(0), Rc).astype(Rc.dtype)
    relax = {k: 1.0 - WE.shape(v)[0].astype(np.float64) for k, v in maps.items()}
    # ---- pairs
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    pairs = [p for p in json.loads(txt)["pairs"] if p["type"] in X.TYPES]
    P7 = np.array([at7[(stem, p["id"])] for p in pairs], np.int64).reshape(-1, 2)
    Lp = CE.point_levels(D["logI"], D["chi"], D["satf"], P7[:, 0], P7[:, 1], D["e7"][P7[:, 0], P7[:, 1]].astype(np.float64))
    pst = flank_step(Lp)
    ones = np.ones(Rc.shape, bool)
    out_rows = []
    for j, p in enumerate(pairs):
        bnd = MC.seg_hits(MT.qd(p), ones)
        out_rows.append(dict(image=stem, id=p["id"], type=p["type"], d=float(relax_c[bnd[:, 0], bnd[:, 1]].max()),
                             v={k: float(m[bnd[:, 0], bnd[:, 1]].max()) for k, m in relax.items()},
                             step=None if not np.isfinite(pst[j]) else float(pst[j])))
    info = dict(depth=dep, depth_info=dinfo, nodes=int(nsel.sum()), node_steps_valid=int(np.isfinite(st).sum()),
                z={k: int((np.nan_to_num(st, nan=-1.0) > dep[int(k[1:].split('_')[0])] + float(k.split('_m')[1])).sum()) for k in SETTINGS},
                groove=ginfo, C_px=int(Cst.sum()), C2_px=int(C2m.sum()), M_px=int(M_f.sum()), M2_px=int(M2.sum()),
                gates=dict(vote_reproduces_C=gate_C, illum_reproduces_f=gate_illum, M_equals_round4=gate_M))
    return stem, out_rows, info


def run(workers):
    man = X.manifests()
    ccfg = json.loads((PB.CFG_DIR / "weights" / "c_disc_conf.json").read_text())
    cmp_ = C.CODEBASE / ccfg["reference"]["manifest"]
    if X.sha(cmp_) != ccfg["reference"]["manifest_sha256"]:
        raise SystemExit("c manifest not pinned")
    cman = {"c_disc_conf": {s: e["file_sha256"] for s, e in json.loads(cmp_.read_text())["images"].items()}}
    if X.sha(MAT_MAN) != MAT_MAN_SHA:
        raise SystemExit("ceiling material manifest differs")
    mman = json.loads(MAT_MAN.read_text())["files"]
    st = PB.split_table()
    train = sorted(s for s, r in st.items() if r["split"] == "train")
    if len(train) != 60 or any(st[s]["split"] != "val" for s in DEV):
        raise SystemExit("split check failed")
    for s in train + list(DEV):
        if mman[f"bundles/ceiling_contour__material/{s}.npz"] != X.sha(MAT / f"{s}.npz"):
            raise SystemExit(f"{s}: ceiling material differs from its manifest")
    at7 = X.at7_map()
    stems = train + list(DEV)
    with ProcessPoolExecutor(min(workers, 4), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(one, [(s, {k: v for k, v in at7.items() if k[0] == s}, man, cman) for s in stems]))
    rows = [q for _, R_, _ in res for q in R_]
    info = {s: i for s, _, i in res}
    gates = {k: all(info[s]["gates"][k] for s in stems) for k in ("vote_reproduces_C", "illum_reproduces_f", "M_equals_round4")}
    OUT5.mkdir(parents=True, exist_ok=True)
    (OUT5 / "rows.json").write_text(json.dumps(rows))
    (OUT5 / "info.json").write_text(json.dumps(info, indent=1, default=float))
    if not all(gates.values()):
        raise SystemExit(f"gate failed: {gates}; {[s for s in stems if not all(info[s]['gates'].values())]}")
    trows = [q for q in rows if q["image"] in train]
    # c vs pre-screen
    meta = json.loads((X.PRESCREEN / "pair_meta.json").read_text())
    pv = np.load(X.PRESCREEN / "pair_values.npz")["c_disc_conf__none"]
    ref = {(m["image"], m["id"]): float(v) for m, v in zip(meta, pv)}
    chk = max(abs(q["d"] - ref[(q["image"], q["id"])]) for q in trows)
    r4 = {(q["image"], q["id"]): q["cf"] for q in json.loads((X.OUT4 / "cceil_rows.json").read_text())}
    chk_ceil = max(abs(q["v"]["ceil"] - r4[(q["image"], q["id"])]) for q in trows)
    if chk > 1e-6 or chk_ceil > 1e-6:
        raise SystemExit(f"c / c_ceil pair values differ: {chk}, {chk_ceil}")
    out = dict(gates=gates, check_c_vs_prescreen=chk, check_ceil_vs_round4=chk_ceil, validation={}, arms={}, dev={})
    # ---- validation (train)
    for q in QS:
        for mg in MARGINS:
            k = f"q{q}_m{mg}"
            per, tot_i, fc_i, tot_m, fc_m = {}, 0, 0, 0, 0
            for s in train:
                th = info[s]["depth"][q] + mg
                ii = [x["step"] for x in trows if x["image"] == s and x["type"] == "i" and x["step"] is not None]
                mm = [x["step"] for x in trows if x["image"] == s and x["type"] == "m" and x["step"] is not None]
                per[s] = dict(n_i=len(ii), fc_i=int(sum(v > th for v in ii)), n_m=len(mm), fc_m=int(sum(v > th for v in mm)))
                tot_i += len(ii); fc_i += per[s]["fc_i"]; tot_m += len(mm); fc_m += per[s]["fc_m"]
            rates = [v["fc_i"] / v["n_i"] for v in per.values() if v["n_i"] >= 5]
            out["validation"][k] = dict(i_rate=fc_i / tot_i, n_i=tot_i, m_rate=fc_m / tot_m, n_m=tot_m,
                                        per_image_median=float(np.median(rates)), per_image_max=float(max(rates)),
                                        images_over_10pct=sorted(s for s, v in per.items() if v["n_i"] >= 5 and v["fc_i"] / v["n_i"] > 0.10),
                                        per_image=per)
    # ---- arms
    sc = X.scopes_of(train)
    g3 = json.loads(X.STAGE6.read_text())["cfg3.batch20k"]
    for key in [f"q{q}_m{m}" for q in QS for m in MARGINS] + ["ceil2", "ceil"]:
        va = [q["v"][key] for q in trows]
        k_ = sum(1 for q in trows if q["type"] == "i" and q["d"] >= 0.5 and q["v"][key] < 0.5)
        blk = {s_: X.compare(trows, st_, va) for s_, st_ in sc.items()}
        if k_ > 0:
            P = X.choose_p(np.array([q["d"] for q in trows if q["type"] == "i" and q["d"] >= 0.5]), k_)
            vc = [1.0 - (1.0 - q["d"]) ** P["p"] for q in trows]
            blk["control"] = dict(p=P, all60=X.compare(trows, train, vc), paired=X.paired(trows, train, va, vc))
        else:
            blk["control"] = None
        blk["bar"] = X.bar(blk["train"])
        dv = {}
        for s in DEV:
            rr = [q for q in rows if q["image"] == s]
            fail = {q["id"] for q in g3[s] if q["kind"] == "m" and q["el0.30"] and q["fail0.30"]}
            un = lambda q: q["d"] >= 0.5 and q["v"][key] < 0.5
            dv[s] = dict(m_unrelaxed=sum(1 for q in rr if q["type"] == "m" and un(q)), m_c_relaxed=sum(1 for q in rr if q["type"] == "m" and q["d"] >= 0.5),
                         i_unrelaxed=sum(1 for q in rr if q["type"] == "i" and un(q)), i_c_relaxed=sum(1 for q in rr if q["type"] == "i" and q["d"] >= 0.5),
                         fail_m=len(fail), fail_m_c_relaxed=sum(1 for q in rr if q["id"] in fail and q["d"] >= 0.5),
                         fail_m_unrelaxed=sum(1 for q in rr if q["id"] in fail and un(q)))
        blk["dev"] = dv
        out["arms"][key] = blk
    floors = [f"q{q}_m{m}" for q in QS for m in MARGINS]
    best = max(floors, key=lambda k: out["arms"][k]["train"]["net"]["v"])
    passing = []
    if out["arms"][best]["bar"]["passed"]:
        passing += [k for k in floors if out["arms"][k]["bar"]["passed"]]
    if out["arms"]["ceil2"]["bar"]["passed"]:
        passing.append("ceil2")
    out["bar"] = dict(c_floor_best=best, c_floor=out["arms"][best]["bar"], c_ceil2=out["arms"]["ceil2"]["bar"], passing=passing)
    out["dev_depth"] = {s: info[s]["depth"] for s in DEV}
    (OUT5 / "results.json").write_text(json.dumps(out, indent=1, default=float))
    md = tables(out, info, train)
    (OUT5 / "tables.md").write_text(md)
    print(md)


def tables(out, info, train):
    L = ["# Round 5: illumination floor (c_floor) and groove fix (c_ceil2) (train; dev counts on 3 val images)", "",
         f"Gates: {out['gates']}; c vs pre-screen max |diff| {out['check_c_vs_prescreen']:.1e}; c_ceil (exact M) vs round 4 "
         f"max |diff| {out['check_ceil_vs_round4']:.1e}.", "",
         "## Depth (train, label-free) and validation on train shadow pairs", "",
         "| q | depth median [min, max] over the 60 | literal P_{100-q}(−A) median |", "|---|---|---|"]
    for q in QS:
        dd = [info[s]["depth"][q] for s in train]
        ll = [info[s]["depth_info"]["literal"][q] for s in train]
        L.append(f"| {q} | {np.median(dd):.2f} [{min(dd):.2f}, {max(dd):.2f}] | {np.median(ll):.2f} |")
    L += ["", "| setting | i false-call rate (pooled) | per-image median / max | images > 10% | m share above (info) |", "|---|---|---|---|---|"]
    for k, v in out["validation"].items():
        L.append(f"| {k} | {100 * v['i_rate']:.1f}% of {v['n_i']} | {100 * v['per_image_median']:.1f}% / {100 * v['per_image_max']:.1f}% | "
                 f"{len(v['images_over_10pct'])} | {100 * v['m_rate']:.1f}% of {v['n_m']} |")
    L += ["", "## Arms against c (all 60 train), with level controls", ""] + X.HDR2
    for k, b in out["arms"].items():
        name = {"ceil2": "c_ceil2", "ceil": "c_ceil (round 4, ref)"}.get(k, f"c_floor_{k}")
        L.append(X.row2(name, b["train"]))
        if b["control"]:
            L.append(X.row2(f"  control w_c^{b['control']['p']['p']:.4f}", b["control"]["all60"]))
    L += ["", "| arm | arm − control: caught m (count), points [CI] | bar (net > 0, lower CI > −0.5) |", "|---|---|---|"]
    for k, b in out["arms"].items():
        pc = b["control"]["paired"] if b["control"] else None
        L.append(f"| {k} | " + (f"{pc['caught_m_count']:+d}, {X.fmt(pc['caught_m'], 2)}" if pc else "–") +
                 f" | {'pass' if b['bar']['passed'] else 'fail'} |")
    L += ["", "## Scopes (net, points)", "", "| arm | the42 | the38 | α low | α mid | α high |", "|---|---|---|---|---|---|"]
    for k, b in out["arms"].items():
        L.append(f"| {k} | " + " | ".join(X.fmt(b[s]["net"], 2) for s in ("the42", "the38", "alpha_low", "alpha_mid", "alpha_high")) + " |")
    L += ["", "## Development counts (val: 039, 004, 074)", "",
          "| arm | image | depth q5/q2/q1 | m un-relaxed / c-relaxed | i un-relaxed / c-relaxed | cfg3-failing m un-relaxed / c-relaxed / failing |",
          "|---|---|---|---|---|---|"]
    for k, b in out["arms"].items():
        for s, v in b["dev"].items():
            d = out["dev_depth"][s]
            L.append(f"| {k} | {s} | {d[5]:.2f} / {d[2]:.2f} / {d[1]:.2f} | {v['m_unrelaxed']} / {v['m_c_relaxed']} | {v['i_unrelaxed']} / {v['i_c_relaxed']} | "
                     f"{v['fail_m_unrelaxed']} / {v['fail_m_c_relaxed']} / {v['fail_m']} |")
    b = out["bar"]
    L += ["", f"**Bar:** c_floor best = {b['c_floor_best']}: net {100 * b['c_floor']['net']:+.2f} [{100 * b['c_floor']['ci'][0]:+.2f}, "
          f"{100 * b['c_floor']['ci'][1]:+.2f}] → {'PASSES' if b['c_floor']['passed'] else 'FAILS'}; c_ceil2: net "
          f"{100 * b['c_ceil2']['net']:+.2f} [{100 * b['c_ceil2']['ci'][0]:+.2f}, {100 * b['c_ceil2']['ci'][1]:+.2f}] → "
          f"{'PASSES' if b['c_ceil2']['passed'] else 'FAILS'}. Code for: {b['passing'] or 'none'}.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run",))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    run(a.workers)


if __name__ == "__main__":
    main()
