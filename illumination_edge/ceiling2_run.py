#!/usr/bin/env python3
"""Illumination ceiling, second iteration (METRICS.md "Illumination ceiling, second iteration: shadow-shift pooling,
like-with-like levels, a softness gate and ridge masks"). log_chromaticity env, at most 8 workers:

    illumination_edge/run.sh ceiling2_run.py shift            # label-free s_chi per image (r_s 1.2, 1.35), hashed
    illumination_edge/run.sh ceiling2_run.py stage1           # pair-point levels, pools (6 kinds), r, side chi
    illumination_edge/run.sh ceiling2_run.py choose           # 576 distinct settings, readouts, gate, lists, s_chi validation
    illumination_edge/run.sh ceiling2_run.py masks            # Stage 2 (only if the gate passed): dense + ridge masks, manifest
    illumination_edge/run.sh ceiling2_run.py eval2            # subtraction readouts
    illumination_edge/run.sh ceiling2_run.py spots | tables

Decision scope: val without taiwei_cui_084 (c49faf1); val with 084 beside. Nothing is adopted.
"""

import argparse
import hashlib
import json
import multiprocessing
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import ceiling_run as R1
import cone_sweep as CS
import common as C
import material_trace as MT
import pairs_score as PS
import shadow_guards as SG
import sobel_base_run as SBR
from edges import ceiling as CE      # noqa: E402
from edges import shadow_isd as SI   # noqa: E402

SB = SG.SB
OUT = C.OUT / "ceiling2"
WORKERS = 8
RP = 80
RSS = (1.2, 1.35)
DELTAS = (0.06, 0.10)
QS = (75, 90, 95)
POOLS = [("sh0", None, d) for d in DELTAS] + [("sh1", rs, d) for rs in RSS for d in DELTAS]
REF1 = "R80_P75_d0.06_a0.2_b0.2"
SPOT = {"taiwei_cui_075": ["t=1794166422173", "t=1794166444532", "t=1794171635191", "t=1794171617879"],
        "taiwei_cui_070": ["t=1794165897383"],
        "acharya_mrudula_076": ["t=1794792115214"], "taiwei_cui_097": ["t=1794691931122", "t=1794691932964"],
        "taiwei_cui_100": ["t=1794680109267"], "adke_neel_037": ["t=1794551876376"]}
CODE = R1.CODE


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pkey(sh, rs, d):
    return f"{sh}_d{d}" if sh == "sh0" else f"{sh}_rs{rs}_d{d}"


def settings():
    out = []
    for sh in ("sh0", "sh1"):
        for rs in ((None,) if sh == "sh0" else RSS):
            for d in DELTAS:
                for PL in (75, 90):
                    for PH in (90, 95):
                        for m1 in (0.1, 0.2):
                            for m2 in (0.1, 0.2):
                                for rg in (None, 1.3, 1.5):
                                    for sc in ("bb", "bs"):
                                        out.append(f"{sh}_rs{rs if rs else '-'}_d{d}_L{PL}_H{PH}_a{m1}_b{m2}_g{rg if rg else 'none'}_{sc}")
    return out


def parse(sid):
    sh, rs, d, PL, PH, a, b, g, sc = sid.split("_")
    return dict(sh=sh, rs=None if rs == "rs-" else float(rs[2:]), delta=float(d[1:]), PL=int(PL[1:]), PH=int(PH[1:]), m1=float(a[1:]),
                m2=float(b[1:]), rg=None if g == "gnone" else float(g[1:]), scope=sc)


SIDS = settings()


def image_data(stem):
    D = R1.image_data(stem)
    c3, c9 = SB.read_cache(SBR.CACHE, stem, 3)[0], SB.read_cache(SBR.CACHE, stem, 9)[0]
    c7 = SB.read_cache(SBR.CACHE, stem, 7)[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        D["r"] = np.where(c9["vmag"] > 0, c3["vmag"].astype(np.float64) / c9["vmag"], np.nan)
    D["v7"] = c7["v"]
    return D


# ---------------------------------------------------------------- s_chi (label-free)
def shift_one(stem):
    cv2.setNumThreads(1)
    D = image_data(stem)
    vm = D["vmag7"]
    fin = np.isfinite(vm)
    cut = float(np.percentile(vm[fin], 90))
    cen = SI.edge_centres(vm, D["e7"]) & fin & (vm >= cut)
    th = CE.theta(D["v7"], D["isdu"])
    cen &= np.isfinite(th) & (np.degrees(th) <= 10.0) & np.isfinite(D["r"])
    rows, cols = np.nonzero(cen)
    L = CE.point_levels(D["logI"], D["chi"], D["satf"], rows, cols, D["e7"][rows, cols].astype(np.float64)) if len(rows) else None
    out = dict(stem=stem, vmag_p90=cut, n_strong_aligned=int(len(rows)))
    for rs in RSS:
        if L is None:
            out[str(rs)] = CE.shift_estimate(np.zeros((0, 3)))
            continue
        sel = (L["cls"] == CE.CLS_STEP) & (D["r"][rows, cols] <= rs)
        d = (L["chi_bright_step"] - L["chi_dark_step"])[sel]
        out[str(rs)] = CE.shift_estimate(d)
    return stem, out


def shift():
    J = [s for _, s in SBR.jobs()]
    with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(shift_one, J))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "shift.json").write_text(json.dumps(res, indent=1))
    print(f"shift.json sha256 {sha(OUT / 'shift.json')}; fallbacks: " +
          ", ".join(f"r_s {rs}: {sum(v[str(rs)]['fallback'] for v in res.values())}" for rs in RSS))


def load_shift():
    return json.loads((OUT / "shift.json").read_text())


# ---------------------------------------------------------------- per-point quantities (one code path, Stages 1 and 2)
def point_quantities(D, rows, cols, sh, pool_keys, chunk=40000):
    rows, cols = np.asarray(rows, np.int64), np.asarray(cols, np.int64)
    ang = D["e7"][rows, cols].astype(np.float64)
    parts = [CE.point_levels(D["logI"], D["chi"], D["satf"], rows[s:s + chunk], cols[s:s + chunk], ang[s:s + chunk])
             for s in range(0, len(rows), chunk)]
    L = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    refP = CE.ref_percentiles(L, (75, 90))
    app = ((L["cls"] == CE.CLS_BRIGHT_BAND) | (L["cls"] == CE.CLS_STEP)) & L["lev_ok"]
    pools = CE.Pools(D["b"], D["chi"], D["sat"], rmax=RP)
    ix = np.nonzero(app)[0]
    E, NP = {}, {}
    for k in pool_keys:
        p = k.split("_")
        d = float(p[-1][1:])
        alt = None
        if p[0] == "sh1":
            s = np.array(sh[p[1][2:]]["s"], np.float64)
            alt = L["chi_ref"][ix] + s[None, :]
        e = np.full((len(rows), len(QS)), np.nan)
        n = np.zeros(len(rows), np.int64)
        e[ix], n[ix] = pools.ell(rows[ix], cols[ix], ang[ix], L["lo_c"][ix], L["hi_c"][ix], L["chi_ref"][ix], RP, d, QS, chi_alt=alt)
        E[k], NP[k] = e, n
    return L, refP, E, NP, D["r"][rows, cols], ang


def calls_for(L, refP, E, r, sid):
    c = parse(sid)
    k = pkey(c["sh"], c["rs"], c["delta"])
    return CE.calls2(L["cls"], L["lev_ok"], refP[:, (75, 90).index(c["PL"])], E[k][:, QS.index(c["PL"])], L["hi"],
                     E[k][:, QS.index(c["PH"])], r, c["m1"], c["m2"], c["rg"], c["scope"])


ALL_POOLS = [pkey(*p) for p in POOLS]


def stage1_one(job):
    cv2.setNumThreads(1)
    stem, pts, sh = job
    D = image_data(stem)
    rows = np.array([p["at7"][0] for p in pts])
    cols = np.array([p["at7"][1] for p in pts])
    L, refP, E, NP, r, ang = point_quantities(D, rows, cols, sh, ALL_POOLS)
    dside = L["chi_bright_step"] - L["chi_dark_step"]
    recs = []
    for j, p in enumerate(pts):
        recs.append(dict(image=stem, id=p["id"], type=p["kind"], at=[int(rows[j]), int(cols[j])], mx=p["mx"], my=p["my"],
                         cls=CE.CLS_NAMES[int(L["cls"][j])], beta=float(L["beta"][j]), pol=float(L["pol"][j]), W=float(L["W"][j]),
                         lev_ok=bool(L["lev_ok"][j]), ref=float(L["ref"][j]), hi=float(L["hi"][j]), refP=[float(x) for x in refP[j]],
                         r=float(r[j]), E={k: [float(x) for x in v[j]] for k, v in E.items()}, NP={k: int(v[j]) for k, v in NP.items()},
                         dside=[float(x) for x in dside[j]]))
    return stem, recs


def stage1():
    sh = load_shift()
    P = R1.pair_points()
    J = [s for _, s in SBR.jobs()]
    t0 = time.time()
    with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(stage1_one, [(s, P[s], sh[s]) for s in J]))
    with open(OUT / "pairs.jsonl", "w") as f:
        for _, recs in res:
            for r in recs:
                f.write(json.dumps(r) + "\n")
    print(f"stage1: {sum(len(r) for _, r in res)} pairs, {time.time() - t0:.0f} s")


# ---------------------------------------------------------------- Stage 1 readouts
def load_pairs():
    return [json.loads(l) for l in open(OUT / "pairs.jsonl")]


def call_matrix(rows):
    """(n_pairs, len(SIDS)) int8 calls, computed per image (the same calls2 path as the dense masks)."""
    M = np.zeros((len(rows), len(SIDS)), np.int8)
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(r["image"], []).append(i)
    for s, ix in by.items():
        R = [rows[i] for i in ix]
        L = dict(cls=np.array([{v: k for k, v in CE.CLS_NAMES.items()}[r["cls"]] for r in R]), lev_ok=np.array([r["lev_ok"] for r in R]),
                 hi=np.array([r["hi"] for r in R]))
        refP = np.array([r["refP"] for r in R])
        E = {k: np.array([r["E"][k] for r in R]) for k in ALL_POOLS}
        rr = np.array([r["r"] for r in R])
        for j, sid in enumerate(SIDS):
            M[ix, j] = calls_for(L, refP, E, rr, sid)
    return M


def choose():
    rows = load_pairs()
    # r gate check against the stored edge_profile_v2 r
    v2 = {}
    for line in open(SG.V2):
        x = json.loads(line)
        v2[(x["image"], x["id"])] = x["r"]
    rgate = all((not np.isfinite(r["r"]) and not np.isfinite(v2[(r["image"], r["id"])])) or abs(r["r"] - v2[(r["image"], r["id"])]) < 1e-6
                for r in rows if (r["image"], r["id"]) in v2)
    if not rgate:
        raise SystemExit("GATE FAILED: r from the caches differs from the stored edge_profile_v2 r")
    missed = {}
    for line in open(R1.TV / "pairs.jsonl"):
        x = json.loads(line)
        if x["type"] == "m":
            missed[(x["image"], x["id"])] = bool(x["F"]["veto_w8_stageA"])
    ref1 = {}
    for line in open(R1.OUT / "pairs.jsonl"):
        x = json.loads(line)
        ref1[(x["image"], x["id"])] = x["calls"][REF1]
    M = call_matrix(rows)
    names = SIDS + ["first_run_" + REF1]
    M = np.concatenate([M, np.array([[ref1[(r["image"], r["id"])]] for r in rows], np.int8)], 1)
    np.save(OUT / "calls.npy", M)
    S = R1.scopes()
    T = np.array([r["type"] for r in rows])
    IMG = np.array([r["image"] for r in rows])
    MIS = np.array([missed.get((r["image"], r["id"]), False) for r in rows])
    CLS = np.array([r["cls"] for r in rows])
    mat = M == CE.MATERIAL
    res = dict(names=names, scopes=S, settings={n: {} for n in names}, r_gate=True)
    ci = lambda b: [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]
    for sc, st in S.items():
        ixs = {s: i for i, s in enumerate(st)}
        sel = np.isin(IMG, st)
        pi = np.array([ixs[s] for s in IMG[sel]])
        cnt = R1.boot_counts(len(st))

        def per(mask_rows, mask_cols=None):
            """per-image counts (n_img, n_cols) of rows in mask_rows (and called where mask_cols given)."""
            w = mask_rows[sel]
            if mask_cols is None:
                return np.bincount(pi[w], minlength=len(st)).astype(float)[:, None]
            out = np.zeros((len(st), mask_cols.shape[1]))
            np.add.at(out, pi[w], mask_cols[sel][w].astype(float))
            return out
        blocks = {}
        for key, rm in (("missed", (T == "m") & MIS), ("all_m", T == "m"), ("i", T == "i"), ("b", T == "b")):
            n = per(rm)
            k = per(rm, mat)
            blocks[key] = (k, n)
        sh_ = lambda k, n: (k.sum(0) / n.sum(), (cnt @ k) / (cnt @ n))
        vals = {key: sh_(*blocks[key]) for key in blocks}
        score_v = vals["missed"][0] - vals["i"][0]
        score_b = vals["missed"][1] - vals["i"][1]
        nd = {ty: (M[sel & (T == ty)] == CE.NO_DECISION).mean(0) for ty in ("i", "m", "b")}
        na = {ty: (M[sel & (T == ty)] == CE.NOT_APPLICABLE).mean(0) for ty in ("i", "m", "b")}
        split = {g: {ty: dict(n=int((sel & (T == ty) & (CLS == g)).sum()), k=mat[sel & (T == ty) & (CLS == g)].sum(0)) for ty in ("i", "m")}
                 for g in ("bright band", "step")}
        kmis_cls = {g: mat[sel & (T == "m") & MIS & (CLS == g)].sum(0) for g in ("bright band", "step")}
        for j, nm in enumerate(names):
            e = {key: dict(v=float(vals[key][0][j]), ci=ci(vals[key][1][:, j]), k=int(blocks[key][0][:, j].sum()), n=int(blocks[key][1].sum()))
                 for key in vals}
            e["score"] = dict(v=float(score_v[j]), ci=ci(score_b[:, j]))
            e.update({f"nodec_{ty}": float(nd[ty][j]) for ty in nd})
            e.update({f"na_{ty}": float(na[ty][j]) for ty in na})
            e["split"] = {g: {ty: dict(n=split[g][ty]["n"], k=int(split[g][ty]["k"][j])) for ty in ("i", "m")} | {"m_missed_k": int(kmis_cls[g][j])}
                          for g in split}
            res["settings"][nm][sc] = e
    tr = {n: res["settings"][n]["train"] for n in SIDS}
    passing = [n for n in SIDS if tr[n]["i"]["v"] <= 0.05 and tr[n]["missed"]["v"] >= 0.15]
    order = sorted(SIDS, key=lambda n: (-tr[n]["score"]["v"], -tr[n]["missed"]["v"], SIDS.index(n)))
    res["order"] = order
    res["passing"] = sorted(passing, key=lambda n: (-tr[n]["score"]["v"], -tr[n]["missed"]["v"], SIDS.index(n)))
    res["gate_passed"] = bool(passing)
    res["chosen"] = res["passing"][:3]
    res["listed"] = res["chosen"] if passing else order[:3]
    # the gate's two conditions separately (information)
    res["n_i_le_5"] = sum(tr[n]["i"]["v"] <= 0.05 for n in SIDS)
    res["n_missed_ge_15"] = sum(tr[n]["missed"]["v"] >= 0.15 for n in SIDS)
    res["best_missed_with_i_le_5"] = max((n for n in SIDS if tr[n]["i"]["v"] <= 0.05), key=lambda n: tr[n]["missed"]["v"], default=None)
    res["best_i_with_missed_ge_15"] = min((n for n in SIDS if tr[n]["missed"]["v"] >= 0.15), key=lambda n: tr[n]["i"]["v"], default=None)
    gl = R1.glossy_map()
    split_map = SBR.split_map()
    li = [n for n in res["listed"]]
    cols = [names.index(n) for n in li]
    res["false_i"] = [dict(image=r["image"], id=r["id"], split=split_map[r["image"]], glossy=gl[r["image"]], cls=r["cls"], r=r["r"],
                           settings=[li[k] for k, c in enumerate(cols) if M[i, c] == CE.MATERIAL])
                      for i, r in enumerate(rows) if r["type"] == "i" and any(M[i, c] == CE.MATERIAL for c in cols)]
    j1 = names.index("first_run_" + REF1)
    first_false = [i for i, r in enumerate(rows) if r["type"] == "i" and M[i, j1] == CE.MATERIAL]
    # the first run's 498 = called at any of its top three; read them from its stage1.json
    f1 = json.loads((R1.OUT / "stage1.json").read_text())["false_i"]
    key_ix = {(r["image"], r["id"]): i for i, r in enumerate(rows)}
    res["first_run_false_i"] = dict(n=len(f1), n_top_setting=len(first_false),
                                    cleared={n: sum(M[key_ix[(x["image"], x["id"])], names.index(n)] != CE.MATERIAL for x in f1) for n in li},
                                    still_called={n: [dict(image=x["image"], id=x["id"]) for x in f1
                                                      if M[key_ix[(x["image"], x["id"])], names.index(n)] == CE.MATERIAL] for n in li})
    res["validation"] = validate(rows)
    (OUT / "stage1.json").write_text(json.dumps(res, default=float))
    print("gate passed:", res["gate_passed"], "chosen:", res["chosen"])
    print("listed:", [(n, round(100 * tr[n]["missed"]["v"], 1), round(100 * tr[n]["i"]["v"], 1), round(100 * tr[n]["score"]["v"], 1)) for n in res["listed"]])
    print("settings with train i <= 5 %:", res["n_i_le_5"], "with missed >= 15 %:", res["n_missed_ge_15"])
    for k in ("best_missed_with_i_le_5", "best_i_with_missed_ge_15"):
        n = res[k]
        if n:
            print(k, n, round(100 * tr[n]["missed"]["v"], 1), round(100 * tr[n]["i"]["v"], 1))


def validate(rows):
    sh = load_shift()
    out = {}
    for rs in RSS:
        per = []
        for s, v in sh.items():
            d = np.array([r["dside"] for r in rows if r["image"] == s and r["type"] == "i" and r["cls"] == "step" and np.isfinite(r["dside"]).all()])
            if len(d) < 3:
                continue
            si = np.median(d, 0)
            se = np.array(v[str(rs)]["s"])
            ns, ni = float(np.linalg.norm(se)), float(np.linalg.norm(si))
            ang = float(np.degrees(np.arccos(np.clip(se @ si / (ns * ni), -1, 1)))) if ns > 0 and ni > 0 else float("nan")
            per.append(dict(image=s, n_i=len(d), s_chi=se.tolist(), s_i=si.tolist(), norm_s_chi=ns, norm_s_i=ni, angle=ang,
                            dist=float(np.linalg.norm(se - si)), fallback=v[str(rs)]["fallback"]))
        a = np.array([p["norm_s_chi"] for p in per])
        b = np.array([p["norm_s_i"] for p in per])
        rk = lambda x: np.argsort(np.argsort(x)).astype(float)
        out[str(rs)] = dict(per_image=per, n_images=len(per), median_angle=float(np.nanmedian([p["angle"] for p in per])),
                            share_closer=float(np.mean([p["dist"] < p["norm_s_i"] for p in per])),
                            pearson=float(np.corrcoef(a, b)[0, 1]), spearman=float(np.corrcoef(rk(a), rk(b))[0, 1]),
                            median_norm_s_chi=float(np.median(a)), median_norm_s_i=float(np.median(b)))
    return out


# ---------------------------------------------------------------- Stage 2 (only if the gate passed)
def chosen():
    S1 = json.loads((OUT / "stage1.json").read_text())
    if not S1["gate_passed"]:
        raise SystemExit("the registered gate did not pass: Stage 2 is not run")
    return S1["chosen"]


def mask_ids(ch):
    return [f"{sid}__L{L}" for sid in ch for L in (10, 20)]


def dense_one(job):
    cv2.setNumThreads(1)
    stem, ch, sh = job
    t0 = time.time()
    D = image_data(stem)
    cen = SI.edge_centres(D["vmag7"], D["e7"])
    rows, cols = np.nonzero(cen)
    keys = sorted({pkey(parse(s)["sh"], parse(s)["rs"], parse(s)["delta"]) for s in ch})
    L, refP, E, NP, r, _ = point_quantities(D, rows, cols, sh, keys)
    Z = np.load(R1.CAND / f"{stem}.npz")
    m1c, ilc = Z["m1"].astype(bool), Z["illum"].astype(bool)
    raw = np.load(CS.S6 / "inputs" / "raw" / f"{stem}.npz")["illum"].astype(bool)
    checks = dict(cand_rebuild=bool(np.array_equal(raw & ~(C.dist_to(m1c) <= 4.0), ilc)))
    stats = dict(n_centres=int(len(rows)))
    for sid in ch:
        c = calls_for(L, refP, E, r, sid)
        C0 = np.zeros(cen.shape, bool)
        C0[rows[c == CE.MATERIAL], cols[c == CE.MATERIAL]] = True
        stats[sid] = dict(n_called=int(C0.sum()))
        for Lr in (10, 20):
            Cm = CE.ridge_filter(C0, Lr)
            m1 = m1c | Cm
            il = raw & ~(C.dist_to(m1) <= 4.0)
            mid = f"{sid}__L{Lr}"
            p = OUT / "masks" / mid
            p.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(p / f"{stem}.npz", C=Cm, m1=m1, illum=il)
            stats[mid] = dict(n_C=int(Cm.sum()), illum_removed=int((ilc & ~il).sum()))
    stats["t_s"] = time.time() - t0
    return stem, stats, checks


def masks():
    ch = chosen()
    sh = load_shift()
    J = [s for _, s in SBR.jobs()]
    t0 = time.time()
    with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(dense_one, [(s, ch, sh[s]) for s in J]))
    bad = [(s, k) for s, _, c in res for k, v in c.items() if not v]
    if bad:
        raise SystemExit(f"GATE FAILED: {bad[:10]}")
    man = OUT / "masks_sha256.txt"
    man.write_text("\n".join(f"{sha(OUT / 'masks' / m / f'{s}.npz')}  ./{m}/{s}.npz" for m in mask_ids(ch) for s in sorted(J)) + "\n")
    (OUT / "mask_stats.json").write_text(json.dumps(dict(wall_s=time.time() - t0, per_image={s: st for s, st, _ in res}), indent=1))
    print(f"masks {(time.time() - t0) / 60:.1f} min; manifest {sha(man)}")


def eval_one(job):
    cv2.setNumThreads(1)
    stem, thin, mids = job
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    F = {"cand": np.load(R1.CAND / f"{stem}.npz")["illum"].astype(bool)}
    for m in mids:
        F[m] = np.load(OUT / "masks" / m / f"{stem}.npz")["illum"].astype(bool)
    rows = []
    for p in json.loads(txt)["pairs"]:
        if p["type"] in ("i", "m", "b"):
            q = MT.qd(p)
            rows.append(dict(image=stem, id=p["id"], type=p["type"], mx=(p["A"]["x"] + p["B"]["x"]) / 2, my=(p["A"]["y"] + p["B"]["y"]) / 2,
                             thin=bool(thin.get(p["id"], False)), F={k: bool(PS.near_segment(q, f)) for k, f in F.items()}))
    return stem, rows


def eval2():
    ch = chosen()
    mids = mask_ids(ch)
    thin = {}
    for line in open(SG.V2):
        r = json.loads(line)
        if r["type"] == "i":
            thin.setdefault(r["image"], {})[r["id"]] = bool(r["beta"] >= 0.5 and r["W"] <= 10.0)
    J = [s for _, s in SBR.jobs()]
    with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = dict(ex.map(eval_one, [(s, thin.get(s, {}), mids) for s in J]))
    S = R1.scopes()
    res = dict(configs={})
    for m in mids:
        e = {}
        for sc, st in S.items():
            x = SG.block(recs, st, m, "cand")
            x["thin_unrelaxed"] = R1.unrelaxed_thin(recs, st, m)
            x["holds"] = bool(x["net"]["v"] > 0 and x["net"]["ci"][0] > 0)
            e[sc] = x
        res["configs"][m] = e
    st = json.loads((OUT / "mask_stats.json").read_text())["per_image"]
    res["mask_size"] = {m: dict(median_C=float(np.median([v[m]["n_C"] for v in st.values()])),
                                median_removed=float(np.median([v[m]["illum_removed"] for v in st.values()]))) for m in mids}
    show = ["cand"] + mids
    gg = {}
    for grp in R1.G084:
        for ty in ("i", "m"):
            R = [r for r in recs["taiwei_cui_084"] if r["type"] == ty and SBR.group_of(r["mx"], r["my"]) == grp]
            gg[f"{grp} / {ty}"] = dict(n=len(R), **{k: float(np.mean([r["F"][k] for r in R])) for k in show})
    res["spot"] = dict(shown=show, g084=gg, pairs=[dict(image=s, id=i, **next(r for r in recs[s] if r["id"] == i)["F"]) for s, li in SPOT.items() for i in li])
    (OUT / "results2.json").write_text(json.dumps(res, default=float))
    for m in mids:
        print(m, {sc: (round(100 * res["configs"][m][sc]["net"]["v"], 1), [round(100 * v, 1) for v in res["configs"][m][sc]["net"]["ci"]])
                  for sc in ("train", "val_without_084", "val")})


# ---------------------------------------------------------------- spot checks
def plot2(D, r, sid_on, sid_off, sh, path, calls):
    c = parse(sid_on)
    row, col = r["at"]
    ang = float(D["e7"][row, col])
    L = CE.point_levels(D["logI"], D["chi"], D["satf"], np.array([row]), np.array([col]), np.array([ang]))
    k_on = pkey("sh1", c["rs"], c["delta"])
    k_off = pkey("sh0", None, c["delta"])
    lv = {}
    for nm, k in (("off", k_off), ("on", k_on)):
        e = r["E"][k]
        lv[nm] = (e[QS.index(c["PL"])] - c["m1"], e[QS.index(c["PH"])] + c["m2"], r["NP"][k])
    refPL = r["refP"][(75, 90).index(c["PL"])]
    Wd, Ht, l0, r0_, t0, b0 = 640, 480, 70, 20, 96, 60
    pl = np.full((Ht, Wd, 3), 255, np.uint8)
    b = L["b"][0]
    vals = [v for v in [*b, refPL, r["hi"], *lv["off"][:2], *lv["on"][:2]] if np.isfinite(v)]
    lo_, hi_ = min(vals) - 0.05, max(vals) + 0.05
    fx = lambda t: int(round(l0 + (t + 12) / 24 * (Wd - l0 - r0_)))
    fy = lambda v: int(round(Ht - b0 - (v - lo_) / (hi_ - lo_) * (Ht - b0 - t0)))
    ink = (50, 50, 50)
    rm = L["refmask"][0]
    for j in np.nonzero(rm)[0]:
        cv2.rectangle(pl, (fx(CE.T[j] - 0.25), t0), (fx(CE.T[j] + 0.25), Ht - b0), (235, 225, 205), -1)
    for i in range(5):
        v = lo_ + (hi_ - lo_) * i / 4
        cv2.line(pl, (l0, fy(v)), (Wd - r0_, fy(v)), (230, 230, 230), 1)
        cv2.putText(pl, f"{v:.2f}", (5, fy(v) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, ink, 1, cv2.LINE_AA)
    for (nm, col_, dash) in (("off", (40, 40, 200), False), ("on", (0, 140, 0), True)):
        for v, lab in ((lv[nm][0], f"P{c['PL']}(pool {nm})-m1"), (lv[nm][1], f"P{c['PH']}(pool {nm})+m2")):
            if np.isfinite(v):
                if dash:
                    for x0 in range(l0, Wd - r0_, 12):
                        cv2.line(pl, (x0, fy(v)), (min(x0 + 6, Wd - r0_), fy(v)), col_, 1)
                else:
                    cv2.line(pl, (l0, fy(v)), (Wd - r0_, fy(v)), col_, 1, cv2.LINE_AA)
                cv2.putText(pl, lab, (Wd - r0_ - 165, fy(v) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col_, 1, cv2.LINE_AA)
    pts = np.array([[fx(t), fy(v)] for t, v in zip(CE.T, b)], np.int32)
    cv2.polylines(pl, [pts], False, (150, 90, 30), 2, cv2.LINE_AA)
    for v, col_, lab in ((refPL, (200, 120, 0), f"P{c['PL']}(reference)"), (r["hi"], (0, 120, 200), "median bright")):
        if np.isfinite(v):
            cv2.line(pl, (l0, fy(v)), (l0 + 40, fy(v)), col_, 3)
            cv2.putText(pl, f"{lab} {v:.2f}", (l0 + 45, fy(v) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col_, 1, cv2.LINE_AA)
    cv2.rectangle(pl, (l0, t0), (Wd - r0_, Ht - b0), ink, 1)
    for t in (-12, -8, -3, 0, 3, 8, 12):
        cv2.putText(pl, str(t), (fx(t) - 6, Ht - b0 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, ink, 1, cv2.LINE_AA)
    cv2.putText(pl, "t (px along e)", (Wd // 2 - 40, Ht - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ink, 1, cv2.LINE_AA)
    cv2.putText(pl, f"{r['image']} {r['id']} ({r['type']}) {r['cls']} r {r['r']:.2f}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, ink, 1, cv2.LINE_AA)
    cv2.putText(pl, f"on: {sid_on}", (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.38, ink, 1, cv2.LINE_AA)
    cv2.putText(pl, f"calls: shift off {calls['off']} (pool {lv['off'][2]}), shift on {calls['on']} (pool {lv['on'][2]})", (10, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, ink, 1, cv2.LINE_AA)
    cv2.putText(pl, "solid: shift off; dashed: shift on", (10, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.38, ink, 1, cv2.LINE_AA)
    rgb = R1.to_rgb8(D["img"])
    H, W = rgb.shape[:2]
    half = RP + 10
    pools = CE.Pools(D["b"], D["chi"], D["sat"], rmax=RP)
    crops = []
    for nm in ("off", "on"):
        y0, x0 = row - half, col - half
        crop = np.zeros((2 * half + 1, 2 * half + 1, 3), np.uint8)
        ys, xs = slice(max(y0, 0), min(row + half + 1, H)), slice(max(x0, 0), min(col + half + 1, W))
        crop[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0] = rgb[ys, xs]
        if L["lev_ok"][0] and r["cls"] in ("bright band", "step"):
            alt = (L["chi_ref"][0] + np.array(sh[str(c["rs"])]["s"])) if nm == "on" else None
            pr, pc = pools.mask(row, col, ang, L["lo_c"][0], L["hi_c"][0], L["chi_ref"][0], RP, c["delta"], chi_alt=alt)
            ov = crop.copy()
            ov[pr - y0, pc - x0] = (255, 255, 0)
            crop = cv2.addWeighted(crop, 0.55, ov, 0.45, 0)
        e = np.array([np.cos(ang), np.sin(ang)])
        tg = np.array([-e[1], e[0]])
        cxy = np.array([half, half], float)
        for s in (L["lo_c"][0], L["hi_c"][0]):
            cv2.line(crop, tuple(int(v) for v in cxy + s * e - RP * tg), tuple(int(v) for v in cxy + s * e + RP * tg), (0, 0, 255), 1, cv2.LINE_AA)
        cv2.circle(crop, (half, half), 2, (0, 0, 255), -1)
        cv2.circle(crop, (half, half), RP, (255, 255, 255), 1, cv2.LINE_AA)
        sc_ = (Ht // 2 - 15) / crop.shape[0]
        crop = cv2.resize(crop, None, fx=sc_, fy=sc_, interpolation=cv2.INTER_NEAREST)
        cv2.putText(crop, f"pool, shift {nm}", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        crops.append(crop)
    cw = crops[0].shape[1]
    canvas = np.full((Ht, Wd + cw + 20, 3), 255, np.uint8)
    canvas[:, :Wd] = pl
    canvas[5:5 + crops[0].shape[0], Wd + 10:Wd + 10 + cw] = crops[0]
    canvas[Ht // 2 + 5:Ht // 2 + 5 + crops[1].shape[0], Wd + 10:Wd + 10 + cw] = crops[1]
    cv2.imwrite(str(path), canvas)


def spots():
    S1 = json.loads((OUT / "stage1.json").read_text())
    sid = S1["chosen"][0] if S1["gate_passed"] else S1["order"][0]
    c = parse(sid)
    rs = c["rs"] if c["rs"] else RSS[0]
    base_ = sid.split("_", 2)[2]
    sid_on, sid_off = f"sh1_rs{rs}_{base_}", f"sh0_rs-_{base_}"
    rows = load_pairs()
    M = np.load(OUT / "calls.npy")
    names = S1["names"]
    jon, joff = names.index(sid_on), names.index(sid_off)
    key = {(r["image"], r["id"]): i for i, r in enumerate(rows)}
    named = [(s, i) for s, li in SPOT.items() for i in li]
    named += [(r["image"], r["id"]) for r in rows if r["image"] == "taiwei_cui_084" and r["type"] == "i" and SBR.group_of(r["mx"], r["my"]) == "wall cast shadow"]
    sh = load_shift()
    pdir = OUT / "profiles"
    pdir.mkdir(parents=True, exist_ok=True)
    out = dict(setting=sid, on=sid_on, off=sid_off, pairs=[])
    cache = {}
    for s, i in named:
        r = rows[key[(s, i)]]
        if s not in cache:
            cache = {s: image_data(s)}
        calls = dict(off=CODE[int(M[key[(s, i)], joff])], on=CODE[int(M[key[(s, i)], jon])])
        path = pdir / f"{s}_{i.replace('=', '')}_{r['type']}.png"
        plot2(cache[s], r, sid_on, sid_off, sh[s], path, calls)
        out["pairs"].append(dict(image=s, id=i, type=r["type"], cls=r["cls"], r=r["r"], calls=calls, first_run=None, plot=str(path)))
    f1 = {}
    for line in open(R1.OUT / "pairs.jsonl"):
        x = json.loads(line)
        f1[(x["image"], x["id"])] = CODE[x["calls"][REF1]]
    for p in out["pairs"]:
        p["first_run"] = f1[(p["image"], p["id"])]
    (OUT / "spots.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"spots: {len(out['pairs'])} plots in {pdir}")


# ---------------------------------------------------------------- tables
def tables():
    S1 = json.loads((OUT / "stage1.json").read_text())
    sh = load_shift()
    f = lambda e: f"{100 * e['v']:.1f} [{100 * e['ci'][0]:.1f}, {100 * e['ci'][1]:.1f}]"
    d = lambda e: f"{100 * e['v']:+.1f} [{100 * e['ci'][0]:+.1f}, {100 * e['ci'][1]:+.1f}]"
    L = ["# Illumination ceiling, second iteration (shares %, differences pp). Decision scope: val without 084.", "",
         f"**Gate (train i called ≤ 5 % and missed m caught ≥ 15 %): {'PASSED' if S1['gate_passed'] else 'NOT PASSED'}.** "
         f"Passing settings: {len(S1['passing'])}. Settings with train i ≤ 5 %: {S1['n_i_le_5']}; with missed m ≥ 15 %: {S1['n_missed_ge_15']}.",
         f"Chosen: {', '.join(S1['chosen']) or 'none'}. Listed (false-call lists): {', '.join(S1['listed'])}.", "",
         "## s_χ per image (label-free)", "", "| image | r_s 1.2: n / ‖s_χ‖ / spread | r_s 1.35: n / ‖s_χ‖ / spread |", "|---|---|---|"]
    for s, v in sh.items():
        cell = lambda e: f"{e['n']} / {np.linalg.norm(e['s']):.3f} / {e['spread']:.3f}" + (" (fallback)" if e["fallback"] else "")
        L.append(f"| {s} | {cell(v['1.2'])} | {cell(v['1.35'])} |")
    L += ["", "## s_χ validation against the i-pair shift (images with ≥ 3 i steps)", ""]
    for rs, v in S1["validation"].items():
        L.append(f"- r_s {rs}: {v['n_images']} images; median ∠(s_χ, s_i) {v['median_angle']:.1f}°; ‖s_χ − s_i‖ < ‖s_i‖ in {100 * v['share_closer']:.0f} %; "
                 f"median ‖s_χ‖ {v['median_norm_s_chi']:.3f} vs ‖s_i‖ {v['median_norm_s_i']:.3f}; norms Pearson {v['pearson']:.2f}, Spearman {v['spearman']:.2f}")
    for sc in S1["scopes"]:
        L += ["", f"## Stage 1, {sc} (sorted by train score)", "",
              "| setting | missed m caught | all m | i called | b called | score | no dec. i / m | n.a. i / m | bands: m / i called | steps: m / i called |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for n in ["first_run_" + REF1] + S1["order"]:
            e = S1["settings"][n][sc]
            sp = e["split"]
            tag = " **(passes)**" if n in S1["passing"] else ""
            L.append(f"| {n}{tag} | {f(e['missed'])} ({e['missed']['k']}/{e['missed']['n']}) | {100 * e['all_m']['v']:.1f} | {f(e['i'])} ({e['i']['k']}/{e['i']['n']}) | "
                     f"{100 * e['b']['v']:.1f} | {d(e['score'])} | {100 * e['nodec_i']:.1f} / {100 * e['nodec_m']:.1f} | {100 * e['na_i']:.1f} / {100 * e['na_m']:.1f} | "
                     f"{sp['bright band']['m']['k']}/{sp['bright band']['m']['n']} / {sp['bright band']['i']['k']}/{sp['bright band']['i']['n']} | "
                     f"{sp['step']['m']['k']}/{sp['step']['m']['n']} / {sp['step']['i']['k']}/{sp['step']['i']['n']} |")
    L += ["", f"## i pairs called material at {', '.join(S1['listed'])}", "", "| image | split | glossy | id | class | r | settings |", "|---|---|---|---|---|---|---|"]
    L += [f"| {r['image']} | {r['split']} | {'G' if r['glossy'] else ''} | {r['id']} | {r['cls']} | {r['r']:.2f} | {', '.join(r['settings'])} |" for r in S1["false_i"]]
    fr = S1["first_run_false_i"]
    L += ["", f"## The first run's {fr['n']} false-called i pairs: cleared by each listed setting", ""]
    L += [f"- {n}: cleared {k} of {fr['n']}; still called {len(fr['still_called'][n])}" for n, k in fr["cleared"].items()]
    p2 = OUT / "results2.json"
    if p2.exists():
        R2 = json.loads(p2.read_text())
        L += ["", "## Stage 2 subtraction (against the discrete candidate; pp)", "", "| mask | scope | Δ i recall | Δ m FR | net | holds | thin i un-relaxed |",
              "|---|---|---|---|---|---|---|"]
        for m, e in R2["configs"].items():
            for sc, x in e.items():
                t = x["thin_unrelaxed"]
                L.append(f"| {m} | {sc} | {d(x['d_recall'])} | {d(x['d_false_relax'])} | {d(x['net'])} | {x['holds']} | {t['k']}/{t['n']} |")
        L += ["", "Mask sizes (median per image): " + "; ".join(f"{m}: C {v['median_C']:.0f}, illum removed {v['median_removed']:.0f}" for m, v in R2["mask_size"].items())]
    ps = OUT / "spots.json"
    if ps.exists():
        SP = json.loads(ps.read_text())
        L += ["", f"## Spot checks (shift off: {SP['off']}; shift on: {SP['on']})", "", "| image | id | type | class | r | first run | shift off | shift on | plot |",
              "|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {p['image']} | {p['id']} | {p['type']} | {p['cls']} | {p['r']:.2f} | {p['first_run']} | {p['calls']['off']} | {p['calls']['on']} | {Path(p['plot']).name} |"
              for p in SP["pairs"]]
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print(f"wrote {OUT / 'tables.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("shift", "stage1", "choose", "masks", "eval2", "spots", "tables"))
    a = ap.parse_args()
    dict(shift=shift, stage1=stage1, choose=choose, masks=masks, eval2=eval2, spots=spots, tables=tables)[a.cmd]()


if __name__ == "__main__":
    main()
