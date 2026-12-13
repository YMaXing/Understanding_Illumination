#!/usr/bin/env python3
"""Illumination ceiling for bright lightness-like material edges (METRICS.md, same title). log_chromaticity env:

    illumination_edge/run.sh ceiling_run.py stage1 [--workers 28]   # pair-point levels, ell and calls (48 settings)
    illumination_edge/run.sh ceiling_run.py choose                   # Stage 1 readouts, top three (train rule)
    illumination_edge/run.sh ceiling_run.py time1                    # one image (075), dense, the top three, timed
    illumination_edge/run.sh ceiling_run.py masks [--workers 28]     # label-free dense masks + subtraction illum, manifest
    illumination_edge/run.sh ceiling_run.py eval2 [--workers 28]     # gate (dense path at pair points), subtraction readouts
    illumination_edge/run.sh ceiling_run.py cont [--workers 28]      # continuous base + ceiling (information)
    illumination_edge/run.sh ceiling_run.py paint | spots | tables

Decision scope: val without taiwei_cui_084 (c49faf1); val with 084 beside every number. Nothing is adopted.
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

import common as C
import cone_sweep as CS
import continuous_screen as CSN
import m_confusion as MC
import material_trace as MT
import pairs_score as PS
import shadow_guards as SG
import sobel_base_run as SBR
from edges import ceiling as CE      # noqa: E402  (sys.path set by shadow_guards)
from edges import shadow_isd as SI   # noqa: E402

SB = SG.SB
OUT = C.OUT / "ceiling"
TV = C.OUT / "thin_veto"
CAND = TV / "masks" / "veto_w8_stageA"
SIDS = CE.setting_ids()
COMBOS = sorted({(CE.parse(s)["Rp"], CE.parse(s)["delta"]) for s in SIDS})
PS_ = (75, 90)
CONT_ID = "k9_s0.1_cos460_cand_soft3"
SPOT = {"taiwei_cui_075": ["t=1794166422173", "t=1794166444532", "t=1794171635191", "t=1794171617879", "t=1794171590032",
                           "t=1794171588342", "t=1794166135247"],
        "taiwei_cui_070": ["t=1794176887209", "t=1794165897383"]}
G084 = ("upper rail line", "wall cast shadow")
CODE = {CE.MATERIAL: "material", CE.NOT_MATERIAL: "not", CE.NO_DECISION: "no decision", CE.NOT_APPLICABLE: "n.a."}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ckey(Rp, d):
    return f"R{Rp}_d{d}"


def glossy_map():
    return {r["stem"]: bool(r["glossy_pool"]) for r in json.loads(SBR.SPLIT.read_text())["images"]}


def scopes():
    J = SBR.jobs()
    split = SBR.split_map()
    gl = glossy_map()
    s42 = [s for n, s in J if n != "draw54"]
    s38 = [s for n, s in J if n == "draw54"]
    allst = s42 + s38
    val = [s for s in allst if split[s] == "val"]
    return {"train": [s for s in allst if split[s] == "train"], "val_without_084": [s for s in val if s != "taiwei_cui_084"],
            "val": val, "the42": s42, "the38": s38, "glossy": [s for s in allst if gl[s]], "not_glossy": [s for s in allst if not gl[s]]}


def image_data(stem):
    img = SB.load_rgb(SBR.img_path(stem))
    isdu = SB.load_isd(SBR.isd_path(stem), img.shape).astype(np.float64)
    isdu /= np.linalg.norm(isdu, axis=-1, keepdims=True)
    logI = SB.log_image(img)
    b, chi, sat = CE.maps(img, isdu, logI)
    c7 = SB.read_cache(SBR.CACHE, stem, 7)[0]
    return dict(img=img, isdu=isdu, logI=logI, b=b, chi=chi, sat=sat, satf=sat.astype(np.float32), e7=c7["e_angle"],
                vmag7=c7["vmag"], M=int(img.max()))


def levels_at(D, rows, cols, combos, chunk=40000):
    """Levels at points and ell for each (Rp, delta) in combos (P 75 and 90). The one code path of Stages 1 and 2."""
    rows, cols = np.asarray(rows, np.int64), np.asarray(cols, np.int64)
    ang = D["e7"][rows, cols].astype(np.float64)
    parts = [CE.point_levels(D["logI"], D["chi"], D["satf"], rows[s:s + chunk], cols[s:s + chunk], ang[s:s + chunk])
             for s in range(0, len(rows), chunk)]
    L = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else {}
    app = ((L["cls"] == CE.CLS_BRIGHT_BAND) | (L["cls"] == CE.CLS_STEP)) & L["lev_ok"]
    pools = CE.Pools(D["b"], D["chi"], D["sat"], rmax=80)
    ix = np.nonzero(app)[0]
    E, NP = {}, {}
    for Rp, d in combos:
        ell = np.full((len(rows), len(PS_)), np.nan)
        npool = np.zeros(len(rows), np.int64)
        e, n = pools.ell(rows[ix], cols[ix], ang[ix], L["lo_c"][ix], L["hi_c"][ix], L["chi_ref"][ix], Rp, d, PS_)
        ell[ix], npool[ix] = e, n
        E[ckey(Rp, d)], NP[ckey(Rp, d)] = ell, npool
    return L, E, NP, ang


def call_of(L, E, sid):
    c = CE.parse(sid)
    return CE.calls(L, E[ckey(c["Rp"], c["delta"])][:, PS_.index(c["P"])], c["m1"], c["m2"])


# ---------------------------------------------------------------- Stage 1
def pair_points():
    P = {}
    for line in open(SBR.OUT / "pairs.jsonl"):
        r = json.loads(line)
        if r["kind"] in ("i", "m", "b"):
            P.setdefault(r["image"], []).append(r)
    return P


def stage1_one(job):
    cv2.setNumThreads(1)
    stem, pts, missed = job
    t0 = time.time()
    D = image_data(stem)
    rows = np.array([p["at7"][0] for p in pts])
    cols = np.array([p["at7"][1] for p in pts])
    L, E, NP, ang = levels_at(D, rows, cols, COMBOS)
    calls = {sid: call_of(L, E, sid) for sid in SIDS}
    recs = []
    for j, p in enumerate(pts):
        tex = None
        if L["cls"][j] == CE.CLS_BRIGHT_BAND and L["W"][j] >= 6 and not L["W_cens"][j]:
            tex = CE.texture(D["b"], D["satf"], int(rows[j]), int(cols[j]), float(ang[j]), float(L["tl"][j]), float(L["tr"][j]))
        recs.append(dict(image=stem, id=p["id"], type=p["kind"], at=[int(rows[j]), int(cols[j])], mx=p["mx"], my=p["my"],
                         missed=bool(missed.get(p["id"], False)) if p["kind"] == "m" else None,
                         cls=CE.CLS_NAMES[int(L["cls"][j])], beta=float(L["beta"][j]), pol=float(L["pol"][j]), W=float(L["W"][j]),
                         W_cens=bool(L["W_cens"][j]), tl=float(L["tl"][j]), tr=float(L["tr"][j]), ref=float(L["ref"][j]), hi=float(L["hi"][j]),
                         plus_bright=bool(L["plus_bright"][j]), n_excl=int(L["n_excl"][j]), lev_ok=bool(L["lev_ok"][j]),
                         ell={k: [float(x) for x in v[j]] for k, v in E.items()}, npool={k: int(v[j]) for k, v in NP.items()},
                         calls={sid: int(c[j]) for sid, c in calls.items()}, tex=tex))
    return stem, recs, dict(M=D["M"], n_sat=int(D["sat"].sum()), n_px=int(D["sat"].size)), time.time() - t0


def stage1(workers):
    P = pair_points()
    missed = {}
    for line in open(TV / "pairs.jsonl"):
        r = json.loads(line)
        if r["type"] == "m":
            missed.setdefault(r["image"], {})[r["id"]] = bool(r["F"]["veto_w8_stageA"])
    J = [s for _, s in SBR.jobs()]
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(stage1_one, [(s, P[s], missed.get(s, {})) for s in J]))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "pairs.jsonl", "w") as f:
        for _, recs, _, _ in res:
            for r in recs:
                f.write(json.dumps(r) + "\n")
    (OUT / "saturation.json").write_text(json.dumps({s: st for s, _, st, _ in res}, indent=1))
    print(f"stage1: {sum(len(r[1]) for r in res)} pairs on {len(res)} images, {time.time() - t0:.0f} s")


# ---------------------------------------------------------------- bootstrap helpers
def boot_counts(n, B=2000):
    idx = np.random.default_rng(0).integers(0, n, (B, n))
    cnt = np.zeros((B, n))
    for b in range(B):
        cnt[b] = np.bincount(idx[b], minlength=n)
    return cnt


def share(num, den, cnt):
    """Point share and 95 % CI from per-image numerators / denominators (ratio of sums)."""
    v = num.sum() / den.sum() if den.sum() else float("nan")
    with np.errstate(all="ignore"):
        b = (cnt @ num) / (cnt @ den)
    return dict(v=float(v), ci=[float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))] if den.sum() else [None, None],
                n=int(den.sum()), k=int(num.sum()))


def diff_share(n1, d1, n2, d2, cnt):
    v = n1.sum() / d1.sum() - n2.sum() / d2.sum()
    with np.errstate(all="ignore"):
        b = (cnt @ n1) / (cnt @ d1) - (cnt @ n2) / (cnt @ d2)
    return dict(v=float(v), ci=[float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))])


def load_stage1():
    by = {}
    for line in open(OUT / "pairs.jsonl"):
        r = json.loads(line)
        by.setdefault(r["image"], []).append(r)
    return by


# ---------------------------------------------------------------- Stage 1 readouts and the choice
GROUPS = {"bright band": lambda r: r["cls"] == "bright band", "step +": lambda r: r["cls"] == "step" and r["pol"] > 0,
          "step −": lambda r: r["cls"] == "step" and r["pol"] < 0}


def choose():
    by = load_stage1()
    S = scopes()
    res = dict(settings={}, scopes=S)
    for sc, st in S.items():
        cnt = boot_counts(len(st))
        per = lambda f: np.array([sum(1 for r in by[s] if f(r)) for s in st], float)
        for sid in SIDS:
            mat = lambda r: r["calls"][sid] == CE.MATERIAL
            e = {}
            n_missed, k_missed = per(lambda r: r["type"] == "m" and r["missed"]), per(lambda r: r["type"] == "m" and r["missed"] and mat(r))
            n_i, k_i = per(lambda r: r["type"] == "i"), per(lambda r: r["type"] == "i" and mat(r))
            e["caught_missed"] = share(k_missed, n_missed, cnt)
            e["caught_all_m"] = share(per(lambda r: r["type"] == "m" and mat(r)), per(lambda r: r["type"] == "m"), cnt)
            e["i_false"] = share(k_i, n_i, cnt)
            e["b_called"] = share(per(lambda r: r["type"] == "b" and mat(r)), per(lambda r: r["type"] == "b"), cnt)
            e["score"] = diff_share(k_missed, n_missed, k_i, n_i, cnt)
            for ty in ("i", "m", "b"):
                n_t = sum(1 for s in st for r in by[s] if r["type"] == ty)
                e[f"nodec_{ty}"] = sum(1 for s in st for r in by[s] if r["type"] == ty and r["calls"][sid] == CE.NO_DECISION) / max(n_t, 1)
                e[f"na_{ty}"] = sum(1 for s in st for r in by[s] if r["type"] == ty and r["calls"][sid] == CE.NOT_APPLICABLE) / max(n_t, 1)
            e["split"] = {g: {ty: dict(n=sum(1 for s in st for r in by[s] if r["type"] == ty and f(r)),
                                       k=sum(1 for s in st for r in by[s] if r["type"] == ty and f(r) and mat(r)),
                                       k_missed=sum(1 for s in st for r in by[s] if r["type"] == ty and f(r) and mat(r) and r["missed"]),
                                       n_missed=sum(1 for s in st for r in by[s] if r["type"] == ty and f(r) and r["missed"]))
                              for ty in ("i", "m", "b")} for g, f in GROUPS.items()}
            res["settings"].setdefault(sid, {})[sc] = e
    tr = {sid: res["settings"][sid]["train"] for sid in SIDS}
    order = sorted(SIDS, key=lambda s: (-tr[s]["score"]["v"], -tr[s]["caught_missed"]["v"], SIDS.index(s)))
    res["order"] = order
    res["top3"] = order[:3]
    # class / polarity census and descriptor agreement (information)
    v2 = {}
    for line in open(SG.V2):
        r = json.loads(line)
        v2[(r["image"], r["id"])] = r
    allr = [r for s in by for r in by[s]]
    agree = [((r["beta"] >= 0.5) == (v2[(r["image"], r["id"])]["beta"] >= 0.5)) and (r["pol"] == v2[(r["image"], r["id"])]["pol"])
             for r in allr if (r["image"], r["id"]) in v2 and np.isfinite(r["beta"])]
    res["descriptor_agreement"] = dict(n=len(agree), share=float(np.mean(agree)))
    res["census"] = {ty: {c: sum(1 for r in allr if r["type"] == ty and r["cls"] == c) for c in CE.CLS_NAMES.values()} for ty in ("i", "m", "b")}
    sat = json.loads((OUT / "saturation.json").read_text())
    res["saturation"] = dict(images_with_sat=sum(1 for v in sat.values() if v["n_sat"] > 0), median_sat_px=float(np.median([v["n_sat"] for v in sat.values()])),
                             max_sat=max(sat.items(), key=lambda kv: kv[1]["n_sat"])[0], total_sat_px=int(sum(v["n_sat"] for v in sat.values())),
                             pairs_with_excluded_samples={ty: sum(1 for r in allr if r["type"] == ty and r["n_excl"] > 0) for ty in ("i", "m", "b")},
                             pairs_no_decision_by_saturation={ty: sum(1 for r in allr if r["type"] == ty and r["cls"] in ("bright band", "step")
                                                                     and not r["lev_ok"]) for ty in ("i", "m", "b")})
    # false-material i list at the top three
    gl = glossy_map()
    split = SBR.split_map()
    fl = []
    for r in allr:
        if r["type"] != "i":
            continue
        hit = [sid for sid in res["top3"] if r["calls"][sid] == CE.MATERIAL]
        if hit:
            c0 = CE.parse(hit[0])
            fl.append(dict(image=r["image"], id=r["id"], split=split[r["image"]], glossy=gl[r["image"]], cls=r["cls"], pol=r["pol"],
                           ref=r["ref"], hi=r["hi"], ell=r["ell"][ckey(c0["Rp"], c0["delta"])][PS_.index(c0["P"])], W=r["W"],
                           n_excl=r["n_excl"], settings=hit))
    res["false_i"] = fl
    (OUT / "stage1.json").write_text(json.dumps(res, default=float))
    print("top3:", res["top3"], [(round(tr[s]["score"]["v"], 4), round(tr[s]["caught_missed"]["v"], 4), round(tr[s]["i_false"]["v"], 4)) for s in res["top3"]])
    print("false i at top3:", len(fl))


# ---------------------------------------------------------------- Stage 2 dense masks
def top3():
    return json.loads((OUT / "stage1.json").read_text())["top3"]


def dense_one(job):
    cv2.setNumThreads(1)
    stem, sids, write = job
    t0 = time.time()
    D = image_data(stem)
    cen = SI.edge_centres(D["vmag7"], D["e7"])
    rows, cols = np.nonzero(cen)
    combos = sorted({(CE.parse(s)["Rp"], CE.parse(s)["delta"]) for s in sids})
    L, E, NP, _ = levels_at(D, rows, cols, combos)
    t1 = time.time()
    stats = dict(n_centres=int(len(rows)), by_class={n: int((L["cls"] == c).sum()) for c, n in CE.CLS_NAMES.items()},
                 n_applicable=int((((L["cls"] == CE.CLS_BRIGHT_BAND) | (L["cls"] == CE.CLS_STEP)) & L["lev_ok"]).sum()), t_levels_s=t1 - t0)
    out = {}
    for sid in sids:
        c = call_of(L, E, sid)
        Cm = np.zeros(cen.shape, bool)
        Cm[rows[c == CE.MATERIAL], cols[c == CE.MATERIAL]] = True
        out[sid] = Cm
        stats[sid] = dict(n_material=int(Cm.sum()), n_nodec=int((c == CE.NO_DECISION).sum()), n_na=int((c == CE.NOT_APPLICABLE).sum()),
                          n_material_band=int(((c == CE.MATERIAL) & (L["cls"] == CE.CLS_BRIGHT_BAND)).sum()))
    checks = {}
    if write:
        Z = np.load(CAND / f"{stem}.npz")
        m1c, ilc = Z["m1"].astype(bool), Z["illum"].astype(bool)
        raw = np.load(CS.S6 / "inputs" / "raw" / f"{stem}.npz")["illum"].astype(bool)
        checks["cand_rebuild"] = bool(np.array_equal(raw & ~(C.dist_to(m1c) <= 4.0), ilc))
        for sid, Cm in out.items():
            m1 = m1c | Cm
            il = raw & ~(C.dist_to(m1) <= 4.0)
            p = OUT / "masks" / sid
            p.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(p / f"{stem}.npz", C=Cm, m1=m1, illum=il)
            stats[sid]["n_m1_added"] = int((Cm & ~m1c).sum())
            stats[sid]["illum_removed"] = int((ilc & ~il).sum())
    stats["t_total_s"] = time.time() - t0
    return stem, stats, checks


def time1():
    sids = top3()
    t0 = time.time()
    stem, st, _ = dense_one(("taiwei_cui_075", sids, False))
    w = time.time() - t0
    sh = json.loads((C.OUT / "shadow_isd" / "shadow_isd.json").read_text())
    tot = sum(v["n_centres"] for v in sh.values())
    est = w * tot / st["n_centres"] / 28 / 3600
    print(json.dumps(st, indent=1))
    print(f"075: {w:.1f} s for {st['n_centres']} centres; estimate for 80 images (all {tot} centres) with 28 workers: {est:.2f} h "
          f"({'over' if est > 4 else 'under'} 4 h)")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "time1.json").write_text(json.dumps(dict(stem=stem, wall_s=w, stats=st, estimate_h=est), indent=1))


def masks(workers):
    sids = top3()
    J = [s for _, s in SBR.jobs()]
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(dense_one, [(s, sids, True) for s in J]))
    bad = [(s, k) for s, _, c in res for k, v in c.items() if not v]
    if bad:
        raise SystemExit(f"GATE FAILED: {bad[:20]}")
    lines = [f"{sha(OUT / 'masks' / sid / f'{s}.npz')}  ./{sid}/{s}.npz" for sid in sids for s in sorted(J)]
    man = OUT / "masks_sha256.txt"
    man.write_text("\n".join(lines) + "\n")
    (OUT / "mask_stats.json").write_text(json.dumps(dict(wall_s=time.time() - t0, per_image={s: st for s, st, _ in res}), indent=1))
    print(f"masks: {len(res)} images, {(time.time() - t0) / 60:.1f} min; cand rebuild gate ok; manifest {sha(man)}")


# ---------------------------------------------------------------- Stage 2 readouts
def gate_one(job):
    cv2.setNumThreads(1)
    stem, pts, sids = job
    D = image_data(stem)
    rows = np.array([p["at"][0] for p in pts])
    cols = np.array([p["at"][1] for p in pts])
    combos = sorted({(CE.parse(s)["Rp"], CE.parse(s)["delta"]) for s in sids})
    L, E, _, _ = levels_at(D, rows, cols, combos)
    return stem, {sid: bool(np.array_equal(call_of(L, E, sid), np.array([p["calls"][sid] for p in pts]))) for sid in sids}


def eval_one(job):
    cv2.setNumThreads(1)
    stem, thin, sids = job
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    F = {"cand": np.load(CAND / f"{stem}.npz")["illum"].astype(bool)}
    for sid in sids:
        F[sid] = np.load(OUT / "masks" / sid / f"{stem}.npz")["illum"].astype(bool)
    rows = []
    for p in json.loads(txt)["pairs"]:
        if p["type"] not in ("i", "m", "b"):
            continue
        q = MT.qd(p)
        rows.append(dict(image=stem, id=p["id"], type=p["type"], mx=(p["A"]["x"] + p["B"]["x"]) / 2, my=(p["A"]["y"] + p["B"]["y"]) / 2,
                         thin=bool(thin.get(p["id"], False)), F={k: bool(PS.near_segment(q, f)) for k, f in F.items()}))
    return stem, rows


def unrelaxed_thin(recs, stems, X):
    base = np.array([sum(r["F"]["cand"] for r in recs[s] if r["type"] == "i" and r["thin"]) for s in stems], float)
    er = np.array([sum(r["F"]["cand"] and not r["F"][X] for r in recs[s] if r["type"] == "i" and r["thin"]) for s in stems], float)
    return share(er, base, boot_counts(len(stems)))


def eval2(workers):
    sids = top3()
    by = load_stage1()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        g = dict(ex.map(gate_one, [(s, by[s], sids) for s in by]))
    bad = [(s, k) for s, d in g.items() for k, v in d.items() if not v]
    if bad:
        raise SystemExit(f"GATE FAILED (dense path at pair points): {bad[:10]}")
    thin = {}
    for line in open(SG.V2):
        r = json.loads(line)
        if r["type"] == "i":
            thin.setdefault(r["image"], {})[r["id"]] = bool(r["beta"] >= 0.5 and r["W"] <= 10.0)
    J = [s for _, s in SBR.jobs()]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = dict(ex.map(eval_one, [(s, thin.get(s, {}), sids) for s in J]))
    # the candidate's crossings must equal the thin-veto run's stored ones
    stored = {}
    for line in open(TV / "pairs.jsonl"):
        r = json.loads(line)
        stored[(r["image"], r["id"])] = r["F"]["veto_w8_stageA"]
    gate_c = all(stored[(r["image"], r["id"])] == r["F"]["cand"] for s in J for r in recs[s])
    if not gate_c:
        raise SystemExit("GATE FAILED: candidate crossings differ from the thin-veto run's")
    S = scopes()
    res = dict(gate_dense_at_pairs=True, gate_candidate_crossings=True, configs={})
    for sid in sids:
        e = {}
        for sc, st in S.items():
            x = SG.block(recs, st, sid, "cand")
            x["thin_unrelaxed"] = unrelaxed_thin(recs, st, sid)
            x["holds"] = bool(x["net"]["v"] > 0 and x["net"]["ci"][0] > 0)
            e[sc] = x
        res["configs"][sid] = e
    # 084 groups and spot pairs (relaxed or not)
    show = ["cand"] + sids
    gg = {}
    for grp in G084:
        for ty in ("i", "m"):
            R = [r for r in recs["taiwei_cui_084"] if r["type"] == ty and SBR.group_of(r["mx"], r["my"]) == grp]
            gg[f"{grp} / {ty}"] = dict(n=len(R), **{k: float(np.mean([r["F"][k] for r in R])) for k in show})
    sp = []
    for s, li in SPOT.items():
        for i in li:
            r = next(r for r in recs[s] if r["id"] == i)
            sp.append(dict(image=s, id=i, type=r["type"], **{k: r["F"][k] for k in show}))
    res["spot"] = dict(shown=show, g084=gg, pairs=sp)
    st = json.loads((OUT / "mask_stats.json").read_text())["per_image"]
    res["mask_size"] = {sid: dict(median_C=float(np.median([v[sid]["n_material"] for v in st.values()])),
                                  median_band=float(np.median([v[sid]["n_material_band"] for v in st.values()])),
                                  median_centres=float(np.median([v["n_centres"] for v in st.values()])),
                                  median_illum_removed=float(np.median([v[sid]["illum_removed"] for v in st.values()]))) for sid in sids}
    with open(OUT / "pairs2.jsonl", "w") as f:
        for s in J:
            for r in recs[s]:
                f.write(json.dumps(r) + "\n")
    (OUT / "results2.json").write_text(json.dumps(res, default=float))
    for sid in sids:
        e = res["configs"][sid]
        print(sid, {sc: (round(100 * e[sc]["net"]["v"], 1), [round(100 * x, 1) for x in e[sc]["net"]["ci"]]) for sc in ("train", "val_without_084", "val")})


# ---------------------------------------------------------------- continuous base (information)
def cont_one(job):
    cv2.setNumThreads(1)
    stem, sids = job
    model = SG.colour_model()
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    pairs = [p for p in json.loads(txt)["pairs"] if p["type"] in ("i", "m", "b")]
    img = SB.load_rgb(SBR.img_path(stem))
    isdu = SB.load_isd(SBR.isd_path(stem), img.shape).astype(np.float64)
    isdu /= np.linalg.norm(isdu, axis=-1, keepdims=True)
    ch = SB.read_cache(SBR.CACHE, stem, 9)[0]
    m1c = np.load(CAND / f"{stem}.npz")["m1"].astype(bool)
    H, W = m1c.shape
    ones = np.ones((H, W), bool)
    bands = [MC.seg_hits(MT.qd(p), ones) for p in pairs]
    seg = np.concatenate([np.full(len(b), j) for j, b in enumerate(bands)])
    P = np.concatenate(bands)
    rr, cc = P[:, 0], P[:, 1]
    c = CSN.parse(CONT_ID)
    vals = {}
    for key, m in [("none", m1c)] + [(sid, np.load(OUT / "masks" / sid / f"{stem}.npz")["m1"].astype(bool)) for sid in sids]:
        rel = CSN.relax(ch["vmag"][rr, cc], ch["v"][rr, cc], isdu[rr, cc], {"cand": C.dist_to(m)[rr, cc]}, c, model)
        out = np.full(len(pairs), -1.0)
        np.maximum.at(out, seg, rel)
        vals[key] = out.astype(np.float32)
    return stem, [dict(image=stem, id=p["id"], type=p["type"], **{k: float(v[j]) for k, v in vals.items()}) for j, p in enumerate(pairs)]


def cont(workers):
    sids = top3()
    J = [s for _, s in SBR.jobs()]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        rows = [r for _, rr in ex.map(cont_one, [(s, sids) for s in J]) for r in rr]
    Z = np.load(CSN.OUT / "pair_values.npz")
    ids = list(Z["ids"])
    meta = json.loads((CSN.OUT / "pair_meta.json").read_text())
    pos = {(m["image"], m["id"]): i for i, m in enumerate(meta)}
    jc, jd = ids.index(CONT_ID), ids.index("discrete_cand")
    gate = all(abs(Z["V"][pos[(r["image"], r["id"])], jc] - r["none"]) < 1e-6 for r in rows)
    if not gate:
        raise SystemExit("GATE FAILED: recomputed continuous values differ from the screen's stored column")
    for r in rows:
        r["disc"] = float(Z["V"][pos[(r["image"], r["id"])], jd])
    S = scopes()
    res = dict(gate_stored_column=True, scopes={})
    for sc, st in S.items():
        R = [r for r in rows if r["image"] in st and r["type"] in ("i", "m")]
        img_ix = {s: i for i, s in enumerate(st)}
        pi = np.array([img_ix[r["image"]] for r in R])
        cnt = boot_counts(len(st))
        Wb = cnt[:, pi]
        pos_ = np.array([r["type"] == "i" for r in R])
        ci = lambda b: [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]
        xd = np.array([r["disc"] for r in R], float)
        r0 = float(np.mean(xd[pos_] >= 0.5))
        frc = float(np.mean(xd[~pos_] >= 0.5))
        e = {}
        base_b = CSN.weighted_auc(np.array([r["none"] for r in R], float), pos_, Wb)
        for key in ["none"] + sids:
            x = np.array([r[key] for r in R], float)
            a = CSN.weighted_auc(x, pos_, np.ones((1, len(x))))[0]
            ab = CSN.weighted_auc(x, pos_, Wb)
            mt = CSN.matched_fr(x[pos_], np.ones(pos_.sum()), x[~pos_], np.ones((~pos_).sum()), r0) - frc
            mb = []
            for b in range(Wb.shape[0]):
                wb = Wb[b]
                r0b = (wb[pos_] * (xd[pos_] >= 0.5)).sum() / wb[pos_].sum()
                frcb = (wb[~pos_] * (xd[~pos_] >= 0.5)).sum() / wb[~pos_].sum()
                mb.append(CSN.matched_fr(x[pos_], wb[pos_], x[~pos_], wb[~pos_], r0b) - frcb)
            e[key] = dict(auc=dict(v=float(a), ci=ci(ab)), d_auc_vs_none=dict(v=float(a - CSN.weighted_auc(np.array([r["none"] for r in R], float), pos_, np.ones((1, len(x))))[0]),
                                                                              ci=ci(ab - base_b)), matched=dict(v=float(mt), ci=ci(np.array(mb))))
        res["scopes"][sc] = e
    (OUT / "cont.json").write_text(json.dumps(res, default=float))
    for sc in ("train", "val_without_084", "val"):
        print(sc, {k: (round(v["auc"]["v"], 3), round(v["d_auc_vs_none"]["v"], 4), round(100 * v["matched"]["v"], 1)) for k, v in res["scopes"][sc].items()})


# ---------------------------------------------------------------- paint in shadow (information)
def paint():
    S1 = json.loads((OUT / "stage1.json").read_text())
    sid = S1["top3"][0]
    c = CE.parse(sid)
    k = ckey(c["Rp"], c["delta"])
    jP = PS_.index(c["P"])
    by = load_stage1()
    v2 = {}
    for line in open(SG.V2):
        r = json.loads(line)
        v2[(r["image"], r["id"])] = r
    sel = lambda r: (r["type"] in ("i", "m") and r["cls"] in ("bright band", "step") and r["lev_ok"] and np.isfinite(r["ell"][k][jP])
                     and r["ref"] < r["ell"][k][jP] - c["m1"])
    res = dict(setting=sid, scopes={})
    for sc, st in scopes().items():
        R = [r for s in st for r in by[s] if sel(r)]
        img_ix = {s: i for i, s in enumerate(st)}
        cnt = boot_counts(len(st))
        e = dict(n_i=sum(r["type"] == "i" for r in R), n_m=sum(r["type"] == "m" for r in R),
                 n_band_i=sum(r["type"] == "i" and r["cls"] == "bright band" for r in R), n_band_m=sum(r["type"] == "m" and r["cls"] == "bright band" for r in R))
        for name, f in (("r", lambda r: v2.get((r["image"], r["id"]), {}).get("r", np.nan)),
                        ("texture", lambda r: (r["tex"] or {}).get("score", np.nan) if r["tex"] else np.nan)):
            for sub, g in (("all", lambda r: True), ("bands", lambda r: r["cls"] == "bright band"), ("steps", lambda r: r["cls"] == "step")):
                if name == "texture" and sub != "bands":
                    continue
                RR = [r for r in R if g(r) and np.isfinite(f(r))]
                if not RR or not any(r["type"] == "m" for r in RR) or not any(r["type"] == "i" for r in RR):
                    e[f"{name}_{sub}"] = dict(n_i=sum(r["type"] == "i" for r in RR), n_m=sum(r["type"] == "m" for r in RR), auc=None)
                    continue
                x = np.array([f(r) for r in RR], float)
                pos_ = np.array([r["type"] == "m" for r in RR])
                Wb = cnt[:, np.array([img_ix[r["image"]] for r in RR])]
                ab = CSN.weighted_auc(x, pos_, Wb)
                e[f"{name}_{sub}"] = dict(n_i=int((~pos_).sum()), n_m=int(pos_.sum()), auc=float(CSN.weighted_auc(x, pos_, np.ones((1, len(x))))[0]),
                                          ci=[float(np.nanpercentile(ab, 2.5)), float(np.nanpercentile(ab, 97.5))],
                                          median_m=float(np.median(x[pos_])), median_i=float(np.median(x[~pos_])))
        res["scopes"][sc] = e
    (OUT / "paint.json").write_text(json.dumps(res, default=float))
    for sc in ("train", "val_without_084", "val"):
        print(sc, json.dumps(res["scopes"][sc]))


# ---------------------------------------------------------------- spot checks
def to_rgb8(img):
    l = np.log(np.maximum(img.astype(np.float64), 1.0))
    lo, hi = np.percentile(l, 1), np.percentile(l, 99.5)
    x = np.clip((l - lo) / max(hi - lo, 1e-6), 0, 1)
    return (x[..., ::-1] * 255).astype(np.uint8)


def plot(D, r, sid, path, title_extra=""):
    c = CE.parse(sid)
    row, col = r["at"]
    ang = float(D["e7"][row, col])
    L = CE.point_levels(D["logI"], D["chi"], D["satf"], np.array([row]), np.array([col]), np.array([ang]))
    k = ckey(c["Rp"], c["delta"])
    ell = r["ell"][k][PS_.index(c["P"])]
    Wd, Ht, l0, r0_, t0, b0 = 640, 460, 70, 20, 80, 60
    pl = np.full((Ht, Wd, 3), 255, np.uint8)
    b = L["b"][0]
    ok = L["ok"][0]
    vals = [v for v in [*b, ell, ell - c["m1"], ell + c["m2"], r["ref"], r["hi"]] if np.isfinite(v)]
    lo_, hi_ = min(vals) - 0.05, max(vals) + 0.05
    fx = lambda t: int(round(l0 + (t + 12) / 24 * (Wd - l0 - r0_)))
    fy = lambda v: int(round(Ht - b0 - (v - lo_) / (hi_ - lo_) * (Ht - b0 - t0)))
    ink, grey = (50, 50, 50), (230, 230, 230)
    if r["cls"] == "bright band":
        for a_, b_ in ((-12, -8), (8, 12)):
            cv2.rectangle(pl, (fx(a_), t0), (fx(b_), Ht - b0), (235, 225, 205), -1)
        cc_ = 0.5 * (r["tl"] + r["tr"])
        cv2.rectangle(pl, (fx(cc_ - r["W"] / 4), t0), (fx(cc_ + r["W"] / 4), Ht - b0), (205, 235, 205), -1)
    else:
        dk = (-8, -3) if r["plus_bright"] else (3, 8)
        br = (3, 8) if r["plus_bright"] else (-8, -3)
        cv2.rectangle(pl, (fx(dk[0]), t0), (fx(dk[1]), Ht - b0), (235, 225, 205), -1)
        cv2.rectangle(pl, (fx(br[0]), t0), (fx(br[1]), Ht - b0), (205, 235, 205), -1)
    for i in range(5):
        v = lo_ + (hi_ - lo_) * i / 4
        cv2.line(pl, (l0, fy(v)), (Wd - r0_, fy(v)), grey, 1)
        cv2.putText(pl, f"{v:.2f}", (5, fy(v) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, ink, 1, cv2.LINE_AA)
    for v, col_, lab in ((ell, (40, 40, 200), "ell"), (ell - c["m1"], (120, 120, 220), "ell-m1"), (ell + c["m2"], (120, 120, 220), "ell+m2")):
        if np.isfinite(v):
            cv2.line(pl, (l0, fy(v)), (Wd - r0_, fy(v)), col_, 1, cv2.LINE_AA)
            cv2.putText(pl, lab, (Wd - r0_ - 55, fy(v) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col_, 1, cv2.LINE_AA)
    pts = np.array([[fx(t), fy(v)] for t, v in zip(CE.T, b)], np.int32)
    cv2.polylines(pl, [pts], False, (150, 90, 30), 2, cv2.LINE_AA)
    for (x_, y_), o in zip(pts, ok):
        cv2.circle(pl, (int(x_), int(y_)), 3, (150, 90, 30) if o else (0, 0, 255), -1, cv2.LINE_AA)
    for v, col_, lab in ((r["ref"], (200, 120, 0), "reference"), (r["hi"], (0, 150, 0), "interior" if r["cls"] == "bright band" else "bright side")):
        if np.isfinite(v):
            cv2.putText(pl, f"{lab} {v:.2f}", (l0 + 5, fy(v) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col_, 1, cv2.LINE_AA)
            cv2.line(pl, (l0, fy(v)), (l0 + 40, fy(v)), col_, 2)
    cv2.rectangle(pl, (l0, t0), (Wd - r0_, Ht - b0), ink, 1)
    cv2.putText(pl, "t (px along e)", (Wd // 2 - 40, Ht - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ink, 1, cv2.LINE_AA)
    for t in (-12, -8, -3, 0, 3, 8, 12):
        cv2.putText(pl, str(t), (fx(t) - 6, Ht - b0 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, ink, 1, cv2.LINE_AA)
    code = r["calls"][sid]
    cv2.putText(pl, f"{r['image']} {r['id']} ({r['type']})  {sid}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, ink, 1, cv2.LINE_AA)
    cv2.putText(pl, f"{r['cls']} beta {r['beta']:.2f} pol {r['pol']:+.0f} W {r['W']:.1f}  ell {ell:.3f}  pool {r['npool'][k]}  call: {CODE[code]} {title_extra}",
                (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.42, ink, 1, cv2.LINE_AA)
    # crop with the pool
    Rp = c["Rp"]
    half = Rp + 10
    rgb = to_rgb8(D["img"])
    H, W = rgb.shape[:2]
    y0, x0 = row - half, col - half
    crop = np.zeros((2 * half + 1, 2 * half + 1, 3), np.uint8)
    ys, xs = slice(max(y0, 0), min(row + half + 1, H)), slice(max(x0, 0), min(col + half + 1, W))
    crop[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0] = rgb[ys, xs]
    if L["lev_ok"][0] and r["cls"] in ("bright band", "step"):
        pools = CE.Pools(D["b"], D["chi"], D["sat"], rmax=80)
        pr, pc = pools.mask(row, col, ang, L["lo_c"][0], L["hi_c"][0], L["chi_ref"][0], Rp, c["delta"])
        ov = crop.copy()
        ov[pr - y0, pc - x0] = (255, 255, 0)
        crop = cv2.addWeighted(crop, 0.55, ov, 0.45, 0)
    e = np.array([np.cos(ang), np.sin(ang)])
    tg = np.array([-e[1], e[0]])
    cxy = np.array([half, half], float)
    for s in (L["lo_c"][0], L["hi_c"][0]):
        p1 = cxy + s * e - Rp * tg
        p2 = cxy + s * e + Rp * tg
        cv2.line(crop, tuple(int(v) for v in p1), tuple(int(v) for v in p2), (0, 0, 255), 1, cv2.LINE_AA)
    cv2.arrowedLine(crop, (half, half), tuple(int(v) for v in cxy + 12 * e), (0, 255, 255), 1, cv2.LINE_AA, tipLength=0.3)
    cv2.circle(crop, (half, half), 2, (0, 0, 255), -1)
    cv2.circle(crop, (half, half), Rp, (255, 255, 255), 1, cv2.LINE_AA)
    scale = (Ht - 20) / crop.shape[0]
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    canvas = np.full((Ht, Wd + crop.shape[1] + 20, 3), 255, np.uint8)
    canvas[:, :Wd] = pl
    canvas[10:10 + crop.shape[0], Wd + 10:Wd + 10 + crop.shape[1]] = crop
    cv2.imwrite(str(path), canvas)


def spots():
    S1 = json.loads((OUT / "stage1.json").read_text())
    t3 = S1["top3"]
    sid = t3[0]
    by = load_stage1()
    pdir = OUT / "profiles"
    pdir.mkdir(parents=True, exist_ok=True)
    out = dict(setting=sid, top3=t3, pairs=[], g084={}, five=[])

    def row_of(r, path):
        c = CE.parse(sid)
        k = ckey(c["Rp"], c["delta"])
        return dict(image=r["image"], id=r["id"], type=r["type"], cls=r["cls"], beta=r["beta"], pol=r["pol"], W=r["W"], ref=r["ref"], hi=r["hi"],
                    ell=r["ell"][k][PS_.index(c["P"])], npool=r["npool"][k], n_excl=r["n_excl"], calls={s: CODE[r["calls"][s]] for s in t3},
                    plot=str(path) if path else None)
    named = []
    for s, li in SPOT.items():
        for i in li:
            named.append(next(r for r in by[s] if r["id"] == i))
    for grp in G084:
        for ty in ("i", "m"):
            R = [r for r in by["taiwei_cui_084"] if r["type"] == ty and SBR.group_of(r["mx"], r["my"]) == grp]
            out["g084"][f"{grp} / {ty}"] = dict(n=len(R), **{s: dict(material=float(np.mean([r["calls"][s] == CE.MATERIAL for r in R])),
                                                                      not_material=float(np.mean([r["calls"][s] == CE.NOT_MATERIAL for r in R])),
                                                                      no_decision=float(np.mean([r["calls"][s] == CE.NO_DECISION for r in R])),
                                                                      na=float(np.mean([r["calls"][s] == CE.NOT_APPLICABLE for r in R]))) for s in t3})
            named += R[:3]
    allr = [r for s in by for r in by[s]]
    c = CE.parse(sid)
    k = ckey(c["Rp"], c["delta"])
    mg = lambda r: (min(r["ref"] + c["m1"], r["hi"] - c["m2"]) - r["ell"][k][PS_.index(c["P"])]) if np.isfinite(r["ell"][k][PS_.index(c["P"])]) else -np.inf
    I = [r for r in allr if r["type"] == "i" and any(r["calls"][s] == CE.MATERIAL for s in t3)]
    five = sorted(I, key=lambda r: (-sum(r["calls"][s] == CE.MATERIAL for s in t3), -mg(r)))[:5]
    cache = {}
    for kind, rows_ in (("pairs", named), ("five", five)):
        for r in rows_:
            if r["image"] not in cache:
                cache = {r["image"]: image_data(r["image"])}
            path = pdir / f"{r['image']}_{r['id'].replace('=', '')}_{r['type']}.png"
            plot(cache[r["image"]], r, sid, path)
            x = row_of(r, path)
            if kind == "five":
                x["n_top3_calling"] = sum(r["calls"][s] == CE.MATERIAL for s in t3)
                x["glossy"] = glossy_map()[r["image"]]
                x["split"] = SBR.split_map()[r["image"]]
            out[kind].append(x)
    (OUT / "spots.json").write_text(json.dumps(out, default=float, indent=1))
    print(f"spots: {len(out['pairs'])} named / 084 pairs and {len(out['five'])} five-i plots in {pdir}")


# ---------------------------------------------------------------- tables
def tables():
    S1 = json.loads((OUT / "stage1.json").read_text())
    f = lambda e: f"{100 * e['v']:.1f} [{100 * e['ci'][0]:.1f}, {100 * e['ci'][1]:.1f}]" if e["ci"][0] is not None else f"{100 * e['v']:.1f}"
    d = lambda e: f"{100 * e['v']:+.1f} [{100 * e['ci'][0]:+.1f}, {100 * e['ci'][1]:+.1f}]"
    sat = S1["saturation"]
    L = ["# Illumination ceiling: tables (shares %, differences pp). Decision scope: val without 084.", "",
         f"Saturation: {sat['images_with_sat']} of 80 images have near-saturated pixels; median {sat['median_sat_px']:.0f} px per image; "
         f"total {sat['total_sat_px']}; most in {sat['max_sat']}. Pairs with an excluded level sample: {sat['pairs_with_excluded_samples']}; "
         f"no decision because a level window is empty: {sat['pairs_no_decision_by_saturation']}.", "",
         f"Class census at the pair points (b(t) descriptors): {S1['census']}. Agreement of the β class and polarity with the stored p(t) "
         f"descriptors: {100 * S1['descriptor_agreement']['share']:.1f} % of {S1['descriptor_agreement']['n']}.", "",
         f"**Top three (train score = missed m caught − i called):** {', '.join(S1['top3'])}", ""]
    for sc in S1["scopes"]:
        L += [f"## Stage 1, {sc}", "",
              "| setting | missed m caught | all m caught | i called (false) | b called | score | no decision i / m / b | n.a. i / m / b |",
              "|---|---|---|---|---|---|---|---|"]
        for sid in S1["order"]:
            e = S1["settings"][sid][sc]
            L.append(f"| {sid}{' **(top 3)**' if sid in S1['top3'] else ''} | {f(e['caught_missed'])} ({e['caught_missed']['k']}/{e['caught_missed']['n']}) | "
                     f"{f(e['caught_all_m'])} | {f(e['i_false'])} ({e['i_false']['k']}/{e['i_false']['n']}) | {f(e['b_called'])} | {d(e['score'])} | "
                     f"{100 * e['nodec_i']:.1f} / {100 * e['nodec_m']:.1f} / {100 * e['nodec_b']:.1f} | {100 * e['na_i']:.1f} / {100 * e['na_m']:.1f} / {100 * e['na_b']:.1f} |")
        L.append("")
        L += [f"### Split by class and polarity, {sc} (called / n; missed m caught / missed)", "",
              "| setting | bright band: m (missed) / i / b | step +: m (missed) / i / b | step −: m (missed) / i / b |", "|---|---|---|---|"]
        for sid in S1["order"]:
            sp = S1["settings"][sid][sc]["split"]
            cell = lambda g: (f"{sp[g]['m']['k']}/{sp[g]['m']['n']} ({sp[g]['m']['k_missed']}/{sp[g]['m']['n_missed']}) / "
                              f"{sp[g]['i']['k']}/{sp[g]['i']['n']} / {sp[g]['b']['k']}/{sp[g]['b']['n']}")
            L.append(f"| {sid} | {cell('bright band')} | {cell('step +')} | {cell('step −')} |")
        L.append("")
    L += ["## i pairs called material at the top three settings", "", "| image | split | glossy | id | class | pol | reference | bright | ell (first setting) | W | settings |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['image']} | {r['split']} | {'G' if r['glossy'] else ''} | {r['id']} | {r['cls']} | {r['pol']:+.0f} | {r['ref']:.3f} | {r['hi']:.3f} | {r['ell']:.3f} | "
          f"{r['W']:.1f} | {', '.join(r['settings'])} |" for r in S1["false_i"]]
    p2 = OUT / "results2.json"
    if p2.exists():
        R2 = json.loads(p2.read_text())
        T1 = json.loads((OUT / "time1.json").read_text())
        L += ["", f"## Stage 2 timing: 075, {T1['stats']['n_centres']} centres, {T1['wall_s']:.1f} s; estimate {T1['estimate_h']:.2f} h for 80 with 28 workers", "",
              "## Stage 2 subtraction (against the discrete candidate; pp)", "",
              "| setting | scope | Δ i recall | Δ m false relaxation | net | holds | thin i un-relaxed (of candidate-relaxed) |", "|---|---|---|---|---|---|---|"]
        for sid, e in R2["configs"].items():
            for sc, x in e.items():
                t = x["thin_unrelaxed"]
                L.append(f"| {sid} | {sc} | {d(x['d_recall'])} | {d(x['d_false_relax'])} | {d(x['net'])} | {x['holds']} | "
                         f"{t['k']}/{t['n']}" + (f" ({100 * t['v']:.1f} %)" if t["n"] else "") + " |")
        L += ["", "Mask size (medians per image): " + "; ".join(f"{sid}: centres {m['median_centres']:.0f}, C {m['median_C']:.0f} (bands {m['median_band']:.0f}), "
                                                               f"illum px removed vs candidate {m['median_illum_removed']:.0f}" for sid, m in R2["mask_size"].items()), ""]
        sp = R2["spot"]
        L += ["### Stage 2 spot checks (share relaxed / relaxed)", "", "| item | " + " | ".join(sp["shown"]) + " |", "|---|" + "---|" * len(sp["shown"])]
        L += [f"| 084 {g} (n {e['n']}) | " + " | ".join(f"{e[k]:.2f}" for k in sp["shown"]) + " |" for g, e in sp["g084"].items()]
        L += [f"| {r['image'][-3:]} {r['id']} {r['type']} | " + " | ".join(str(int(r[k])) for k in sp["shown"]) + " |" for r in sp["pairs"]]
    pc = OUT / "cont.json"
    if pc.exists():
        R3 = json.loads(pc.read_text())
        L += ["", f"## Continuous base {CONT_ID} with the ceiling mask in its material term (information)", "",
              "| scope | variant | AUC | Δ AUC vs no ceiling | matched (pp; vs discrete candidate at ρ 0.5) |", "|---|---|---|---|---|"]
        for sc, e in R3["scopes"].items():
            for k, x in e.items():
                L.append(f"| {sc} | {k} | {x['auc']['v']:.3f} [{x['auc']['ci'][0]:.3f}, {x['auc']['ci'][1]:.3f}] | {x['d_auc_vs_none']['v']:+.4f} "
                         f"[{x['d_auc_vs_none']['ci'][0]:+.4f}, {x['d_auc_vs_none']['ci'][1]:+.4f}] | {d(x['matched'])} |")
    pp_ = OUT / "paint.json"
    if pp_.exists():
        R4 = json.loads(pp_.read_text())
        L += ["", f"## Paint in shadow (reference not lit; {R4['setting']}; AUC m vs i)", "", "| scope | n i / m (bands i / m) | r all | r bands | r steps | texture (bands W ≥ 6) |",
              "|---|---|---|---|---|---|"]
        a = lambda x: (f"{x['auc']:.3f} [{x['ci'][0]:.3f}, {x['ci'][1]:.3f}] ({x['n_i']} / {x['n_m']})" if x["auc"] is not None else f"– ({x['n_i']} / {x['n_m']})")
        for sc, e in R4["scopes"].items():
            L.append(f"| {sc} | {e['n_i']} / {e['n_m']} ({e['n_band_i']} / {e['n_band_m']}) | {a(e['r_all'])} | {a(e['r_bands'])} | {a(e['r_steps'])} | {a(e['texture_bands'])} |")
    ps = OUT / "spots.json"
    if ps.exists():
        SP = json.loads(ps.read_text())
        L += ["", f"## Spot checks (plots at {SP['setting']})", "", "| image | id | type | class | β | pol | reference | bright | ell | pool | calls (top three) | plot |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in SP["pairs"] + SP["five"]:
            L.append(f"| {r['image'][-3:] if r['image'].startswith('taiwei') else r['image']} | {r['id']} | {r['type']} | {r['cls']} | {r['beta']:.2f} | {r['pol']:+.0f} | "
                     f"{r['ref']:.3f} | {r['hi']:.3f} | {r['ell']:.3f} | {r['npool']} | {' / '.join(r['calls'].values())} | {Path(r['plot']).name} |")
        L += ["", "### 084 groups (shares at each top-three setting: material / not / no decision / n.a.)", ""]
        for g, e in SP["g084"].items():
            L.append(f"- {g} (n {e['n']}): " + "; ".join(f"{s}: {e[s]['material']:.2f} / {e[s]['not_material']:.2f} / {e[s]['no_decision']:.2f} / {e[s]['na']:.2f}"
                                                         for s in SP["top3"]))
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print(f"wrote {OUT / 'tables.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("stage1", "choose", "time1", "masks", "eval2", "cont", "paint", "spots", "tables"))
    ap.add_argument("--workers", type=int, default=28)
    a = ap.parse_args()
    dict(stage1=lambda: stage1(a.workers), choose=choose, time1=time1, masks=lambda: masks(a.workers), eval2=lambda: eval2(a.workers),
         cont=lambda: cont(a.workers), paint=paint, spots=spots, tables=tables)[a.cmd]()


if __name__ == "__main__":
    main()
