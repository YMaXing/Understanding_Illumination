#!/usr/bin/env python3
"""Ceiling contour integration (METRICS.md "Ceiling contour integration: contour voting, stripe filling and regions").
log_chromaticity env, at most 4 workers (two other sessions share the machine):

    illumination_edge/run.sh contour_run.py dense             # label-free: ceiling v2 calls A, B, C at every k = 7 edge centre
    illumination_edge/run.sh contour_run.py gate_dense        # dense path reproduces the v2 Stage 1 calls at pair points that are centres
    illumination_edge/run.sh contour_run.py contours          # label-free: contours (omega x g), voted masks (48), stripes; manifest
    illumination_edge/run.sh contour_run.py pairs             # Stage 1 pair readouts (48 settings + references), top three
    illumination_edge/run.sh contour_run.py submasks          # label-free: subtraction masks for the top three; manifest
    illumination_edge/run.sh contour_run.py eval_sub          # subtraction readouts against the discrete candidate
    illumination_edge/run.sh contour_run.py spots | tables

Decision scope: val without taiwei_cui_084 (c49faf1); val with 084 beside. Nothing is adopted.
"""

import argparse
import functools
import hashlib
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import ceiling2_run as C2
import ceiling_run as R1
import common as C
import sobel_base_run as SBR
from edges import ceiling as CE      # noqa: E402
from edges import contour_vote as CV  # noqa: E402
from edges import shadow_isd as SI   # noqa: E402

OUT = C.OUT / "ceiling_contour"
WORKERS = 4
CEIL = {"A": "sh0_rs-_d0.1_L75_H90_a0.2_b0.1_g1.5_bs",
        "B": "sh0_rs-_d0.1_L75_H90_a0.2_b0.2_g1.3_bs",
        "C": "sh0_rs-_d0.1_L75_H95_a0.2_b0.1_g1.3_bs"}
POOLKEY = "sh0_d0.1"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def stems():
    return [s for _, s in SBR.jobs()]


# ---------------------------------------------------------------- dense calls (label-free)
def dense_one(stem):
    cv2.setNumThreads(1)
    t0 = time.time()
    D = C2.image_data(stem)
    cen = SI.edge_centres(D["vmag7"], D["e7"])
    rows, cols = np.nonzero(cen)
    L, refP, E, NP, r, ang = C2.point_quantities(D, rows, cols, {}, [POOLKEY])
    calls = np.stack([C2.calls_for(L, refP, E, r, CEIL[k]) for k in "ABC"]).astype(np.int8)
    p = OUT / "dense" / f"{stem}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, rows=rows.astype(np.int32), cols=cols.astype(np.int32), calls=calls, cls=L["cls"].astype(np.int8),
                        beta=L["beta"].astype(np.float32), pol=L["pol"].astype(np.float32), W=L["W"].astype(np.float32),
                        W_cens=L["W_cens"].astype(bool), tl=L["tl"].astype(np.float32), tr=L["tr"].astype(np.float32),
                        lev_ok=L["lev_ok"].astype(bool), r=r.astype(np.float32), ang=ang.astype(np.float32),
                        npool=NP[POOLKEY].astype(np.int32), shape=np.array(cen.shape, np.int32))
    return stem, dict(n_centres=int(len(rows)), n_called={k: int((calls[i] == CE.MATERIAL).sum()) for i, k in enumerate("ABC")},
                      t_s=time.time() - t0)


def dense():
    J = stems()
    t0 = time.time()
    (OUT / "dense").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = {}
        for s, st in ex.map(dense_one, J):
            res[s] = st
            print(f"{s}: {st['n_centres']} centres, {st['t_s']:.0f} s ({len(res)}/{len(J)})", flush=True)
    man = OUT / "dense_sha256.txt"
    man.write_text("".join(f"{sha(OUT / 'dense' / f'{s}.npz')}  ./dense/{s}.npz\n" for s in sorted(J)))
    (OUT / "dense_stats.json").write_text(json.dumps(dict(wall_s=time.time() - t0, workers=WORKERS, per_image=res), indent=1))
    print(f"dense {(time.time() - t0) / 60:.1f} min; manifest {sha(man)}")


@functools.lru_cache(maxsize=2)
def load_dense(stem):
    with np.load(OUT / "dense" / f"{stem}.npz") as z:
        return {k: z[k] for k in z.files}


def gate_dense():
    """At pair points that are centres, the dense calls equal ceiling v2's stored Stage 1 calls (A, B, C)."""
    rows = C2.load_pairs()
    M = np.load(C2.OUT / "calls.npy")
    names = json.loads((C2.OUT / "stage1.json").read_text())["names"]
    cols = {k: names.index(CEIL[k]) for k in "ABC"}
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(r["image"], []).append(i)
    n_pts, n_cen, bad = 0, 0, []
    for s, ix in by.items():
        D = load_dense(s)
        H, W = D["shape"]
        pos = np.full((H, W), -1, np.int64)
        pos[D["rows"], D["cols"]] = np.arange(len(D["rows"]))
        for i in ix:
            n_pts += 1
            y, x = rows[i]["at"]
            j = pos[y, x]
            if j < 0:
                continue
            n_cen += 1
            for q, k in enumerate("ABC"):
                if int(D["calls"][q, j]) != int(M[i, cols[k]]):
                    bad.append(dict(image=s, id=rows[i]["id"], setting=k, dense=int(D["calls"][q, j]), stage1=int(M[i, cols[k]])))
    out = dict(n_pair_points=n_pts, n_at_centres=n_cen, share_at_centres=n_cen / n_pts, mismatches=bad, passed=not bad)
    (OUT / "gate_dense.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "mismatches"}), f"mismatches {len(bad)}")
    if bad:
        raise SystemExit("GATE FAILED: dense calls differ from the Stage 1 calls")


# ---------------------------------------------------------------- contours and votes (label-free)
OMEGAS, GAPS, VS, LCS = (20, 40), (0, 2), (0.3, 0.5), (10, 20)


def settings():
    return [f"{k}_w{w}_g{g}_v{v}_L{L}" for k in "ABC" for w in OMEGAS for g in GAPS for v in VS for L in LCS]


def sparse(sid):
    k, w, g, v, L = sid.split("_")
    return dict(ceil=k, omega=int(w[1:]), g=int(g[1:]), v=float(v[1:]), L=int(L[1:]))


SETS = settings()


def contours_one(stem):
    t0 = time.time()
    D = load_dense(stem)
    n = len(D["rows"])
    labs, cst = {}, {}
    for w in OMEGAS:
        for g in GAPS:
            E = CV.link_edges(D["rows"].astype(np.int64), D["cols"].astype(np.int64), D["ang"].astype(np.float64), tuple(D["shape"]), w, g)
            lab = CV.components(n, E)
            labs[f"w{w}_g{g}"] = lab.astype(np.int32)
            ln = np.bincount(lab)
            cst[f"w{w}_g{g}"] = dict(n_contours=int(len(ln)), n_ge10=int((ln >= 10).sum()), n_ge20=int((ln >= 20).sum()),
                                     share_centres_ge10=float(ln[ln >= 10].sum() / n), share_centres_ge20=float(ln[ln >= 20].sum() / n),
                                     median_len_ge10=float(np.median(ln[ln >= 10])) if (ln >= 10).any() else 0.0, max_len=int(ln.max()))
    votes = np.zeros((len(SETS), n), bool)
    sst = {}
    for j, sid in enumerate(SETS):
        p = sparse(sid)
        called = D["calls"]["ABC".index(p["ceil"])] == CE.MATERIAL
        lab = labs[f"w{p['omega']}_g{p['g']}"]
        m, st = CV.vote(lab, called, p["L"], p["v"])
        votes[j] = m
        sst[sid] = dict(n_C=int(m.sum()), n_material_contours=int(st["material"].sum()), n_called=int(called.sum()),
                        called_on_material=int((called & m).sum()))
    p = OUT / "contours" / f"{stem}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, votes=np.packbits(votes, axis=1), n=np.int64(n), **{f"lab_{k}": v for k, v in labs.items()})
    return stem, dict(contours=cst, settings=sst, t_s=time.time() - t0)


@functools.lru_cache(maxsize=2)
def load_votes(stem):
    with np.load(OUT / "contours" / f"{stem}.npz") as z:
        v = np.unpackbits(z["votes"], axis=1, count=int(z["n"])).astype(bool)
        labs = {k[4:]: z[k] for k in z.files if k.startswith("lab_")}
    return v, labs


def contours():
    if not json.loads((OUT / "gate_dense.json").read_text())["passed"]:
        raise SystemExit("dense gate not passed")
    J = stems()
    t0 = time.time()
    with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(contours_one, J))
    man = OUT / "contours_sha256.txt"
    man.write_text("".join(f"{sha(OUT / 'contours' / f'{s}.npz')}  ./contours/{s}.npz\n" for s in sorted(J)))
    (OUT / "contour_stats.json").write_text(json.dumps(dict(wall_s=time.time() - t0, per_image=res), indent=1))
    med = lambda f: float(np.median([f(v) for v in res.values()]))
    for k in res[J[0]]["contours"]:
        print(k, {q: med(lambda v: v["contours"][k][q]) for q in res[J[0]]["contours"][k]})
    print(f"contours {(time.time() - t0) / 60:.1f} min; manifest {sha(man)}")


# ---------------------------------------------------------------- Stage 1: pair readouts (labelled)
def disc2():
    y, x = np.mgrid[-2:3, -2:3]
    return ((y * y + x * x) <= 4).astype(np.uint8)


def near2(mask, pts):
    d = cv2.dilate(mask.astype(np.uint8), disc2())
    return d[pts[:, 0], pts[:, 1]].astype(bool)


def ref_names():
    return ([f"v2point_{k}" for k in "ABC"] + [f"raw2px_{k}" for k in "ABC"] + [f"ridge2px_{k}_L{L}" for k in "ABC" for L in (10, 20)])


def pairs_one(job):
    cv2.setNumThreads(1)
    stem, pts = job
    D = load_dense(stem)
    V, _ = load_votes(stem)
    shape = tuple(D["shape"])
    P = np.array([p["at7"] for p in pts], np.int64)
    r, c = D["rows"], D["cols"]
    cols = {}
    for j, sid in enumerate(SETS):
        cols[sid] = near2(CV.to_mask(r, c, V[j], shape), P)
    for q, k in enumerate("ABC"):
        cols[f"raw2px_{k}"] = near2(CV.to_mask(r, c, D["calls"][q] == CE.MATERIAL, shape), P)
        for L in (10, 20):
            Cm = np.load(C2.OUT / "masks" / f"{CEIL[k]}__L{L}" / f"{stem}.npz")["C"].astype(bool)
            cols[f"ridge2px_{k}_L{L}"] = near2(Cm, P)
    has = near2(CV.to_mask(r, c, np.ones(len(r), bool), shape), P)
    return stem, [p["id"] for p in pts], cols, has


def pairs():
    P = R1.pair_points()
    J = stems()
    v2 = {}
    M2 = np.load(C2.OUT / "calls.npy")
    names2 = json.loads((C2.OUT / "stage1.json").read_text())["names"]
    for i, r in enumerate(C2.load_pairs()):
        v2[(r["image"], r["id"])] = {k: bool(M2[i, names2.index(CEIL[k])] == CE.MATERIAL) for k in "ABC"}
    with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(pairs_one, [(s, P[s]) for s in J]))
    missed = {}
    for line in open(R1.TV / "pairs.jsonl"):
        x = json.loads(line)
        if x["type"] == "m":
            missed[(x["image"], x["id"])] = bool(x["F"]["veto_w8_stageA"])
    names = SETS + ref_names()
    rows, Ms, HAS = [], [], []
    for s, ids, cols, has in res:
        kinds = {p["id"]: p["kind"] for p in P[s]}
        for j, i in enumerate(ids):
            rows.append(dict(image=s, id=i, type=kinds[i], missed=missed.get((s, i), False)))
            vv = v2[(s, i)]
            Ms.append([cols[n][j] for n in SETS] + [vv[k] for k in "ABC"] + [cols[n][j] for n in ref_names()[3:]])
            HAS.append(has[j])
    M = np.array(Ms, bool)
    HAS = np.array(HAS, bool)
    np.save(OUT / "pair_calls.npy", M)
    with open(OUT / "pair_rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    S = R1.scopes()
    T = np.array([r["type"] for r in rows])
    IMG = np.array([r["image"] for r in rows])
    MIS = np.array([r["missed"] for r in rows])
    ci = lambda b: [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]
    res_ = dict(names=names, scopes=S, settings={n: {} for n in names}, no_centre={})
    for sc, st in S.items():
        ixs = {s: i for i, s in enumerate(st)}
        sel = np.isin(IMG, st)
        pi = np.array([ixs[s] for s in IMG[sel]])
        cnt = R1.boot_counts(len(st))

        def per(rm, mc=None):
            w = rm[sel]
            if mc is None:
                return np.bincount(pi[w], minlength=len(st)).astype(float)[:, None]
            out = np.zeros((len(st), mc.shape[1]))
            np.add.at(out, pi[w], mc[sel][w].astype(float))
            return out
        blocks = {key: (per(rm, M), per(rm)) for key, rm in (("missed", (T == "m") & MIS), ("all_m", T == "m"), ("i", T == "i"), ("b", T == "b"))}
        with np.errstate(all="ignore"):
            vals = {key: (k.sum(0) / n.sum(), (cnt @ k) / (cnt @ n)) for key, (k, n) in blocks.items()}
        sv, sb = vals["missed"][0] - vals["i"][0], vals["missed"][1] - vals["i"][1]
        for j, nm in enumerate(names):
            e = {key: dict(v=float(vals[key][0][j]), ci=ci(vals[key][1][:, j]), k=int(blocks[key][0][:, j].sum()), n=int(blocks[key][1].sum()))
                 for key in vals}
            e["score"] = dict(v=float(sv[j]), ci=ci(sb[:, j]))
            res_["settings"][nm][sc] = e
        res_["no_centre"][sc] = {ty: float(1 - HAS[sel & (T == ty)].mean()) for ty in ("i", "m", "b")}
    tr = {n: res_["settings"][n]["train"] for n in SETS}
    order = sorted(SETS, key=lambda n: (-tr[n]["score"]["v"], -tr[n]["missed"]["v"], SETS.index(n)))
    res_["order"], res_["top3"] = order, order[:3]
    (OUT / "stage1.json").write_text(json.dumps(res_, default=float))
    print("top3:", [(n, round(100 * tr[n]["missed"]["v"], 1), round(100 * tr[n]["i"]["v"], 1), round(100 * tr[n]["score"]["v"], 1)) for n in order[:3]])
    for n in order[:3]:
        v = res_["settings"][n]["val_without_084"]
        print(n, "val-084", round(100 * v["missed"]["v"], 1), round(100 * v["i"]["v"], 1), round(100 * v["score"]["v"], 1), v["score"]["ci"])


def top3():
    return json.loads((OUT / "stage1.json").read_text())["top3"]


# ---------------------------------------------------------------- Stage 2a: subtraction masks (label-free) and readouts
def submask_one(job):
    cv2.setNumThreads(1)
    stem, ch = job
    import cone_sweep as CS
    D = load_dense(stem)
    V, _ = load_votes(stem)
    shape = tuple(D["shape"])
    Z = np.load(R1.CAND / f"{stem}.npz")
    m1c, ilc = Z["m1"].astype(bool), Z["illum"].astype(bool)
    raw = np.load(CS.S6 / "inputs" / "raw" / f"{stem}.npz")["illum"].astype(bool)
    checks = dict(cand_rebuild=bool(np.array_equal(raw & ~(C.dist_to(m1c) <= 4.0), ilc)))
    st = {}
    for sid in ch:
        Cm = CV.to_mask(D["rows"], D["cols"], V[SETS.index(sid)], shape)
        m1 = m1c | Cm
        il = raw & ~(C.dist_to(m1) <= 4.0)
        p = OUT / "masks" / sid
        p.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p / f"{stem}.npz", C=Cm, m1=m1, illum=il)
        st[sid] = dict(n_C=int(Cm.sum()), illum_removed=int((ilc & ~il).sum()))
    return stem, st, checks


def submasks():
    ch = top3()
    J = stems()
    with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(submask_one, [(s, ch) for s in J]))
    bad = [(s, k) for s, _, c in res for k, v in c.items() if not v]
    if bad:
        raise SystemExit(f"GATE FAILED: {bad[:10]}")
    man = OUT / "masks_sha256.txt"
    man.write_text("".join(f"{sha(OUT / 'masks' / m / f'{s}.npz')}  ./masks/{m}/{s}.npz\n" for m in ch for s in sorted(J)))
    (OUT / "mask_stats.json").write_text(json.dumps(dict(per_image={s: st for s, st, _ in res}, gate_empty_mask_rebuilds_candidate=True), indent=1))
    print(f"masks: gate passed on {len(res)}; manifest {sha(man)}")


def eval_sub_one(job):
    import subprocess
    import material_trace as MT
    import pairs_score as PS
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


def eval_sub():
    import shadow_guards as SG
    mids = top3()
    man = OUT / "masks_sha256.txt"
    for line in man.read_text().splitlines():
        h, p = line.split("  ")
        if sha(OUT / p[2:]) != h:
            raise SystemExit(f"{p}: differs from the manifest")
    thin = {}
    for line in open(SG.V2):
        r = json.loads(line)
        if r["type"] == "i":
            thin.setdefault(r["image"], {})[r["id"]] = bool(r["beta"] >= 0.5 and r["W"] <= 10.0)
    J = stems()
    with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = dict(ex.map(eval_sub_one, [(s, thin.get(s, {}), mids) for s in J]))
    S = R1.scopes()
    res = dict(configs={}, masks_manifest=sha(man))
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
    tr = {m: res["configs"][m]["train"]["net"]["v"] for m in mids}
    choice = sorted(mids, key=lambda m: (-tr[m], mids.index(m)))[0]
    res["choice"] = dict(id=choice, train=res["configs"][choice]["train"]["net"], val_without_084=res["configs"][choice]["val_without_084"]["net"],
                         passes=res["configs"][choice]["val_without_084"]["holds"])
    gg = {}
    for grp in R1.G084:
        for ty in ("i", "m"):
            R = [r for r in recs["taiwei_cui_084"] if r["type"] == ty and SBR.group_of(r["mx"], r["my"]) == grp]
            gg[f"{grp} / {ty}"] = dict(n=len(R), **{k: float(np.mean([r["F"][k] for r in R])) for k in ["cand"] + mids})
    res["g084"] = gg
    res["spot"] = [dict(image=s, id=i, **next(r for r in recs[s] if r["id"] == i)["F"]) for s, li in SPOT.items() for i in li]
    (OUT / "results_sub.json").write_text(json.dumps(res, default=float))
    for m in mids:
        print(m, {sc: (round(100 * res["configs"][m][sc]["net"]["v"], 1), [round(100 * v, 1) for v in res["configs"][m][sc]["net"]["ci"]])
                  for sc in ("train", "val_without_084", "val")})
    print("subtraction route:", res["choice"])


SPOT = {"taiwei_cui_075": ["t=1794166422173", "t=1794166444532", "t=1794171635191", "t=1794171617879"],
        "taiwei_cui_070": ["t=1794165897383"]}


# ---------------------------------------------------------------- Stage 2b: stripes (label-free)
AS = (50, 200)


def stripes_one(job):
    cv2.setNumThreads(1)
    stem, ch = job
    D = load_dense(stem)
    V, labs = load_votes(stem)
    shape = tuple(D["shape"])
    out, st = {}, {}
    for sid in ch:
        p = sparse(sid)
        lab = labs[f"w{p['omega']}_g{p['g']}"].astype(np.int64)
        called = D["calls"]["ABC".index(p["ceil"])] == CE.MATERIAL
        node_mat = V[SETS.index(sid)]
        is_st = CV.stripe_contours(lab, node_mat, called, D["cls"])
        M = CV.stripe_mask(D["rows"].astype(np.int64), D["cols"].astype(np.int64), D["ang"].astype(np.float64), lab, is_st, D["cls"],
                           D["W"], D["W_cens"], D["tl"], D["tr"], shape)
        st[sid] = dict(n_stripe_contours=int(is_st.sum()), n_material_contours=int(np.unique(lab[node_mat]).size), stripe_px=int(M.sum()))
        for A in AS:
            slab, K = CV.stripe_regions(M, A)
            out[f"{sid}__As{A}"] = slab.astype(np.int32)
            st[sid][f"As{A}"] = dict(n_regions=K, px=int((slab > 0).sum()))
    p = OUT / "stripes" / f"{stem}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **out)
    return stem, st


def stripes():
    ch = top3()
    J = stems()
    with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(stripes_one, [(s, ch) for s in J]))
    man = OUT / "stripes_sha256.txt"
    man.write_text("".join(f"{sha(OUT / 'stripes' / f'{s}.npz')}  ./stripes/{s}.npz\n" for s in sorted(J)))
    (OUT / "stripe_stats.json").write_text(json.dumps(res, indent=1))
    for sid in ch:
        print(sid, {k: float(np.median([v[sid][k] if not isinstance(v[sid][k], dict) else v[sid][k]["n_regions"] for v in res.values()]))
                    for k in res[J[0]][sid]})
    print(f"stripes manifest {sha(man)}")


# ---------------------------------------------------------------- spot checks: the five i pairs, profile plots
def contour_share_at(stem, sid, at):
    """Called share of the material contour nearest to x (within 2 px) at setting sid; 0 if none."""
    D = load_dense(stem)
    V, labs = load_votes(stem)
    p = sparse(sid)
    lab = labs[f"w{p['omega']}_g{p['g']}"].astype(np.int64)
    called = D["calls"]["ABC".index(p["ceil"])] == CE.MATERIAL
    _, st = CV.vote(lab, called, p["L"], p["v"])
    m = V[SETS.index(sid)]
    d2 = (D["rows"] - at[0]) ** 2 + (D["cols"] - at[1]) ** 2
    ok = m & (d2 <= 4)
    if not ok.any():
        return 0.0, None
    j = np.nonzero(ok)[0][np.argmin(d2[ok])]
    return float(st["share"][lab[j]]), int(st["length"][lab[j]])


def plot_profile(D, r, sid, path, extra):
    k = sparse(sid)["ceil"]
    c = C2.parse(CEIL[k])
    row, col = r["at"]
    ang = float(D["e7"][row, col])
    L = CE.point_levels(D["logI"], D["chi"], D["satf"], np.array([row]), np.array([col]), np.array([ang]))
    e = r["E"][POOLKEY]
    lv = dict(lo=e[C2.QS.index(c["PL"])] - c["m1"], hi=e[C2.QS.index(c["PH"])] + c["m2"])
    refPL = r["refP"][(75, 90).index(c["PL"])]
    Wd, Ht, l0, r0_, t0, b0 = 640, 440, 70, 20, 90, 55
    pl = np.full((Ht, Wd, 3), 255, np.uint8)
    b = L["b"][0]
    vals = [v for v in [*b, refPL, r["hi"], lv["lo"], lv["hi"]] if np.isfinite(v)]
    lo_, hi_ = min(vals) - 0.05, max(vals) + 0.05
    fx = lambda t: int(round(l0 + (t + 12) / 24 * (Wd - l0 - r0_)))
    fy = lambda v: int(round(Ht - b0 - (v - lo_) / (hi_ - lo_) * (Ht - b0 - t0)))
    ink = (50, 50, 50)
    for j in np.nonzero(L["refmask"][0])[0]:
        cv2.rectangle(pl, (fx(CE.T[j] - 0.25), t0), (fx(CE.T[j] + 0.25), Ht - b0), (235, 225, 205), -1)
    for i in range(5):
        v = lo_ + (hi_ - lo_) * i / 4
        cv2.line(pl, (l0, fy(v)), (Wd - r0_, fy(v)), (230, 230, 230), 1)
        cv2.putText(pl, f"{v:.2f}", (5, fy(v) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, ink, 1, cv2.LINE_AA)
    for v, lab, col_ in ((lv["lo"], f"P{c['PL']}(pool)-m1", (40, 40, 200)), (lv["hi"], f"P{c['PH']}(pool)+m2", (0, 140, 0))):
        if np.isfinite(v):
            cv2.line(pl, (l0, fy(v)), (Wd - r0_, fy(v)), col_, 1, cv2.LINE_AA)
            cv2.putText(pl, lab, (Wd - r0_ - 140, fy(v) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col_, 1, cv2.LINE_AA)
    pts = np.array([[fx(t), fy(v)] for t, v in zip(CE.T, b) if np.isfinite(v)], np.int32)
    cv2.polylines(pl, [pts], False, (150, 90, 30), 2, cv2.LINE_AA)
    for v, col_, lab in ((refPL, (200, 120, 0), f"P{c['PL']}(reference)"), (r["hi"], (0, 120, 200), "median bright")):
        if np.isfinite(v):
            cv2.line(pl, (l0, fy(v)), (l0 + 40, fy(v)), col_, 3)
            cv2.putText(pl, f"{lab} {v:.2f}", (l0 + 45, fy(v) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col_, 1, cv2.LINE_AA)
    cv2.rectangle(pl, (l0, t0), (Wd - r0_, Ht - b0), ink, 1)
    for t in (-12, -8, -3, 0, 3, 8, 12):
        cv2.putText(pl, str(t), (fx(t) - 6, Ht - b0 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, ink, 1, cv2.LINE_AA)
    cv2.putText(pl, f"{r['image']} {r['id']} ({r['type']}) {r['cls']} r {r['r']:.2f} W {r['W']:.1f}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, ink, 1, cv2.LINE_AA)
    cv2.putText(pl, f"ceiling {k} = {CEIL[k]}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.38, ink, 1, cv2.LINE_AA)
    cv2.putText(pl, extra[:95], (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.38, ink, 1, cv2.LINE_AA)
    # crop: called centres (red) and the first setting's material contours (blue) around x
    Dn = load_dense(r["image"])
    V, _ = load_votes(r["image"])
    rgb = R1.to_rgb8(D["img"])
    H, W = rgb.shape[:2]
    half = 60
    y0, x0 = max(0, min(row - half, H - 2 * half)), max(0, min(col - half, W - 2 * half))
    crop = rgb[y0:y0 + 2 * half, x0:x0 + 2 * half].copy()
    sel = (Dn["rows"] >= y0) & (Dn["rows"] < y0 + 2 * half) & (Dn["cols"] >= x0) & (Dn["cols"] < x0 + 2 * half)
    vm = V[SETS.index(sid)] & sel
    called = (Dn["calls"]["ABC".index(k)] == CE.MATERIAL) & sel
    crop[Dn["rows"][vm] - y0, Dn["cols"][vm] - x0] = (255, 120, 0)
    crop[Dn["rows"][called] - y0, Dn["cols"][called] - x0] = (0, 0, 255)
    cv2.circle(crop, (col - x0, row - y0), 3, (0, 255, 0), 1)
    crop = cv2.resize(crop, (Ht - 20, Ht - 20), interpolation=cv2.INTER_NEAREST)
    canvas = np.full((Ht, Wd + Ht, 3), 255, np.uint8)
    canvas[:, :Wd] = pl
    canvas[10:Ht - 10, Wd + 10:Wd + Ht - 10] = crop
    cv2.putText(canvas, "red: called centres; blue: material contour centres", (Wd + 15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas)


def spots():
    S1 = json.loads((OUT / "stage1.json").read_text())
    ch = S1["top3"]
    M = np.load(OUT / "pair_calls.npy")
    rows = [json.loads(l) for l in open(OUT / "pair_rows.jsonl")]
    cols3 = [S1["names"].index(s) for s in ch]
    v2 = {(r["image"], r["id"]): r for r in C2.load_pairs()}
    det, cand = {}, []
    for j, r in enumerate(rows):
        if r["type"] != "i":
            continue
        n = int(sum(M[j, c] for c in cols3))
        if n:
            sh, ln = contour_share_at(r["image"], ch[0], v2[(r["image"], r["id"])]["at"])
            det[f"{r['image']} {r['id']}"] = sh
            cand.append((n, sh, j, r, ln))
    (OUT / "five_detail.json").write_text(json.dumps(det, indent=1))
    cand.sort(key=lambda x: (-x[0], -x[1], x[2]))
    pdir = OUT / "profiles"
    pdir.mkdir(parents=True, exist_ok=True)
    out = []
    for n, sh, j, r, ln in cand[:5]:
        rec = v2[(r["image"], r["id"])]
        D = C2.image_data(r["image"])
        calls = "/".join("M" if M[j, c] else "-" for c in cols3)
        path = pdir / f"{r['image']}_{r['id'].replace('=', '')}_i.png"
        plot_profile(D, rec, ch[0], path, f"contour calls top3 {calls}; contour share {sh:.2f}, length {ln} at {ch[0]}")
        out.append(dict(image=r["image"], id=r["id"], n_top3=n, contour_share=sh, contour_len=ln, cls=rec["cls"], r=rec["r"], W=rec["W"],
                        calls=calls, plot=str(path)))
    named = []
    for s, li in list(SPOT.items()):
        for i in li:
            j = next(k for k, r in enumerate(rows) if r["image"] == s and r["id"] == i)
            rec = v2[(s, i)]
            named.append(dict(image=s, id=i, type=rows[j]["type"], cls=rec["cls"], r=rec["r"], W=rec["W"],
                              v2_point={k: bool(M[j, S1["names"].index(f"v2point_{k}")]) for k in "ABC"},
                              contour={sid: bool(M[j, S1["names"].index(sid)]) for sid in ch},
                              share_first=contour_share_at(s, ch[0], rec["at"])))
    w084 = []
    for j, r in enumerate(rows):
        if r["image"] == "taiwei_cui_084" and r["type"] == "i":
            rec = v2[(r["image"], r["id"])]
            if SBR.group_of(rec["mx"], rec["my"]) == "wall cast shadow":
                w084.append(dict(id=r["id"], cls=rec["cls"], contour={sid: bool(M[j, S1["names"].index(sid)]) for sid in ch},
                                 v2_point={k: bool(M[j, S1["names"].index(f"v2point_{k}")]) for k in "ABC"}))
    res = dict(top3=ch, five_i=out, named=named, wall084=w084)
    (OUT / "spots.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float)[:3000])


# ---------------------------------------------------------------- tables
def tables():
    S1 = json.loads((OUT / "stage1.json").read_text())
    f = lambda e: f"{100 * e['v']:.1f} [{100 * e['ci'][0]:.1f}, {100 * e['ci'][1]:.1f}]"
    d = lambda e: f"{100 * e['v']:+.1f} [{100 * e['ci'][0]:+.1f}, {100 * e['ci'][1]:+.1f}]"
    gd = json.loads((OUT / "gate_dense.json").read_text())
    cs = json.loads((OUT / "contour_stats.json").read_text())["per_image"]
    L = ["# Ceiling contour integration (shares %, differences pp). Decision scope: val without 084.", "",
         f"Dense gate: {gd['n_at_centres']} of {gd['n_pair_points']} pair points are edge centres ({100 * gd['share_at_centres']:.1f} %); "
         f"mismatches {len(gd['mismatches'])}.", "", "## Contours per image (label-free; medians over the 80)", "",
         "| ω, g | contours | ≥ 10 | ≥ 20 | centres on ≥ 10 % | centres on ≥ 20 % | median length (≥ 10) | max length |", "|---|---|---|---|---|---|---|---|"]
    for k in cs[next(iter(cs))]["contours"]:
        md = lambda q: float(np.median([v["contours"][k][q] for v in cs.values()]))
        L.append(f"| {k} | {md('n_contours'):.0f} | {md('n_ge10'):.0f} | {md('n_ge20'):.0f} | {100 * md('share_centres_ge10'):.1f} | "
                 f"{100 * md('share_centres_ge20'):.1f} | {md('median_len_ge10'):.0f} | {md('max_len'):.0f} |")
    L += ["", "Per setting (medians): |C| (voted centres), material contours, called centres, called centres on material contours.", ""]
    L += ["| setting | C | material contours | called | called on material |", "|---|---|---|---|---|"]
    for sid in SETS:
        md = lambda q: float(np.median([v["settings"][sid][q] for v in cs.values()]))
        L.append(f"| {sid} | {md('n_C'):.0f} | {md('n_material_contours'):.0f} | {md('n_called'):.0f} | {md('called_on_material'):.0f} |")
    L += ["", f"**Top three (train score):** {', '.join(S1['top3'])}", ""]
    for sc in S1["scopes"]:
        nc = S1["no_centre"][sc]
        L += ["", f"## Stage 1, {sc} (sorted by train score; references last). No centre within 2 px: i {100 * nc['i']:.1f} %, m {100 * nc['m']:.1f} %, "
              f"b {100 * nc['b']:.1f} %", "", "| setting | missed m caught | all m | i called | b called | score |", "|---|---|---|---|---|---|"]
        for n in S1["order"] + ref_names():
            e = S1["settings"][n][sc]
            tag = " **(top 3)**" if n in S1["top3"] else ""
            L.append(f"| {n}{tag} | {f(e['missed'])} ({e['missed']['k']}/{e['missed']['n']}) | {100 * e['all_m']['v']:.1f} | {f(e['i'])} ({e['i']['k']}/{e['i']['n']}) | "
                     f"{100 * e['b']['v']:.1f} | {d(e['score'])} |")
    p2 = OUT / "results_sub.json"
    if p2.exists():
        R2 = json.loads(p2.read_text())
        L += ["", "## Subtraction (against the discrete candidate; pp)", "", "| mask | scope | Δ i recall | Δ m FR | net | holds | thin i erased |",
              "|---|---|---|---|---|---|---|"]
        for m, e in R2["configs"].items():
            for sc, x in e.items():
                t = x["thin_unrelaxed"]
                L.append(f"| {m} | {sc} | {d(x['d_recall'])} | {d(x['d_false_relax'])} | {d(x['net'])} | {x['holds']} | {t['k']}/{t['n']} |")
        L += ["", "Mask sizes (median per image): " + "; ".join(f"{m}: C {v['median_C']:.0f}, illum removed {v['median_removed']:.0f}" for m, v in R2["mask_size"].items()),
              "", f"**Subtraction route:** {R2['choice']['id']}: train {d(R2['choice']['train'])}, val − 084 {d(R2['choice']['val_without_084'])}; "
              f"passes: **{R2['choice']['passes']}**", "", "084 groups (relaxed share): " + "; ".join(
                  f"{g} (n {v['n']}): " + ", ".join(f"{k} {v[k]:.2f}" for k in v if k != "n") for g, v in R2["g084"].items())]
    st = OUT / "stripe_stats.json"
    if st.exists():
        SS = json.loads(st.read_text())
        L += ["", "## Stripes (label-free; medians per image)", ""]
        for sid in S1["top3"]:
            md = lambda f_: float(np.median([f_(v[sid]) for v in SS.values()]))
            L.append(f"- {sid}: stripe contours {md(lambda x: x['n_stripe_contours']):.0f} of {md(lambda x: x['n_material_contours']):.0f} material; "
                     f"stripe px {md(lambda x: x['stripe_px']):.0f}; regions A_s 50: {md(lambda x: x['As50']['n_regions']):.0f} "
                     f"({md(lambda x: x['As50']['px']):.0f} px), A_s 200: {md(lambda x: x['As200']['n_regions']):.0f} ({md(lambda x: x['As200']['px']):.0f} px)")
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print(f"wrote {OUT / 'tables.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("dense", "gate_dense", "contours", "pairs", "submasks", "eval_sub", "stripes", "spots", "tables"))
    a = ap.parse_args()
    dict(dense=dense, gate_dense=gate_dense, contours=contours, pairs=pairs, submasks=submasks, eval_sub=eval_sub,
         stripes=stripes, spots=spots, tables=tables)[a.cmd]()


if __name__ == "__main__":
    main()
