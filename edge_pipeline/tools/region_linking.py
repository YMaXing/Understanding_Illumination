#!/usr/bin/env python3
"""Region merge threshold and a first material-linking layer (METRICS.md "Region merge threshold and a first
material-linking layer"). Metrics env:

    edge_pipeline/run.sh tools/region_linking.py merge_time1 [--stem S]          # Part A: one bundle-only rebuild, timed
    edge_pipeline/run.sh tools/region_linking.py merge_build [--workers 12]      # Part A: x1.0 (parity) + 9 arms
    edge_pipeline/run.sh tools/region_linking.py merge_parity                    # x1.0 rebuild == candidate, bit for bit
    edge_pipeline/run.sh tools/region_linking.py link --inputs candidate --settings tier1 [--workers 12]   # label-free
    edge_pipeline/run.sh tools/region_linking.py manifest                        # SHA-256 of every label-free output
    edge_pipeline/run.sh tools/region_linking.py evalA | evalB | evalC           # labelled readouts

Inputs (region maps = bundle group_ids) are read from the sobel-base outputs through read-only links; everything this
run writes goes to outputs/region_linking/. Linking (edge_pipeline.material_linking) is label-free.
"""

import argparse
import hashlib
import itertools
import json
import multiprocessing
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import combined_region as CR
import region_sweep as RS
import region_sweep_eval as RSE
from edge_pipeline import sources as SRC

OUT = SRC.OUT / "region_linking"
FOLD = SRC.OUT / "fold_regions"
MULTS = (0.75, 1.25, 1.5)
MERGE_PARAMS = {"beta": 4.0, "score_gamma": 0.5, "veto_threshold": 2.0}
SENSE = {"m": "sep", "b": "sep", "i": "tog", "s_lit": "tog", "s_shadow": "tog", "d_same": "tog"}
TERC = ((4.70, "alpha < 4.70"), (7.20, "alpha 4.70-7.20"), (np.inf, "alpha >= 7.20"))


# ---------------------------------------------------------------- inputs and settings
def merge_arms(with_default=True):
    a = [f"{p}_x{m}" for p in MERGE_PARAMS for m in MULTS]
    return (["default_x1.0"] if with_default else []) + a


def inputs():
    a = CR.alpha()
    I = {"candidate": lambda s: CR.ROOT0(1.5 if a[s] < CR.AC else 3.43) / s / "bundle_depth_default" / f"{s}.npz",
         "frozen": lambda s: CR.ROOT0(3.43) / s / "bundle" / f"{s}.npz",
         "cone1.5": lambda s: CR.ROOT0(1.5) / s / "bundle" / f"{s}.npz",
         "cone2.0": lambda s: CR.ROOT0(2.0) / s / "bundle" / f"{s}.npz",
         "folds_all_t0.5": lambda s: FOLD / "all_t0.5_gnone" / s / f"{s}.npz",
         "folds_concave_t0.5": lambda s: FOLD / "concave_t0.5_gnone" / s / f"{s}.npz"}
    for arm in merge_arms(False):
        I[f"merge_{arm}"] = (lambda ar: lambda s: OUT / "merge" / ar / s / f"{s}.npz")(arm)
    return I


def sname(dchi, db, dt, method, amin):
    return f"c{dchi}_b{db if db is not None else 'none'}_t{dt if dt is not None else 'none'}_{method[:3]}_a{amin}"


def parse(name):
    c, b, t, m, a = name.split("_")
    f = lambda x: None if x == "none" else float(x)
    return dict(dchi=float(c[1:]), db=f(b[1:]), dt=f(t[1:]), method={"ave": "average", "com": "complete"}[m], a_min=int(a[1:]))


def tier1():
    """The 48 settings in the registered grid order (also the tie-break order)."""
    return [sname(c, b, t, m, a) for c in (0.02, 0.04) for b in (0.1, 0.2) for t in (0.3, 0.6, None)
            for m in ("complete", "average") for a in (500, 200)]


def tier2(name):
    p = parse(name)
    return sname(p["dchi"], None, p["dt"], p["method"], p["a_min"])


def image_paths(s):
    return RS.CANON / s / "images" / f"{s}.tif", RS.CANON / s / "isd" / f"{s}_isd.tiff"


def load_L(path):
    with np.load(path) as z:
        return z["group_ids"].astype(np.int64)


# ---------------------------------------------------------------- Part A: merge-parameter rebuilds
def merge_cfg(W, arm, stem):
    txt = (W / "cfg_depth_default.yaml").read_text()
    if "depth_edges_bound_regions: true" not in txt:
        raise SystemExit(f"{W}: not a depth-on config")
    p, m = arm.rsplit("_x", 1)
    if p != "default":
        old = f"      {p}: {MERGE_PARAMS[p]}\n"
        if txt.count(old) != 1:
            raise SystemExit(f"{W}: {old!r} not found exactly once")
        txt = txt.replace(old, f"      {p}: {MERGE_PARAMS[p] * float(m)!r}\n")
    out = OUT / "merge" / arm / "_cfg" / f"{stem}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(txt)
    return out


def merge_one(job):
    import cv2
    cv2.setNumThreads(1)
    setname, stem, arms = job
    import e2e_optimum as EO
    a = CR.alpha()
    W = CR.ROOT0(1.5 if a[stem] < CR.AC else 3.43) / stem
    P = EO.paths(W, stem, "cfg3")
    T = {}
    for arm in arms:
        cfgp = merge_cfg(W, arm, stem)
        t0 = time.time()
        EO.build(P, stem, setname, cfgp, OUT / "merge" / arm / stem, EO.CREATED_C3)
        T[arm] = time.time() - t0
    return stem, T


def merge_time1(stem):
    n = next(n for n, s in RS.jobs() if s == stem)
    t0 = time.time()
    _, T = merge_one((n, stem, ["beta_x1.5"]))
    v = list(T.values())[0]
    print(f"one build {v:.1f} s; wall incl. imports {time.time() - t0:.1f} s; estimate 10 arms x 80 / 12 workers = {v * 800 / 12 / 60:.1f} min")


def merge_build(workers):
    RS.links()
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(merge_one, [(n, s, merge_arms()) for n, s in RS.jobs()]))
    (OUT / "merge" / "timing.json").write_text(json.dumps(dict(wall_s=time.time() - t0, per_image=res), indent=1))
    print(f"built {len(merge_arms())} arms on {len(res)} images in {(time.time() - t0) / 60:.1f} min")


def merge_parity():
    cand = inputs()["candidate"]
    bad = []
    for _, s in RS.jobs():
        with np.load(cand(s)) as a, np.load(OUT / "merge" / "default_x1.0" / s / f"{s}.npz") as b:
            for k in ("group_ids", "region/s2", "region/s1_units"):
                if not np.array_equal(a[k], b[k]):
                    bad.append((s, k))
    out = dict(n_images=len(RS.jobs()), mismatches=bad, passed=not bad)
    (OUT / "merge" / "parity.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
    if bad:
        raise SystemExit("parity failed")


# ---------------------------------------------------------------- Part B / C: label-free linking
def link_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import material_linking as ML
    stem, inames, settings = job
    I = inputs()
    t0 = time.time()
    ip, sp = image_paths(stem)
    img = ML.load_rgb(ip)
    F = ML.pixel_fields(img, ML.load_isd(sp, img.shape))
    T = dict(fields=time.time() - t0)
    for iname in inames:
        L = load_L(I[iname](stem))
        t1 = time.time()
        dpath = OUT / "descr" / iname / f"{stem}.npz"
        D = ML.describe(L, F)
        dpath.parent.mkdir(parents=True, exist_ok=True)
        np.savez(dpath, **D.arrays())
        T[f"{iname}/describe"] = time.time() - t1
        t1 = time.time()
        G, A = {}, {}
        terms = {}
        for st in settings:
            p = parse(st)
            if p["a_min"] not in terms:
                terms[p["a_min"]] = ML.pair_terms(D, ML.eligible(D, p["a_min"]))
            g = ML.link(D, p["dchi"], p["db"], p["dt"], p["method"], p["a_min"], terms[p["a_min"]])
            G[st] = g
            A[st] = ML.anchor_shift(L, D, g, F["b"], F["valid"])
        gp = OUT / "groups" / iname / stem
        gp.mkdir(parents=True, exist_ok=True)
        np.savez(gp / "groups.npz", labels=D.labels, **G)
        (gp / "anchor.json").write_text(json.dumps(A))
        T[f"{iname}/link"] = time.time() - t1
        T[f"{iname}/n_settings"] = len(settings)
    return stem, T


def link(inames, settings, workers, tag):
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(link_one, [(s, inames, settings) for _, s in RS.jobs()]))
    (OUT / f"timing_link_{tag}.json").write_text(json.dumps(dict(wall_s=time.time() - t0, inputs=inames, n_settings=len(settings), per_image=res), indent=1))
    print(f"linked {len(inames)} inputs x {len(settings)} settings on {len(res)} images in {(time.time() - t0) / 60:.1f} min")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def manifest(tag):
    files = sorted(p for d in ("descr", "groups", "merge") if (OUT / d).exists() for p in (OUT / d).rglob("*")
                   if p.is_file() and p.suffix in (".npz", ".json") and p.name != "timing.json")
    m = {str(p.relative_to(OUT)): sha(p) for p in files}
    mp = OUT / f"manifest_{tag}.json"
    mp.write_text(json.dumps(m, indent=0, sort_keys=True))
    print(f"{len(m)} files; {mp.name} sha256 {sha(mp)}")


# ---------------------------------------------------------------- labelled readouts
def pairs_of(s):
    txt = subprocess.run(["git", "show", f"{SRC.ANNOTATIONS_TAG}:metrics/annotations/{s}.json"], cwd=RS.CODEBASE, check=True,
                         capture_output=True, text=True).stdout
    return [p for p in json.loads(txt)["pairs"] if RSE.kind(p)]


def patch_hist(L, x, y, r):
    H, W = L.shape
    v = L[max(y - r, 0):min(y + r, H - 1) + 1, max(x - r, 0):min(x + r, W - 1) + 1].ravel()
    return np.unique(v, return_counts=True)


def mode_label(lab, cnt, lut=None):
    """Most frequent (group) label over a patch; ties go to the smaller label (RSE.patch_label at group level)."""
    if lut is not None:
        lab = lut[lab]
    u, inv = np.unique(lab, return_inverse=True)
    c = np.bincount(inv, weights=cnt)
    return int(u[np.argmax(c)])


def scopes_of(J):
    split = {s: SRC.split_of(s) for _, s in J}
    s42 = [s for n, s in J if n != "draw54"]
    s38 = [s for n, s in J if n == "draw54"]
    allst = s42 + s38
    val = [s for s in allst if split[s] == "val"]
    return {"train": [s for s in allst if split[s] == "train"], "val_without_084": [s for s in val if s != "taiwei_cui_084"],
            "val": val, "the42": s42, "the38": s38, "all80": allst}


def collect(arms, need_anchor=False):
    """arms: {arm: (input, setting or None)}. Returns rows by image (pair dicts with same[arm]) and per-image stats."""
    I = inputs()
    J = RS.jobs()
    by, st = {}, {}
    for _, s in J:
        P = pairs_of(s)
        rows = [dict(image=s, id=p["id"], kind=RSE.kind(p), mx=(p["A"]["x"] + p["B"]["x"]) / 2, my=(p["A"]["y"] + p["B"]["y"]) / 2,
                     ax=p["A"]["x"], ay=p["A"]["y"], bx=p["B"]["x"], by=p["B"]["y"], same={}) for p in P]
        st[s] = {}
        for iname in sorted({v[0] for v in arms.values()}):
            L = load_L(I[iname](s))
            hA = [patch_hist(L, p["A"]["x"], p["A"]["y"], p["A"]["r"]) for p in P]
            hB = [patch_hist(L, p["B"]["x"], p["B"]["y"], p["B"]["r"]) for p in P]
            labs, area = np.unique(L, return_counts=True)
            gz = None
            anc = None
            for arm, (inm, setting) in arms.items():
                if inm != iname:
                    continue
                if setting is None:
                    lut = None
                    groups = np.arange(1, len(labs) + 1)
                else:
                    if gz is None:
                        gz = np.load(OUT / "groups" / iname / s / "groups.npz")
                        anc = json.loads((OUT / "groups" / iname / s / "anchor.json").read_text())
                        if not np.array_equal(gz["labels"], labs):
                            raise SystemExit(f"{iname}/{s}: labels differ from the region map")
                    groups = gz[setting]
                    lut = np.zeros(int(labs.max()) + 1, np.int64)
                    lut[labs] = groups
                for r, a, b in zip(rows, hA, hB):
                    r["same"][arm] = mode_label(*a, lut) == mode_label(*b, lut)
                sz = np.bincount(groups)[1:]
                st[s][arm] = dict(n_regions=int(len(labs)), n_groups=int(len(sz)), singleton_regions=int((sz == 1).sum()),
                                  multi_sizes=sz[sz >= 2].tolist(), median_region_size=float(np.median(area)),
                                  anchor=(anc[setting] if setting is not None and anc is not None else None))
            if gz is not None:
                gz.close()
        by[s] = rows
    return by, st


def readouts(by, st, arms, ref, stems):
    """Shares and paired deltas against arm `ref` on image set `stems`."""
    idx = np.random.default_rng(0).integers(0, len(stems), (2000, len(stems)))
    val = lambda r, k: (not r["same"][k]) if SENSE[r["kind"]] == "sep" else r["same"][k]
    cnt = lambda f: np.array([sum(f(r) for r in by[s]) for s in stems], float)
    den = {kd: cnt(lambda r, kd=kd: r["kind"] == kd) for kd in SENSE}
    den["mb"] = den["m"] + den["b"]
    base = {kd: cnt(lambda r, kd=kd: r["kind"] == kd and val(r, ref)) for kd in SENSE}
    base["mb"] = base["m"] + base["b"]
    out = {}
    for k in arms:
        e = {}
        num = {kd: cnt(lambda r, kd=kd: r["kind"] == kd and val(r, k)) for kd in SENSE}
        num["mb"] = num["m"] + num["b"]
        for kd in list(SENSE) + ["mb"]:
            e[kd] = dict(RSE.share_ci(num[kd], den[kd], idx), delta=RSE.diff_ci(num[kd] - base[kd], den[kd], idx))

        def comb(a, b):
            v = (num[a] - base[a]).sum() / den[a].sum() + (num[b] - base[b]).sum() / den[b].sum()
            bs = (num[a] - base[a])[idx].sum(1) / den[a][idx].sum(1) + (num[b] - base[b])[idx].sum(1) / den[b][idx].sum(1)
            return dict(v=float(v), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
        e["net"] = comb("m", "i")                       # Δ m separated + Δ i together
        e["score"] = comb("d_same", "mb")               # Δ same-material together + Δ (m + b) separated
        S = [st[s][k] for s in stems]
        nreg = sum(x["n_regions"] for x in S)
        multi = [v for x in S for v in x["multi_sizes"]]
        e["over"] = dict(median_regions=float(np.median([x["n_regions"] for x in S])), median_region_size=float(np.median([x["median_region_size"] for x in S])),
                         median_groups=float(np.median([x["n_groups"] for x in S])), singleton_share=float(sum(x["singleton_regions"] for x in S) / nreg),
                         median_group_size=float(np.median(multi)) if multi else 1.0, n_multi_groups=len(multi))
        if S[0]["anchor"] is not None:
            mv = [x["anchor"]["moved"] for x in S]
            e["anchor"] = dict(median_moved=float(np.median(mv)), mean_moved=float(np.mean(mv)), total_moved=int(sum(mv)),
                               share_of_regions=float(sum(mv) / nreg))
        out[k] = e
    return out


def fmt(e):
    return RSE.pc(e)


def fd(e):
    return RSE.pc(e, True)


def row_md(k, x):
    o = x["over"]
    anc = f" | {x['anchor']['median_moved']:.0f} / {x['anchor']['total_moved']}" if "anchor" in x else " | —"
    return (f"| {k} | {fmt(x['m'])} ({fd(x['m']['delta'])}) | {fmt(x['b'])} ({fd(x['b']['delta'])}) | {fmt(x['mb'])} ({fd(x['mb']['delta'])}) | "
            f"{fmt(x['i'])} ({fd(x['i']['delta'])}) | {fmt(x['s_lit'])} ({fd(x['s_lit']['delta'])}) | {fmt(x['s_shadow'])} ({fd(x['s_shadow']['delta'])}) | "
            f"{fmt(x['d_same'])} ({fd(x['d_same']['delta'])}) | {fd(x['net'])} | {fd(x['score'])} | {o['median_regions']:.0f} | {o['median_groups']:.0f} | "
            f"{100 * o['singleton_share']:.1f} | {o['median_group_size']:.0f}{anc} |")


HEAD = ["| arm | m sep (Δ) | b sep (Δ) | m+b sep (Δ) | i tog (Δ) | lit-lit (Δ) | dark-dark (Δ) | same-material (Δ) | net (Δm sep + Δi tog) | "
        "score (Δ same-mat + Δ m+b sep) | regions / img | groups / img | singleton share % | median group size | anchor moved / img (median / total) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]


def spot_rows(by, show):
    out = []
    for s, ids in RSE.SPOT.items():
        for i in ids:
            r = next((r for r in by[s] if r["id"] == i), None)
            if r:
                out.append(dict(image=s, id=i, kind=r["kind"], **{k: r["same"][k] for k in show}))
    g = {}
    for grp in ("upper rail line", "wall cast shadow"):
        for ty in ("i", "m"):
            R = [r for r in by["taiwei_cui_084"] if r["kind"] == ty and RSE.group_of(r["mx"], r["my"]) == grp]
            g[f"{grp} / {ty}"] = dict(n=len(R), **{k: float(np.mean([r["same"][k] for r in R])) for k in show})
    return out, g


def spot_md(sp, g, show):
    L = ["| item | " + " | ".join(show) + " |", "|---|" + "---|" * len(show)]
    L += [f"| 084 {k} (n {e['n']}) | " + " | ".join(f"{e[a]:.2f}" for a in show) + " |" for k, e in g.items()]
    L += [f"| {r['image'][-3:]} {r['id']} {r['kind']} | " + " | ".join("same" if r[a] else "split" for a in show) + " |" for r in sp]
    return L


# ---- Part A
def evalA():
    arms = {"candidate": ("candidate", None)}
    for arm in merge_arms(False):
        arms[arm] = (f"merge_{arm}", None)
    by, st = collect(arms)
    J = RS.jobs()
    S = scopes_of(J)
    res = dict(scopes={sc: readouts(by, st, arms, "candidate", stems) for sc, stems in S.items()})
    cand = merge_arms(False)
    key = lambda a: (-res["scopes"]["train"][a]["net"]["v"], abs(float(a.rsplit("_x", 1)[1]) - 1), list(MERGE_PARAMS).index(a.rsplit("_x", 1)[0]))
    best = sorted(cand, key=key)[0]
    d = res["scopes"]["val_without_084"][best]["net"]
    res["best"] = dict(arm=best, holds=bool(d["v"] > 0 and d["ci"][0] > 0))
    sp, g = spot_rows(by, list(arms))
    res["spot"], res["g084"] = sp, g
    (OUT / "A").mkdir(parents=True, exist_ok=True)
    (OUT / "A" / "results.json").write_text(json.dumps(res, indent=1, default=float))
    L = ["Part A: merge parameters (GAEC, configuration 3) on the region candidate; shares %, Δ pp against the candidate at "
         "the default merge (β 4.0, γ 0.5, lo 2.0). No linking (groups = regions). Decision scope: val without 084.", ""]
    for sc in S:
        L += [f"## {sc}", ""] + HEAD + [row_md(k, res["scopes"][sc][k]) for k in arms] + [""]
    L += [f"Best by train net: **{best}** (holds on val without 084: {res['best']['holds']}).", "", "## Spot checks (same region)", ""]
    L += spot_md(sp, g, list(arms))
    (OUT / "A" / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[-40:]))


# ---- Part B
def evalB():
    T1 = tier1()
    arms = {"candidate": ("candidate", None)} | {k: ("candidate", k) for k in T1}
    by, st = collect(arms)
    J = RS.jobs()
    S = scopes_of(J)
    res = dict(scopes={sc: readouts(by, st, arms, "candidate", stems) for sc, stems in S.items()})
    tr = res["scopes"]["train"]
    order = sorted(T1, key=lambda k: (-tr[k]["score"]["v"], T1.index(k)))
    top3 = order[:3]
    hold = lambda k: bool(res["scopes"]["val_without_084"][k]["score"]["v"] > 0 and res["scopes"]["val_without_084"][k]["score"]["ci"][0] > 0)
    res["top3"] = [dict(id=k, holds=hold(k)) for k in top3]
    # tier 2 (information): only the top tier-1 setting's twin is read, after the choice
    alpha = CR.alpha()
    t2 = tier2(top3[0])
    by2, st2 = collect({"candidate": ("candidate", None), t2: ("candidate", t2)})
    for s in by:
        for r, r2 in zip(by[s], by2[s]):
            if r["id"] != r2["id"] or r["same"]["candidate"] != r2["same"]["candidate"]:
                raise SystemExit("tier-2 rows do not align")
            r["same"][t2] = r2["same"][t2]
        st[s][t2] = st2[s][t2]
    for sc, stems in S.items():
        res["scopes"][sc] |= readouts(by, st, {t2: 0}, "candidate", stems)
    res["tier2"] = dict(tier1=top3[0], tier2=t2, available=True)
    if True:
        tb = {}
        bounds = [0.0] + [t for t, _ in TERC]
        for sc in ("train", "val_without_084", "val", "all80"):
            for i, (_, tn) in enumerate(TERC):
                stems = [s for s in S[sc] if bounds[i] <= alpha[s] < bounds[i + 1]]
                if not stems:
                    continue
                ro = readouts(by, st, {"candidate": 0, top3[0]: 0, t2: 0}, "candidate", stems)
                fl = lambda k: sum(r["kind"] in ("m", "b") and not r["same"]["candidate"] and r["same"][k] for s in stems for r in by[s])
                nmb = sum(r["kind"] in ("m", "b") for s in stems for r in by[s])
                tb[f"{sc} | {tn}"] = dict(n_images=len(stems), n_mb=nmb, false_links_t1=fl(top3[0]), false_links_t2=fl(t2),
                                          t1={kd: ro[top3[0]][kd]["delta"] for kd in ("mb", "i", "d_same", "s_lit", "s_shadow")},
                                          t2={kd: ro[t2][kd]["delta"] for kd in ("mb", "i", "d_same", "s_lit", "s_shadow")})
        res["tier2"]["by_tercile"] = tb
    # spot checks and the most-linked pairs
    show = ["candidate"] + top3
    sp, g = spot_rows(by, show)
    res["spot"], res["g084"] = sp, g
    allst = S["all80"]
    nlink = lambda r: sum(r["same"][k] for k in T1)
    fm = sorted([r for s in allst for r in by[s] if r["kind"] == "m" and not r["same"]["candidate"] and nlink(r) > 0], key=lambda r: -nlink(r))[:5]
    fs = sorted([r for s in allst for r in by[s] if r["kind"] == "d_same" and not r["same"]["candidate"] and r["same"][top3[0]]], key=lambda r: -nlink(r))[:5]
    res["five_m"] = [dict(image=r["image"], id=r["id"], n_settings=nlink(r), **{k: r["same"][k] for k in show}) for r in fm]
    res["five_same"] = [dict(image=r["image"], id=r["id"], n_settings=nlink(r), **{k: r["same"][k] for k in show}) for r in fs]
    res["crops"] = crops(fm + fs, top3[0])
    (OUT / "B").mkdir(parents=True, exist_ok=True)
    (OUT / "B" / "results.json").write_text(json.dumps(res, indent=1, default=float))
    tablesB(res, list(S), T1, top3, show)


def tablesB(res, scopes, T1, top3, show):
    L = ["Part B: tier-1 linking on the region candidate; shares %, Δ pp against the candidate without linking. "
         "Score = Δ same-material together + Δ (m + b) separated (the registered choice rule). Decision scope: val without 084.", ""]
    for sc in scopes:
        ks = ["candidate"] + T1 + [k for k in res["scopes"][sc] if k not in T1 and k != "candidate"]
        L += [f"## {sc}", ""] + HEAD + [row_md(k, res["scopes"][sc][k]) for k in ks] + [""]
    L += ["## Top three by train score", "", "| setting | train score | val − 084 score | holds | val score | train net | val − 084 net |", "|---|---|---|---|---|---|---|"]
    for t in res["top3"]:
        k = t["id"]
        g = lambda sc, f: fd(res["scopes"][sc][k][f])
        L.append(f"| {k} | {g('train', 'score')} | {g('val_without_084', 'score')} | {t['holds']} | {g('val', 'score')} | {g('train', 'net')} | {g('val_without_084', 'net')} |")
    t2 = res["tier2"]
    L += ["", f"## Tier 2 (no brightness condition) at {t2['tier1']} → {t2['tier2']}, by α tercile", "",
          "| scope / tercile | images | m+b pairs | false links t1 / t2 | Δ m+b sep t1 / t2 | Δ i tog t1 / t2 | Δ same-mat t1 / t2 | Δ lit-lit t1 / t2 | Δ dark-dark t1 / t2 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, e in t2.get("by_tercile", {}).items():
        c = lambda kd: f"{fd(e['t1'][kd])} / {fd(e['t2'][kd])}"
        L.append(f"| {k} | {e['n_images']} | {e['n_mb']} | {e['false_links_t1']} / {e['false_links_t2']} | {c('mb')} | {c('i')} | {c('d_same')} | {c('s_lit')} | {c('s_shadow')} |")
    L += ["", "## Spot checks (same group)", ""] + spot_md(res["spot"], res["g084"], show)
    L += ["", "| five m most often falsely linked (of 48) | n | " + " | ".join(show) + " |", "|---|---|" + "---|" * len(show)]
    L += [f"| {r['image']} {r['id']} | {r['n_settings']} | " + " | ".join("same" if r[k] else "split" for k in show) + " |" for r in res["five_m"]]
    L += ["", "| five same-material newly linked by the top setting (n of 48) | n | " + " | ".join(show) + " |", "|---|---|" + "---|" * len(show)]
    L += [f"| {r['image']} {r['id']} | {r['n_settings']} | " + " | ".join("same" if r[k] else "split" for k in show) + " |" for r in res["five_same"]]
    L += ["", "Crops: " + ", ".join(res["crops"])]
    (OUT / "B" / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[-45:]))


def crops(rows, top, dest=None, iname="candidate"):
    import cv2
    from edge_pipeline import material_linking as ML
    I = inputs()
    d = dest if dest is not None else OUT / "B" / "crops"
    d.mkdir(parents=True, exist_ok=True)
    pal = np.random.default_rng(1).integers(40, 255, (1 << 16, 3)).astype(np.uint8)
    paths = []
    for r in rows:
        s = r["image"]
        L = load_L(I[iname](s))
        gz = np.load(OUT / "groups" / iname / s / "groups.npz")
        G = ML.group_map(L, ML.Descriptors(labels=gz["labels"], **{k: None for k in ("area", "n_int", "med_l", "chi", "b", "sigma", "hist", "anchor")}), gz[top])
        img = ML.load_rgb(image_paths(s)[0]).astype(np.float64)
        disp = np.clip(img / max(np.percentile(img, 99), 1.0), 0, 1) ** (1 / 2.2)
        disp = cv2.cvtColor((disp * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        H, W = L.shape
        cx, cy = int((r["ax"] + r["bx"]) / 2), int((r["ay"] + r["by"]) / 2)
        y0, x0 = min(max(cy - 80, 0), H - 160), min(max(cx - 80, 0), W - 160)
        tiles = []
        for name, arr in (("image", None), ("regions", L), (f"groups {top}", G)):
            t = disp[y0:y0 + 160, x0:x0 + 160].copy() if arr is None else pal[arr[y0:y0 + 160, x0:x0 + 160] % (1 << 16)][..., ::-1].copy()
            for (px, py) in ((r["ax"], r["ay"]), (r["bx"], r["by"])):
                cv2.rectangle(t, (int(px) - x0 - 3, int(py) - y0 - 3), (int(px) - x0 + 3, int(py) - y0 + 3), (0, 0, 0), -1)
            t = cv2.resize(t, (320, 320), interpolation=cv2.INTER_NEAREST)
            cv2.putText(t, name, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(t)
        gA, gB = G[int(r["ay"]), int(r["ax"])], G[int(r["by"]), int(r["bx"])]
        full = (disp * 0.35).astype(np.uint8)
        full[G == gA] = (0, 0, 255)
        full[G == gB] = (255, 0, 0) if gB != gA else (255, 0, 255)
        cv2.rectangle(full, (x0, y0), (x0 + 160, y0 + 160), (255, 255, 255), 2)
        full = cv2.resize(full, (int(320 * W / H), 320), interpolation=cv2.INTER_AREA)
        cv2.putText(full, "A's group red, B's blue (same: magenta)", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2, cv2.LINE_AA)
        sep = np.full((320, 6, 3), 255, np.uint8)
        out = np.concatenate([tiles[0], sep, tiles[1], sep, tiles[2], sep, full], 1)
        p = d / f"{s}_{r['id'].replace('=', '')}_{r['kind']}.png"
        cv2.imwrite(str(p), out)
        paths.append(str(p.relative_to(SRC.OUT.parent.parent)))
    return paths


# ---- Part C
def evalC():
    rb = json.loads((OUT / "B" / "results.json").read_text())
    ra = json.loads((OUT / "A" / "results.json").read_text())
    top3 = [t["id"] for t in rb["top3"]]
    ins = ["candidate", "frozen", "cone1.5", "cone2.0", "folds_all_t0.5", "folds_concave_t0.5", f"merge_{ra['best']['arm']}"]
    arms = {}
    for i in ins:
        arms[f"{i} | none"] = (i, None)
        for k in top3:
            arms[f"{i} | {k}"] = (i, k)
    by, st = collect(arms)
    S = scopes_of(RS.jobs())
    res = dict(inputs=ins, top3=top3, scopes={sc: readouts(by, st, arms, "candidate | none", stems) for sc, stems in S.items()})
    show = [f"{i} | {top3[0]}" for i in ins]
    sp, g = spot_rows(by, ["candidate | none"] + show)
    res["spot"], res["g084"] = sp, g
    (OUT / "C").mkdir(parents=True, exist_ok=True)
    (OUT / "C" / "results.json").write_text(json.dumps(res, indent=1, default=float))
    L = ["Part C: linking (Part B's top three) on other region inputs; shares %, Δ pp against the region candidate without "
         "linking. Decision scope: val without 084.", ""]
    for sc in S:
        L += [f"## {sc}", ""] + HEAD + [row_md(k, res["scopes"][sc][k]) for k in arms] + [""]
    L += ["## Spot checks (same group, top setting)", ""] + spot_md(sp, g, ["candidate | none"] + show)
    (OUT / "C" / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:30]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("merge_time1", "merge_build", "merge_parity", "link", "manifest", "evalA", "evalB", "evalC"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--stem", default="taiwei_cui_075")
    ap.add_argument("--inputs", nargs="*", default=["candidate"])
    ap.add_argument("--settings", nargs="*", default=["tier1"])
    ap.add_argument("--tag", default="B")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "merge_time1":
        merge_time1(a.stem)
    elif a.cmd == "merge_build":
        merge_build(a.workers)
    elif a.cmd == "merge_parity":
        merge_parity()
    elif a.cmd == "link":
        st = tier1() if a.settings == ["tier1"] else a.settings
        link(a.inputs, st, a.workers, a.tag)
    elif a.cmd == "manifest":
        manifest(a.tag)
    else:
        globals()[a.cmd]()


if __name__ == "__main__":
    main()
