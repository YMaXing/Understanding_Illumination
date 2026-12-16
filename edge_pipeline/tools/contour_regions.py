#!/usr/bin/env python3
"""Ceiling contour integration, regions (METRICS.md "Ceiling contour integration: contour voting, stripe filling and
regions", items 5b, 6 and 7). Metrics env, at most 4 workers:

    edge_pipeline/run.sh tools/contour_regions.py time1 [--stem S]   # one C-into-occlusion rebuild, timed; estimate
    edge_pipeline/run.sh tools/contour_regions.py build              # <sid>__Conly rebuilds for the top three
    edge_pipeline/run.sh tools/contour_regions.py maps               # label-free: carving, linking (cannot-link off / on), parity, manifest
    edge_pipeline/run.sh tools/contour_regions.py eval               # readouts, the gate
    edge_pipeline/run.sh tools/contour_regions.py crops              # spot-check panels
    edge_pipeline/run.sh tools/contour_regions.py bundles            # only if the gate passed

Base = the region candidate (alpha rule + depth_edges_bound_regions; the combined-region arm's work folders and depth-on
configs). C (a top-three setting's voted mask, from illumination_edge/outputs/ceiling_contour/masks, manifest-pinned) is
OR-ed into the occlusion mask pipeline.region_inputs hands the builder, in this process only (ceiling v2's mechanism).
Stripe regions (illumination_edge/outputs/ceiling_contour/stripes) are carved out afterwards. Linking: branch A's tier-2
winner (material_linking v1.0), cannot-link off (the winner unchanged) or on.
"""

import argparse
import hashlib
import json
import multiprocessing
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import combined_region as CR
import region_linking as RL
import region_sweep as RS
import region_sweep_eval as RSE
from edge_pipeline import sources as SRC

sys.path.insert(0, str(RS.CODEBASE))
from edges import contour_vote as CV  # noqa: E402

OUT = SRC.OUT / "ceiling_contour_regions"
CC = RS.IE / "outputs" / "ceiling_contour"
LINK_A = SRC.OUT / "region_linking2" / "branchA"
WIN = "c0.06_bnone_tnone_ave_a200"
WORKERS = 4
AS = (50, 200)
CL_BIG = 1000.0


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def top3():
    return json.loads((CC / "stage1.json").read_text())["top3"]


def cand_path(s):
    a = CR.alpha()
    return CR.ROOT0(1.5 if a[s] < CR.AC else 3.43) / s / "bundle_depth_default" / f"{s}.npz"


def check_manifest(name, sub):
    man = CC / name
    for line in man.read_text().splitlines():
        h, p = line.split("  ")
        if sha(CC / p[2:]) != h:
            raise SystemExit(f"{p}: differs from its manifest")
    return sha(man)


# ---------------------------------------------------------------- rebuilds (C into occlusion)
def build_one(job):
    import cv2
    cv2.setNumThreads(1)
    setname, stem, sids = job
    import e2e_optimum as EO
    from edge_pipeline import pipeline as PL
    a = CR.alpha()
    W = CR.ROOT0(1.5 if a[stem] < CR.AC else 3.43) / stem
    P = EO.paths(W, stem, "cfg3")
    cfgp = W / "cfg_depth_default.yaml"
    if "depth_edges_bound_regions: true" not in cfgp.read_text():
        raise SystemExit(f"{cfgp}: not a depth-on config")
    orig = PL.region_inputs
    T = {}
    for sid in sids:
        Cm = np.load(CC / "masks" / sid / f"{stem}.npz")["C"].astype(bool)

        def ri(setname_, stem_, ev, g, prm, _C=Cm):
            im, mat, occ, sky = orig(setname_, stem_, ev, g, prm)
            if _C.shape != occ.shape:
                raise SystemExit(f"{stem_}: mask {_C.shape} != occlusion mask {occ.shape}")
            return im, mat, occ | _C, sky
        PL.region_inputs = ri
        t0 = time.time()
        EO.build(P, stem, setname, cfgp, OUT / f"{sid}__Conly" / stem, EO.CREATED_C3)
        T[sid] = time.time() - t0
    PL.region_inputs = orig
    return stem, T


def time1(stem):
    RS.links()
    check_manifest("masks_sha256.txt", "masks")
    n = next(n for n, s in RS.jobs() if s == stem)
    t0 = time.time()
    _, T = build_one((n, stem, top3()[:1]))
    tb = list(T.values())[0]
    t1 = time.time()
    maps_one(stem, only_time=True)
    tm = time.time() - t1
    est = (3 * tb + tm) * 80 / WORKERS / 60
    out = dict(stem=stem, rebuild_s=tb, maps_and_linking_s=tm, estimate_min=est, workers=WORKERS, over_2h=est > 120)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "time1.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), f"wall {time.time() - t0:.0f} s")


def build():
    RS.links()
    msha = check_manifest("masks_sha256.txt", "masks")
    t0 = time.time()
    with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(build_one, [(n, s, top3()) for n, s in RS.jobs()]))
    (OUT / "timing_build.json").write_text(json.dumps(dict(wall_s=time.time() - t0, workers=WORKERS, masks_manifest=msha, per_image=res), indent=1))
    print(f"built {len(top3())} arms on {len(res)} images in {(time.time() - t0) / 60:.1f} min")


# ---------------------------------------------------------------- maps and linking (label-free)
def load_L(p):
    with np.load(p) as z:
        return z["group_ids"].astype(np.int64)


def link_cl(ML, D, stripe_labels, cannot):
    """The winner (dchi 0.06, no b / texture term, average, A_min 200); cannot: stripe / non-stripe pairs at CL_BIG."""
    p = RL.parse(WIN)
    if not cannot:
        return ML.link(D, p["dchi"], p["db"], p["dt"], p["method"], p["a_min"])
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    el = ML.eligible(D, p["a_min"])
    R = len(D.labels)
    raw = np.arange(R) + 1_000_000
    idx = np.flatnonzero(el)
    if len(idx) >= 2:
        M = ML.normalised(ML.pair_terms(D, el), p["dchi"], p["db"], p["dt"])
        s = np.isin(D.labels[idx], stripe_labels)
        M[s[:, None] != s[None, :]] = CL_BIG
        np.fill_diagonal(M, 0.0)
        Z = linkage(squareform(M, checks=False), method=p["method"])
        raw[idx] = fcluster(Z, t=1.0, criterion="distance")
    first = {}
    for r in range(R):
        first.setdefault(int(raw[r]), len(first) + 1)
    return np.array([first[int(x)] for x in raw], np.int64)


def map_arms(sids):
    A = ["candidate"]
    for sid in sids:
        A += [f"{sid}__Conly"] + [f"{sid}__As{a}" for a in AS] + [f"{sid}__Sonly_As{a}" for a in AS]
    return A


def linked_arms(sids):
    """(arm name, map name, cannot-link)."""
    out = [("candidate+link", "candidate", False)]
    for sid in sids:
        out.append((f"{sid}__Conly+link", f"{sid}__Conly", False))
        for a in AS:
            for m in (f"{sid}__As{a}", f"{sid}__Sonly_As{a}"):
                out += [(f"{m}+link_cl0", m, False), (f"{m}+link_cl1", m, True)]
    return out


def maps_one(stem, only_time=False):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import material_linking as ML
    sids = top3()[:1] if only_time else top3()
    t0 = time.time()
    cand = load_L(cand_path(stem))
    with np.load(CC / "stripes" / f"{stem}.npz") as z:
        slab = {k: z[k] for k in z.files}
    maps, stripes = {"candidate": cand}, {"candidate": np.zeros(0, np.int64)}
    for sid in sids:
        cp = OUT / f"{sid}__Conly" / stem / f"{stem}.npz"
        Lc = load_L(cp) if cp.exists() else cand
        maps[f"{sid}__Conly"], stripes[f"{sid}__Conly"] = Lc, np.zeros(0, np.int64)
        for a in AS:
            sl = slab[f"{sid}__As{a}"]
            maps[f"{sid}__As{a}"], stripes[f"{sid}__As{a}"] = CV.carve(Lc, sl)
            maps[f"{sid}__Sonly_As{a}"], stripes[f"{sid}__Sonly_As{a}"] = CV.carve(cand, sl)
    ip, sp = RL.image_paths(stem)
    img = ML.load_rgb(ip)
    F = ML.pixel_fields(img, ML.load_isd(sp, img.shape))
    G, chk = {}, {}
    descr = {}
    for arm, m, cannot in linked_arms(sids):
        if m not in descr:
            descr[m] = ML.describe(maps[m], F)
        G[arm] = link_cl(ML, descr[m], stripes[m], cannot)
    if only_time:
        return
    with np.load(LINK_A / "groups" / "map" / stem / "groups.npz") as gz:
        chk["parity_labels"] = bool(np.array_equal(gz["labels"], descr["candidate"].labels))
        chk["parity_groups"] = bool(np.array_equal(gz[WIN], G["candidate+link"]))
    p = OUT / "maps" / f"{stem}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = {f"map/{k}": v.astype(np.int32) for k, v in maps.items()}
    arr |= {f"stripes/{k}": v for k, v in stripes.items()}
    arr |= {f"labels/{m}": descr[m].labels for m in descr}
    arr |= {f"groups/{k}": v for k, v in G.items()}
    np.savez_compressed(p, **arr)
    return stem, dict(checks=chk, t_s=time.time() - t0,
                      n_regions={k: int(len(np.unique(v))) for k, v in maps.items()}, n_stripes={k: int(len(v)) for k, v in stripes.items()},
                      n_groups={k: int(v.max()) for k, v in G.items()})


def maps():
    check_manifest("stripes_sha256.txt", "stripes")
    J = [s for _, s in RS.jobs()]
    t0 = time.time()
    with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(maps_one, J))
    bad = [s for s, v in res.items() if not all(v["checks"].values())]
    (OUT / "maps_stats.json").write_text(json.dumps(dict(wall_s=time.time() - t0, parity_failed=bad, per_image=res), indent=1))
    if bad:
        raise SystemExit(f"PARITY FAILED (candidate + linking vs branch A's stored winner groups): {bad[:10]}")
    man = OUT / "maps_sha256.txt"
    files = [OUT / "maps" / f"{s}.npz" for s in sorted(J)] + sorted((OUT).glob("*__Conly/*/*.npz"))
    man.write_text("".join(f"{sha(f)}  ./{f.relative_to(OUT)}\n" for f in files))
    print(f"maps + linking {(time.time() - t0) / 60:.1f} min; parity passed on {len(J)}; manifest {sha(man)}")


# ---------------------------------------------------------------- readouts (labelled)
def group_map(z, arm, mname):
    L = z[f"map/{mname}"].astype(np.int64)
    if "+link" not in arm:
        return L
    labs = z[f"labels/{mname}"]
    lut = np.zeros(int(labs.max()) + 1, np.int64)
    lut[labs] = z[f"groups/{arm}"]
    return lut[L]


def all_arms(sids):
    return [(a, a) for a in map_arms(sids)] + [(a, m) for a, m, _ in linked_arms(sids)]


def collect(sids):
    by, st = {}, {}
    for _, s in RS.jobs():
        P = RL.pairs_of(s)
        rows = [dict(image=s, id=p["id"], kind=RSE.kind(p), mx=(p["A"]["x"] + p["B"]["x"]) / 2, my=(p["A"]["y"] + p["B"]["y"]) / 2,
                     ax=p["A"]["x"], ay=p["A"]["y"], bx=p["B"]["x"], by=p["B"]["y"], same={}) for p in P]
        st[s] = {}
        with np.load(OUT / "maps" / f"{s}.npz") as z:
            for arm, m in all_arms(sids):
                G = group_map(z, arm, m)
                L = z[f"map/{m}"]
                for r, p in zip(rows, P):
                    r["same"][arm] = RSE.patch_label(G, p["A"]["x"], p["A"]["y"], p["A"]["r"]) == RSE.patch_label(G, p["B"]["x"], p["B"]["y"], p["B"]["r"])
                labs, area = np.unique(L, return_counts=True)
                if "+link" in arm:
                    g = z[f"groups/{arm}"]
                    sz = np.bincount(g)[1:]
                else:
                    sz = np.ones(len(labs), np.int64)
                st[s][arm] = dict(n_regions=int(len(labs)), n_groups=int(len(sz)), singleton_regions=int((sz == 1).sum()),
                                  multi_sizes=sz[sz >= 2].tolist(), median_region_size=float(np.median(area)), anchor=None,
                                  n_stripes=int(len(z[f"stripes/{m}"])))
        by[s] = rows
    return by, st


def scopes():
    S = RL.scopes_of(RS.jobs())
    gl = {r["stem"]: bool(r["glossy_pool"]) for r in json.loads((RS.CODEBASE / "metrics" / "splits" / "split100.json").read_text())["images"]}
    S["glossy"] = [s for s in S["all80"] if gl[s]]
    S["not_glossy"] = [s for s in S["all80"] if not gl[s]]
    return {k: S[k] for k in ("train", "val_without_084", "val", "the42", "the38", "glossy", "not_glossy")}


def registered(sids):
    return [f"{sid}__As{a}+link_cl{c}" for sid in sids for a in AS for c in (0, 1)]


def evaluate():
    sids = top3()
    msha = sha(OUT / "maps_sha256.txt")
    for line in (OUT / "maps_sha256.txt").read_text().splitlines():
        h, p = line.split("  ")
        if sha(OUT / p[2:]) != h:
            raise SystemExit(f"{p}: differs from the manifest")
    by, st = collect(sids)
    arms = [a for a, _ in all_arms(sids)]
    S = scopes()
    res = dict(top3=sids, arms=arms, maps_manifest=msha, scopes={})
    for sc, stems in S.items():
        r0 = RL.readouts(by, st, arms, "candidate", stems)
        r1 = RL.readouts(by, st, arms, "candidate+link", stems)
        e = {}
        for k in arms:
            x = r0[k]
            x["net_vs_candidate"] = x.pop("net")
            x["score_vs_candidate"] = x.pop("score")
            x["net_vs_candidate_link"] = r1[k]["net"]
            x["score_vs_candidate_link"] = r1[k]["score"]
            x["median_stripes"] = float(np.median([st[s][k]["n_stripes"] for s in stems]))
            ref = "net_vs_candidate_link" if "+link" in k else "net_vs_candidate"
            x["holds"] = bool(x[ref]["v"] > 0 and x[ref]["ci"][0] > 0)
            e[k] = x
        res["scopes"][sc] = e
    # parity of the readouts: candidate + linking against branch A's stored results (train)
    A = json.loads((LINK_A / "results.json").read_text())["scopes"]["train"][WIN]
    mine = res["scopes"]["train"]["candidate+link"]
    res["parity_readouts"] = dict(net=[mine["net_vs_candidate"]["v"], A["net"]["v"]], score=[mine["score_vs_candidate"]["v"], A["score"]["v"]],
                                  passed=bool(abs(mine["net_vs_candidate"]["v"] - A["net"]["v"]) < 1e-12 and abs(mine["score_vs_candidate"]["v"] - A["score"]["v"]) < 1e-12))
    tr, vv = res["scopes"]["train"], res["scopes"]["val_without_084"]
    reg = registered(sids)
    best = sorted(reg, key=lambda k: (-tr[k]["net_vs_candidate_link"]["v"], reg.index(k)))[0]
    res["region_route"] = dict(id=best, train=tr[best]["net_vs_candidate_link"], val_without_084=vv[best]["net_vs_candidate_link"],
                               val=res["scopes"]["val"][best]["net_vs_candidate_link"], passes=vv[best]["holds"])
    sp, g = RL.spot_rows(by, ["candidate", "candidate+link"] + [f"{sids[0]}__Conly", f"{sids[0]}__As200", f"{sids[0]}__As200+link_cl0",
                                                                  f"{sids[0]}__As200+link_cl1", f"{sids[0]}__As50", f"{sids[0]}__As50+link_cl1", best])
    res["spot"], res["g084"] = sp, g
    res["spot_all"] = {f"{r['image']} {r['id']}": dict(kind=r["kind"], **{k: bool(r["same"][k]) for k in arms})
                       for s, ids in SPOTS.items() for r in by[s] if r["id"] in ids}
    res["wall084"] = {k: dict(n=n, same=float(np.mean(v))) for k, (n, v) in wall084(by, arms).items()}
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("parity:", res["parity_readouts"])
    print("region route:", json.dumps(res["region_route"]))
    tables(res)


SPOTS = {"taiwei_cui_075": ["t=1794166422173", "t=1794166444532", "t=1794171635191", "t=1794171617879"], "taiwei_cui_070": ["t=1794165897383"]}


def wall084(by, arms):
    R = [r for r in by["taiwei_cui_084"] if r["kind"] == "i" and RSE.group_of(r["mx"], r["my"]) == "wall cast shadow"]
    return {k: (len(R), [r["same"][k] for r in R]) for k in arms}


def tables(res):
    pc = RSE.pc
    f = lambda e: f"{100 * e['v']:+.1f} [{100 * e['ci'][0]:+.1f}, {100 * e['ci'][1]:+.1f}]"
    L = ["# Ceiling contour regions (shares %, nets pp). Decision scope: val without 084. Net = Δ m separated + Δ i together.", "",
         f"Top three contour settings: {', '.join(res['top3'])}. Parity of candidate + linking with branch A: {res['parity_readouts']['passed']}.", "",
         f"**Region route:** {res['region_route']['id']}: train {f(res['region_route']['train'])}, val − 084 {f(res['region_route']['val_without_084'])} "
         f"(val {f(res['region_route']['val'])}); passes: **{res['region_route']['passes']}**.", ""]
    for sc, e in res["scopes"].items():
        L += [f"## {sc}", "", "| arm | m sep | b sep | i tog | lit-lit | dark-dark | same-material | regions / img | groups / img | stripes / img | "
              "net vs candidate | net vs candidate + link | score vs candidate | holds |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in res["arms"]:
            x = e[k]
            L.append(f"| {k} | {pc(x['m'])} | {pc(x['b'])} | {pc(x['i'])} | {pc(x['s_lit'])} | {pc(x['s_shadow'])} | {pc(x['d_same'])} | "
                     f"{x['over']['median_regions']:.0f} | {x['over']['median_groups']:.0f} | {x['median_stripes']:.0f} | {f(x['net_vs_candidate'])} | "
                     f"{f(x['net_vs_candidate_link'])} | {f(x['score_vs_candidate'])} | {x['holds']} |")
        L.append("")
    L += ["## 084 wall cast shadow i (same-region share)", ""] + [f"- {k}: {v['same']:.2f} (n {v['n']})" for k, v in res["wall084"].items()]
    L += ["", "## Named pairs (same region / group)", ""]
    for nm, v in res["spot_all"].items():
        L.append(f"- {nm} ({v['kind']}): " + "; ".join(f"{k} {'same' if v[k] else 'split'}" for k in res["arms"]))
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:8]))


# ---------------------------------------------------------------- spot-check crops (label-free images; pairs drawn)
def colour(lab):
    rng = np.random.default_rng(1)
    u, inv = np.unique(lab, return_inverse=True)
    pal = rng.integers(40, 230, (len(u), 3)).astype(np.uint8)
    return pal[inv].reshape(*lab.shape, 3)


def crops():
    import cv2
    sids = top3()
    R = json.loads((OUT / "results.json").read_text())
    best = R["region_route"]["id"]
    sid = best.split("__")[0]
    A_s = int(best.split("__As")[1].split("+")[0])
    by, _ = collect(sids)
    S1 = json.loads((CC / "stage1.json").read_text())
    names = S1["names"]
    M = np.load(CC / "pair_calls.npy")
    prow = [json.loads(l) for l in open(CC / "pair_rows.jsonl")]
    key = {(r["image"], r["id"]): i for i, r in enumerate(prow)}
    cols3 = [names.index(s) for s in sids]
    targets = [(s, i) for s, ids in SPOTS.items() for i in ids]
    targets += [(r["image"], r["id"]) for r in by["taiwei_cui_084"] if r["kind"] == "i" and RSE.group_of(r["mx"], r["my"]) == "wall cast shadow"]
    five = five_i(M, prow, cols3, names, sids)
    targets += [(x["image"], x["id"]) for x in five]
    dest = OUT / "crops"
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    cache = {}
    for s, i in targets:
        r = next(r for r in by[s] if r["id"] == i)
        if s not in cache:
            cache.clear()
            with np.load(CC / "dense" / f"{s}.npz") as z:
                dn = {k: z[k] for k in ("rows", "cols", "calls", "shape")}
            with np.load(CC / "contours" / f"{s}.npz") as z:
                V = np.unpackbits(z["votes"], axis=1, count=int(z["n"])).astype(bool)
                labs = {k[4:]: z[k] for k in z.files if k.startswith("lab_")}
            with np.load(CC / "stripes" / f"{s}.npz") as z:
                sl = z[f"{sid}__As{A_s}"]
            with np.load(OUT / "maps" / f"{s}.npz") as z:
                G = {k: group_map(z, k, m) for k, m in all_arms(sids) if k in ("candidate", "candidate+link", f"{sid}__As{A_s}",
                                                                                 f"{sid}__As{A_s}+link_cl0", f"{sid}__As{A_s}+link_cl1")}
            ip, _ = RL.image_paths(s)
            img = cv2.imread(str(ip), cv2.IMREAD_UNCHANGED).astype(np.float64)
            l = np.log(np.maximum(img, 1.0))
            lo, hi = np.percentile(l, 1), np.percentile(l, 99.5)
            rgb = (np.clip((l - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
            cache[s] = (dn, V, labs, sl, G, rgb)
        dn, V, labs, sl, G, rgb = cache[s]
        p = sparse(sid)
        lab = labs[f"w{p['omega']}_g{p['g']}"]
        ln = np.bincount(lab)
        H, W = rgb.shape[:2]
        cx, cy = int(round(r["mx"])), int(round(r["my"]))
        y0, x0 = max(0, min(cy - 80, H - 160)), max(0, min(cx - 80, W - 160))
        ys, xs = slice(y0, y0 + 160), slice(x0, x0 + 160)
        im = rgb.copy()
        tint = sl > 0
        im[tint] = (0.5 * im[tint] + 0.5 * np.array([255, 255, 0])).astype(np.uint8)
        long_ = ln[lab] >= p["L"]
        im[dn["rows"][long_], dn["cols"][long_]] = (150, 150, 150)
        vm = V[S1["names"].index(sid)] if sid in S1["names"] else V[0]
        im[dn["rows"][vm], dn["cols"][vm]] = (0, 0, 255)
        panels = [im[ys, xs]] + [colour(G[k])[ys, xs] for k in ("candidate", f"{sid}__As{A_s}", "candidate+link", f"{sid}__As{A_s}+link_cl0",
                                                                f"{sid}__As{A_s}+link_cl1")]
        titles = ["contours (grey >= L_c, blue material), stripes (yellow)", "candidate", f"arm {sid} As{A_s}", "candidate + link",
                  "arm + link, cannot-link off", "arm + link, cannot-link on"]
        tiles = []
        for pn, t in zip(panels, titles):
            pn = cv2.resize(np.ascontiguousarray(pn), (320, 320), interpolation=cv2.INTER_NEAREST)
            for e, c in (("a", (0, 255, 0)), ("b", (255, 0, 255))):
                px, py = (r["ax"], r["ay"]) if e == "a" else (r["bx"], r["by"])
                cv2.circle(pn, (int((px - x0) * 2), int((py - y0) * 2)), 6, c, 2)
            canvas = np.full((345, 320, 3), 255, np.uint8)
            canvas[25:] = pn
            cv2.putText(canvas, t[:52], (3, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
            tiles.append(canvas)
        row = np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:], 1)], 0)
        head = np.full((30, row.shape[1], 3), 255, np.uint8)
        ci = key.get((s, i))
        calls = "/".join("M" if (ci is not None and M[ci, c]) else "-" for c in cols3)
        same = "; ".join(f"{k.replace(sid + '__', '')}: {'same' if r['same'][k] else 'split'}" for k in G)
        cv2.putText(head, f"{s} {i} ({r['kind']}) contour calls top3 {calls} | {same}"[:150], (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        fn = dest / f"{s}_{i.replace('=', '')}_{r['kind']}.png"
        cv2.imwrite(str(fn), np.concatenate([head, row], 0)[..., ::-1])
        out.append(dict(image=s, id=i, kind=r["kind"], calls_top3=calls, same={k: bool(r["same"][k]) for k in G}, crop=str(fn)))
    (OUT / "crops.json").write_text(json.dumps(dict(setting=sid, A_s=A_s, five_i=five, crops=out), indent=1))
    print(f"{len(out)} crops in {dest}")


def sparse(sid):
    k, w, g, v, L = sid.split("_")
    return dict(ceil=k, omega=int(w[1:]), g=int(g[1:]), v=float(v[1:]), L=int(L[1:]))


def five_i(M, prow, cols3, names, sids):
    """The five i pairs most often called across the top three; ties: the contour's called share at the first setting
    (descending, from the stage-1 detail file), then annotation order."""
    det = json.loads((CC / "five_detail.json").read_text()) if (CC / "five_detail.json").exists() else {}
    cand = []
    for j, r in enumerate(prow):
        if r["type"] != "i":
            continue
        n = int(sum(M[j, c] for c in cols3))
        if n:
            cand.append((n, det.get(f"{r['image']} {r['id']}", 0.0), j, r))
    cand.sort(key=lambda x: (-x[0], -x[1], x[2]))
    return [dict(image=r["image"], id=r["id"], n_top3=n, share_first=sh) for n, sh, _, r in cand[:5]]


# ---------------------------------------------------------------- bundles (only if the gate passed)
def bundles():
    import importlib.util
    R = json.loads((OUT / "results.json").read_text())
    SUB = json.loads((CC / "results_sub.json").read_text())
    reg_pass, sub_pass = R["region_route"]["passes"], SUB["choice"]["passes"]
    if not (reg_pass or sub_pass):
        print("no route passed: nothing written")
        return
    if reg_pass:
        arm = R["region_route"]["id"]
    else:
        sid = SUB["choice"]["id"]
        cands = [k for k in registered(R["top3"]) if k.startswith(sid + "__")]
        arm = sorted(cands, key=lambda k: (-R["scopes"]["train"][k]["net_vs_candidate_link"]["v"], cands.index(k)))[0]
    sid, rest = arm.split("__")
    mname = f"{sid}__{rest.split('+')[0]}"
    cannot = arm.endswith("cl1")
    spec = importlib.util.spec_from_file_location("bundle_reader", SRC.ROOT / "edge_pipeline" / "bundle_reader.py")
    BR = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(BR)
    dest = OUT / "bundles" / "regions"
    dest.mkdir(parents=True, exist_ok=True)
    msha = sha(OUT / "maps_sha256.txt")
    for _, s in RS.jobs():
        src = OUT / f"{sid}__Conly" / s / f"{s}.npz"
        meta = json.loads(src.with_suffix(".json").read_text())
        with np.load(src, allow_pickle=False) as z:
            arrays = {a: z[a] for a in z.files}
        if BR.content_hash(arrays, meta) != meta["content_hash"]:
            raise SystemExit(f"{s}: source bundle hash mismatch")
        with np.load(OUT / "maps" / f"{s}.npz") as z:
            Lr = z[f"map/{mname}"].astype(np.int64)
            labels, groups, stl = z[f"labels/{mname}"], z[f"groups/{arm}"], z[f"stripes/{mname}"]
        lut = np.zeros(int(labels.max()) + 1, np.int32)
        lut[labels] = groups
        gm = lut[Lr].astype(np.int32)
        arrays["group_ids"] = gm
        arrays["region/groups"] = gm
        arrays["region/link_table"] = np.c_[labels, groups].astype(np.int64)
        arrays["region/carved"] = Lr.astype(np.int32)
        arrays["region/stripe_labels"] = stl.astype(np.int64)
        meta["groups"] = dict(source=f"{meta['groups']['source']}+ceiling_contour_stripes+material_linking_v1", status="emitted",
                              stripes=dict(setting=sid, A_s=int(mname.split("As")[1]), module="edges/contour_vote.py", n=int(len(stl)),
                                           note="stripe regions carved out of the C-into-occlusion rebuild; region/carved is the carved map"),
                              linking=dict(setting=WIN, params=RL.parse(WIN), cannot_link=cannot, module="edge_pipeline/material_linking.py",
                                           module_version="1.0", branch="ceiling-contour", maps_manifest_sha256=msha,
                                           note="region.content_hash refers to the C-into-occlusion rebuild before carving; group_ids, region/groups, "
                                                "region/link_table, region/carved and region/stripe_labels are added here"))
        meta["content_hash"] = BR.content_hash(arrays, meta)
        np.savez_compressed(dest / f"{s}.npz", **arrays)
        (dest / f"{s}.json").write_text(json.dumps(meta, indent=1))
        b = BR.read_bundle(dest, s)
        if not np.array_equal(b["group_ids"], gm):
            raise SystemExit(f"{s}: read-back differs")
    files = sorted(dest.glob("*"))
    if sub_pass:
        md = OUT / "bundles" / "material"
        md.mkdir(parents=True, exist_ok=True)
        for _, s in RS.jobs():
            shutil.copy2(CC / "masks" / SUB["choice"]["id"] / f"{s}.npz", md / f"{s}.npz")
        files += sorted(md.glob("*"))
    man = OUT / "bundles" / "manifest_sha256.txt"
    man.write_text("".join(f"{sha(f)}  ./{f.relative_to(OUT / 'bundles')}\n" for f in files))
    info = dict(region_arm=arm, region_route_passed=reg_pass, subtraction_route_passed=sub_pass,
                subtraction_setting=SUB["choice"]["id"] if sub_pass else None, manifest=str(man), manifest_sha256=sha(man), n_files=len(files))
    (OUT / "bundles" / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("time1", "build", "maps", "eval", "crops", "bundles"))
    ap.add_argument("--stem", default="taiwei_cui_075")
    a = ap.parse_args()
    {"time1": lambda: time1(a.stem), "build": build, "maps": maps, "eval": evaluate, "crops": crops, "bundles": bundles}[a.cmd]()


if __name__ == "__main__":
    main()
