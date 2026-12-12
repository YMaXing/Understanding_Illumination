#!/usr/bin/env python3
"""Rescue run, Stage 2: region level (METRICS.md "Material detector: confirmation and rescue run, plus the depth-edge region
policy"). Metrics env:

    edge_pipeline/run.sh tools/region_variants.py chain --cid tol2_cap [--workers 12]   # 2c: full chain for a variant detector
    edge_pipeline/run.sh tools/region_variants.py depth --det frozen [--workers 12]     # 2b: bundle-only, depth boundaries on
    edge_pipeline/run.sh tools/region_variants.py time1                                 # one bundle-only rebuild, timed
    edge_pipeline/run.sh tools/region_variants.py eval | tables

Frozen-detector work folders are the region sweep's (outputs/region_sweep/phi3.43); variant detectors get
outputs/region_variants/<cid>/. The depth variants rebuild only the bundle, into <W>/bundle_depth_<v>/, with the option
switched on in a work-folder copy of the configuration-3 config; the threshold variants replace the occlusion mask
pipeline.region_inputs hands the builder, in this process only. No tracked file is edited.
"""

import argparse
import json
import multiprocessing
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import region_sweep as RS
import region_sweep_eval as RSE
from edge_pipeline import sources as SRC

ROOT_V = SRC.OUT / "region_variants"
VAR_CFG = RS.IE / "detector_configs" / "variants"
DEPTH = {"default": None, "w025": 0.25, "w05": 0.5}
CHAIN = ("tol2_cap", "finetau3")
ALPHA_RULES = [(pn, ac) for pn in (1.5, 2.0, 2.5) for ac in (3.1, 4.0, 4.7, 6.0)]


def det_root(det):
    return RS.root(3.43) if det == "frozen" else ROOT_V / det


def _root_override(key):
    return ROOT_V / str(key)


# ---------------------------------------------------------------- 2c chain
def stages_one_v(job):
    RS.root = _root_override
    return RS.stages_one(job)


def chain(cid, workers, stems=None):
    RS.links()
    RS.root = _root_override
    J = [j for j in RS.jobs() if stems is None or j[1] in stems]
    RS.prep(cid, [s for _, s in J])
    R = ROOT_V / cid
    T = {}
    t0 = time.time()
    by = {}
    for n, s in J:
        by.setdefault(n, []).append(s)
    for n, st in by.items():
        RS.sh([RS.IE / "run.sh", "export_fields.py", "paths", "--set", n, "--stems", *st, "--img-dir", R / "_in/img", "--isd-dir", R / "_in/isd",
               "--raw-dir", R / "_in/raw", "--geom-dir", R / "_in/geom", "--step-dir", R / "_in/step", "--out", R / "_export",
               "--workers", workers, "--detector-config", VAR_CFG / f"{cid}.json"], R / f"export_{n}.log")
    T["export"] = time.time() - t0
    t0 = time.time()
    RS.s1(cid, J, workers)
    T["s1"] = time.time() - t0
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        per = dict(ex.map(stages_one_v, [(cid, n, s) for n, s in J]))
    T["in_process"] = time.time() - t0
    T["per_image"] = per
    (R / "timing.json").write_text(json.dumps(T, indent=1))
    print(json.dumps({k: v for k, v in T.items() if k != "per_image"}))


# ---------------------------------------------------------------- 2b depth bundles
_ORIG = {}


def depth_one(job):
    import cv2
    cv2.setNumThreads(1)
    det, v, setname, stem = job
    import e2e_optimum as EO
    from edge_pipeline import pipeline as PL
    from edge_pipeline import regions as RE
    W = det_root(det) / stem
    P = EO.paths(W, stem, "cfg3")
    base = EO.CONFIG_C3.read_text() if det == "frozen" else (W / EO.CONFIG_C3.name).read_text()
    old = "depth_edges_bound_regions: false"
    if base.count(old) != 1:
        raise SystemExit("config: depth_edges_bound_regions line not found exactly once")
    cfgp = W / f"cfg_depth_{v}.yaml"
    cfgp.write_text(base.replace(old, "depth_edges_bound_regions: true"))
    if not _ORIG:
        _ORIG["ri"] = PL.region_inputs
    tau = DEPTH[v]
    if tau is None:
        PL.region_inputs = _ORIG["ri"]
    else:
        def ri(setname_, stem_, ev, g, prm, _t=tau):
            im, mat, occ, sky = _ORIG["ri"](setname_, stem_, ev, g, prm)
            return im, mat, RE.upsample_nearest(ev.get("geom.depth_w_net").astype(np.float32) < _t, g.shape), sky
        PL.region_inputs = ri
    t0 = time.time()
    EO.build(P, stem, setname, cfgp, W / f"bundle_depth_{v}", EO.CREATED_C3)
    return stem, time.time() - t0


def depth(det, workers, variants=tuple(DEPTH), stems=None):
    RS.links()
    J = [j for j in RS.jobs() if stems is None or j[1] in stems]
    T = {}
    for v in variants:
        t0 = time.time()
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            list(ex.map(depth_one, [(det, v, n, s) for n, s in J]))
        T[v] = time.time() - t0
    print(det, json.dumps(T))
    return T


# ---------------------------------------------------------------- readouts
def arms():
    a = {"frozen": lambda s: RS.root(3.43) / s / "bundle" / f"{s}.npz"}
    for cid in CHAIN:
        a[f"2c_{cid}"] = (lambda c: lambda s: ROOT_V / c / s / "bundle" / f"{s}.npz")(cid)
    for det in ("frozen",) + CHAIN:
        for v in DEPTH:
            a[f"2b_{det}_depth_{v}"] = (lambda d, vv: lambda s: det_root(d) / s / f"bundle_depth_{vv}" / f"{s}.npz")(det, v)
    return a


def evaluate():
    J = RS.jobs()
    split = {s: SRC.split_of(s) for _, s in J}
    alpha = {s: v["alpha_map"] for s, v in json.loads((RS.IE / "outputs" / "shadow_isd" / "shadow_isd.json").read_text()).items()}
    A = arms()
    for pn, ac in ALPHA_RULES:
        A[f"2a_phi{pn}_ac{ac}"] = (lambda p, c: lambda s: RS.root(p if alpha[s] < c else 3.43) / s / "bundle" / f"{s}.npz")(pn, ac)
    A = {k: f for k, f in A.items() if all(f(s).exists() for _, s in J)}
    rows, per_img = [], {}
    for n, s in J:
        txt = subprocess.run(["git", "show", f"{SRC.ANNOTATIONS_TAG}:metrics/annotations/{s}.json"], cwd=RS.CODEBASE, check=True,
                             capture_output=True, text=True).stdout
        pairs = [p for p in json.loads(txt)["pairs"] if RSE.kind(p)]
        G = {}
        per_img[s] = {}
        cache = {}
        for k, f in A.items():
            pth = f(s)
            if pth not in cache:
                with np.load(pth) as z:
                    cache[pth] = z["group_ids"]
            G[k] = cache[pth]
            lab, cnt = np.unique(G[k], return_counts=True)
            per_img[s][k] = dict(n_regions=int(len(lab)), median_size=float(np.median(cnt)))
        for p in pairs:
            r = dict(image=s, id=p["id"], kind=RSE.kind(p), mx=(p["A"]["x"] + p["B"]["x"]) / 2, my=(p["A"]["y"] + p["B"]["y"]) / 2, same={})
            for k in A:
                r["same"][k] = RSE.patch_label(G[k], p["A"]["x"], p["A"]["y"], p["A"]["r"]) == RSE.patch_label(G[k], p["B"]["x"], p["B"]["y"], p["B"]["r"])
            rows.append(r)
    by = {}
    for r in rows:
        by.setdefault(r["image"], []).append(r)
    s42 = [s for n, s in J if n != "draw54"]
    s38 = [s for n, s in J if n == "draw54"]
    allst = s42 + s38
    val = [s for s in allst if split[s] == "val"]
    scopes = {"train": [s for s in allst if split[s] == "train"], "val": val, "val_without_084": [s for s in val if s != "taiwei_cui_084"],
              "the42": s42, "the38": s38, "all80": allst}
    # pair-level downstream for the alpha rules, from the cone sweep's masks
    cs_rows = {}
    for line in open(RS.IE / "outputs" / "cone_sweep" / "pairs.jsonl"):
        r = json.loads(line)
        cs_rows.setdefault(r["image"], []).append(r)

    def cnt(rows_, key):
        return np.array([sum(f(r) for r in rows_ if r["kind"] == key) if callable(f) else 0 for f in [None]])

    def region_block(k, stems):
        idx = np.random.default_rng(0).integers(0, len(stems), (2000, len(stems)))
        out = {}
        sense = {"m": "sep", "b": "sep", "i": "tog", "s_lit": "tog", "s_shadow": "tog", "d_same": "tog"}
        val_of = lambda r, kk: (not r["same"][kk]) if sense[r["kind"]] == "sep" else r["same"][kk]
        for kind_ in sense:
            den = np.array([sum(r["kind"] == kind_ for r in by.get(s, [])) for s in stems], float)
            num = np.array([sum(r["kind"] == kind_ and val_of(r, k) for r in by.get(s, [])) for s in stems], float)
            nb = np.array([sum(r["kind"] == kind_ and val_of(r, "frozen") for r in by.get(s, [])) for s in stems], float)
            out[kind_] = dict(RSE.share_ci(num, den, idx), delta=RSE.diff_ci(num - nb, den, idx))
        dm = {kk: np.array([sum(r["kind"] == kk for r in by.get(s, [])) for s in stems], float) for kk in ("m", "i")}
        a_ = np.array([sum(r["kind"] == "m" and (val_of(r, k) - val_of(r, "frozen")) for r in by.get(s, [])) for s in stems], float)
        b_ = np.array([sum(r["kind"] == "i" and (val_of(r, k) - val_of(r, "frozen")) for r in by.get(s, [])) for s in stems], float)
        v = a_.sum() / dm["m"].sum() + b_.sum() / dm["i"].sum()
        bs = a_[idx].sum(1) / dm["m"][idx].sum(1) + b_[idx].sum(1) / dm["i"][idx].sum(1)
        out["net"] = dict(v=float(v), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
        out["overseg"] = dict(median_n_regions=float(np.median([per_img[s][k]["n_regions"] for s in stems])),
                              median_region_size=float(np.median([per_img[s][k]["median_size"] for s in stems])))
        return out

    def pair_block(pn, ac, stems):
        idx = np.random.default_rng(0).integers(0, len(stems), (2000, len(stems)))
        key = lambda s: f"phi{pn if alpha[s] < ac else 3.43}_h1.0"
        def arr(kind_, newold):
            return np.array([sum(r["type"] == kind_ and (r["F"][key(s)] if newold == "new" else r["F0"]) for r in cs_rows[s]) for s in stems], float)
        ni = np.array([sum(r["type"] == "i" for r in cs_rows[s]) for s in stems], float)
        nm = np.array([sum(r["type"] == "m" for r in cs_rows[s]) for s in stems], float)
        di, dmf = arr("i", "new") - arr("i", "old"), arr("m", "new") - arr("m", "old")
        net_b = di[idx].sum(1) / ni[idx].sum(1) - dmf[idx].sum(1) / nm[idx].sum(1)
        return dict(d_recall=RSE.diff_ci(di, ni, idx), d_false_relax=RSE.diff_ci(dmf, nm, idx),
                    net=dict(v=float(di.sum() / ni.sum() - dmf.sum() / nm.sum()), ci=[float(np.percentile(net_b, 2.5)), float(np.percentile(net_b, 97.5))]))

    res = dict(arms=sorted(A), scopes=scopes, region={}, pair_alpha={}, depth_extra={})
    for k in A:
        res["region"][k] = {sc: region_block(k, st) for sc, st in scopes.items()}
    for pn, ac in ALPHA_RULES:
        res["pair_alpha"][f"2a_phi{pn}_ac{ac}"] = {sc: pair_block(pn, ac, st) for sc, st in scopes.items()}
        res["pair_alpha"][f"2a_phi{pn}_ac{ac}"]["n_images_switched"] = sum(alpha[s] < ac for s in allst)
    for det in ("frozen",) + CHAIN:
        base = "frozen" if det == "frozen" else f"2c_{det}"
        for v in DEPTH:
            k = f"2b_{det}_depth_{v}"
            if k not in A or base not in A:
                continue
            e = {}
            for sc, st in scopes.items():
                M = [r for s in st for r in by.get(s, []) if r["kind"] == "m"]
                I = [r for s in st for r in by.get(s, []) if r["kind"] == "i"]
                e[sc] = dict(m_sep_only_depth=float(np.mean([(not r["same"][k]) and r["same"][base] for r in M])),
                             i_split_by_depth=float(np.mean([r["same"][base] and not r["same"][k] for r in I])))
            res["depth_extra"][k] = e
    order = sorted(A, key=lambda k: -res["region"][k]["train"]["net"]["v"])
    order = [k for k in order if k != "frozen"]
    res["top3"] = [dict(id=k, train_net=res["region"][k]["train"]["net"], val_net=res["region"][k]["val"]["net"],
                        holds_on_val=bool(res["region"][k]["val"]["net"]["v"] > 0 and res["region"][k]["val"]["net"]["ci"][0] > 0)) for k in order[:3]]
    tr = {k: res["region"][k]["train"] for k in A if k != "frozen"}
    res["frontier"] = [k for k, e in tr.items() if not any(
        e2["m"]["delta"]["v"] >= e["m"]["delta"]["v"] and e2["i"]["delta"]["v"] >= e["i"]["delta"]["v"]
        and (e2["m"]["delta"]["v"] > e["m"]["delta"]["v"] or e2["i"]["delta"]["v"] > e["i"]["delta"]["v"]) for k2, e2 in tr.items() if k2 != k)]
    spot = {}
    for t in res["top3"]:
        k = t["id"]
        sp = []
        for s, ids in RSE.SPOT.items():
            for i in ids:
                r = next((r for r in by[s] if r["id"] == i), None)
                if r:
                    sp.append(dict(image=s, id=i, kind=r["kind"], frozen=r["same"]["frozen"], this=r["same"][k]))
        g = {}
        for grp in ("upper rail line", "wall cast shadow"):
            for ty in ("i", "m"):
                R = [r for r in by["taiwei_cui_084"] if r["kind"] == ty and RSE.group_of(r["mx"], r["my"]) == grp]
                if R:
                    g[f"{grp} / {ty}"] = dict(n=len(R), frozen=float(np.mean([r["same"]["frozen"] for r in R])), this=float(np.mean([r["same"][k] for r in R])))
        spot[k] = dict(pairs=sp, g084=g)
    res["spot"] = spot
    ROOT_V.mkdir(parents=True, exist_ok=True)
    with open(ROOT_V / "pairs.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (ROOT_V / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("top3:", [t["id"] for t in res["top3"]])


def pc(e, signed=False):
    return RSE.pc(e, signed)


def tables():
    R = json.loads((ROOT_V / "results.json").read_text())
    L = ["Region level: shares in %, changes in percentage points against the frozen regions. net = Δ m separated + Δ i together.", ""]
    for sc in ("train", "val", "val_without_084", "the42", "the38"):
        L += [f"## {sc}", "", "| arm | m separated (Δ) | i together (Δ) | net | b separated | lit-lit | dark-dark | same-material | regions / image | median region size |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for k in R["arms"]:
            x = R["region"][k][sc]
            L.append(f"| {k} | {pc(x['m'])} ({pc(x['m']['delta'], True)}) | {pc(x['i'])} ({pc(x['i']['delta'], True)}) | {pc(x['net'], True)} | {pc(x['b'])} | "
                     f"{pc(x['s_lit'])} | {pc(x['s_shadow'])} | {pc(x['d_same'])} | {x['overseg']['median_n_regions']:.0f} | {x['overseg']['median_region_size']:.0f} |")
        L.append("")
    L += ["## 2a pair-level downstream (cone-sweep masks; Δ recall / Δ false-relax / net, pp)", "", "| rule | images switched | train | val | val − 084 | the42 | the38 |", "|---|---|---|---|---|---|---|"]
    for k, e in R["pair_alpha"].items():
        cell = lambda x: f"{pc(x['d_recall'], True)} / {pc(x['d_false_relax'], True)} / {pc(x['net'], True)}"
        L.append(f"| {k} | {e['n_images_switched']} | " + " | ".join(cell(e[sc]) for sc in ("train", "val", "val_without_084", "the42", "the38")) + " |")
    L += ["", "## 2b depth extras (share of m separated only by depth / i split by depth)", "", "| arm | train | val | val − 084 | the42 | the38 |", "|---|---|---|---|---|---|"]
    for k, e in R["depth_extra"].items():
        L.append(f"| {k} | " + " | ".join(f"{100 * e[sc]['m_sep_only_depth']:.1f} / {100 * e[sc]['i_split_by_depth']:.1f}" for sc in ("train", "val", "val_without_084", "the42", "the38")) + " |")
    L += ["", "## Train frontier (Δ m separated ↑, Δ i together ↑)", "", ", ".join(R["frontier"]), "",
          "## Top three by train region net", "", "| rank | arm | train net | val net | holds on val |", "|---|---|---|---|---|"]
    for i, t in enumerate(R["top3"], 1):
        L.append(f"| {i} | {t['id']} | {pc(t['train_net'], True)} | {pc(t['val_net'], True)} | {t['holds_on_val']} |")
    for k, sp in R["spot"].items():
        L += ["", f"### Spot checks: {k} (same region: frozen / this)", "", "| image | id | kind | frozen | this |", "|---|---|---|---|---|"]
        for r in sp["pairs"]:
            L.append(f"| {r['image'][-3:]} | {r['id']} | {r['kind']} | {'same' if r['frozen'] else 'split'} | {'same' if r['this'] else 'split'} |")
        for g, x in sp["g084"].items():
            L.append(f"| 084 | {g} | n {x['n']} | {x['frozen']:.2f} | {x['this']:.2f} |")
    (ROOT_V / "tables.md").write_text("\n".join(L) + "\n")
    print("written", ROOT_V / "tables.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["chain", "depth", "time1", "eval", "tables"])
    ap.add_argument("--cid")
    ap.add_argument("--det", default="frozen")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    if a.cmd == "chain":
        chain(a.cid, a.workers)
    elif a.cmd == "depth":
        depth(a.det, a.workers)
    elif a.cmd == "time1":
        T = depth("frozen", 1, variants=("w05",), stems={"taiwei_cui_075"})
        ROOT_V.mkdir(parents=True, exist_ok=True)
        (ROOT_V / "time1.json").write_text(json.dumps(T, indent=1))
    elif a.cmd == "eval":
        evaluate()
    else:
        tables()


if __name__ == "__main__":
    main()
