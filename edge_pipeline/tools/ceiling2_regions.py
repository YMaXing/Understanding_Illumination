#!/usr/bin/env python3
"""Illumination ceiling, second iteration, Stage 2 regions (METRICS.md "Illumination ceiling, second iteration: shadow-shift
pooling, like-with-like levels, a softness gate and ridge masks", item 4). Copy of ceiling_regions.py with the second
iteration's folders and arms (chosen settings x ridge length L 10, 20); at most 8 workers.
Metrics env:

    edge_pipeline/run.sh tools/ceiling2_regions.py time1 [--stem S]
    edge_pipeline/run.sh tools/ceiling2_regions.py build [--workers 8]
    edge_pipeline/run.sh tools/ceiling2_regions.py eval

Base = the region candidate (alpha rule + depth_edges_bound_regions; the combined-region arm's work folders and depth-on
configs). Each arm ORs one top-three setting's ceiling mask C (full resolution, label-free, manifest-pinned) into the
occlusion mask pipeline.region_inputs hands the builder, in this process only. Bundles go to outputs/ceiling_regions/<sid>/.
"""

import argparse
import hashlib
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

OUT = SRC.OUT / "ceiling2_regions"
CE_OUT = RS.IE / "outputs" / "ceiling2"


def arms():
    S1 = json.loads((CE_OUT / "stage1.json").read_text())
    if not S1["gate_passed"]:
        raise SystemExit("the registered gate did not pass: no Stage 2")
    return [f"{sid}__L{L}" for sid in S1["chosen"] for L in (10, 20)]


def check_manifest():
    man = CE_OUT / "masks_sha256.txt"
    for line in man.read_text().splitlines():
        h, p = line.split("  ")
        if hashlib.sha256((CE_OUT / "masks" / p[2:]).read_bytes()).hexdigest() != h:
            raise SystemExit(f"{p}: ceiling mask differs from its manifest")
    return hashlib.sha256(man.read_bytes()).hexdigest()


def build_one(job):
    import cv2
    cv2.setNumThreads(1)
    setname, stem, arm_list = job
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
    for arm in arm_list:
        Cm = np.load(CE_OUT / "masks" / arm / f"{stem}.npz")["C"].astype(bool)

        def ri(setname_, stem_, ev, g, prm, _C=Cm):
            im, mat, occ, sky = orig(setname_, stem_, ev, g, prm)
            if _C.shape != occ.shape:
                raise SystemExit(f"{stem_}: ceiling mask {_C.shape} != occlusion mask {occ.shape}")
            return im, mat, occ | _C, sky
        PL.region_inputs = ri
        t0 = time.time()
        EO.build(P, stem, setname, cfgp, OUT / arm / stem, EO.CREATED_C3)
        T[arm] = time.time() - t0
    PL.region_inputs = orig
    return stem, T


def time1(stem):
    RS.links()
    check_manifest()
    n = next(n for n, s in RS.jobs() if s == stem)
    t0 = time.time()
    _, T = build_one((n, stem, arms()[:1]))
    print(f"one build {T} s; wall incl. imports {time.time() - t0:.1f} s; estimate 6 arms x 80 images / 8 workers = "
          f"{list(T.values())[0] * 6 * 80 / 8 / 60:.0f} min")


def build(workers):
    RS.links()
    msha = check_manifest()
    t0 = time.time()
    al = arms()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(build_one, [(n, s, al) for n, s in RS.jobs()]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "timing.json").write_text(json.dumps(dict(wall_s=time.time() - t0, manifest_sha256=msha, per_image=res), indent=1))
    print(f"built {len(al)} arms on {len(res)} images in {(time.time() - t0) / 60:.1f} min")


def evaluate():
    J = RS.jobs()
    a = CR.alpha()
    split = {s: SRC.split_of(s) for _, s in J}
    gl = {r["stem"]: bool(r["glossy_pool"]) for r in json.loads((RS.CODEBASE / "metrics" / "splits" / "split100.json").read_text())["images"]}
    A = {"frozen": lambda s: CR.ROOT0(3.43) / s / "bundle" / f"{s}.npz",
         "candidate": lambda s: CR.ROOT0(1.5 if a[s] < CR.AC else 3.43) / s / "bundle_depth_default" / f"{s}.npz"}
    for arm in arms():
        A[arm] = (lambda ar: lambda s: OUT / ar / s / f"{s}.npz")(arm)
    miss = [str(f(s)) for f in A.values() for _, s in J if not f(s).exists()]
    if miss:
        raise SystemExit(f"missing bundles: {miss[:5]}")
    by, nreg = {}, {}
    for n, s in J:
        txt = subprocess.run(["git", "show", f"{SRC.ANNOTATIONS_TAG}:metrics/annotations/{s}.json"], cwd=RS.CODEBASE, check=True,
                             capture_output=True, text=True).stdout
        pairs = [p for p in json.loads(txt)["pairs"] if RSE.kind(p)]
        G = {}
        nreg[s] = {}
        for k, f in A.items():
            with np.load(f(s)) as z:
                G[k] = z["group_ids"]
            nreg[s][k] = int(len(np.unique(G[k])))
        by[s] = [dict(image=s, id=p["id"], kind=RSE.kind(p), mx=(p["A"]["x"] + p["B"]["x"]) / 2, my=(p["A"]["y"] + p["B"]["y"]) / 2,
                      same={k: RSE.patch_label(G[k], p["A"]["x"], p["A"]["y"], p["A"]["r"]) == RSE.patch_label(G[k], p["B"]["x"], p["B"]["y"], p["B"]["r"])
                            for k in A}) for p in pairs]
    s42 = [s for n, s in J if n != "draw54"]
    s38 = [s for n, s in J if n == "draw54"]
    allst = s42 + s38
    val = [s for s in allst if split[s] == "val"]
    scopes = {"train": [s for s in allst if split[s] == "train"], "val_without_084": [s for s in val if s != "taiwei_cui_084"], "val": val,
              "the42": s42, "the38": s38, "glossy": [s for s in allst if gl[s]], "not_glossy": [s for s in allst if not gl[s]]}
    sense = {"m": "sep", "b": "sep", "i": "tog", "s_lit": "tog", "s_shadow": "tog", "d_same": "tog"}
    vo = lambda r, k: (not r["same"][k]) if sense[r["kind"]] == "sep" else r["same"][k]

    def net(k, ref, stems):
        idx = np.random.default_rng(0).integers(0, len(stems), (2000, len(stems)))
        dm = np.array([sum(r["kind"] == "m" for r in by[s]) for s in stems], float)
        di = np.array([sum(r["kind"] == "i" for r in by[s]) for s in stems], float)
        a_ = np.array([sum(r["kind"] == "m" and (vo(r, k) - vo(r, ref)) for r in by[s]) for s in stems], float)
        b_ = np.array([sum(r["kind"] == "i" and (vo(r, k) - vo(r, ref)) for r in by[s]) for s in stems], float)
        bs = a_[idx].sum(1) / dm[idx].sum(1) + b_[idx].sum(1) / di[idx].sum(1)
        return dict(v=float(a_.sum() / dm.sum() + b_.sum() / di.sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                    d_sep=float(a_.sum() / dm.sum()), d_tog=float(b_.sum() / di.sum()))

    res = dict(arms=list(A), scopes=scopes, region={})
    for k in A:
        e = {}
        for sc, st in scopes.items():
            idx = np.random.default_rng(0).integers(0, len(st), (2000, len(st)))
            x = {}
            for kd in sense:
                den = np.array([sum(r["kind"] == kd for r in by[s]) for s in st], float)
                num = np.array([sum(r["kind"] == kd and vo(r, k) for r in by[s]) for s in st], float)
                x[kd] = RSE.share_ci(num, den, idx)
            x["net_vs_candidate"] = net(k, "candidate", st)
            x["net_vs_frozen"] = net(k, "frozen", st)
            x["holds"] = bool(x["net_vs_candidate"]["v"] > 0 and x["net_vs_candidate"]["ci"][0] > 0)
            x["n_regions"] = float(np.median([nreg[s][k] for s in st]))
            e[sc] = x
        res["region"][k] = e
    show = list(A)
    g = {}
    for grp in ("upper rail line", "wall cast shadow"):
        for ty in ("i", "m"):
            R = [r for r in by["taiwei_cui_084"] if r["kind"] == ty and RSE.group_of(r["mx"], r["my"]) == grp]
            g[f"{grp} / {ty}"] = dict(n=len(R), **{k: float(np.mean([r["same"][k] for r in R])) for k in show})
    sp = []
    for s, ids in RSE.SPOT.items():
        for i in ids:
            r = next((r for r in by[s] if r["id"] == i), None)
            if r:
                sp.append(dict(image=s, id=i, kind=r["kind"], **{k: r["same"][k] for k in show}))
    res["spot"] = dict(shown=show, g084=g, pairs=sp)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    tables(res)


def tables(res):
    pc = RSE.pc
    f = lambda e: f"{100 * e['v']:+.1f} [{100 * e['ci'][0]:+.1f}, {100 * e['ci'][1]:+.1f}]"
    L = ["Region level (shares %, nets pp). Decision scope: val without 084. Net = Δ m separated + Δ i together.", ""]
    for sc in res["scopes"]:
        L += [f"## {sc}", "", "| arm | m sep | b sep | i tog | lit-lit | dark-dark | same-material | regions / img | net vs candidate | holds | net vs frozen |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in res["arms"]:
            x = res["region"][k][sc]
            L.append(f"| {k} | {pc(x['m'])} | {pc(x['b'])} | {pc(x['i'])} | {pc(x['s_lit'])} | {pc(x['s_shadow'])} | {pc(x['d_same'])} | {x['n_regions']:.0f} | "
                     f"{f(x['net_vs_candidate'])} | {x['holds']} | {f(x['net_vs_frozen'])} |")
        L.append("")
    sp = res["spot"]
    L += ["## Spot checks (same region)", "", "| item | " + " | ".join(sp["shown"]) + " |", "|---|" + "---|" * len(sp["shown"])]
    L += [f"| 084 {gname} (n {e['n']}) | " + " | ".join(f"{e[k]:.2f}" for k in sp["shown"]) + " |" for gname, e in sp["g084"].items()]
    L += [f"| {r['image'][-3:]} {r['id']} {r['kind']} | " + " | ".join("same" if r[k] else "split" for k in sp["shown"]) + " |" for r in sp["pairs"]]
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:12]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("time1", "build", "eval"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stem", default="taiwei_cui_075")
    a = ap.parse_args()
    if a.cmd == "time1":
        time1(a.stem)
    elif a.cmd == "build":
        build(a.workers)
    else:
        evaluate()


if __name__ == "__main__":
    main()
