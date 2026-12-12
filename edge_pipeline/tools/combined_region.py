#!/usr/bin/env python3
"""Shadow-guard run, item 4: the combined region arm (METRICS.md "Shadow guards for the wider subtraction tolerance, plus
the combined region arm"). Metrics env:

    edge_pipeline/run.sh tools/combined_region.py build [--workers 12]   # bundle-only depth rebuilds in phi1.5 work folders
    edge_pipeline/run.sh tools/combined_region.py eval                   # labelled readouts and tables

Combined = alpha rule (cone 1.5 deg if alpha_map < 4.7 deg, else 3.43 deg) with depth edges bounding regions (the option's
default). Images on 1.5 deg get <W>/bundle_depth_default in outputs/region_sweep/phi1.5/<stem>/ (region_variants.depth_one
with the work folder's own re-pinned config); the others reuse phi3.43/<stem>/bundle_depth_default.
"""

import argparse
import json
import multiprocessing
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import region_sweep as RS
import region_sweep_eval as RSE
import region_variants as RV
from edge_pipeline import sources as SRC

OUT = SRC.OUT / "combined_region"
AC = 4.7
ROOT0 = RS.root


def alpha():
    return {s: v["alpha_map"] for s, v in json.loads((RS.IE / "outputs" / "shadow_isd" / "shadow_isd.json").read_text()).items()}


def depth_one_c(job):
    RV.det_root = lambda det: ROOT0(1.5) if det == "phi1.5" else ROOT0(3.43)
    return RV.depth_one(job)


def build(workers):
    RS.links()
    a = alpha()
    J = [(n, s) for n, s in RS.jobs() if a[s] < AC]
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        list(ex.map(depth_one_c, [("phi1.5", "default", n, s) for n, s in J]))
    print(f"{len(J)} bundle-only depth rebuilds in phi1.5 work folders, {time.time() - t0:.0f} s")


def evaluate():
    J = RS.jobs()
    a = alpha()
    split = {s: SRC.split_of(s) for _, s in J}
    A = {"frozen": lambda s: ROOT0(3.43) / s / "bundle" / f"{s}.npz",
         "alpha_rule": lambda s: ROOT0(1.5 if a[s] < AC else 3.43) / s / "bundle" / f"{s}.npz",
         "depth_default": lambda s: ROOT0(3.43) / s / "bundle_depth_default" / f"{s}.npz",
         "combined": lambda s: ROOT0(1.5 if a[s] < AC else 3.43) / s / "bundle_depth_default" / f"{s}.npz"}
    miss = [str(f(s)) for f in A.values() for _, s in J if not f(s).exists()]
    if miss:
        raise SystemExit(f"missing bundles: {miss[:5]}")
    by, per_img = {}, {}
    for n, s in J:
        txt = subprocess.run(["git", "show", f"{SRC.ANNOTATIONS_TAG}:metrics/annotations/{s}.json"], cwd=RS.CODEBASE, check=True,
                             capture_output=True, text=True).stdout
        pairs = [p for p in json.loads(txt)["pairs"] if RSE.kind(p)]
        G = {}
        per_img[s] = {}
        for k, f in A.items():
            with np.load(f(s)) as z:
                G[k] = z["group_ids"]
            lab, cnt = np.unique(G[k], return_counts=True)
            per_img[s][k] = dict(n_regions=int(len(lab)), median_size=float(np.median(cnt)))
        by[s] = [dict(image=s, id=p["id"], kind=RSE.kind(p), mx=(p["A"]["x"] + p["B"]["x"]) / 2, my=(p["A"]["y"] + p["B"]["y"]) / 2,
                      same={k: RSE.patch_label(G[k], p["A"]["x"], p["A"]["y"], p["A"]["r"]) == RSE.patch_label(G[k], p["B"]["x"], p["B"]["y"], p["B"]["r"])
                            for k in A}) for p in pairs]
    s42 = [s for n, s in J if n != "draw54"]
    s38 = [s for n, s in J if n == "draw54"]
    allst = s42 + s38
    val = [s for s in allst if split[s] == "val"]
    scopes = {"train": [s for s in allst if split[s] == "train"], "val_without_084": [s for s in val if s != "taiwei_cui_084"], "val": val,
              "the42": s42, "the38": s38}
    sense = {"m": "sep", "b": "sep", "i": "tog", "s_lit": "tog", "s_shadow": "tog", "d_same": "tog"}

    def block(k, stems):
        idx = np.random.default_rng(0).integers(0, len(stems), (2000, len(stems)))
        val_of = lambda r, kk: (not r["same"][kk]) if sense[r["kind"]] == "sep" else r["same"][kk]
        out = {}
        for kd in sense:
            den = np.array([sum(r["kind"] == kd for r in by[s]) for s in stems], float)
            num = np.array([sum(r["kind"] == kd and val_of(r, k) for r in by[s]) for s in stems], float)
            nb = np.array([sum(r["kind"] == kd and val_of(r, "frozen") for r in by[s]) for s in stems], float)
            out[kd] = dict(RSE.share_ci(num, den, idx), delta=RSE.diff_ci(num - nb, den, idx))
        dm = {kk: np.array([sum(r["kind"] == kk for r in by[s]) for s in stems], float) for kk in ("m", "i")}
        a_ = np.array([sum(r["kind"] == "m" and (val_of(r, k) - val_of(r, "frozen")) for r in by[s]) for s in stems], float)
        b_ = np.array([sum(r["kind"] == "i" and (val_of(r, k) - val_of(r, "frozen")) for r in by[s]) for s in stems], float)
        bs = a_[idx].sum(1) / dm["m"][idx].sum(1) + b_[idx].sum(1) / dm["i"][idx].sum(1)
        out["net"] = dict(v=float(a_.sum() / dm["m"].sum() + b_.sum() / dm["i"].sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
        out["n_regions"] = float(np.median([per_img[s][k]["n_regions"] for s in stems]))
        out["region_size"] = float(np.median([per_img[s][k]["median_size"] for s in stems]))
        return out

    res = dict(n_alpha_switched=sum(a[s] < AC for s in allst), scopes=scopes, arms={k: {sc: block(k, st) for sc, st in scopes.items()} for k in A})
    for k in A:
        dn = res["arms"][k]["val_without_084"]["net"]
        res["arms"][k]["holds_decision"] = bool(dn["v"] > 0 and dn["ci"][0] > 0)
    g = {}
    for k in A:
        for grp in ("upper rail line", "wall cast shadow"):
            for ty in ("i", "m"):
                R = [r for r in by["taiwei_cui_084"] if r["kind"] == ty and RSE.group_of(r["mx"], r["my"]) == grp]
                if R:
                    g.setdefault(f"{grp} / {ty}", dict(n=len(R)))[k] = float(np.mean([r["same"][k] for r in R]))
    res["g084"] = g
    spot = []
    for s, ids in RSE.SPOT.items():
        for i in ids:
            r = next((r for r in by[s] if r["id"] == i), None)
            if r:
                spot.append(dict(image=s, id=i, kind=r["kind"], **{k: r["same"][k] for k in A}))
    res["spot"] = spot
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    pc = RSE.pc
    L = [f"Region level: shares %, Δ pp against frozen regions; net = Δ m separated + Δ i together. Decision scope: val without 084. "
         f"Alpha rule switches {res['n_alpha_switched']} of {len(allst)} images to cone 1.5 deg.", ""]
    for sc in scopes:
        L += [f"## {sc}{' (decision scope)' if sc == 'val_without_084' else ''}", "",
              "| arm | m separated (Δ) | i together (Δ) | net | b separated (Δ) | lit-lit (Δ) | dark-dark (Δ) | same-material (Δ) | regions / image | median region size |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for k in A:
            x = res["arms"][k][sc]
            c = lambda q: f"{pc(x[q])} ({pc(x[q]['delta'], True)})"
            L.append(f"| {k} | {c('m')} | {c('i')} | {pc(x['net'], True)} | {c('b')} | {c('s_lit')} | {c('s_shadow')} | {c('d_same')} | {x['n_regions']:.0f} | {x['region_size']:.0f} |")
        L.append("")
    L += ["Holds on val without 084 (net > 0, CI excluding 0): " + ", ".join(f"{k} {res['arms'][k]['holds_decision']}" for k in A if k != "frozen"), "",
          "## 084 groups (share in the same region)", "", "| group | n | " + " | ".join(A) + " |", "|---|---|" + "---|" * len(A)]
    for gname, e in g.items():
        L.append(f"| {gname} | {e['n']} | " + " | ".join(f"{e[k]:.2f}" for k in A) + " |")
    L += ["", "## 070 / 075 pairs (same region)", "", "| image | id | kind | " + " | ".join(A) + " |", "|---|---|---|" + "---|" * len(A)]
    for r in spot:
        L.append(f"| {r['image'][-3:]} | {r['id']} | {r['kind']} | " + " | ".join("same" if r[k] else "split" for k in A) + " |")
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:12]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "eval"))
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    build(a.workers) if a.cmd == "build" else evaluate()


if __name__ == "__main__":
    main()
