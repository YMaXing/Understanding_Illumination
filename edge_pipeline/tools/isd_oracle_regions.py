#!/usr/bin/env python3
"""Oracle ISD run, region outcomes for arm (b) on the selected images (METRICS.md "Oracle ISD correction on badly-mapped
images, with tolerance 4 px and the texture cap; image-only trigger search", item 3; information only). Metrics env:

    edge_pipeline/run.sh tools/isd_oracle_regions.py chain --v global [--workers 12]   # export (b config), s1, ..., bundle on S_3
    edge_pipeline/run.sh tools/isd_oracle_regions.py eval                              # labelled readouts, S_3 and S_4

Work folders ROOT/b_<v>_s3/<stem>/ link every input to the canonical configuration-3 cache except isd, which holds the
corrected TIFF (also the export's --isd-dir entry). ORACLE UPPER BOUND, NOT A METHOD.
"""

import argparse
import json
import subprocess
import time

import numpy as np

import region_sweep as RS
import region_sweep_eval as RSE
from edge_pipeline import sources as SRC

ROOT_O = SRC.OUT / "isd_oracle"
CFG = RS.IE / "detector_configs" / "isd_oracle"
CORR = RS.IE / "outputs" / "isd_oracle" / "isd"
FROZEN_ROOT = RS.root(3.43)


def _root(key):
    return ROOT_O / str(key)


def stages_one_o(job):
    RS.root = _root
    return RS.stages_one(job)


def chain(v, workers):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    cid = f"b_{v}_s3"
    cfg = json.loads((CFG / f"{cid}.json").read_text())
    sel = set(cfg["selected"])
    RS.links()
    RS.root = _root
    J = [j for j in RS.jobs() if j[1] in sel]
    RS.prep(cid, [s for _, s in J])
    R = ROOT_O / cid
    for _, s in J:
        src = CORR / v / f"{s}_isd.tiff"
        W = R / s
        if (W / "isd").is_symlink():
            (W / "isd").unlink()
        (W / "isd").mkdir(exist_ok=True)
        for dst in (W / "isd" / f"{s}_isd.tiff", R / "_in" / "isd" / f"{s}_isd.tiff"):
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            dst.symlink_to(src)
    T = {}
    t0 = time.time()
    by = {}
    for n, s in J:
        by.setdefault(n, []).append(s)
    for n, st in by.items():
        RS.sh([RS.IE / "run.sh", "export_fields.py", "paths", "--set", n, "--stems", *st, "--img-dir", R / "_in/img", "--isd-dir", R / "_in/isd",
               "--raw-dir", R / "_in/raw", "--geom-dir", R / "_in/geom", "--step-dir", R / "_in/step", "--out", R / "_export",
               "--workers", workers, "--detector-config", CFG / f"{cid}.json"], R / f"export_{n}.log")
    T["export"] = time.time() - t0
    gates = {s: json.loads((R / "_export" / f"{s}.json").read_text())["gate_pass"] for _, s in J}
    if not all(gates.values()):
        raise SystemExit(f"export gate FAILED: {[s for s, g in gates.items() if not g]}")
    t0 = time.time()
    RS.s1(cid, J, workers)
    T["s1"] = time.time() - t0
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        per = dict(ex.map(stages_one_o, [(cid, n, s) for n, s in J]))
    T["in_process"] = time.time() - t0
    T["per_image"] = per
    T["gates"] = gates
    (R / "timing.json").write_text(json.dumps(T, indent=1))
    print(json.dumps({k: v_ for k, v_ in T.items() if k not in ("per_image", "gates")}), f"gates pass on {len(gates)}")


def evaluate():
    sel = {s: json.loads((CFG / f"b_global_s{s}.json").read_text())["selected"] for s in (3, 4)}
    split = {s: SRC.split_of(s) for _, s in RS.jobs()}
    rows, nreg = {}, {}
    arms = {"frozen": lambda s: FROZEN_ROOT / s / "bundle" / f"{s}.npz"}
    for v in ("global", "local"):
        arms[f"b_{v}"] = (lambda vv: lambda s: ROOT_O / f"b_{vv}_s3" / s / "bundle" / f"{s}.npz")(v)
    for s in sel[3]:
        txt = subprocess.run(["git", "show", f"{SRC.ANNOTATIONS_TAG}:metrics/annotations/{s}.json"], cwd=RS.CODEBASE, check=True,
                             capture_output=True, text=True).stdout
        pairs = [p for p in json.loads(txt)["pairs"] if RSE.kind(p)]
        Gs = {}
        nreg[s] = {}
        for k, f in arms.items():
            with np.load(f(s)) as z:
                Gs[k] = z["group_ids"]
            nreg[s][k] = int(len(np.unique(Gs[k])))
        rows[s] = [dict(kind=RSE.kind(p), same={k: RSE.patch_label(G, p["A"]["x"], p["A"]["y"], p["A"]["r"]) ==
                                                RSE.patch_label(G, p["B"]["x"], p["B"]["y"], p["B"]["r"]) for k, G in Gs.items()}) for p in pairs]
    res = dict(selected=sel, n_regions=nreg, scopes={})
    sense = {"m": "sep", "b": "sep", "i": "tog"}
    for s, st in sel.items():
        for scn, stems in (("selected", st), ("selected_val", [x for x in st if split[x] == "val"]), ("selected_train", [x for x in st if split[x] == "train"])):
            idx = np.random.default_rng(0).integers(0, len(stems), (2000, len(stems)))
            e = {}
            for k in arms:
                e[k] = {}
                for kd, sn in sense.items():
                    val_of = lambda r, kk: (not r["same"][kk]) if sn == "sep" else r["same"][kk]
                    den = np.array([sum(r["kind"] == kd for r in rows[x]) for x in stems], float)
                    num = np.array([sum(r["kind"] == kd and val_of(r, k) for r in rows[x]) for x in stems], float)
                    nb = np.array([sum(r["kind"] == kd and val_of(r, "frozen") for r in rows[x]) for x in stems], float)
                    e[k][kd] = dict(RSE.share_ci(num, den, idx), delta=RSE.diff_ci(num - nb, den, idx), n=int(den.sum()))
                e[k]["median_regions"] = float(np.median([nreg[x][k] for x in stems]))
            res["scopes"][f"s{s}_{scn}"] = dict(n_images=len(stems), arms=e)
    (ROOT_O / "regions_results.json").write_text(json.dumps(res, indent=1, default=float))
    L = ["# Arm (b) region outcomes on the selected images (oracle; information only). Shares %, Δ pp against frozen.", ""]
    for sc, E in res["scopes"].items():
        e = E["arms"]
        L += [f"## {sc} ({E['n_images']} images)", "",
              "| arm | m separated (Δ) | b separated (Δ) | i together (Δ) | median regions / image |", "|---|---|---|---|---|"]
        for k, x in e.items():
            c = lambda q: f"{RSE.pc(x[q])} ({RSE.pc(x[q]['delta'], True)}) n {x[q]['n']}"
            L.append(f"| {k} | {c('m')} | {c('b')} | {c('i')} | {x['median_regions']:.0f} |")
        L.append("")
    L += ["## Regions per image", "", "| image | split | frozen | b_global | b_local |", "|---|---|---|---|---|"]
    L += [f"| {s} | {split[s]} | {n['frozen']} | {n['b_global']} | {n['b_local']} |" for s, n in nreg.items()]
    (ROOT_O / "regions_tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("chain", "eval"))
    ap.add_argument("--v", choices=("global", "local"))
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    chain(a.v, a.workers) if a.cmd == "chain" else evaluate()


if __name__ == "__main__":
    main()
