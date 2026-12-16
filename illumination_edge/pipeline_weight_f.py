#!/usr/bin/env python3
"""Pipeline study: the sixth smoothness-weight arm, f_cand_ceiling = "discrete candidate + ceiling contour" (owner, added
after Stage 1's registration; METRICS.md "Pipeline study, Stage 0: arm f"). log_chromaticity env, label-free maps:

    illumination_edge/run.sh pipeline_weight_f.py export [--workers 7]   # R maps, mask gates, pair gate
    illumination_edge/run.sh pipeline_weight_f.py register               # the manifest to pin

m1' = the discrete candidate's m1 (thin_veto veto_w8_stageA) OR the voted ceiling mask C of setting C_w40_g0_v0.3_L10
(<Project>/pipeline_study/bundles/ceiling_contour__material, manifest ceiling_contour__all80.json 53112e2d...);
illum = raw & ~(dist_to(m1') <= 4); R = policy.illum_relaxation_edt(illum, 2, 1); weight = configuration 3's shaping.
Gates:
  * masks: m1' and illum equal the research session's stored m1 and illum bit for bit (every image);
  * pair: near_segment(pair, illum) per i / m / b pair, aggregated with the research session's own readout code
    (shadow_guards.block against the candidate, ceiling_run.unrelaxed_thin, per ceiling_run.scopes), equals its stored
    results_sub.json for C_w40_g0_v0.3_L10 exactly (values and CIs), and the spot calls match.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import json
import multiprocessing
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import ceiling_run as R1
import common as C
import m_confusion as MC
import material_trace as MT
import pairs_score as PS
import pipeline_weights as PW
import shadow_guards as SG
import sobel_base_run as SBR

PO, WE = PW.PO, PW.WE
ARM = "f_cand_ceiling"
SID = "C_w40_g0_v0.3_L10"
CFG = PW.CFG_DIR / f"{ARM}.json"
OUT = PW.OUTW / ARM
PROJECT = PP.root("project")  # project folder (project_paths.py)
STORED = PP.legacy("codebase-contour") / "illumination_edge" / "outputs" / "ceiling_contour" / "results_sub.json"
STORED_SHA = "6a6b9df06b26c2717ee0"            # prefix pinned in the research session's results entry (b95ffba)


def masks(stem, p):
    m = p["material"]
    root = C.CODEBASE
    cand_f = root / m["cand_dir"] / f"{stem}.npz"
    tv = {}
    for line in (root / m["cand_manifest"]).read_text().splitlines():
        h, _, name = line.partition("  ")
        tv[name.strip()] = h
    if WE.sha(root / m["cand_manifest"]) != m["cand_manifest_sha256"] or tv.get(f"./{Path(m['cand_dir']).name}/{stem}.npz") != WE.sha(cand_f):
        raise SystemExit(f"{cand_f}: not the registered candidate mask")
    man_p = (root / m["ceiling_manifest"]).resolve()
    if WE.sha(man_p) != m["ceiling_manifest_sha256"]:
        raise SystemExit("ceiling manifest differs from the pinned 53112e2d...")
    ce_f = (root / m["ceiling_dir"]).resolve() / f"{stem}.npz"
    if json.loads(man_p.read_text())["files"][f"bundles/ceiling_contour__material/{stem}.npz"] != WE.sha(ce_f):
        raise SystemExit(f"{ce_f}: differs from the ceiling manifest")
    m1c = np.load(cand_f)[m["cand_key"]].astype(bool)
    Z = np.load(ce_f)
    Cm, m1_their, il_their = Z[m["ceiling_key"]].astype(bool), Z["m1"].astype(bool), Z["illum"].astype(bool)
    raw = np.load(root / p["subtraction"]["raw"] / f"{stem}.npz")["illum"].astype(bool)
    m1p = m1c | Cm
    il = raw & ~(C.dist_to(m1p) <= float(p["subtraction"]["tol"]))
    g = dict(m1_equals_stored=bool(np.array_equal(m1p, m1_their)), illum_equals_stored=bool(np.array_equal(il, il_their)),
             n_C=int(Cm.sum()), illum_removed_vs_cand=int((np.load(cand_f)["illum"].astype(bool) & ~il).sum()))
    return il, dict(gates=g, cand_m1=WE.sha(cand_f), ceiling=WE.sha(ce_f))


def one(job):
    stem, thin = job
    cv2.setNumThreads(1)
    p = WE.load_weight_config(CFG, require_pinned=False)["params"]
    il, info = masks(stem, p)
    R = PO.illum_relaxation_edt(il.astype(np.float32), p["band"]["r0"], p["band"]["sigma"])
    cand_il = np.load(C.CODEBASE / p["material"]["cand_dir"] / f"{stem}.npz")["illum"].astype(bool)
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    relax = 1.0 - PO.transfer(R, WE.GAMMA, WE.W_MIN).astype(np.float64)
    ones = np.ones(il.shape, bool)
    rows = []
    for q0 in json.loads(txt)["pairs"]:
        if q0["type"] not in ("i", "m", "b"):
            continue
        q = MT.qd(q0)
        b = MC.seg_hits(q, ones)
        v = relax[b[:, 0], b[:, 1]]
        j = int(np.argmax(v))
        rows.append(dict(image=stem, id=q0["id"], type=q0["type"], mx=(q0["A"]["x"] + q0["B"]["x"]) / 2,
                         my=(q0["A"]["y"] + q0["B"]["y"]) / 2, thin=bool(thin.get(q0["id"], False)),
                         F={"cand": bool(PS.near_segment(q, cand_il)), "f": bool(PS.near_segment(q, il))},
                         relax_max=float(v[j]), at=[int(b[j, 0]), int(b[j, 1])]))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{stem}.npz", R=R)
    cfg = WE.load_weight_config(CFG, require_pinned=False)
    (OUT / f"{stem}.json").write_text(json.dumps(dict(stem=stem, weight_config=WE.record(cfg), entry=WE.entry(R), info=info,
                                                      code=dict(pipeline_weight_f=WE.sha(Path(__file__)))), indent=1))
    return stem, rows, info


def export(workers):
    stems = [s for _, s in SBR.jobs()]
    thin = {}
    for line in open(SG.V2):
        r = json.loads(line)
        if r["type"] == "i":
            thin.setdefault(r["image"], {})[r["id"]] = bool(r["beta"] >= 0.5 and r["W"] <= 10.0)
    t0 = time.time()
    with ProcessPoolExecutor(min(workers, 8), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(one, [(s, thin.get(s, {})) for s in stems]))
    recs = {s: rows for s, rows, _ in res}
    mask_gates = {s: inf["gates"] for s, _, inf in res}
    stored_raw = STORED.read_bytes()
    stored = json.loads(stored_raw)
    ref = stored["configs"][SID]
    pair = {}
    for sc, st in R1.scopes().items():
        x = SG.block(recs, st, "f", "cand")
        x["thin_unrelaxed"] = R1.unrelaxed_thin(recs, st, "f")
        mine = json.loads(json.dumps(x, default=float))
        theirs = {k: ref[sc][k] for k in mine}
        pair[sc] = dict(equal=mine == theirs, net=mine["net"], stored_net=theirs["net"])
    spots = {(r["image"], r["id"]): r[SID] for r in stored["spot"]}
    spot_ok = all(next(x for x in recs[s] if x["id"] == i)["F"]["f"] == v for (s, i), v in spots.items())
    summ = dict(images=len(res), wall_s=time.time() - t0, stored=str(STORED), stored_sha256=WE.sha(STORED),
                stored_sha_prefix_ok=WE.sha(STORED).startswith(STORED_SHA),
                masks_equal_all=all(g["m1_equals_stored"] and g["illum_equals_stored"] for g in mask_gates.values()),
                masks_failed=[s for s, g in mask_gates.items() if not (g["m1_equals_stored"] and g["illum_equals_stored"])],
                pair_gate=pair, pair_gate_all=all(v["equal"] for v in pair.values()), spots_equal=spot_ok, n_spots=len(spots),
                median_C=float(np.median([g["n_C"] for g in mask_gates.values()])),
                median_illum_removed=float(np.median([g["illum_removed_vs_cand"] for g in mask_gates.values()])))
    summ["passed"] = bool(summ["masks_equal_all"] and summ["pair_gate_all"] and spot_ok and summ["stored_sha_prefix_ok"])
    (OUT / "export.json").write_text(json.dumps(summ, indent=1, default=float))
    (OUT / "export_pairs.json").write_text(json.dumps(recs))
    print(json.dumps({k: v for k, v in summ.items() if k != "pair_gate"}, indent=1, default=float))
    print(json.dumps({k: (v["equal"], round(100 * v["net"]["v"], 2), [round(100 * c, 2) for c in v["net"]["ci"]]) for k, v in pair.items()}))


def register():
    cfg = WE.load_weight_config(CFG, require_pinned=False)
    if not json.loads((OUT / "export.json").read_text())["passed"]:
        raise SystemExit("the arm f gates did not pass: not registered")
    ent = {}
    for s in [s for _, s in SBR.jobs()]:
        R = np.load(OUT / f"{s}.npz")["R"]
        rec = json.loads((OUT / f"{s}.json").read_text())
        if WE.entry(R) != rec["entry"] or rec["weight_config"]["param_hash"] != cfg["param_hash"]:
            raise SystemExit(f"{s}: file differs from its export record")
        ent[s] = dict(WE.entry(R), file_sha256=WE.sha(OUT / f"{s}.npz"))
    print(ARM, WE.write_manifest(cfg, ent, WE.CODEBASE / cfg["reference"]["manifest"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("export", "register"))
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    export(a.workers) if a.cmd == "export" else register()


if __name__ == "__main__":
    main()
