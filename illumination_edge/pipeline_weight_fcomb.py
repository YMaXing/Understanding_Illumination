#!/usr/bin/env python3
"""Pipeline study hand-off (GPU session): exporter for the two combined-fusion arms, c_fcomb_q02 and c_fcomb_q05
(fuse_comb.py; screen bf6cca1 on branch training). Same record format, output folder, register and pinning as
pipeline_weight_contour_d.py's c_fuse arms. log_chromaticity env, label-free:

    illumination_edge/run.sh pipeline_weight_fcomb.py export   --arm c_fcomb_q05 [--stems S ...] [--out DIR] [--workers 4]
    illumination_edge/run.sh pipeline_weight_fcomb.py register --arm c_fcomb_q05      # writes the manifest; pin its SHA-256
    illumination_edge/run.sh pipeline_weight_fcomb.py verify   --arm c_fcomb_q05 [--out DIR]   # train only: vs the screen

R = c's registered R (c_disc_conf), set to 0 within 5 px of the c-relaxed k = 7 centres whose P(material) under the
combined model >= the arm's threshold, strictly nearer them than the other centres (exact distances, ties kept) -
fuse_run's zero rule, unchanged. Train images: their fold's model (out of fold); every other image: the all-60 refit.
verify (train 60 only; reads the train annotations to locate pairs, as pipeline_weight_contour_d.py verify does):
  1. every node's 44 inputs from the export path equal the screen's stored inputs (round 9's 13 cues + cfuse_comb's 31);
  2. every train pair's value from the exported R equals the screen's rows.json value for the setting (|diff| <= 1e-6);
  3. the counts recomputed from those values (material pairs caught, shadow pairs lost) equal the screen's results.json.
"""

import argparse
import json
import multiprocessing
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import pipeline_weight_contour_d as PW

PB, WE, C = PW.PB, PW.WE, PW.C
ARMS = ("c_fcomb_q02", "c_fcomb_q05")


def R_fcomb(stem, p):
    import contour_on_d as X
    import fuse_comb as FC
    for name, h in p["model_files_sha256"].items():
        if WE.sha(FC.MODEL_DIR / f"{name}.json") != h:
            raise SystemExit(f"c_fcomb model file {name}.json differs from the pinned SHA-256")
    Rc = PW.arm_R_checked("c_disc_conf", stem)
    return FC.node_map(stem, Rc, X.manifests(), p["q"])


def one(job):
    arm, stem, out = job
    cv2.setNumThreads(1)
    cfg = WE.load_weight_config(PW.cfg_path(arm), require_pinned=False)
    R, info = R_fcomb(stem, cfg["params"])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{stem}.npz", R=R)
    (out / f"{stem}.json").write_text(json.dumps(dict(stem=stem, weight_config=WE.record(cfg), entry=WE.entry(R), info=info,
                                                      code=dict(pipeline_weight_fcomb=WE.sha(Path(__file__)),
                                                                fuse_comb=WE.sha(Path(__file__).with_name("fuse_comb.py")))), indent=1))
    return stem, info


def export(arm, stems, out, workers):
    stems = stems or PB.all80()
    d = PW.out_dir(arm, out)
    with ProcessPoolExecutor(min(workers, 4), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(one, [(arm, s, str(d)) for s in stems]))
    print(json.dumps(dict(arm=arm, out=str(d), images=len(res)), indent=1))


def _check_inputs(stem):
    import contour_on_d as X
    import fuse_comb as FC
    import fuse_run as FR
    Rc = PW.arm_R_checked("c_disc_conf", stem)
    r, c, V = FC.node_inputs(stem, Rc, X.manifests())
    f9, fs = np.load(FR.OUT9 / "feats" / f"{stem}.npz"), np.load(FC.SCREEN / "feats" / f"{stem}.npz")
    if not (np.array_equal(r, f9["r"]) and np.array_equal(c, f9["c"])):
        return stem, dict(nodes_equal=False)
    ref = np.concatenate([f9["Xn"], fs["Sn"]], 1)
    nan_eq = bool(np.array_equal(np.isnan(V), np.isnan(ref)))
    dmax = float(np.max(np.abs(np.nan_to_num(V) - np.nan_to_num(ref)), initial=0.0))
    return stem, dict(nodes_equal=True, nodes=int(len(r)), nan_pattern_equal=nan_eq, max_abs_input_diff=dmax)


def verify(arm, out, workers):
    import contour_on_d as X
    import fuse_comb as FC
    import m_confusion as MC
    import material_trace as MT
    import sobel_base_run as SBR
    d = PW.out_dir(arm, out)
    key = arm.split("_")[-1]
    st = PB.split_table()
    train = sorted(s for s, r in st.items() if r["split"] == "train")
    with ProcessPoolExecutor(min(workers, 4), mp_context=multiprocessing.get_context("spawn")) as ex:
        inp = dict(ex.map(_check_inputs, train))
    rows = {(q["image"], q["id"]): q for q in json.loads((FC.SCREEN / "rows.json").read_text())}
    res_screen = json.loads((FC.SCREEN / "results.json").read_text())["arms"][key]["combined"]["counts"]
    res, vals = {}, []
    for s in train:
        R = np.load(d / f"{s}.npz")["R"]
        relax = 1.0 - WE.shape(R)[0].astype(np.float64)
        txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{s}.json"], cwd=SBR.ROOT, check=True,
                             capture_output=True, text=True).stdout
        ones = np.ones(R.shape, bool)
        dmax = 0.0
        for p in json.loads(txt)["pairs"]:
            if p["type"] not in X.TYPES:
                continue
            b = MC.seg_hits(MT.qd(p), ones)
            q = rows[(s, p["id"])]
            v = float(relax[b[:, 0], b[:, 1]].max())
            dmax = max(dmax, abs(v - q["v"][key]))
            vals.append((q["type"], q["d"], v))
        res[s] = dict(inp[s], pair_max_abs=dmax)
    caught = sum(1 for t, dd, v in vals if t == "m" and dd >= X.RHO and v < X.RHO)
    lost = sum(1 for t, dd, v in vals if t == "i" and dd >= X.RHO and v < X.RHO)
    summ = dict(arm=arm, images=len(res), nodes_equal_all=all(v["nodes_equal"] for v in res.values()),
                nan_pattern_equal_all=all(v.get("nan_pattern_equal", False) for v in res.values()),
                max_abs_input_diff=max(v.get("max_abs_input_diff", np.inf) for v in res.values()),
                pair_max_abs=max(v["pair_max_abs"] for v in res.values()),
                counts=dict(caught_m=caught, lost_i=lost), counts_screen=dict(caught_m=res_screen["caught_m"], lost_i=res_screen["lost_i"]))
    summ["passed"] = bool(summ["nodes_equal_all"] and summ["nan_pattern_equal_all"] and summ["max_abs_input_diff"] <= 1e-9
                          and summ["pair_max_abs"] <= 1e-6 and summ["counts"] == summ["counts_screen"])
    (d / "verify.json").write_text(json.dumps(dict(summary=summ, images=res), indent=1))
    print(json.dumps(summ, indent=1))
    if not summ["passed"]:
        raise SystemExit(f"{arm}: verify FAILED")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("export", "register", "verify"))
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--stems", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.arm, a.stems, a.out, a.workers)
    elif a.cmd == "register":
        PW.register(a.arm, a.out)
    else:
        verify(a.arm, a.out, a.workers)


if __name__ == "__main__":
    main()
