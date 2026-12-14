#!/usr/bin/env python3
"""Pipeline study: decisive-d smoothness-weight arms (DECISIONS, strength checks 23f6e14, item 5; direction from the
Stage 6 val diagnosis; parameters chosen on train only; any val check is not independent). For the evaluation session
to export R, register, and build bundles with pipeline_bundles.py, once the owner approves solves. log_chromaticity env,
label-free:

    illumination_edge/run.sh pipeline_weight_decisive.py export   --arm d_dec_t0.6 [--stems S ...] [--out DIR] [--workers 4]
    illumination_edge/run.sh pipeline_weight_decisive.py register --arm d_dec_t0.6 [--out DIR]   # writes the manifest; pin its SHA-256
    illumination_edge/run.sh pipeline_weight_decisive.py verify   --arm d_dec_t0.8 --out DIR     # train only: pair readouts

Rule (R = the relaxation map before shaping; weight = configuration 3's shaping, as every arm):
  d_dec_t{t}   R' = 1 where 1 - w(R_d) >= t (the pair readout's relaxation, <= 0.95), else R' = R_d
               (R_d = d_soft_conf's registered R). A pair d relaxes at >= t reads 0.95; below t it is unchanged.
"""

import argparse
import json
import multiprocessing
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import common as C
import pipeline_weight_contour_d as PWC

PB, WE = PWC.PB, PWC.WE
ARMS = ("d_dec_t0.5", "d_dec_t0.6", "d_dec_t0.7", "d_dec_t0.8")


def cfg_path(arm):
    return PB.CFG_DIR / "weights" / f"{arm}.json"


def relax_of(R):
    """The relaxation as every arm's pair readout reads it (pipeline_weights.readout for the non-e arms)."""
    return 1.0 - WE.shape(R)[0].astype(np.float64)


def R_decisive(stem, p):
    Rd = PWC.arm_R_checked("d_soft_conf", stem)
    M = relax_of(Rd) >= p["t"]
    return np.where(M, np.float32(1.0), Rd).astype(Rd.dtype), dict(saturated_px=int(M.sum()))


def one(job):
    arm, stem, out = job
    cv2.setNumThreads(1)
    cfg = WE.load_weight_config(cfg_path(arm), require_pinned=False)
    R, info = R_decisive(stem, cfg["params"])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{stem}.npz", R=R)
    (out / f"{stem}.json").write_text(json.dumps(dict(stem=stem, weight_config=WE.record(cfg), entry=WE.entry(R), info=info,
                                                      code=dict(pipeline_weight_decisive=WE.sha(Path(__file__)))), indent=1))
    return stem, info


def export(arm, stems, out, workers):
    stems = stems or PB.all80()
    d = PWC.out_dir(arm, out)
    with ProcessPoolExecutor(min(workers, 4), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(one, [(arm, s, str(d)) for s in stems]))
    print(json.dumps(dict(arm=arm, out=str(d), images=len(res)), indent=1))


def register(arm, out):
    cfg = WE.load_weight_config(cfg_path(arm), require_pinned=False)
    d = PWC.out_dir(arm, out)
    ent = {}
    for s in PB.all80():
        R = np.load(d / f"{s}.npz")["R"]
        rec = json.loads((d / f"{s}.json").read_text())
        if WE.entry(R) != rec["entry"] or rec["weight_config"]["param_hash"] != cfg["param_hash"]:
            raise SystemExit(f"{s}: file differs from its export record")
        ent[s] = dict(WE.entry(R), file_sha256=WE.sha(d / f"{s}.npz"))
    print(arm, "manifest SHA-256 to pin:", WE.write_manifest(cfg, ent, d / "manifest.json"))


def verify(arm, out):
    """Train only: every annotated pair's readout on the exported R equals 0.95 where d's export value is >= t, and d's
    export value below t (within 1e-6)."""
    import m_confusion as MC
    import material_trace as MT
    import sobel_base_run as SBR
    t = json.loads(cfg_path(arm).read_text())["params"]["t"]
    d = Path(out)
    st = PB.split_table()
    train = sorted(s for s, r in st.items() if r["split"] == "train")
    exp = json.loads((PB.OUTW / "export_pairs.json").read_text())
    res = {}
    for s in train:
        x = relax_of(np.load(d / f"{s}.npz")["R"])
        dv = {r["id"]: r["value"] for r in exp[s]["d_soft_conf"]}
        txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{s}.json"], cwd=SBR.ROOT, check=True,
                             capture_output=True, text=True).stdout
        ones = np.ones(x.shape, bool)
        dmax, n, nsat = 0.0, 0, 0
        for p in json.loads(txt)["pairs"]:
            if p["type"] not in ("i", "m", "b"):
                continue
            b = MC.seg_hits(MT.qd(p), ones)
            want = 0.95 if dv[p["id"]] >= t else dv[p["id"]]
            nsat += dv[p["id"]] >= t
            dmax = max(dmax, abs(float(x[b[:, 0], b[:, 1]].max()) - want))
            n += 1
        res[s] = dict(pairs=n, saturated_pairs=int(nsat), pair_max_abs=dmax)
    summ = dict(arm=arm, t=t, images=len(res), pairs=sum(v["pairs"] for v in res.values()),
                saturated_pairs=sum(v["saturated_pairs"] for v in res.values()), pair_max_abs=max(v["pair_max_abs"] for v in res.values()))
    summ["passed"] = bool(summ["pair_max_abs"] <= 1e-6)
    (d / "verify.json").write_text(json.dumps(dict(summary=summ, images=res), indent=1))
    print(json.dumps(summ, indent=1))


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
        register(a.arm, a.out)
    else:
        verify(a.arm, a.out)


if __name__ == "__main__":
    main()
