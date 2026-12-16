#!/usr/bin/env python3
"""Pipeline study, c_ceil / c_lvl evaluation (DECISIONS 95fef91), step 1: pair relaxations of c_ceil and c_lvl on the 80
train + val images (the maximum over each annotated pair's band of 1 − w(R), as every pair readout; c and configuration 3
come from weights/export_pairs.json). Reads annotations: train / val only, never test. log_chromaticity env:

    illumination_edge/run.sh ../training/tools/cceil_relax.py
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

CB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CB / "illumination_edge"))
import pipeline_weights as PW  # noqa: E402

OUT = PP.root("pipeline_study") / "eval" / "cceil"
ARMS = ["c_ceil", "c_lvl"]          # --arms / --out override (c_fuse: eval/cfuse)


def one(job):
    s, arms = job
    import cv2
    cv2.setNumThreads(1)
    st = PW.SG.SBR.split_map()
    if st[s] not in ("train", "val"):
        raise SystemExit(f"{s}: train / val only")
    out = {}
    for arm in arms:
        R = np.load(PW.OUTW / arm / f"{s}.npz")["R"]
        x = 1.0 - PW.WE.shape(R)[0].astype(np.float64)
        pairs, bands = PW.pair_bands(s, R.shape)
        out[arm] = [dict(id=p["id"], type=p["type"], value=float(x[b[:, 0], b[:, 1]].max())) for p, b in zip(pairs, bands)]
    return s, out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*")
    ap.add_argument("--out")
    a = ap.parse_args()
    global OUT
    if a.arms:
        ARMS[:] = a.arms
    if a.out:
        OUT = PP.root("pipeline_study") / "eval" / a.out
    st = PW.SG.SBR.split_map()
    stems = sorted(s for s, v in st.items() if v in ("train", "val"))
    with ProcessPoolExecutor(6, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(one, [(s, tuple(ARMS)) for s in stems]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pair_relax.json").write_text(json.dumps(res))
    print(len(res), "images")


if __name__ == "__main__":
    main()
