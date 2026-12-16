#!/usr/bin/env python3
"""Pipeline study, e_step evaluation (DECISIONS 888b9a8), step 1: pair relaxations of e and the four e_step settings on
the 12 screening images (train), as cceil_relax: the maximum over each annotated pair's band of 1 - w(R). Reads train
annotations of screen12 only. log_chromaticity env:

    illumination_edge/run.sh ../training/tools/estep_relax.py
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

OUT = PP.root("pipeline_study") / "eval" / "estep"
ARMS = ["e_sobel_cont", "e_step_r03_k08", "e_step_r03_k16", "e_step_r05_k08", "e_step_r05_k16"]
SETS = CB / "edge_pipeline" / "configs" / "pipeline_study" / "imagesets.json"


def one(s):
    import cv2
    cv2.setNumThreads(1)
    if PW.SG.SBR.split_map()[s] != "train":
        raise SystemExit(f"{s}: train only")
    out = {}
    for arm in ARMS:
        R = np.load(PW.OUTW / arm / f"{s}.npz")["R"]
        x = 1.0 - PW.WE.shape(R)[0].astype(np.float64)
        pairs, bands = PW.pair_bands(s, R.shape)
        out[arm] = [dict(id=p["id"], type=p["type"], value=float(x[b[:, 0], b[:, 1]].max())) for p, b in zip(pairs, bands)]
    return s, out


def main():
    stems = json.loads(SETS.read_text())["sets"]["screen12"]
    with ProcessPoolExecutor(6, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(one, stems))
    # e's values must equal those of the e2 evaluation (same R files, same readout)
    e2 = json.loads((OUT.parent / "e2" / "pair_relax.json").read_text())
    same = all(res[s]["e_sobel_cont"] == e2[s]["e_sobel_cont"] for s in stems)
    if not same:
        raise SystemExit("e's pair relaxations differ from eval/e2/pair_relax.json")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pair_relax.json").write_text(json.dumps(res))
    print(len(res), "images; e equals eval/e2's pair relaxations:", same)


if __name__ == "__main__":
    main()
