#!/usr/bin/env python3
"""Ceiling contour integration (METRICS.md "Ceiling contour integration: contour voting, stripe filling and regions").
log_chromaticity env, at most 4 workers (two other sessions share the machine):

    illumination_edge/run.sh contour_run.py dense             # label-free: ceiling v2 calls A, B, C at every k = 7 edge centre
    illumination_edge/run.sh contour_run.py gate_dense        # dense path reproduces the v2 Stage 1 calls at pair points that are centres
    illumination_edge/run.sh contour_run.py contours          # label-free: contours (omega x g), voted masks (48), stripes; manifest
    illumination_edge/run.sh contour_run.py pairs             # Stage 1 pair readouts (48 settings + references), top three
    illumination_edge/run.sh contour_run.py submasks          # label-free: subtraction masks for the top three; manifest
    illumination_edge/run.sh contour_run.py eval_sub          # subtraction readouts against the discrete candidate
    illumination_edge/run.sh contour_run.py spots | tables

Decision scope: val without taiwei_cui_084 (c49faf1); val with 084 beside. Nothing is adopted.
"""

import argparse
import hashlib
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import ceiling2_run as C2
import ceiling_run as R1
import common as C
import sobel_base_run as SBR
from edges import ceiling as CE      # noqa: E402
from edges import shadow_isd as SI   # noqa: E402

OUT = C.OUT / "ceiling_contour"
WORKERS = 4
CEIL = {"A": "sh0_rs-_d0.1_L75_H90_a0.2_b0.1_g1.5_bs",
        "B": "sh0_rs-_d0.1_L75_H90_a0.2_b0.2_g1.3_bs",
        "C": "sh0_rs-_d0.1_L75_H95_a0.2_b0.1_g1.3_bs"}
POOLKEY = "sh0_d0.1"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def stems():
    return [s for _, s in SBR.jobs()]


# ---------------------------------------------------------------- dense calls (label-free)
def dense_one(stem):
    cv2.setNumThreads(1)
    t0 = time.time()
    D = C2.image_data(stem)
    cen = SI.edge_centres(D["vmag7"], D["e7"])
    rows, cols = np.nonzero(cen)
    L, refP, E, NP, r, ang = C2.point_quantities(D, rows, cols, {}, [POOLKEY])
    calls = np.stack([C2.calls_for(L, refP, E, r, CEIL[k]) for k in "ABC"]).astype(np.int8)
    p = OUT / "dense" / f"{stem}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, rows=rows.astype(np.int32), cols=cols.astype(np.int32), calls=calls, cls=L["cls"].astype(np.int8),
                        beta=L["beta"].astype(np.float32), pol=L["pol"].astype(np.float32), W=L["W"].astype(np.float32),
                        W_cens=L["W_cens"].astype(bool), tl=L["tl"].astype(np.float32), tr=L["tr"].astype(np.float32),
                        lev_ok=L["lev_ok"].astype(bool), r=r.astype(np.float32), ang=ang.astype(np.float32),
                        npool=NP[POOLKEY].astype(np.int32), shape=np.array(cen.shape, np.int32))
    return stem, dict(n_centres=int(len(rows)), n_called={k: int((calls[i] == CE.MATERIAL).sum()) for i, k in enumerate("ABC")},
                      t_s=time.time() - t0)


def dense():
    J = stems()
    t0 = time.time()
    (OUT / "dense").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = {}
        for s, st in ex.map(dense_one, J):
            res[s] = st
            print(f"{s}: {st['n_centres']} centres, {st['t_s']:.0f} s ({len(res)}/{len(J)})", flush=True)
    man = OUT / "dense_sha256.txt"
    man.write_text("".join(f"{sha(OUT / 'dense' / f'{s}.npz')}  ./dense/{s}.npz\n" for s in sorted(J)))
    (OUT / "dense_stats.json").write_text(json.dumps(dict(wall_s=time.time() - t0, workers=WORKERS, per_image=res), indent=1))
    print(f"dense {(time.time() - t0) / 60:.1f} min; manifest {sha(man)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("dense",))
    a = ap.parse_args()
    dict(dense=dense)[a.cmd]()


if __name__ == "__main__":
    main()
