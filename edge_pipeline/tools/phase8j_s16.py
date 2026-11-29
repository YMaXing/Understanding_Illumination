#!/usr/bin/env python3
"""Phase 8j Part 3 helper (runs in the step detector's environment, edges/.venv, which has scikit-image): the step
detector's own σ = 16 two-sided response at given pixels, float32 (edges/step_edges._accept's step test without its
Canny and threshold stages): preprocess to log luma; direction from smooth_and_gradient at σ; S_a with a = max(σ, a_min);
|S_a(x + d n) − S_a(x − d n)|, d = d_mult · a. Available iff both sample points lie inside the image.

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 edges/.venv/bin/python edge_pipeline/tools/phase8j_s16.py JOBS.json WORKERS
JOBS.json: [{"stem", "image", "pts": <npz with rr, cc>, "out": <npz>}]; writes s16 (float32) and avail (bool).
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
SIGMA = 16.0


def one(job):
    from edges.canny_edges import load_tiff, preprocess, smooth_and_gradient
    from edges.step_edges import StepConfig
    cfg = StepConfig()
    image, _ = load_tiff(job["image"])
    planes, valid, _ = preprocess(image, cfg)
    L = planes[0]
    H, W = L.shape
    with np.load(job["pts"]) as z:
        rr, cc = z["rr"].astype(np.float64), z["cc"].astype(np.float64)
    S, gr, gc, _, _ = smooth_and_gradient(L, valid, SIGMA)
    a = max(SIGMA, cfg.a_min)
    Sa = S if a == SIGMA else smooth_and_gradient(L, valid, a)[0]
    d = cfg.d_mult * a
    ir, ic = rr.astype(int), cc.astype(int)
    g1, g2 = gr[ir, ic], gc[ir, ic]
    n = np.hypot(g1, g2) + 1e-12
    nr, nc = g1 / n, g2 / n
    pr, pc, qr, qc = rr + d * nr, cc + d * nc, rr - d * nr, cc - d * nc
    P = ndi.map_coordinates(Sa, [pr, pc], order=1, mode="nearest")
    Q = ndi.map_coordinates(Sa, [qr, qc], order=1, mode="nearest")
    inside = lambda r_, c_: (r_ >= 0) & (r_ <= H - 1) & (c_ >= 0) & (c_ <= W - 1)
    avail = inside(pr, pc) & inside(qr, qc)
    np.savez_compressed(job["out"], s16=np.abs(P - Q).astype(np.float32), avail=avail, shape=np.array([H, W]))
    return job["stem"]


if __name__ == "__main__":
    import multiprocessing
    jobs = json.loads(Path(sys.argv[1]).read_text())
    with ProcessPoolExecutor(int(sys.argv[2]), mp_context=multiprocessing.get_context("spawn")) as ex:
        print(len(list(ex.map(one, jobs))))
