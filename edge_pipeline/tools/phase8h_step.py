#!/usr/bin/env python3
"""Phase 8h Part 2 helper (runs in the step detector's environment, edges/.venv, which has scikit-image).

The step detector's own step test at σ 8, 16, 32 (edges/step_edges._accept without the Canny and threshold stages):
preprocess to log luma, direction from smooth_and_gradient at σ, contrast |S_a(x + d n) − S_a(x − d n)| with
a = max(σ, a_min), d = d_mult · a; the maximum over the pixels within 3 px of each point. Label-free given the points.

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 edges/.venv/bin/python edge_pipeline/tools/phase8h_step.py IN.json OUT.json WORKERS
IN.json: [{"stem", "image", "shape", "points": [[r, c], ...]}]; OUT.json: {stem: [[s8, s16, s32], ...]}.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SIGMAS = (8.0, 16.0, 32.0)


def one(job):
    from edges.canny_edges import load_tiff, preprocess, smooth_and_gradient
    from edges.step_edges import StepConfig
    cfg = StepConfig()
    image, _ = load_tiff(job["image"])
    planes, valid, _ = preprocess(image, cfg)
    L = planes[0]
    H, W = L.shape
    if [H, W] != list(job["shape"]):
        raise ValueError(f"{job['stem']}: detector plane {H}x{W} differs from {job['shape']}")
    win = []
    for r, c in job["points"]:
        R = 3
        rr, cc = np.mgrid[max(int(np.floor(r)) - R, 0):min(int(np.ceil(r)) + R + 1, H), max(int(np.floor(c)) - R, 0):min(int(np.ceil(c)) + R + 1, W)]
        k = (rr - r) ** 2 + (cc - c) ** 2 <= 9.0
        win.append((rr[k].astype(float), cc[k].astype(float)))
    out = np.zeros((len(win), len(SIGMAS)))
    for j, s in enumerate(SIGMAS):
        S, gr, gc, _, _ = smooth_and_gradient(L, valid, s)
        a = max(s, cfg.a_min)
        Sa = S if a == s else smooth_and_gradient(L, valid, a)[0]
        d = cfg.d_mult * a
        for i, (rr, cc) in enumerate(win):
            ir, ic = rr.astype(int), cc.astype(int)
            g1, g2 = gr[ir, ic], gc[ir, ic]
            n = np.hypot(g1, g2) + 1e-12
            nr, nc = g1 / n, g2 / n
            P = ndi.map_coordinates(Sa, [rr + d * nr, cc + d * nc], order=1, mode="nearest")
            Q = ndi.map_coordinates(Sa, [rr - d * nr, cc - d * nc], order=1, mode="nearest")
            out[i, j] = float(np.max(np.abs(P - Q))) if len(rr) else float("nan")
    return job["stem"], out.tolist()


if __name__ == "__main__":
    jobs = json.loads(Path(sys.argv[1]).read_text())
    import multiprocessing
    with ProcessPoolExecutor(int(sys.argv[3]), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(one, jobs))
    Path(sys.argv[2]).write_text(json.dumps(res))
