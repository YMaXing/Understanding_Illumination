#!/usr/bin/env python3
"""Screen 2a prep (report only): tone-mapped solved R PNGs of configuration 3 and arm c (train 60 + 039) for SAM 2.1
base-plus, with the phase8i tone map and the phase8i_sam.py settings of round 7 (run separately in segmodel/.venv, CPU).

    illumination_edge/run.sh iter_sam_prep.py [--workers 4]
Writes outputs/contour_on_d/iter/sam_r/<arm>/png/<stem>.png, jobs.json and sources.json.
"""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import cv2

import contour_on_d as X
import iter_common as IC

OUT = X.OUT / "iter" / "sam_r"


def one(job):
    cv2.setNumThreads(1)
    arm, stem = job
    I = IC.image(stem)
    lR, _, f, h = IC.solved(arm, stem)
    v = IC.tone(lR, IC.valid(I))
    p = OUT / arm / "png" / f"{stem}.png"
    cv2.imwrite(str(p), v[..., ::-1])
    return arm, stem, dict(source=f, source_sha256=h, png_sha256=IC.sha(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    ss = IC.stems() + [IC.DEV]
    for arm in IC.ARMS:
        (OUT / arm / "png").mkdir(parents=True, exist_ok=True)
        (OUT / arm / "masks").mkdir(parents=True, exist_ok=True)
    jobs = [(arm, s) for s in ss for arm in IC.ARMS]
    with ProcessPoolExecutor(min(a.workers, 4), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(one, jobs))
    src = {}
    for arm, s, d in res:
        src.setdefault(arm, {})[s] = d
    (OUT / "sources.json").write_text(json.dumps(src, indent=1))
    # 039 first, then train, alternating arms, so a partial run is still usable
    order = [IC.DEV] + IC.stems()
    jl = [dict(stem=s, png=str(OUT / arm / "png" / f"{s}.png"), out=str(OUT / arm / "masks" / f"{s}.npz")) for s in order for arm in IC.ARMS]
    (OUT / "jobs.json").write_text(json.dumps(jl, indent=1))
    print(len(jl), "jobs")


if __name__ == "__main__":
    main()
