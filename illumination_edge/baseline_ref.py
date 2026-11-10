#!/usr/bin/env python3
"""Phase 3 reference baseline (comparison only; nothing here is tuned): the set difference
    illum = step edges  minus  pixels within --remove-px (2) of a geometric edge (geom_v1_1 w < thr) or a material edge

    illumination_edge/run.sh baseline_ref.py all      [--workers 8]      # = step, material, combine
    illumination_edge/run.sh baseline_ref.py step     # step detector at its defaults, run in the ../edges uv env
    illumination_edge/run.sh baseline_ref.py material # material_edges.detect at its defaults (own noise fit)
    illumination_edge/run.sh baseline_ref.py combine  # write detection npz folders for bench_score / pairs_score
    ... --tag v2                                     # benchmark v2 (outputs/benchmark_v2 -> det_v2/, material_v2/)

Inputs: the 10 original images and the 180 benchmark images (outputs/benchmark/images). Each benchmark image gets
the ISD map of its source image (manifest column `isd`, resize-512 by default), as every detector does.

Step:      ../edges `python -m edges.run_canny_batch --detector step` with no tuning flags, run from the codebase
           root with `uv run --project ../edges`; its npz (coords, shape) is read back. Outputs in
           outputs/baseline/step/{orig,bench}/.
Material:  log_chromaticity/material_edges.detect(img, isd) with its defaults (alpha 0.06, floor 0.03, lo 2, hi 4,
           and its own estimate_noise), the raw ISD map exactly as its CLI reads it. outputs/baseline/material/.
Combine:   outputs/det/<method>/<name>.npz with bool arrays illum, material (ambiguous: none), where <name> is the
           stem for originals and the manifest id for benchmark images:
             step_raw            illum = raw step edges; material = none (recall reference only)
             ref_w0.5            the reference: step minus (geom w<0.5 or material) within 2 px; material = material
             ref_w0.3, ref_w0.7  the same with geometric thresholds 0.3 / 0.7
             diag_geom_w0.5      step minus geom only (diagnostic: recall lost to the geometric mask)
             diag_mat            step minus material only (diagnostic: recall lost to the material edges)
"""

import argparse
import csv
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import common as C

BASE = C.OUT / "baseline"
BENCH = C.OUT / "benchmark"
DET = C.OUT / "det"
BENCH_SUB = "bench"
MAT = BASE / "material"


def configure(tag=""):
    """Point the module at benchmark `tag` ("" = v1: outputs/benchmark, det/, material/; "v2": outputs/benchmark_v2,
    det_v2/, material_v2/, step/bench_v2/). Originals' step edges (step/orig) are shared; their material edges and
    detections are rewritten per tag, so each det folder is self-contained."""
    global BENCH, DET, BENCH_SUB, MAT
    sfx = f"_{tag}" if tag else ""
    BENCH, DET = C.OUT / f"benchmark{sfx}", C.OUT / f"det{sfx}"
    BENCH_SUB, MAT = f"bench{sfx}", BASE / f"material{sfx}"
EDGES = C.CODEBASE / "edges"


def items(bench=None):
    """(name, image path, isd path, stem) for the originals and every benchmark image."""
    bench = bench or BENCH
    out = [(p.stem, p, C.ISD_DIR / f"{p.stem}_isd.tiff", p.stem) for p in C.list_images()]
    with open(bench / "manifest.csv") as f:
        for r in csv.DictReader(f):
            out.append((r["id"], bench / "images" / f"{r['id']}.tif", Path(r["isd"]), r["stem"]))
    return out


# ---------------------------------------------------------------- step detector (../edges env)
def run_step(args):
    orig_in = BASE / "step" / "_orig_inputs"            # the image folder also holds archived/ subfolders
    orig_in.mkdir(parents=True, exist_ok=True)
    for p in C.list_images():
        link = orig_in / p.name
        if not link.exists():
            link.symlink_to(p)
    for src, dst in ((orig_in, BASE / "step" / "orig"), (BENCH / "images", BASE / "step" / BENCH_SUB)):
        step_batch(src, dst, args.workers)


def step_batch(src, dst, workers):
    """The ../edges step detector at its defaults on every TIFF under src; npz outputs under dst."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    cmd = ["uv", "run", "--project", str(EDGES), "python", "-m", "edges.run_canny_batch", "--detector", "step",
           "--in", str(src), "--out", str(dst), "--workers", str(workers)]
    print(" ".join(cmd), flush=True)
    t = time.time()
    subprocess.run(cmd, cwd=C.CODEBASE, env=env, check=True)
    print(f"  {time.time() - t:.0f} s", flush=True)


def reference_masks(step, mat, w, remove_px=2.0, thrs=(0.5, 0.3, 0.7)):
    """The set-difference methods from one image's step edges, material edges and geom_v1_1 w."""
    near_mat = C.dist_to(mat) <= remove_px
    out = dict(step_raw=step, diag_mat=step & ~near_mat)
    for g in thrs:
        out[f"ref_w{g:g}"] = step & ~((C.dist_to(w < g) <= remove_px) | near_mat)
    out[f"diag_geom_w{thrs[0]:g}"] = step & ~(C.dist_to(w < thrs[0]) <= remove_px)
    return out


def load_step(name, stem, sub=None):
    sub = sub or ("orig" if name == stem else BENCH_SUB)
    z = np.load(BASE / "step" / sub / f"{name}.npz")
    H, W = (int(x) for x in z["shape"])
    m = np.zeros((H, W), bool)
    if len(z["coords"]):
        m[z["coords"][:, 0], z["coords"][:, 1]] = True
    return m, json.loads(str(z["meta"]))["runtime_s"]


# ---------------------------------------------------------------- material edges (material_edges defaults)
def _material_one(job):
    cv2.setNumThreads(1)
    name, img_path, isd_path = job
    out = MAT / f"{name}.npz"
    if out.exists():
        return name, None
    img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)[..., ::-1].copy()     # BGR -> RGB, as its CLI
    isd = cv2.imread(str(isd_path), cv2.IMREAD_UNCHANGED)
    if isd is None or isd.shape != img.shape:
        raise ValueError(f"{name}: ISD {None if isd is None else isd.shape} vs image {img.shape}")
    t = time.time()
    r = C.ME.detect(img, isd)
    dt = time.time() - t
    np.savez_compressed(out, edges=r["edges"].astype(bool), runtime_s=dt)
    return name, dt


def run_material(args):
    MAT.mkdir(parents=True, exist_ok=True)
    jobs = [(n, p, i) for n, p, i, _ in items()]
    t = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        times = [dt for _, dt in ex.map(_material_one, jobs) if dt is not None]
    print(f"material: {len(jobs)} images ({len(times)} computed, median {np.median(times) if times else 0:.2f} s "
          f"per image on one thread), {time.time() - t:.0f} s wall")


# ---------------------------------------------------------------- combine
def combine(args):
    rem = args.remove_px
    methods = ["step_raw", "diag_mat"] + [f"ref_w{g:g}" for g in args.geom_thr] + [f"diag_geom_w{args.geom_thr[0]:g}"]
    for m in methods:
        (DET / m).mkdir(parents=True, exist_ok=True)
    geom_cache, rt = {}, []
    for name, _, _, stem in items():
        step, t_step = load_step(name, stem)
        mz = np.load(MAT / f"{name}.npz")
        mat = mz["edges"].astype(bool)
        if stem not in geom_cache:
            geom_cache[stem] = C.load_geom(stem, step.shape)[0]
        none = np.zeros_like(step)
        for m, ill in reference_masks(step, mat, geom_cache[stem], rem, tuple(args.geom_thr)).items():
            np.savez_compressed(DET / m / f"{name}.npz", illum=ill,
                                material=none if m in ("step_raw", f"diag_geom_w{args.geom_thr[0]:g}") else mat)
        rt.append(dict(name=name, step_s=t_step, material_s=float(mz["runtime_s"])))
    with open(BASE / f"runtime{'_' + BENCH_SUB[6:] if BENCH_SUB != 'bench' else ''}.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rt[0]))
        wr.writeheader()
        wr.writerows(rt)
    st = [r["step_s"] for r in rt if r["step_s"] is not None]
    print(f"combine: {len(rt)} images -> {', '.join(methods)} in {DET}")
    print(f"runtime per image: step median {np.median(st) if st else float('nan'):.2f} s, "
          f"material median {np.median([r['material_s'] for r in rt]):.2f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["all", "step", "material", "combine"])
    ap.add_argument("--tag", default="", help='benchmark version: "" = v1 (outputs/benchmark), "v2" = outputs/benchmark_v2')
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--geom-thr", type=float, nargs="+", default=[0.5, 0.3, 0.7],
                    help="geom_v1_1 w thresholds; the first is the reference (default 0.5 0.3 0.7)")
    ap.add_argument("--remove-px", type=float, default=2.0,
                    help="drop step pixels within this distance of a geometric or material edge (default 2)")
    args = ap.parse_args()
    configure(args.tag)
    if args.cmd in ("all", "step"):
        run_step(args)
    if args.cmd in ("all", "material"):
        run_material(args)
    if args.cmd in ("all", "combine"):
        combine(args)


if __name__ == "__main__":
    main()
