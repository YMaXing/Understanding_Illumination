#!/usr/bin/env python3
"""Material-detector ISD allowance sweep (METRICS.md "Material-detector ISD allowance sweep"). log_chromaticity env:

    illumination_edge/run.sh cone_sweep.py parity [--workers 16]        # item 0: parity on all 80 at a = 0.06, h = 1; timing
    illumination_edge/run.sh cone_sweep.py masks --plan full|stage1 [--stage2-phis P1 P2] [--workers 16]
    illumination_edge/run.sh cone_sweep.py eval [--workers 16]          # items 2, 3, 5 (labelled)
    illumination_edge/run.sh cone_sweep.py tables

The colour score's cone factor a (= tan phi; 0.06 exactly at the current point) and the hysteresis scale h are passed to
material_edges' own functions; H29's skip 8.0, H35-SB (glossy_h35sb.sb_material) and the 2 px subtraction are frozen.
Nothing frozen is written: masks go to outputs/cone_sweep/.
"""

import argparse
import hashlib
import json
import multiprocessing
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import spearmanr

import common as C
import edge_profile_run as EPR
import pairs_score as PS
import sobel_base_run as SBR

ME = C.ME
OUT = C.OUT / "cone_sweep"
S6 = SBR.S6
PHIS = (1.0, 1.5, 2.0, 2.5, 3.0, 3.43)
HS = (1.0, 1.25, 1.5)
SKIP, MIN_LEN, REMOVE = 8.0, 10, 2.0


def a_of(phi):
    return 0.06 if phi == 3.43 else float(np.tan(np.deg2rad(phi)))


def sname(phi, h):
    return f"phi{phi}_h{h}"


def inputs(stem):
    img = C.load_rgb(S6 / "inputs" / "img" / f"{stem}.tif")
    isd = cv2.imread(str(S6 / "inputs" / "isd" / f"{stem}_isd.tiff"), cv2.IMREAD_UNCHANGED)
    raw = np.load(S6 / "inputs" / "raw" / f"{stem}.npz")["illum"].astype(bool)
    gw = np.load(S6 / "inputs" / "geom" / f"{stem}.npz")["w"].astype(np.float32)
    return img, isd, raw, gw


def strengths(img, isd, a):
    """material_edges.detect's fine and coarse passes with alpha = a (detect / material_h29 defaults otherwise)."""
    H, W = img.shape[:2]
    noise = ME.estimate_noise(img)
    fine = ME.boundary_strength(img, isd, 4.0, 8, a, 0.03, guard=1.5, noise=noise)
    small = cv2.resize(img.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    small_isd = cv2.resize(isd.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    coarse = ME.boundary_strength(small, small_isd, 6.0, 8, a, 0.03, guard=1.0, noise=[(g / 4, r2 / 4) for g, r2 in noise])
    up = lambda x: cv2.resize(x.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    Sc = up(coarse["strength"])
    Tc = (np.arctan2(up(np.sin(2 * coarse["theta"])), up(np.cos(2 * coarse["theta"]))) / 2) % np.pi
    return fine, Sc, Tc


def mat29(fine, Sc, Tc, h):
    """candidates_v2.material_h29 with lo = 2h, hi = 4h (coarse) and fine lo = 2h; skip 8.0 and min length 10 unchanged."""
    lo, hi = 2.0 * h, 4.0 * h
    coarse_edges = ME.thin_edges(Sc, Tc, lo, hi, MIN_LEN)
    support = cv2.dilate(coarse_edges.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    S, T = fine["strength"], fine["theta"]
    H, W = S.shape
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float32)
    dy, dx = np.sin(T), np.cos(T)
    a = ndi.map_coordinates(S, [rr + dy, cc + dx], order=1, mode="nearest")
    b = ndi.map_coordinates(S, [rr - dy, cc - dx], order=1, mode="nearest")
    fcand = (S * ((S >= a) & (S >= b))) > lo
    f16 = S.astype(np.float16).astype(np.float32)
    pre = fcand & (support | (f16 >= SKIP))
    lab, n = ndi.label(pre, structure=np.ones((3, 3)))
    ln = np.bincount(lab.ravel(), minlength=n + 1)
    ln[0] = 0
    return pre & (ln >= MIN_LEN)[lab]


def release_and_subtract(img, isd, raw, gw, m29):
    import glossy_h35sb as GH
    import make_benchmark as MB
    m1 = GH.sb_material(img, isd, raw, m29, MB.geom_regions(gw))
    return m1, raw & ~(C.dist_to(m1) <= REMOVE)


# ================================================================ item 0
def parity_one(stem):
    cv2.setNumThreads(1)
    t0 = time.time()
    img, isd, raw, gw = inputs(stem)
    fine, Sc, Tc = strengths(img, isd, 0.06)
    t1 = time.time()
    m29 = mat29(fine, Sc, Tc, 1.0)
    t2 = time.time()
    m1, il = release_and_subtract(img, isd, raw, gw, m29)
    t3 = time.time()
    ref29 = np.load(S6 / "runner" / "h29" / f"{stem}.npz")["material"].astype(bool)
    ref = np.load(S6 / "runner" / "h29_h35sb" / f"{stem}.npz")
    return dict(stem=stem, h29=bool(np.array_equal(m29, ref29)), m1=bool(np.array_equal(m1, ref["material"].astype(bool))),
                illum=bool(np.array_equal(il, ref["illum"].astype(bool))), t_strength=t1 - t0, t_thresh=t2 - t1, t_release=t3 - t2)


def parity(workers):
    stems = [s for _, s in SBR.jobs()]
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = list(ex.map(parity_one, stems))
    wall = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    ok = all(r["h29"] and r["m1"] and r["illum"] for r in recs)
    med = {k: float(np.median([r[k] for r in recs])) for k in ("t_strength", "t_thresh", "t_release")}
    # estimate: per image, 6 strength passes + 18 x (threshold + release)
    per_img_full = 6 * med["t_strength"] + 18 * (med["t_thresh"] + med["t_release"])
    per_img_s1 = 6 * (med["t_strength"] + med["t_thresh"] + med["t_release"])
    rep = dict(ok=ok, n=len(recs), mismatches=[r for r in recs if not (r["h29"] and r["m1"] and r["illum"])], median_seconds=med,
               wall_parity_s=wall, workers=workers, est_full_grid_min=per_img_full * len(recs) / workers / 60 * 1.15,
               est_stage1_min=per_img_s1 * len(recs) / workers / 60 * 1.15, records=recs)
    (OUT / "parity.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "records"}, indent=1))
    if not ok:
        raise SystemExit("PARITY FAILED")


# ================================================================ masks
def masks_one(job):
    cv2.setNumThreads(1)
    stem, plan = job
    img, isd, raw, gw = inputs(stem)
    t = {}
    for phi, hs in plan.items():
        t0 = time.time()
        fine, Sc, Tc = strengths(img, isd, a_of(float(phi)))
        for h in hs:
            m29 = mat29(fine, Sc, Tc, h)
            m1, il = release_and_subtract(img, isd, raw, gw, m29)
            d = OUT / "masks" / sname(float(phi), h)
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / f"{stem}.npz", m29=m29, m1=m1, illum=il)
        t[phi] = time.time() - t0
    return stem, t


def masks(plan, workers):
    stems = [s for _, s in SBR.jobs()]
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(masks_one, [(s, plan) for s in stems]))
    log = dict(plan=plan, wall_min=(time.time() - t0) / 60, workers=workers)
    p = OUT / "masks_log.json"
    old = json.loads(p.read_text()) if p.exists() else []
    p.write_text(json.dumps(old + [log], indent=1))
    print(json.dumps(log))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["parity", "masks", "eval", "tables"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--plan", choices=["full", "stage1", "stage2"], default="stage1")
    ap.add_argument("--stage2-phis", type=float, nargs="*", default=[])
    a = ap.parse_args()
    if a.cmd == "parity":
        parity(a.workers)
    elif a.cmd == "masks":
        if a.plan == "full":
            plan = {str(p): list(HS) for p in PHIS}
        elif a.plan == "stage1":
            plan = {str(p): [1.0] for p in PHIS}
        else:
            plan = {str(p): [1.25, 1.5] for p in a.stage2_phis}
        masks(plan, a.workers)
    elif a.cmd == "eval":
        import cone_sweep_eval as CE
        CE.evaluate(a.workers)
    else:
        import cone_sweep_eval as CE
        CE.tables()


if __name__ == "__main__":
    main()
