#!/usr/bin/env python3
"""Synthetic glossy v2, case G1 (constant neutral S): does the H35-SB surface bound sit below the true S, and why?
Descriptive check (2026-11-16; DECISIONS.md "G1 surface-bound check"); no randomness.

    illumination_edge/run.sh diagnostics/g1chk.py [--images 20]

Per G1 image (the first N with a glossy region): the added term (synthetic - base) inside the glossy regions on lit
(gamma > 0.99) and umbra (gamma < 0.01) pixels, relative to the true S = F * L_env; then, on the H29 base, every
H35-SB surface inside a glossy region (>= 5 candidates): bound / S, the share of candidates whose darker side mean is
below S, and where those candidates lie (within 5.5 px of the region boundary = half-disk radius 4 + guard 1.5, or
farther). Note: "outside the region" here is per region (it includes the image's other glossy region); g1chk2.py
measures outside the union.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

import common as C, make_benchmark as MB, major_edges as MJ, candidates_v2 as CV, h35_variants_v2 as V, synth_glossy_v2 as SG


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=int, default=20, help="number of G1 images with a glossy region (default 20)")
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(SG.OUT / "G1" / "manifest.csv")) if r["regions"] != "[]"]
    agg = dict(add_in=[], add_out=[], add_lit=[], add_sh=[], ratio=[], frac_below=[], below_near_edge=[], below_far=[], n_surf=0, n_surf_below=0, top_over_S=[])
    for r in rows[:a.images]:
        img = C.load_rgb(SG.OUT / "G1" / "images" / f"{r['id']}.tif").astype(np.float64)
        base = C.load_rgb(C.OUT / "benchmark_v2" / "images" / f"{r['base']}.tif").astype(np.float64)
        gt = np.load(r["gt"]); gam = gt["gamma"].astype(np.float64)
        H, W = img.shape[:2]
        w, sky = C.load_geom(r["stem"], (H, W)); regions = MB.geom_regions(w)
        draws = json.loads(r["draws"]); Le = float(r["L_env_base"])
        dif = (img - base).mean(-1)
        for k, d in draws.items():
            k = int(k); S = d["F"] * Le; m = regions == k
            agg["add_in"].append(np.median(dif[m]) / S); agg["add_out"].append(np.median(dif[~m]))
            lit, sh = m & (gam > 0.99), m & (gam < 0.01)
            if lit.any(): agg["add_lit"].append(np.median(dif[lit]) / S)
            if sh.any(): agg["add_sh"].append(np.median(dif[sh]) / S)
        isd = cv2.imread(r["isd"], cv2.IMREAD_UNCHANGED)
        raw, _ = MJ.step_load(SG.OUT / "G1" / "step" / f"{r['id']}.npz")
        mat29, _ = CV.material_h29(img.astype(np.uint16), isd)
        rr, cc, P, surf, reg = V.prep(img.astype(np.uint16), isd, raw, mat29, regions)
        pmin = P["pmax"].min(1); dmin = np.minimum(P["A"].min(1), P["B"].min(1))
        for k, d in draws.items():
            k = int(k); S = d["F"] * Le; m = regions == k
            edge_d = C.dist_to(~m)                       # distance to the nearest non-glossy pixel
            for s_ in np.unique(surf[reg == k]):
                idx = np.flatnonzero(surf == s_)
                if len(idx) < 5: continue
                agg["n_surf"] += 1
                bound = np.percentile(pmin[idx], 5)
                agg["ratio"].append(bound / S); agg["top_over_S"].append(bound * 39 / 40 / S)
                below = dmin[idx] < S
                agg["frac_below"].append(below.mean())
                agg["n_surf_below"] += bound < S
                de = edge_d[rr[idx], cc[idx]]
                agg["below_near_edge"].append(int((below & (de <= 5.5)).sum())); agg["below_far"].append(int((below & (de > 5.5)).sum()))
    q = lambda x: np.round(np.percentile(x, [10, 50, 90]), 3).tolist()
    print("images", min(a.images, len(rows)))
    print("added term / S inside the glossy region (median per region):", q(agg["add_in"]), "| lit pixels:", q(agg["add_lit"]), "| umbra pixels:", q(agg["add_sh"]))
    print("added term outside the region (DN):", q(agg["add_out"]))
    print("surfaces in glossy regions (>= 5 candidates):", agg["n_surf"], "| bound < true S:", agg["n_surf_below"])
    print("bound / true S:", q(agg["ratio"]), "| grid top (39/40 bound) / S:", q(agg["top_over_S"]))
    print("share of a surface's candidates with min side mean < S:", q(agg["frac_below"]))
    print("candidates below S: within 5.5 px of the region edge", sum(agg["below_near_edge"]), "| farther", sum(agg["below_far"]))


if __name__ == "__main__":
    main()
