#!/usr/bin/env python3
"""Synthetic glossy v2, case G1: the surface bound with and without edge candidates (companion of g1chk.py).
Descriptive check (2026-11-16; DECISIONS.md "G1 surface-bound check"); no randomness.

    illumination_edge/run.sh diagnostics/g1chk2.py [--images 20]

Per G1 image (the first N with a glossy region): max |synthetic - base| outside the union of glossy regions (must be
0), and per H35-SB surface inside a glossy region (H29 base, >= 5 candidates) bound / S over all candidates vs over the
candidates more than 5.5 px inside the region only.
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
    rows = [r for r in csv.DictReader(open(SG.OUT / "G1" / "manifest.csv")) if r["regions"] != "[]"][:a.images]
    out_med, interior_ratio, edge_ratio, nb_int, nb_edge = [], [], [], 0, 0
    for r in rows:
        img = C.load_rgb(SG.OUT / "G1" / "images" / f"{r['id']}.tif").astype(np.float64)
        base = C.load_rgb(C.OUT / "benchmark_v2" / "images" / f"{r['base']}.tif").astype(np.float64)
        H, W = img.shape[:2]
        w, _ = C.load_geom(r["stem"], (H, W)); regions = MB.geom_regions(w)
        draws = json.loads(r["draws"]); Le = float(r["L_env_base"])
        U = np.isin(regions, [int(k) for k in draws])
        out_med.append(float(np.abs((img - base).mean(-1)[~U]).max()))
        isd = cv2.imread(r["isd"], cv2.IMREAD_UNCHANGED)
        raw, _ = MJ.step_load(SG.OUT / "G1" / "step" / f"{r['id']}.npz")
        mat29, _ = CV.material_h29(img.astype(np.uint16), isd)
        rr, cc, P, surf, reg = V.prep(img.astype(np.uint16), isd, raw, mat29, regions)
        pmin = P["pmax"].min(1)
        for k, d in draws.items():
            k = int(k); S = d["F"] * Le
            de = C.dist_to(~(regions == k))[rr, cc]
            for s_ in np.unique(surf[reg == k]):
                idx = np.flatnonzero(surf == s_)
                if len(idx) < 5: continue
                inner = idx[de[idx] > 5.5]
                b_all = np.percentile(pmin[idx], 5) / S
                edge_ratio.append(b_all)
                nb_edge += b_all < 1
                if len(inner) >= 5:
                    bi = np.percentile(pmin[inner], 5) / S
                    interior_ratio.append(bi); nb_int += bi < 1
    q = lambda x: np.round(np.percentile(x, [10, 50, 90]), 3).tolist()
    print("max |synthetic - base| outside all glossy regions (DN), per image: max over images", round(max(out_med), 1))
    print("bound / S, all candidates:", q(edge_ratio), "below S:", nb_edge, "of", len(edge_ratio))
    print("bound / S, candidates > 5.5 px inside the region only:", q(interior_ratio), "below S:", nb_int, "of", len(interior_ratio))


if __name__ == "__main__":
    main()
