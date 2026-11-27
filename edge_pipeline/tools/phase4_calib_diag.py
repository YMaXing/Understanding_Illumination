#!/usr/bin/env python3
"""Phase 4, added post hoc (descriptive, label-free): why the skeleton rule disagrees with the contour-length rule.

    edge_pipeline/run.sh tools/phase4_calib_diag.py [--workers 8]

Written after tools/phase4_calibrate.py showed agreement 0.640 at c = 0, falling as c grows, with the disagreement almost
all "skeleton long, contour short". Hypothesis: a component of Z_i = {T(R_i) < 0.5} merges the bands of several short
illumination contours (8-connected node pieces < 16 px) lying within a band width of each other.
Per Z_i component: the number of 8-connected pieces of the illumination node set {a = 1} inside it, and how many of
those are >= 16 px. Reported (pooled over the 42, at c = 0): the "skeleton long, contour short" pixels by the number
of node pieces in their component, and the component counts. Reads no labels. Writes outputs/phase4/calib_diag.{json,md}.
"""

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import sources as SRC  # noqa: E402

BUNDLES = SRC.OUT / "bundles" / "working_default"
OUT = SRC.OUT / "phase4"
BINS = ((1, 1), (2, 2), (3, 5), (6, 10), (11, 10 ** 9))


def _one(job):
    import cv2
    cv2.setNumThreads(1)
    from scipy import ndimage as ndi
    from edge_pipeline import bundle as BU
    from edge_pipeline import harness as HA
    setname, stem = job
    b = BU.read(BUNDLES, stem)
    Z = b.w_illum_term < 0.5
    mask = HA.illum_node_set(b)
    nl = HA.nearest_long(mask)
    lab, n, cnt, e = HA.skeleton_components(Z)
    skl = (cnt >= HA.L_MIN)
    skl[0] = False
    plab, pn = ndi.label(mask, structure=HA.ST8)
    psize = np.bincount(plab.ravel(), minlength=pn + 1)
    # node pieces per Z_i component (every node pixel lies in Z_i: T(R_i) = 0.05 there)
    pairs = np.unique(np.c_[lab[mask], plab[mask]], axis=0)
    npieces = np.bincount(pairs[:, 0], minlength=n + 1)
    nlong = np.bincount(pairs[:, 0], weights=(psize[pairs[:, 1]] >= HA.L_MIN), minlength=n + 1)
    dis = Z & skl[lab] & ~nl                                # skeleton long, contour short
    agree = Z & (skl[lab] == nl)
    out = dict(set=setname, stem=stem, n_comp=int(n), dis_px=int(dis.sum()), z_px=int(Z.sum()), agree_px=int(agree.sum()))
    k = npieces[lab]
    out["dis_by_pieces"] = {f"{lo}-{hi}" if hi < 10 ** 9 else f">={lo}": int((dis & (k >= lo) & (k <= hi)).sum()) for lo, hi in BINS}
    out["dis_in_comp_with_no_long_piece"] = int((dis & (nlong[lab] == 0)).sum())
    out["comp_by_pieces"] = {f"{lo}-{hi}" if hi < 10 ** 9 else f">={lo}": int(((npieces[1:] >= lo) & (npieces[1:] <= hi)).sum()) for lo, hi in BINS}
    out["comp_skel_long_no_long_piece"] = int((skl[1:] & (nlong[1:] == 0)).sum())
    out["comp_skel_long"] = int(skl[1:].sum())
    out["single_piece_dis_px"] = int((dis & (k == 1)).sum())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_one, SRC.jobs_42()))
    S = dict(z_px=sum(r["z_px"] for r in res), dis_px=sum(r["dis_px"] for r in res), agree_px=sum(r["agree_px"] for r in res),
             n_comp=sum(r["n_comp"] for r in res), comp_skel_long=sum(r["comp_skel_long"] for r in res),
             comp_skel_long_no_long_piece=sum(r["comp_skel_long_no_long_piece"] for r in res),
             dis_in_comp_with_no_long_piece=sum(r["dis_in_comp_with_no_long_piece"] for r in res))
    S["dis_by_pieces"] = {k: sum(r["dis_by_pieces"][k] for r in res) for k in res[0]["dis_by_pieces"]}
    S["comp_by_pieces"] = {k: sum(r["comp_by_pieces"][k] for r in res) for k in res[0]["comp_by_pieces"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "calib_diag.json").write_text(json.dumps(dict(summary=S, per_image=res), indent=1))
    L = ["# Why the skeleton rule disagrees with the contour rule (Phase 4, added post hoc, label-free)", "",
         f"Z_i pixels {S['z_px']}; agreement at c = 0 {S['agree_px'] / S['z_px']:.4f}; skeleton long / contour short {S['dis_px']} px "
         f"({S['dis_px'] / S['z_px']:.4f}).", "",
         f"- Of those, in components that contain no node piece >= 16 px: {S['dis_in_comp_with_no_long_piece']} "
         f"({S['dis_in_comp_with_no_long_piece'] / S['dis_px']:.4f}).",
         f"- Components long by skeleton at c = 0: {S['comp_skel_long']}, of which {S['comp_skel_long_no_long_piece']} contain no node piece >= 16 px.",
         "", "| node pieces in the component | skeleton long / contour short px | share | components |", "|---|---|---|---|"]
    for k in S["dis_by_pieces"]:
        L.append(f"| {k} | {S['dis_by_pieces'][k]} | {S['dis_by_pieces'][k] / S['dis_px']:.4f} | {S['comp_by_pieces'][k]} |")
    (OUT / "calib_diag.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
