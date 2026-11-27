#!/usr/bin/env python3
"""Phase 4: label-free calibration of the end correction c (METRICS.md "Calibration procedure"; DECISIONS.md 2026-11-27).

    edge_pipeline/run.sh tools/phase4_calibrate.py [--workers 8]

On each of the 42 working_default bundles: Z_i = {T(R_i) < 0.5} and its 8-components (illumination-only by
construction). Contour rule at x in Z_i: major_edges.long_only({a = 1}, 16) at x's nearest illumination node pixel.
Skeleton rule: skeleton count + c * free ends >= 16. Agreement = share of Z_i pixels where the two agree, pooled over
the 42; c = argmax over {0, 0.25, ..., 8}, ties to the smallest c. Reads no labels.
Writes outputs/phase4/calibration.{json,md}. c is then recorded in DECISIONS.md and harness.C_END before any labelled
comparison.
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
from edge_pipeline.hashing import file_sha256, obj_hash  # noqa: E402

BUNDLES = SRC.OUT / "bundles" / "working_default"
OUT = SRC.OUT / "phase4"


def _one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import bundle as BU
    from edge_pipeline import harness as HA
    setname, stem = job
    b = BU.read(BUNDLES, stem)
    d = HA.calibration_components(b)
    return setname, stem, {k: v.tolist() for k, v in d.items()}


def main():
    from edge_pipeline import harness as HA
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_one, SRC.jobs_42()))
    comps = [{k: np.asarray(v) for k, v in d.items()} for _, _, d in res]
    table = HA.calibration_agreement(comps)
    c = HA.choose_c(table)
    per_set = {}
    for s in SRC.IE_SETS:
        cs = [cp for (st, _, _), cp in zip(res, comps) if st == s]
        per_set[s] = next(r for r in HA.calibration_agreement(cs, [c]))
    best = next(r for r in table if r["c"] == c)
    at0 = next(r for r in table if r["c"] == 0.0)
    npx = int(sum(cp["p_long"].sum() + cp["p_short"].sum() for cp in comps))
    R = dict(c=c, best=best, at_c0=at0, table=table, per_set_at_c=per_set, n_pixels=npx, n_components=best["components"],
             contour_long_share=float(sum(cp["p_long"].sum() for cp in comps) / npx),
             bundles={stem: file_sha256(BUNDLES / f"{stem}.json") for _, stem, _ in res})
    R["result_hash"] = obj_hash({k: v for k, v in R.items() if k != "bundles"})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "calibration.json").write_text(json.dumps(R, indent=1))
    L = ["# Calibration of the end correction c (Phase 4, label-free)", "",
         f"Z_i = {{T(R_i) < 0.5}} on the 42 working_default bundles: {R['n_components']} components, {npx} pixels; "
         f"{R['contour_long_share']:.4f} of the pixels are long under the contour-length rule.", "",
         f"**c = {c}**: agreement {best['agree']:.4f} (skeleton long / contour short {best['skel_long_contour_short']:.4f}, "
         f"skeleton short / contour long {best['skel_short_contour_long']:.4f}). At c = 0: {at0['agree']:.4f}.", "",
         "| c | agreement | skel long, contour short | skel short, contour long | long components |", "|---|---|---|---|---|"]
    for r in table:
        L.append(f"| {r['c']} | {r['agree']:.4f} | {r['skel_long_contour_short']:.4f} | {r['skel_short_contour_long']:.4f} | {r['comp_long']} |")
    L += ["", "Per set at the chosen c:", ""] + [f"- {s}: agreement {v['agree']:.4f} ({v['components']} components)" for s, v in per_set.items()]
    (OUT / "calibration.md").write_text("\n".join(L) + "\n")
    print(json.dumps({k: R[k] for k in ("c", "best", "at_c0", "per_set_at_c", "n_pixels", "n_components", "contour_long_share")}, indent=1))


if __name__ == "__main__":
    main()
