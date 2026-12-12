#!/usr/bin/env python3
"""Continuous-base screen: the discrete pipelines' native illumination weights (METRICS.md "Continuous Sobel-base
relaxation, with and without a material term, screened against the discrete pipelines at pair level"). Metrics env:

    edge_pipeline/run.sh tools/discrete_weights.py [--workers 12]

Per image: w_frozen = the canonical configuration-3 bundle's w_illum_term; w_cand = policy.transfer(
policy.illum_relaxation_edt(F_cand, r0, sigma), gamma, w_min) with configuration 3's policy, F_cand = the thin-veto run's
veto_w8_stageA illum; w_geom = the bundle's w_geom_term. Gate: the same function on the runner's illum reproduces the
bundle's w_illum_term bit for bit, and the policy is the fixed EDT band with binary a.
"""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import region_sweep as RS
from edge_pipeline import bundle as BU
from edge_pipeline import harness as HA
from edge_pipeline import policy as PO
from edge_pipeline import sources as SRC

S6 = RS.IE / "outputs" / "cbase_p1" / "step6"
CAND = RS.IE / "outputs" / "thin_veto" / "masks" / "veto_w8_stageA"
OUT = RS.IE / "outputs" / "continuous_screen" / "discrete"


def one(job):
    import cv2
    cv2.setNumThreads(1)
    _, stem = job
    B = BU.read(RS.CANON / stem / "bundle", stem)
    cfg = HA.policy_config(B)
    wc = cfg.weight
    ok_cfg = cfg.band == "fixed" and not cfg.extra_material and not cfg.lift_subtraction and not cfg.min_relax_len
    T = lambda il: PO.transfer(PO.illum_relaxation_edt(il.astype(np.float32), wc.r0, wc.sigma), wc.gammas()[0], wc.w_min)
    il = np.load(S6 / "runner" / "h29_h35sb" / f"{stem}.npz")["illum"].astype(bool)
    gate = bool(ok_cfg and np.array_equal(T(il), B.w_illum_term))
    wc_ = T(np.load(CAND / f"{stem}.npz")["illum"].astype(bool))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{stem}.npz", w_frozen=B.w_illum_term.astype(np.float32), w_cand=wc_.astype(np.float32),
                        w_geom=B.w_geom_term.astype(np.float32))
    return stem, gate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(one, RS.jobs()))
    bad = [s for s, g in res.items() if not g]
    (OUT / "gate.json").write_text(json.dumps(res, indent=1))
    if bad:
        raise SystemExit(f"GATE FAILED on {bad}")
    print(f"gate ok on {len(res)}: the EDT band on the runner illum reproduces w_illum_term; candidate weights written")


if __name__ == "__main__":
    main()
