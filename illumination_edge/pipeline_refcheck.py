#!/usr/bin/env python3
"""Pipeline study, Stage 0, integration gate: on the merged branch, confidence_sub's and soft_step_conf's pair readouts
reproduce their stored pair values (every column, the reference columns named). log_chromaticity env:

    illumination_edge/run.sh pipeline_refcheck.py [--stems S ...] [--workers 4]
"""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import common as C
import confidence_sub as CF
import soft_step_conf as SSC

REFS = {"confidence_sub": ["cont_ref_cand_soft3", "discrete_frozen", "discrete_cand"],
        "soft_step_conf": SSC.SREFS + [SSC.DCONF, "discrete_frozen", "discrete_cand"]}
STEMS = ["taiwei_cui_075", "acharya_mrudula_101", "adke_neel_054", "amir_adnan_071"]
TOL = 1e-6


def one(job):
    mod, stem = job
    M = CF if mod == "confidence_sub" else SSC
    _, vals, meta, _, _ = M.pairs_one(stem)
    return mod, stem, vals, [m["id"] for m in meta]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems", nargs="*", default=STEMS)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    J = [(m, s) for m in REFS for s in a.stems]
    with ProcessPoolExecutor(min(a.workers, 8), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(one, J))
    out = {}
    for mod in REFS:
        Z = np.load(C.OUT / mod / "pair_values.npz")
        V, ids = Z["V"], list(Z["ids"])
        meta = json.loads((C.OUT / mod / "pair_meta.json").read_text())
        ix = {(m["image"], m["id"]): i for i, m in enumerate(meta)}
        M = CF if mod == "confidence_sub" else SSC
        if list(M.ALL) != ids:
            raise SystemExit(f"{mod}: column list differs from the stored one")
        d_all, d_ref = 0.0, {c: 0.0 for c in REFS[mod]}
        n = 0
        for m, s, vals, pid in res:
            if m != mod:
                continue
            rows = [ix[(s, p)] for p in pid]
            dif = np.abs(vals.astype(np.float64) - V[rows].astype(np.float64))
            n += len(rows)
            d_all = max(d_all, float(dif.max()))
            for c in REFS[mod]:
                d_ref[c] = max(d_ref[c], float(dif[:, ids.index(c)].max()))
        out[mod] = dict(images=a.stems, pairs=n, columns=len(ids), max_abs_all_columns=d_all, max_abs_reference_columns=d_ref,
                        passed=bool(d_all <= TOL))
    p = C.CODEBASE / "edge_pipeline" / "outputs" / "pipeline_study" / "refcheck.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
