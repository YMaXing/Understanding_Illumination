#!/usr/bin/env python3
"""Phase 7b Parts C / D: loss-level sweep, optimisation side (torch env; METRICS.md "Phase 7b"). Reads no labels.

    training/run.sh tools/sweep_run.py --stage 1 [--workers 3]
    training/run.sh tools/sweep_run.py --stage 2 --arm ARM [--workers 3]       # ARM = the stage-1 arm (from sweep_grade)

Stage 1: arms working_default_regions_v1, working_default_nolap_regions_v1, illum_only_regions_v1 × λ_m {0.03, 0.1, 0.3, 1,
3, 10} at q 0.95. Stage 2: q 0.5 at ARM × the same λ_m. Every config on all 80 train + val images (split guard), with the
registered rule (Adam lr 0.01 from a = 0, stop when |L_t − L_{t−50}| / |L_{t−50}| < 1e-5, cap 3000). Concurrent GPU
workers (spawned processes), one image-config per task, seeded and deterministic per task.
Writes outputs/phase7b/sweep/<config>/<stem>.npz (a, raw) and <stem>.json (steps, converged, S, M, total, seconds,
ℓI SHA-256), and outputs/phase7b/sweep_stage<k>.json.
"""

import argparse
import hashlib
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import common as CM  # noqa: E402

OUT = CM.OUT / "phase7b"
LAMS = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


def cfg_name(arm, q, lam):
    return f"{arm}__q{q}__lam{lam}"


def _one(job):
    import torch
    from training import optimize as OP
    arm, q, lam, stem = job
    d = OUT / "sweep" / cfg_name(arm, q, lam)
    if (d / f"{stem}.json").exists():
        return json.loads((d / f"{stem}.json").read_text())
    lI = CM.log_I(stem)
    li = CM.loss_inputs(arm, stem)
    T = OP.to_tensors(lI, li, "cuda")
    r = OP.optimise(T, lam, q=q, lr=0.01, max_steps=3000, window=50, rel_tol=1e-5, seed=0)
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{stem}.npz", a=r["a"])
    rec = dict(arm=arm, q=q, lam=lam, stem=stem, split=CM.split_table()[stem]["split"], steps=r["steps"], converged=r["converged"],
               S=r["S"], M=r["M"], total=r["total"], seconds=r["seconds"], loss_first=r["loss_first"], a_median=r["a_median"],
               lI_sha256=hashlib.sha256(np.ascontiguousarray(lI).tobytes()).hexdigest(), bundle_content_hash=li["content_hash"],
               config_hash=li["config_hash"], env=CM.env_record("torch"))
    (d / f"{stem}.json").write_text(json.dumps(rec, indent=1))
    del T
    torch.cuda.empty_cache()
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, choices=[1, 2], required=True)
    ap.add_argument("--arm")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    stems = CM.stems("train") + CM.stems("val")
    if a.stage == 1:
        configs = [(arm, 0.95, lam) for arm in CM.ARMS for lam in LAMS]
    else:
        if a.arm not in CM.ARMS:
            raise SystemExit("stage 2 needs --arm (the stage-1 arm)")
        configs = [(a.arm, 0.5, lam) for lam in LAMS]
    jobs = [(arm, q, lam, s) for arm, q, lam in configs for s in stems]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = list(ex.map(_one, jobs))
    wall = time.time() - t0
    S = dict(stage=a.stage, configs=[cfg_name(*c) for c in configs], n_runs=len(recs), wall_s=wall, workers=a.workers,
             converged=sum(r["converged"] for r in recs), at_cap=sum(not r["converged"] for r in recs),
             steps=dict(median=float(np.median([r["steps"] for r in recs])), max=int(max(r["steps"] for r in recs))),
             seconds=dict(mean=float(np.mean([r["seconds"] for r in recs])), max=float(max(r["seconds"] for r in recs))),
             per_config={cfg_name(*c): dict(converged=sum(r["converged"] for r in recs if (r["arm"], r["q"], r["lam"]) == c),
                                            steps_median=float(np.median([r["steps"] for r in recs if (r["arm"], r["q"], r["lam"]) == c])),
                                            seconds_mean=float(np.mean([r["seconds"] for r in recs if (r["arm"], r["q"], r["lam"]) == c])))
                         for c in configs})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"sweep_stage{a.stage}.json").write_text(json.dumps(dict(summary=S, runs=recs), indent=1))
    print(json.dumps({k: v for k, v in S.items() if k != "per_config"}, indent=1))


if __name__ == "__main__":
    main()
