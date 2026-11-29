#!/usr/bin/env python3
"""Phase 7e Part C runs (torch env; METRICS.md "Phase 7e"). Reads no labels.

    taskset -c 0-3 training/run.sh tools/phase7e_runs.py [--models an an_bg] [--lams 0.3 3 10] [--variants i ii iii]

illum_only_regions_v1, q 0.95, s 0.25, δ 1e-4, η 1e-6; the 3 gate images plus 3 train stems drawn by
numpy.random.default_rng(7).choice over the other train stems. Variants: (i) plain, cap 40,000; (ii) block alternation
(one exact offset solve every 2,000 iterations), cap 40,000; (iii) plain, cap 200,000 (λ_m 10 only). Resumable.
Writes outputs/phase7e/runs/<model>__lam<λ>__<variant>/<stem>.npz (x = the coefficients, c) and <stem>.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import common as CM  # noqa: E402
from training import pd_fast as PF  # noqa: E402
from training import pd_param as PP  # noqa: E402
from training import pd_solver as PD  # noqa: E402

ARM = "illum_only_regions_v1"
GATE = ["acharya_mrudula_048", "acharya_mrudula_072", "acharya_mrudula_073"]
Q, S, DELTA, ETA = 0.95, 0.25, 1e-4, 1e-6
OUT = CM.OUT / "phase7e" / "runs"
VARIANTS = {"i": dict(cap=40000, alt=None), "ii": dict(cap=40000, alt=2000), "iii": dict(cap=200000, alt=None)}


def stems():
    pool = [s for s in CM.stems("train") if s not in GATE]
    return GATE + sorted(np.random.default_rng(7).choice(pool, 3, replace=False).tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["an", "an_bg"])
    ap.add_argument("--lams", nargs="+", type=float, default=[0.3, 3.0, 10.0])
    ap.add_argument("--variants", nargs="+", default=["i", "ii", "iii"])
    ap.add_argument("--stems", nargs="+", default=None)
    a = ap.parse_args()
    torch.manual_seed(0)
    env = CM.env_record("torch")
    ss = a.stems or stems()
    print("stems", ss, flush=True)
    for stem in ss:
        CM.assert_allowed(stem)
        li = CM.loss_inputs(ARM, stem)
        lI = CM.log_I(stem).transpose(2, 0, 1)
        n = li["n"].transpose(2, 0, 1)
        for model in a.models:
            for lam in a.lams:
                todo = [v for v in a.variants if (v != "iii" or lam == 10.0)
                        and not (OUT / f"{model}__lam{lam:g}__{v}" / f"{stem}.json").exists()]
                if not todo:
                    continue
                args = (lI, n, li["w"], li["regions"], li["eligible"], Q, lam, DELTA, ETA)
                if model == "an":
                    Pf, Pg = PD.Problem(*args, dtype=torch.float32), PD.Problem(*args, dtype=torch.float64)
                    Pp = PP.ParamProblem(*args, kind="an", device="cuda")
                else:
                    Pf = PP.ParamProblem(*args, kind="an_bg", device="cuda", dtype=torch.float32)
                    Pg = Pp = PP.ParamProblem(*args, kind="an_bg", device="cuda")
                for v in todo:
                    d = OUT / f"{model}__lam{lam:g}__{v}"
                    d.mkdir(parents=True, exist_ok=True)
                    t0 = time.time()
                    snaps = []
                    sd = d / "snaps"

                    def snap(it, x64, c64, stem=stem, sd=sd, snaps=snaps):
                        sd.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(sd / f"{stem}_it{it}.npz", x=x64.float().cpu().numpy(), c=c64.float().cpu().numpy())
                        snaps.append(it)
                    r = PF.solve(model, Pf, Pg, Pp, li["regions"], s=S, tol=PD.TOL, cap=VARIANTS[v]["cap"], alt_every=VARIANTS[v]["alt"],
                                 snap=snap if v in ("ii", "iii") else None)
                    if v in ("ii", "iii") and r["it"] not in snaps:          # stopped early (or at a non-snapshot cap): the stop
                        np.savez_compressed(sd / f"{stem}_stop.npz", x=r["x"].float().cpu().numpy(), c=(r["ct"] * Pg.isq[:, None]).float().cpu().numpy())
                    if model == "an":
                        ob = Pg.objective(r["x"][0], r["ct"])
                        P_over_N, parts = ob["NP"] / Pg.N, dict(S=ob["S"], M=ob["M"], Q=ob["Q"])
                    else:
                        ob = Pg.objective(r["x"], r["ct"])
                        P_over_N, parts = ob["total"], dict(S=ob["S"], M=ob["M"], Q=ob["Q"], E=ob["E"])
                    offs = r["offsets"]
                    rec = dict(stem=stem, arm=ARM, model=model, lam=lam, variant=v, q=Q, s=S, delta=DELTA, eta=ETA, cap=VARIANTS[v]["cap"],
                               alt_every=VARIANTS[v]["alt"], it=r["it"], converged=r["converged"], gap_rel=r["gap"]["rel"], P_over_N=P_over_N, **parts,
                               seconds=r["seconds"], compile_seconds=r["compile_seconds"], wall=time.time() - t0,
                               offset_solves=dict(n=len(offs), seconds=sum(o["seconds"] for o in offs), J_drop=sum(o["J_before"] - o["J_after"] for o in offs),
                                                  steps_median=float(np.median([o["steps"] for o in offs])) if offs else None,
                                                  hit_step_cap=sum(o["steps"] >= PF.OFFSET_MAX_STEPS for o in offs),
                                                  max_last_rel_decrease=max((o["last_rel_decrease"] for o in offs), default=None), records=offs),
                               snapshots=snaps if v in ("ii", "iii") else None, stopped_at=r["it"],
                               config_hash=li["config_hash"], content_hash=li["content_hash"], env=env)
                    np.savez_compressed(d / f"{stem}.npz", x=r["x"].float().cpu().numpy(), c=(r["ct"] * Pg.isq[:, None]).float().cpu().numpy())
                    (d / f"{stem}.json").write_text(json.dumps(rec, indent=1, default=float))
                    print(model, lam, v, stem, "it", r["it"], "conv" if r["converged"] else "    ", "gap %.2e" % r["gap"]["rel"], "P/N %.6f" % P_over_N,
                          "%.0fs" % rec["wall"], ("offsets %d (%.0fs, step-cap hits %d)" % (len(offs), rec["offset_solves"]["seconds"],
                                                                                          rec["offset_solves"]["hit_step_cap"])) if offs else "", flush=True)
                del Pf, Pg, Pp
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
