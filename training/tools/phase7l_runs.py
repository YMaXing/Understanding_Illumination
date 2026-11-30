#!/usr/bin/env python3
"""Phase 7l Parts C and D: per-image solves on all 80 (torch env; METRICS.md "Phase 7l"). Reads no labels.

    taskset -c 0-3 training/run.sh tools/phase7l_runs.py --arm ARM --lam L --model an_bg --name NAME [--groups DIR]

The Phase 7d settings: the amended loss, q 0.95, δ 1e-4, η 1e-6, s 0.25, gap tolerance 1e-3 (pd_solver.TOL), cap 40,000,
no block alternation (Phase 7e variant (i)). --groups DIR: per-stem npz with region_group (index = S2 region id → group id)
from tools/phase7l_linking.py; the material term's group ids become the linked group of each pixel's S2 region (the
eligible mask unchanged). Resumable. Writes outputs/phase7l/runs/<name>/<stem>.npz (x = coefficients) and <stem>.json.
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

Q, S, DELTA, ETA, CAP = 0.95, 0.25, 1e-4, 1e-6, 40000
OUT = CM.OUT / "phase7l" / "runs"


def grouped(arm, stem, regions, gdir):
    z = np.load(gdir / f"{stem}.npz")
    s2 = CM.read_bundle(arm, stem)["region"]["s2"].astype(np.int64)
    rg = z["region_group"].astype(np.int64)
    if s2.max() >= len(rg):
        raise SystemExit(f"{stem}: region_group shorter than the S2 ids")
    return rg[s2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--lam", type=float, required=True)
    ap.add_argument("--model", choices=["an", "an_bg"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--groups", default=None)
    ap.add_argument("--stems", nargs="+", default=None)
    a = ap.parse_args()
    torch.manual_seed(0)
    env = CM.env_record("torch")
    ss = a.stems or (CM.stems("train") + CM.stems("val"))
    d = OUT / a.name
    d.mkdir(parents=True, exist_ok=True)
    for k, stem in enumerate(ss):
        CM.assert_allowed(stem)
        if (d / f"{stem}.json").exists():
            continue
        li = CM.loss_inputs(a.arm, stem)
        regions = li["regions"] if a.groups is None else grouped(a.arm, stem, li["regions"], Path(a.groups))
        lI = CM.log_I(stem).transpose(2, 0, 1)
        n = li["n"].transpose(2, 0, 1)
        args = (lI, n, li["w"], regions, li["eligible"], Q, a.lam, DELTA, ETA)
        if a.model == "an":
            Pf, Pg = PD.Problem(*args, dtype=torch.float32), PD.Problem(*args, dtype=torch.float64)
            Pp = PP.ParamProblem(*args, kind="an", device="cuda")
        else:
            Pf = PP.ParamProblem(*args, kind="an_bg", device="cuda", dtype=torch.float32)
            Pg = Pp = PP.ParamProblem(*args, kind="an_bg", device="cuda")
        t0 = time.time()
        r = PF.solve(a.model, Pf, Pg, Pp, regions, s=S, tol=PD.TOL, cap=CAP, alt_every=None, snap=None)
        if a.model == "an":
            ob = Pg.objective(r["x"][0], r["ct"])
            P_over_N, parts = ob["NP"] / Pg.N, dict(S=ob["S"], M=ob["M"], Q=ob["Q"])
        else:
            ob = Pg.objective(r["x"], r["ct"])
            P_over_N, parts = ob["total"], dict(S=ob["S"], M=ob["M"], Q=ob["Q"], E=ob["E"])
        rec = dict(stem=stem, arm=a.arm, model=a.model, lam=a.lam, q=Q, s=S, delta=DELTA, eta=ETA, cap=CAP, groups=a.groups,
                   n_groups=int(len(np.unique(regions))), it=r["it"], converged=r["converged"], gap_rel=r["gap"]["rel"],
                   P_over_N=P_over_N, **parts, seconds=r["seconds"], compile_seconds=r["compile_seconds"], wall=time.time() - t0,
                   config_hash=li["config_hash"], content_hash=li["content_hash"], env=env)
        np.savez_compressed(d / f"{stem}.npz", x=r["x"].float().cpu().numpy(), c=(r["ct"] * Pg.isq[:, None]).float().cpu().numpy())
        (d / f"{stem}.json").write_text(json.dumps(rec, indent=1, default=float))
        print(k + 1, len(ss), stem, "it", r["it"], "conv" if r["converged"] else "    ", "gap %.2e" % r["gap"]["rel"], "P/N %.6f" % P_over_N,
              "%.0fs" % rec["wall"], flush=True)
        del Pf, Pg, Pp
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
