#!/usr/bin/env python3
"""Phase 7c Part B runner, optimisation side (torch env; METRICS.md "Phase 7c"). Reads no labels.

    training/run.sh tools/phase7c_solve.py --tag TAG --arm ARM --n {bundle,img,lp} --q Q --lam L --delta D --eta E
                                           [--s 1 0.25] [--stems ...] [--tol T] [--cap C]

For each stem and step setting s: the amended loss, solved by training/pd_solver.py (float32 iterations, compiled step,
gap in float64 on the same problem), from a = 0, c = the warm start. Records the gap (registered box form and the
tightened certificate), iterations, seconds, the B1 checks (c optimality, objective vs the stop-gradient form) and
saves a (float32) and c. Writes outputs/phase7c/solve/<TAG>/<run>/<stem>_s<s>.npz and <run>.json.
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
from training import ncand as NC  # noqa: E402
from training import pd_solver as PD  # noqa: E402

GATE_STEMS = ["acharya_mrudula_048", "acharya_mrudula_072", "acharya_mrudula_073"]


def run_name(a):
    return f"{a.arm}__n-{a.n}__q{a.q}_lam{a.lam}_delta{a.delta:g}_eta{a.eta:g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arm", default="working_default_regions_v1", choices=CM.ARMS)
    ap.add_argument("--n", default="bundle", choices=NC.KINDS)
    ap.add_argument("--q", type=float, required=True)
    ap.add_argument("--lam", type=float, required=True)
    ap.add_argument("--delta", type=float, required=True)
    ap.add_argument("--eta", type=float, default=1e-6)
    ap.add_argument("--s", type=float, nargs="+", default=[1.0, 0.25])
    ap.add_argument("--stems", nargs="+", default=GATE_STEMS)
    ap.add_argument("--tol", type=float, default=PD.TOL)
    ap.add_argument("--cap", type=int, default=PD.CAP)
    ap.add_argument("--check-every", type=int, default=1000)
    a = ap.parse_args()
    torch.manual_seed(0)       # deterministic algorithms are not requested: index_add_ (atomics) runs 10x slower under them
    out_dir = CM.OUT / "phase7c" / "solve" / a.tag / run_name(a)
    out_dir.mkdir(parents=True, exist_ok=True)
    R = dict(env=CM.env_record("torch"), args=vars(a), gap_kind=PD.GAP_KIND, deterministic_algorithms=False, runs=[])
    for stem in a.stems:
        CM.assert_allowed(stem)
        li = CM.loss_inputs(a.arm, stem)
        n = NC.n_map(a.n, stem)
        lI = CM.log_I(stem)
        mk = lambda dt: PD.Problem(lI.transpose(2, 0, 1), n.transpose(2, 0, 1), li["w"], li["regions"], li["eligible"],
                                   a.q, a.lam, a.delta, a.eta, dtype=dt)
        Pg, P = mk(torch.float64), mk(torch.float32)
        for s in a.s:
            t0 = time.time()
            r = PD.solve(P, s=s, tol=a.tol, cap=a.cap, check_every=a.check_every, Pg=Pg, gap_kind=PD.GAP_KIND, compile_step=True)
            wall = time.time() - t0
            gbox = Pg.gap(r["a"], r["ct"], *[y.to(torch.float64) for y in r["y"]])
            co = PD.c_optimality(Pg, r["a"], r["c"])
            sg = PD.stopgrad_objective(Pg, r["a"])
            ob = Pg.objective(r["a"], r["ct"])
            rec = dict(stem=stem, s=s, it=r["it"], seconds=r["seconds"], compile_seconds=r["compile_seconds"], wall=wall, converged=r["converged"], gap=r["gap"],
                       gap_box_registered=gbox, box_hit=r["box_hit"], c_optimality=co,
                       P_over_N=ob["NP"] / Pg.N, stopgrad_total=sg["total"], objective_rel_diff=abs(ob["NP"] / Pg.N - sg["total"]) / abs(sg["total"]),
                       S=ob["S"], M=ob["M"], Q=ob["Q"], mean_a2=ob["mean_a2"], sigma=r["sigma"], tau=r["tau"],
                       hist=[dict(it=h["it"], rel=h["rel"], NP=h["NP"], seconds=h["seconds"]) for h in r["hist"]],
                       a_median_eligible=float(r["a"].reshape(-1)[Pg.idx].median()))
            np.savez_compressed(out_dir / f"{stem}_s{s:g}.npz", a=r["a"].float().cpu().numpy(), c=r["c"].float().cpu().numpy(),
                                uniq=Pg.uniq.cpu().numpy())
            R["runs"].append(rec)
            print(stem, "s", s, "it", r["it"], "%.1fs" % r["seconds"], "gap rel %.2e" % r["gap"]["rel"], "conv", r["converged"],
                  "c viol %.1e (%d)" % (co["max_violation"], co["n_violating"]), "obj rel diff %.1e" % rec["objective_rel_diff"],
                  "P/N %.6f" % rec["P_over_N"], flush=True)
        by = {x["s"]: np.load(out_dir / f"{stem}_s{x['s']:g}.npz")["a"] for x in R["runs"] if x["stem"] == stem}
        if len(by) == 2:
            v = list(by.values())
            d = np.abs(v[0].astype(np.float64) - v[1])
            R.setdefault("agreement", {})[stem] = dict(max_abs_da=float(d.max()), p99=float(np.percentile(d, 99)), median=float(np.median(d)))
            print(stem, "max|Δa| between settings %.4f" % d.max(), flush=True)
        del P, Pg
        torch.cuda.empty_cache()
    (out_dir.parent / f"{run_name(a)}.json").write_text(json.dumps(R, indent=1, default=float))


if __name__ == "__main__":
    main()
