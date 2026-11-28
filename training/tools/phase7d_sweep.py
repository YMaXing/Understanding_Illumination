#!/usr/bin/env python3
"""Phase 7d loss-level sweep, optimisation side (torch env; METRICS.md "Phase 7d"). Reads no labels.

    training/run.sh tools/phase7d_sweep.py --configs ARM:Q:LAM [...] [--s 0.25] [--stems all|gate|STEM ...]

The amended loss (δ 1e-4, η 1e-6) per image, solved by training/pd_solver.py with the padded shared compile (one static
compile per canonical shape per process), tolerance 1e-3 on the tight gap, cap 40,000, from a = 0 and c = the warm start.
Resumable: a run whose record exists is skipped. Images are loaded once per arm and image and reused across λ_m.
Writes outputs/phase7d/runs/s<s>/<config>/<stem>.npz (a, c as float32) and <stem>.json (loss parts, iterations, gap,
seconds, hashes, the B1 checks).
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
from training import pd_solver as PD  # noqa: E402

DELTA, ETA = 1e-4, 1e-6
GATE = ["acharya_mrudula_048", "acharya_mrudula_072", "acharya_mrudula_073"]
OUT = CM.OUT / "phase7d" / "runs"


def cfg_name(arm, q, lam):
    return f"{arm}__q{q:g}__lam{lam:g}"


def parse(c):
    arm, q, lam = c.split(":")
    if arm not in CM.ARMS:
        raise SystemExit(f"unknown arm {arm}")
    return arm, float(q), float(lam)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--s", type=float, default=0.25)
    ap.add_argument("--stems", nargs="+", default=["all"])
    a = ap.parse_args()
    torch.manual_seed(0)
    stems = CM.stems("train") + CM.stems("val") if a.stems == ["all"] else GATE if a.stems == ["gate"] else a.stems
    cfgs = [parse(c) for c in a.configs]
    env = CM.env_record("torch")
    t_all = time.time()
    for arm in dict.fromkeys(c[0] for c in cfgs):
        for stem in stems:
            CM.assert_allowed(stem)
            todo = [(q, lam) for (ar, q, lam) in cfgs if ar == arm and not (OUT / f"s{a.s:g}" / cfg_name(arm, q, lam) / f"{stem}.json").exists()]
            if not todo:
                continue
            li = CM.loss_inputs(arm, stem)
            lI = CM.log_I(stem)
            for q, lam in todo:
                d = OUT / f"s{a.s:g}" / cfg_name(arm, q, lam)
                d.mkdir(parents=True, exist_ok=True)
                mk = lambda dt: PD.Problem(lI.transpose(2, 0, 1), li["n"].transpose(2, 0, 1), li["w"], li["regions"], li["eligible"],
                                           q, lam, DELTA, ETA, dtype=dt)
                Pg, P = mk(torch.float64), mk(torch.float32)
                t0 = time.time()
                r = PD.solve(P, s=a.s, tol=PD.TOL, cap=PD.CAP, check_every=1000, Pg=Pg, gap_kind=PD.GAP_KIND, shared_compile=True)
                ob = Pg.objective(r["a"], r["ct"])
                sg = PD.stopgrad_objective(Pg, r["a"])
                co = PD.c_optimality(Pg, r["a"], r["c"])
                rec = dict(stem=stem, arm=arm, q=q, lam=lam, delta=DELTA, eta=ETA, s=a.s, it=r["it"], seconds=r["seconds"],
                           compile_seconds=r["compile_seconds"], wall=time.time() - t0, converged=r["converged"], gap_rel=r["gap"]["rel"],
                           box_hit=r["box_hit"], P_over_N=ob["NP"] / Pg.N, S=ob["S"], M=ob["M"], Q=ob["Q"], mean_a2=ob["mean_a2"],
                           stopgrad_total=sg["total"], objective_rel_diff=abs(ob["NP"] / Pg.N - sg["total"]) / abs(sg["total"]),
                           c_max_violation=co["max_violation"], c_n_violating=co["n_violating"],
                           a_median_eligible=float(r["a"].reshape(-1)[Pg.idx].median()),
                           config_hash=li["config_hash"], content_hash=li["content_hash"], env=env)
                np.savez_compressed(d / f"{stem}.npz", a=r["a"].float().cpu().numpy(), c=r["c"].float().cpu().numpy(), uniq=Pg.uniq.cpu().numpy())
                (d / f"{stem}.json").write_text(json.dumps(rec, indent=1, default=float))
                print(cfg_name(arm, q, lam), stem, "it", r["it"], "%.1fs" % r["seconds"], "gap %.2e" % r["gap"]["rel"], "P/N %.6f" % rec["P_over_N"],
                      "conv" if r["converged"] else "", flush=True)
                del P, Pg
            torch.cuda.empty_cache()
    print("done %.1f h" % ((time.time() - t_all) / 3600), flush=True)


if __name__ == "__main__":
    main()
