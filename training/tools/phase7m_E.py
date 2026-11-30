#!/usr/bin/env python3
"""Phase 7m Part E (torch env; METRICS.md "Phase 7m, consolidated"): region-masked coarse flattening, the flattening
reference's old term (illum_only_regions_v1, a·n + grey, λ_m 1, q 0.95, δ 1e-4, η 1e-6) with the material term on
G^R_σ log R (the normalised Gaussian confined to each region; training/pd_region_smooth.py). Reads no labels.

    taskset -c 0-3 training/run.sh tools/phase7m_E.py --sigma 4 [--stems six|all|a,b]

Part C's solver settings: s 0.25, gap tolerance 1e-3, cap 40,000, no alternation (pd_smooth.solve: float32 compiled step,
float64 certificate every 1,000). Resumable. Writes outputs/phase7m/E/runs/E_sigma<σ>/<stem>.npz (x) and <stem>.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
from training import pd_region_smooth as PS  # noqa: E402

ARM, Q, LAM, DELTA, ETA, S, TOL, CAP = "illum_only_regions_v1", 0.95, 1.0, 1e-4, 1e-6, 0.25, 1e-3, 40000
SIX = ["acharya_mrudula_048", "acharya_mrudula_072", "acharya_mrudula_073", "taiwei_cui_075", "taiwei_cui_080", "visaria_keval_037"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sigma", type=float, required=True)
    ap.add_argument("--stems", default="six")
    a = ap.parse_args()
    torch.manual_seed(0)
    stems = SIX if a.stems == "six" else (CM.stems("train") + CM.stems("val")) if a.stems == "all" else a.stems.split(",")
    d = CM.OUT / "phase7m" / "E" / "runs" / f"E_sigma{a.sigma:g}"
    d.mkdir(parents=True, exist_ok=True)
    env = CM.env_record("torch")
    for k, stem in enumerate(stems):
        CM.assert_allowed(stem)
        if (d / f"{stem}.json").exists():
            continue
        li = CM.loss_inputs(ARM, stem)
        lI = CM.log_I(stem).transpose(2, 0, 1)
        n = li["n"].transpose(2, 0, 1)
        args = (lI, n, li["w"], li["regions"], li["eligible"], Q, LAM, DELTA, ETA, a.sigma)
        Pf = PS.RegionSmoothParamProblem(*args, kind="an_bg", device="cuda", dtype=torch.float32)
        Pg = PS.RegionSmoothParamProblem(*args, kind="an_bg", device="cuda", dtype=torch.float64)
        t0 = time.time()
        r = PS.solve(Pf, Pg, s=S, tol=TOL, cap=CAP)
        ob = r["objective"]
        rec = dict(stem=stem, arm=ARM, model="an_bg", lam=LAM, q=Q, s=S, delta=DELTA, eta=ETA, cap=CAP, sigma_px=a.sigma, gamma=Pg.gamma, n_colours=Pg.n_colours,
                   it=r["it"], converged=r["converged"], gap_rel=r["gap"]["rel"], P_over_N=ob["total"], S=ob["S"], M=ob["M"], Q=ob["Q"], E=ob["E"],
                   seconds=r["seconds"], compile_seconds=r["compile_seconds"], wall=time.time() - t0, hist=r["hist"],
                   config_hash=li["config_hash"], content_hash=li["content_hash"], env=env)
        np.savez_compressed(d / f"{stem}.npz", x=r["x"].float().cpu().numpy(), c=(r["ct"] * Pg.isq[:, None]).float().cpu().numpy())
        (d / f"{stem}.json").write_text(json.dumps(rec, indent=1, default=float))
        print(k + 1, len(stems), stem, "σ", a.sigma, "it", r["it"], "conv" if r["converged"] else "    ", "gap %.2e" % r["gap"]["rel"],
              "P/N %.6f" % ob["total"], "%.0fs" % rec["wall"], flush=True)
        del Pf, Pg
        torch.cuda.empty_cache()
    print("done", flush=True)


if __name__ == "__main__":
    main()
