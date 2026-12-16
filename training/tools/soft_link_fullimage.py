#!/usr/bin/env python3
"""Lift-only soft link on a full screening image, on CPU: does the iteration diverge or does the certificate fail?
Reads stored solves, bundles and link lists; writes only training/outputs/soft_link/fullimage/.

    training/run_cpu.sh tools/soft_link_fullimage.py --stem S --variant pin_floor|floor_ceiling --dtype float32|float64
        [--lam 1e-3] [--cap 8000] [--every 500] [--threads 6]

The harness's inputs for setting sl_v2f_lift (frozen regions, V2-frozen links, targets and pin from
runs/d_soft_conf.g_none.r_frozen), Stage 1 constants; Pf in the given dtype (float32 = the GPU's iterates), the gap in
float64; uncompiled. Every `every` iterations: the relative gap, P/N, and max |Δ log L| against the base's stored solve.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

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
from training import pd_fast as PF  # noqa: E402
from training import pd_link as PL  # noqa: E402

PS = PP.root("pipeline_study")
BASE = "d_soft_conf.g_none.r_frozen"
LINKS = PP.legacy("codebase-reflection") / "training" / "outputs" / "region_failure" / "link_lists" / "v2_frozen_c0.10_a200_g0.7"
Q, LAM, DELTA, ETA, S = 0.95, 1.0, 1e-4, 1e-6, 0.25
G3 = np.ones(3) / np.sqrt(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", required=True)
    ap.add_argument("--variant", required=True, choices=["pin_floor", "floor_ceiling", "base"])
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--cap", type=int, default=8000)
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", type=Path, default=CM.OUT / "soft_link" / "fullimage")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    CM.assert_allowed(a.stem)
    li = CM.loss_inputs(str(PS / "bundles" / BASE), a.stem)
    K, IO, cfg = CM.grader_modules()
    lI = IO.load_image(cfg, a.stem, path=CM.OUT / "phase7m" / "M" / "e2e_cfg3" / a.stem / "images" / f"{a.stem}.tif")["lI"]
    zb = np.load(PS / "runs" / BASE / a.stem / f"{a.stem}_optimum.npz")
    c_hat, pin, Lb = zb["c"].astype(np.float64), zb["x"].astype(np.float64).mean((1, 2)), zb["log_L"].astype(np.float64)
    pairs = np.load(LINKS / f"{a.stem}.npz")["pairs"][:, :2].astype(np.int64)
    args = (lI.transpose(2, 0, 1), li["n"].transpose(2, 0, 1), li["w"], li["regions"], li["eligible"], Q, LAM, DELTA, ETA, pairs, a.lam)
    if a.variant == "base":                                     # λ = 0: the Stage 1 problem itself (reference trajectory)
        args = args[:-1] + (0.0,)
        kw = dict(form="sym")
    else:
        kw = dict(form="lift", c_hat=c_hat, floor=True) | (dict(pin_x=pin) if a.variant == "pin_floor" else dict(ceiling=True))
    dt = torch.float32 if a.dtype == "float32" else torch.float64
    Pf = PL.LinkProblem(*args, dtype=dt, **kw)
    Pg = PL.LinkProblem(*args, **kw)
    n = li["n"].astype(np.float64)
    rows = []
    t0 = time.time()

    # the solve, with a per-checkpoint record: run pd_link.solve's loop by hand through its snap hook is not enough
    # (only at pd_fast.SNAPS), so the checkpoints come from solve's own gap history plus a log L callback here
    orig = Pg.gap_tight

    def gap_and_record(x, ct, *rest):
        G = orig(x, ct, *rest)
        xx = x.cpu().numpy()
        L = xx[0][..., None] * n + xx[1][..., None] * G3
        d = np.abs(L - Lb).max(-1)
        rows.append(dict(rel=G["rel"], P_over_N=G["NP"] / Pg.N, max_dlogL=float(d.max()), p99_dlogL=float(np.percentile(d, 99)),
                         seconds=time.time() - t0))
        print(f"{len(rows) * a.every:6d} rel {G['rel']:.4g} P/N {G['NP'] / Pg.N:.6f} max|dL| {d.max():.3f} p99 {np.percentile(d, 99):.3f} "
              f"{time.time() - t0:.0f}s", flush=True)
        return G
    Pg.gap_tight = gap_and_record
    r = PL.solve(Pf, Pg, s=S, tol=0.0, cap=a.cap, check_every=a.every, compile_step=False)
    base_PN = json.loads((PS / "runs" / BASE / a.stem / f"{a.stem}_optimum.json").read_text())["P_over_N"]
    out = dict(stem=a.stem, variant=a.variant, dtype=a.dtype, lam=a.lam, cap=a.cap, base_P_over_N=base_PN, rows=rows,
               link={k: v for k, v in r["link"].items()}, rule=__doc__)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.stem}_{a.variant}_{a.dtype}_lam{a.lam:g}.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
