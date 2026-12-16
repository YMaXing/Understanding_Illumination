#!/usr/bin/env python3
"""Lift-only soft link on screening crops (CPU): divergence or certificate, and the pin + floor vs floor + ceiling
variants. Reads stored solves and bundles; writes only under training/outputs/soft_link/crops/.

    training/run_cpu.sh tools/soft_link_crops.py --stem S [--lam 1e-3] [--cap 20000] [--variants pin_floor floor_ceiling]

Crop: the 96 × 96 window (stride 16) of the image with the most pixels whose log L moved by > 1 in the GPU solve
runs/<frozen base>.sl_v2f_lift_l1e-3 (against the base's Stage 1 solve), among windows with ≥ 6 kept linked regions.
On the crop (arm d's model, Stage 1 constants, float64 iterates, uncompiled): λ = 0 first (its c is ĉ, its means of a
and b the pin, its log L the reference), then each variant at λ, cap 20,000 with no early stop; every 1,000 iterations
the relative gap and P/N are recorded, and at the end max |Δ log L| against λ = 0 and the anchor changes.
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
from training import pd_link as PL  # noqa: E402

PS = PP.root("pipeline_study")
BASE = "d_soft_conf.g_none.r_frozen"
GPU_RUN = BASE + ".sl_v2f_lift_l1e-3"
LINKS = PP.legacy("codebase-reflection") / "training" / "outputs" / "region_failure" / "link_lists" / "v2_frozen_c0.10_a200_g0.7"
Q, LAM, DELTA, ETA, S = 0.95, 1.0, 1e-4, 1e-6, 0.25
G = 0.0374725623221707
WIN, STRIDE = 96, 16
G3 = np.ones(3) / np.sqrt(3)


def pick_window(stem, reg, el, pairs):
    D = np.abs(np.load(PS / "runs" / GPU_RUN / stem / f"{stem}_optimum.npz")["log_L"].astype(np.float64)
               - np.load(PS / "runs" / BASE / stem / f"{stem}_optimum.npz")["log_L"].astype(np.float64)).max(-1) > 1.0
    H, W = reg.shape
    best = None
    for y in range(0, H - WIN + 1, STRIDE):
        for x in range(0, W - WIN + 1, STRIDE):
            r, e = reg[y:y + WIN, x:x + WIN], el[y:y + WIN, x:x + WIN]
            u = np.unique(r[e])
            k = pairs[np.isin(pairs, u).all(1)]
            if len(np.unique(k)) < 6:
                continue
            n = int(D[y:y + WIN, x:x + WIN].sum())
            if best is None or n > best[0]:
                best = (n, y, x, len(np.unique(k)), len(k))
    return best


def run(args, lam, **kw):
    P = PL.LinkProblem(*args, lam, form="lift" if lam > 0 else "sym", **kw)
    t = time.time()
    r = PL.solve(P, P, s=S, tol=0.0, cap=kw_cap[0], check_every=1000, compile_step=False)
    return P, r, time.time() - t


kw_cap = [20000]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", required=True)
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--cap", type=int, default=20000)
    ap.add_argument("--variants", nargs="+", default=["pin_floor", "floor_ceiling"])
    ap.add_argument("--out", type=Path, default=CM.OUT / "soft_link" / "crops")
    a = ap.parse_args()
    kw_cap[0] = a.cap
    torch.set_num_threads(1)
    CM.assert_allowed(a.stem)
    li = CM.loss_inputs(str(PS / "bundles" / BASE), a.stem)
    pairs = np.load(LINKS / f"{a.stem}.npz")["pairs"][:, :2].astype(np.int64)
    n_, y0, x0, nreg, npair = pick_window(a.stem, li["regions"], li["eligible"], pairs)
    Y, X = slice(y0, y0 + WIN), slice(x0, x0 + WIN)
    K, IO, cfg = CM.grader_modules()
    lI = IO.load_image(cfg, a.stem, path=CM.OUT / "phase7m" / "M" / "e2e_cfg3" / a.stem / "images" / f"{a.stem}.tif")["lI"][Y, X]
    n, w, reg, el = li["n"][Y, X], li["w"][Y, X], li["regions"][Y, X], li["eligible"][Y, X]
    u = np.unique(reg[el])
    pr = pairs[np.isin(pairs, u).all(1)]
    args = (lI.transpose(2, 0, 1), n.transpose(2, 0, 1), w, reg, el, Q, LAM, DELTA, ETA, pr)
    rec = dict(stem=a.stem, window=[y0, x0, WIN], blowup_px_in_window=n_, linked_regions=nreg, pairs=npair, lam=a.lam, cap=a.cap, G=G)
    P0, r0, t0 = run(args, 0.0)
    c0 = P0.c_from_ct(r0["ct"]).numpy()
    x0_ = r0["x"].numpy()
    L0 = x0_[0][..., None] * n + x0_[1][..., None] * G3
    rec["lam0"] = dict(gap=r0["gap"]["rel"], P_over_N=r0["gap"]["NP"] / P0.N, seconds=t0)
    print(json.dumps({k: v for k, v in rec.items()}), flush=True)
    pin = x0_.mean((1, 2))
    for v in a.variants:
        kw = dict(c_hat=c0, floor=True) | (dict(pin_x=pin) if v == "pin_floor" else dict(ceiling=True))
        P, r, t = run(args, a.lam, **kw)
        x = r["x"].numpy()
        L = x[0][..., None] * n + x[1][..., None] * G3
        dc = P.c_from_ct(r["ct"]).numpy() - c0
        hist = [dict(it=h["it"], rel=h["rel"], P_over_N=h["NP"] / P.N) for h in r["hist"]]
        o = P.objective(r["x"], r["ct"])
        rec[v] = dict(gap=r["gap"]["rel"], below_G_at=next((h["it"] for h in hist if h["rel"] <= G), None),
                      P_over_N=o["total"], P_over_N_lam0=rec["lam0"]["P_over_N"], max_dlogL=float(np.abs(L - L0).max()),
                      p99_dlogL=float(np.percentile(np.abs(L - L0).max(-1), 99)), min_dc=float(dc.min()), max_dc=float(dc.max()),
                      hist=hist, seconds=t, link=r["link"])
        print(v, json.dumps({k: (val if k != "hist" else [(h["it"], round(h["rel"], 5), round(h["P_over_N"], 6)) for h in val])
                             for k, val in rec[v].items() if k != "link"}), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.stem}_lam{a.lam:g}.json").write_text(json.dumps(rec, indent=1, default=float))


if __name__ == "__main__":
    main()
