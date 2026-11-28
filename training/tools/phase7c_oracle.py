#!/usr/bin/env python3
"""Phase 7c oracle synthetic test (torch env; METRICS.md "Phase 7c, Part D", run only if a Part B or C stop fires).

    training/run.sh tools/phase7c_oracle.py --delta D [--s 1 0.25]

A 384 × 384 image, 16 seeded Voronoi material regions with constant log R in [−2, −0.2]³ (rng 0); n constant = the
per-image ISD (candidate i) of acharya_mrudula_048; a_true = 0.15 (x/W − 0.5) − 1.5 inside two cast-shadow polygons
that cross region boundaries, with a 4 px linear penumbra; log I = log R + a_true n. Perfect inputs: w = 0 at penumbra
pixels (so every link touching one has weight 0), 1 elsewhere; regions = the true partition; eligible = all. The amended
loss and solver at δ, η 1e-6, the three B3 settings. Recovered if, outside the penumbra, |a − a_true − m| has median
< 0.02 and p99 < 0.1, m = median(a − a_true). Writes outputs/phase7c/oracle.json and oracle_<setting>.npz.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import common as CM  # noqa: E402
from training import ncand as NC  # noqa: E402
from training import pd_solver as PD  # noqa: E402

H = W = 384
SETTINGS = [(0.95, 10.0), (0.95, 0.3), (0.5, 10.0)]


def polygon_mask(pts):
    """Even-odd point-in-polygon on pixel centres."""
    yy, xx = np.mgrid[0:H, 0:W] + 0.5
    inside = np.zeros((H, W), bool)
    n = len(pts)
    for i in range(n):
        (x1, y1), (x2, y2) = pts[i], pts[(i + 1) % n]
        cond = (y1 > yy) != (y2 > yy)
        xint = (x2 - x1) * (yy - y1) / (y2 - y1 + 1e-12) + x1
        inside ^= cond & (xx < xint)
    return inside


def scene():
    rng = np.random.default_rng(0)
    seeds = rng.uniform(0, [W, H], (16, 2))
    yy, xx = np.mgrid[0:H, 0:W]
    d = (xx[..., None] - seeds[:, 0]) ** 2 + (yy[..., None] - seeds[:, 1]) ** 2
    reg = d.argmin(-1)
    logR = rng.uniform(-2, -0.2, (16, 3))[reg]
    hard = polygon_mask([(40, 60), (220, 30), (260, 150), (90, 200)]) | polygon_mask([(200, 250), (360, 210), (330, 370)])
    sd = distance_transform_edt(hard) - distance_transform_edt(~hard)       # > 0 inside
    soft = np.clip(0.5 + sd / 4.0, 0, 1)                                      # 4 px linear ramp
    pen = (soft > 0) & (soft < 1)
    a_true = 0.15 * (xx / W - 0.5) - 1.5 * soft
    n = np.broadcast_to(NC.n_map("img", "acharya_mrudula_048")[0, 0].astype(np.float64), (H, W, 3)).copy()
    lI = logR + a_true[..., None] * n
    w = np.where(pen, 0.0, 1.0)
    return dict(reg=reg, logR=logR, a_true=a_true, pen=pen, n=n, lI=lI, w=w, shadow_frac=float(hard.mean()),
                regions_crossed=int(len(np.unique(reg[hard]))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta", type=float, required=True)
    ap.add_argument("--eta", type=float, default=1e-6)
    ap.add_argument("--s", type=float, nargs="+", default=[1.0, 0.25])
    a = ap.parse_args()
    torch.manual_seed(0)
    sc = scene()
    out = dict(delta=a.delta, eta=a.eta, shadow_frac=sc["shadow_frac"], regions_crossed_by_shadows=sc["regions_crossed"],
               penumbra_frac=float(sc["pen"].mean()), runs=[])
    el = np.ones((H, W), bool)
    keep = ~sc["pen"]
    for q, lam in SETTINGS:
        mk = lambda dt: PD.Problem(sc["lI"].transpose(2, 0, 1), sc["n"].transpose(2, 0, 1), sc["w"], sc["reg"], el, q, lam, a.delta, a.eta, dtype=dt)
        Pg, P = mk(torch.float64), mk(torch.float32)
        maps = {}
        for s in a.s:
            r = PD.solve(P, s=s, Pg=Pg, gap_kind=PD.GAP_KIND, tol=PD.TOL, cap=PD.CAP, check_every=1000, compile_step=True)
            am = r["a"].cpu().numpy()
            e = am - sc["a_true"]
            m = float(np.median(e[keep]))
            dev = np.abs(e - m)[keep]
            sg = PD.stopgrad_objective(Pg, torch.as_tensor(sc["a_true"], dtype=torch.float64, device="cuda"))
            rec = dict(q=q, lam=lam, s=s, it=r["it"], seconds=r["seconds"], gap_rel=r["gap"]["rel"], converged=r["converged"],
                       offset_m=m, dev_median=float(np.median(dev)), dev_p99=float(np.percentile(dev, 99)), dev_max=float(dev.max()),
                       recovered=bool(np.median(dev) < 0.02 and np.percentile(dev, 99) < 0.1),
                       P_over_N_solution=Pg.objective(r["a"], r["ct"])["NP"] / Pg.N, P_stopgrad_at_truth=sg["total"],
                       P_stopgrad_at_solution=PD.stopgrad_objective(Pg, r["a"])["total"])
            maps[s] = am
            out["runs"].append(rec)
            np.savez_compressed(CM.OUT / "phase7c" / f"oracle_q{q}_lam{lam}_s{s:g}.npz", a=am.astype(np.float32))
            print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
        if len(maps) == 2:
            v = list(maps.values())
            out["runs"][-1]["max_abs_da_between_settings"] = float(np.abs(v[0] - v[1]).max())
            print("max|Δa| between settings %.4f" % out["runs"][-1]["max_abs_da_between_settings"], flush=True)
    (CM.OUT / "phase7c" / "oracle.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
