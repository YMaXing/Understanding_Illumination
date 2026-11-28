#!/usr/bin/env python3
"""Phase 7c A4 (grader env, numpy + scipy only; METRICS.md "Phase 7c"). No labels.

    training/grade.sh tools/phase7c_a4.py

Per region (bundle group ids), for every gate config, both arms (working_default from outputs/phase7b/gate, illum_only
from outputs/phase7c/a3/gate): the median over the region's pixels of |a_lr0.01 − a_lr0.003| at step 5000, and the share
of the region's boundary links (4-neighbour links with one end in the region and the other outside) with
w_link = min(w_p, w_q) < 0.5. Spearman across regions (pooled and per image) and a binned table. Regions without
boundary links are excluded. Writes outputs/phase7c/a4.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import common as CM  # noqa: E402

STEMS = ["acharya_mrudula_048", "acharya_mrudula_072", "acharya_mrudula_073"]
CONFIGS = [(0.95, 10.0), (0.95, 0.3), (0.5, 10.0)]
GATES = {"working_default_regions_v1": CM.OUT / "phase7b" / "gate", "illum_only_regions_v1": CM.OUT / "phase7c" / "a3" / "gate"}
BINS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0000001]


def region_share(w, g):
    wx, wy = np.minimum(w[:, 1:], w[:, :-1]), np.minimum(w[1:], w[:-1])
    R = int(g.max()) + 1
    weak, cnt = np.zeros(R), np.zeros(R)
    for B, W_, A, C in ((g[:, 1:] != g[:, :-1], wx, g[:, :-1], g[:, 1:]), (g[1:] != g[:-1], wy, g[:-1], g[1:])):
        for lab in (A[B], C[B]):
            np.add.at(cnt, lab, 1)
            np.add.at(weak, lab, (W_[B] < 0.5).astype(float))
    return np.where(cnt > 0, weak / np.maximum(cnt, 1), np.nan), cnt


def main():
    out = dict(stems=STEMS, regions_equal_across_arms={}, rows=[])
    for s in STEMS:
        out["regions_equal_across_arms"][s] = bool(np.array_equal(CM.loss_inputs(CM.ARMS[0], s)["regions"], CM.loss_inputs("illum_only_regions_v1", s)["regions"]))
    for arm, gate in GATES.items():
        geo = {}
        for s in STEMS:
            li = CM.loss_inputs(arm, s)
            share, cnt = region_share(li["w"], li["regions"])
            geo[s] = (li["regions"], share, cnt)
        for q, lam in CONFIGS:
            X, Y, per = [], [], {}
            for s in STEMS:
                g, share, cnt = geo[s]
                a1 = np.load(gate / f"q{q}_lam{lam}_lr0.01" / f"{s}.npz")["a5000"]
                a2 = np.load(gate / f"q{q}_lam{lam}_lr0.003" / f"{s}.npz")["a5000"]
                d = np.abs(a1.astype(np.float64) - a2)
                order = np.argsort(g.ravel(), kind="stable")
                gs, ds = g.ravel()[order], d.ravel()[order]
                labs, starts = np.unique(gs, return_index=True)
                med = np.array([np.median(x) for x in np.split(ds, starts[1:])])
                sh = share[labs]
                ok = np.isfinite(sh)
                x, y = sh[ok], med[ok]
                X.append(x)
                Y.append(y)
                rho = spearmanr(x, y)
                per[s] = dict(n_regions=int(ok.sum()), spearman=float(rho.statistic), p=float(rho.pvalue))
            X, Y = np.concatenate(X), np.concatenate(Y)
            rho = spearmanr(X, Y)
            table = []
            for lo, hi in zip(BINS[:-1], BINS[1:]):
                m = (X >= lo) & (X < hi)
                table.append(dict(bin=[lo, min(hi, 1.0)], n_regions=int(m.sum()), median_abs_da=float(np.median(Y[m])) if m.any() else None,
                                  p90_abs_da=float(np.percentile(Y[m], 90)) if m.any() else None))
            rec = dict(arm=arm, q=q, lam=lam, n_regions=int(len(X)), spearman=float(rho.statistic), p=float(rho.pvalue), per_image=per, table=table)
            out["rows"].append(rec)
            print(arm[:16], q, lam, "n %d rho %.3f p %.2g" % (len(X), rho.statistic, rho.pvalue),
                  [(t["bin"][0], t["n_regions"], None if t["median_abs_da"] is None else round(t["median_abs_da"], 4)) for t in table],
                  {k: round(v["spearman"], 3) for k, v in per.items()}, flush=True)
    (CM.OUT / "phase7c" / "a4.json").write_text(json.dumps(out, indent=1))
    print("regions equal across arms:", out["regions_equal_across_arms"])


if __name__ == "__main__":
    main()
