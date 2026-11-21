#!/usr/bin/env python3
"""Threshold grids (owner, Phase 2 review): for each statistic, the thresholds at which 1, 2, 5, 10, 15, 20, 30, 43 % of the
|s(4)|-weighted i/b pairs exceed it, pooled over the 46 (t = the smallest pair value whose weighted i/b share strictly above
it is <= the rate; the same rule as Phase 1's t*). Absolute units. The re-tuned D(0.06) 43 % point is t = 2 exactly (the
frozen threshold; it flags 43.2 % of i/b pairs at pair level). -> outputs/dperp/p2_grids.json

    illumination_edge/run.sh dperp/p2_grid.py
"""
import json

import dpcommon as P
import numpy as np

import p0
import p1

RATES = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.43]
STATS = {"S_A": "S_A = d⊥ of the scale-4 step (log-RGB units)", "theta": "θ = atan2(d⊥, |d∥|) (radians)",
         "D06": "current D(0.06) = stored fine_D (detector units)"}
R = [r for r in p0.read_pairs_csv().values()]
pos = np.array([r["type"] == "m" for r in R])
neg = np.array([r["type"] in ("i", "b") for r in R])
w = np.array([float(r["w4"]) for r in R])
out = {}
for k, nm in STATS.items():
    s = np.array([float(r[k]) for r in R])
    rk = p1.Ranked(s, pos, neg)
    g = []
    for f in RATES:
        m = rk.metrics(w[None], np.array([f]))
        if k == "D06" and f == 0.43:
            g.append(dict(rate=f, t=2.0, ib_share_above=float((w * neg * (s > 2)).sum() / (w * neg).sum()),
                          m_share_above=float((w * pos * (s > 2)).sum() / (w * pos).sum()), note="frozen threshold, by rule"))
            continue
        g.append(dict(rate=f, t=float(m["tstar"][0]), ib_share_above=float(m["fpr_at"][0]), m_share_above=float(m["catch"][0])))
    out[k] = dict(name=nm, grid=g)
out["D06"]["current_threshold"] = dict(t=2.0, ib_share_above=float((w * neg * (s > 2)).sum() / (w * neg).sum()),
                                       m_share_above=float((w * pos * (s > 2)).sum() / (w * pos).sum()))
(P.OUT / "p2_grids.json").write_text(json.dumps(out, indent=1))
for k, e in out.items():
    print(e["name"])
    for x in e["grid"]:
        print(f"  {x['rate']:.0%}: t = {x['t']:.5g}   (i/b share above {x['ib_share_above']:.4f}; m share above {x['m_share_above']:.3f})")
    if "current_threshold" in e:
        c = e["current_threshold"]
        print(f"  current: t = 2   (i/b share above {c['ib_share_above']:.4f}; m share above {c['m_share_above']:.3f})")
