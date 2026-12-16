#!/usr/bin/env python3
"""Lift-only soft-link GPU solves (batch softlit12, 9bef755): where log L blows up (CPU, numpy; reads stored solves and
bundles; solves nothing, reads no label).

    training/run_cpu.sh tools/soft_link_diag.py [--out DIR]

Per lift-only run and image: Δ = max over channels of |log L(run) − log L(base)|, base = the run's bundle's Stage 1 solve
(runs/<base bundle id>). Blow-up pixels: Δ > 1.0 (and, beside it, the 100 largest Δ). Each is classified:
  - eligible (in the material term) or not, and why not (band, sky, saturated, small; several may hold);
  - its region (s2 = the solve's groups) anchored (≥ 1 eligible pixel, so it has c_g) or not;
  - for anchored regions: linked (≥ 1 kept pair) or not, and at its floor (c_g within 1e-3 of ĉ_g in every channel).
Shares are of the blow-up pixels; beside them, the same categories' shares of all pixels.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
from training.pd_link import clique_pairs  # noqa: E402

PS = PP.root("pipeline_study")
RUNS = PS / "runs"
LIFT = [f"{b}.sl_{t}_lift_l{l}" for t, b in (("v2f", "d_soft_conf.g_none.r_frozen"), ("v2b", "d_soft_conf.g_none.r_cand"))
        for l in ("3e-4", "1e-3", "1e-2")]
THR = 1.0


def classify(stem, run):
    base = run.split(".sl_")[0]
    z = np.load(PS / "bundles" / base / f"{stem}.npz")
    masks = {k: z[f"region/mask/{k}"].astype(bool) for k in ("band", "sky", "saturated", "small")}
    el = ~(masks["band"] | masks["sky"] | masks["saturated"] | masks["small"])
    reg = z["group_ids"].astype(np.int64)
    u = np.unique(reg[el])
    a = json.loads((RUNS / run / stem / f"{stem}_optimum.json").read_text())
    links = Path(a["soft_link"]["inputs"]["links_file"])
    pairs = np.load(links)["pairs"][:, :2]
    pairs = pairs[np.isin(pairs, u).all(1)]
    linked = np.zeros(int(reg.max()) + 1, bool)
    linked[pairs.ravel()] = True
    zr, zb = np.load(RUNS / run / stem / f"{stem}_optimum.npz"), np.load(RUNS / base / stem / f"{stem}_optimum.npz")
    D = np.abs(zr["log_L"].astype(np.float64) - zb["log_L"].astype(np.float64)).max(-1)
    at_floor = np.zeros(int(reg.max()) + 1, bool)
    at_floor[u] = (np.abs(zr["c"].astype(np.float64) - zb["c"].astype(np.float64)) <= 1e-3).all(1)
    anchored = np.zeros(int(reg.max()) + 1, bool)
    anchored[u] = True

    def cats(m):
        n = max(int(m.sum()), 1)
        an = anchored[reg] & m
        return dict(n=int(m.sum()), eligible=float((el & m).sum() / n), ineligible=float((~el & m).sum() / n),
                    **{f"mask_{k}": float((v & m).sum() / n) for k, v in masks.items()},
                    region_unanchored=float((~anchored[reg] & m).sum() / n),
                    anchored_linked=float((an & linked[reg]).sum() / n), anchored_unlinked=float((an & ~linked[reg]).sum() / n),
                    anchored_at_floor=float((an & at_floor[reg]).sum() / n))
    top = np.zeros(D.size, bool)
    top[np.argsort(D.ravel())[-100:]] = True
    top = top.reshape(D.shape)
    return dict(stem=stem, run=run, max=float(D.max()), p99=float(np.percentile(D, 99)), gap=a["gap_rel"],
                blowup=cats(D > THR), top100=cats(top), all=cats(np.ones_like(el)),
                ineligible_max=float(D[~el].max()) if (~el).any() else None, eligible_max=float(D[el].max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=CM.OUT / "soft_link" / "diag")
    a = ap.parse_args()
    stems = json.loads((PS / "manifests" / "imagesets.json").read_text())["sets"]["screen12"]
    rows = [classify(s, r) for r in LIFT for s in stems]
    agg = {}
    for key in ("blowup", "top100"):
        n = sum(r[key]["n"] for r in rows)
        agg[key] = dict(n=n, **{k: sum(r[key][k] * r[key]["n"] for r in rows) / max(n, 1)
                                for k in rows[0][key] if k != "n"})
    agg["all"] = {k: float(np.mean([r["all"][k] for r in rows])) for k in rows[0]["all"] if k != "n"}
    out = dict(rule=__doc__, threshold=THR, runs=LIFT, aggregate=agg, rows=rows)
    a.out.mkdir(parents=True, exist_ok=True)
    f = a.out / "blowup.json"
    f.write_text(json.dumps(out, indent=1))
    for k, v in agg.items():
        print(k, json.dumps({kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}))
    for r in rows:
        print(f"{r['run'].split('.sl_')[1]:16s} {r['stem']:22s} max {r['max']:7.2f} p99 {r['p99']:.2f} gap {r['gap']:.2f} "
              f"blowup n {r['blowup']['n']:6d} inel {r['blowup']['ineligible']:.2f} unanch {r['blowup']['region_unanchored']:.2f} "
              f"elig_max {r['eligible_max']:.2f} inel_max {r['ineligible_max']}")
    print(f, hashlib.sha256(f.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
