#!/usr/bin/env python3
"""Information (not registered): the net of the d_nocone pixel rule over its actual footprint on train, with the
same-pair stand-ins (configuration 3, c) of conf_cone_check.py. log_chromaticity env:

    illumination_edge/run.sh ../training/tools/conf_cone_footprint.py <dir holding the arm's check.json>
"""

import json
import sys
from pathlib import Path

import numpy as np

EV = Path(__file__).resolve().parents[3] / "pipeline_study" / "eval"
RUNS = {"d": "d_soft_conf.g_none.r_frozen", "cfg3": "a_cfg3.snapshot20k", "c": "c_disc_conf.g_none.r_frozen"}


def main():
    ck = json.loads((Path(sys.argv[1]) / "check.json").read_text())["rows"]
    R = json.loads((EV / "stage1_rerank60" / "rows.json").read_text())
    rows = {a: {s: {r["id"]: r for r in L if r["kind"] in "im" and r["el0.30"]} for s, L in R[r_].items()} for a, r_ in RUNS.items()}
    stems = sorted(rows["d"])
    n = len(stems)
    si = {s: j for j, s in enumerate(stems)}
    idx = np.random.default_rng(0).integers(0, n, (2000, n))
    N = {k: np.zeros(n) for k in "im"}
    for s in stems:
        for x in rows["d"][s].values():
            N[x["kind"]][si[s]] += 1
    out = {}
    sels = {"raised_from_below_0.9_to_ge_0.9": lambda r: r["d"] < 0.9 and r["new"] >= 0.9,
            "raised_by_more_than_0.05": lambda r: r["new"] - r["d"] > 0.05}
    for name, sel in sels.items():
        F = {k: {a: np.zeros(n) for a in RUNS} for k in "im"}
        cnt = {k: 0 for k in "im"}
        for r in ck:
            x = rows["d"].get(r["image"], {}).get(r["id"])
            if x is None or not sel(r):
                continue
            cnt[x["kind"]] += 1
            for a in RUNS:
                F[x["kind"]][a][si[r["image"]]] += rows[a][r["image"]][r["id"]]["fail0.30"]
        res = {"n_eligible": cnt}
        for X in ("cfg3", "c"):
            dE = {k: 100 * (F[k][X].sum() - F[k]["d"].sum()) / N[k].sum() for k in "im"}
            bE = {k: 100 * (F[k][X][idx].sum(1) - F[k]["d"][idx].sum(1)) / N[k][idx].sum(1) for k in "im"}
            res[X] = dict(shadow_gain=-dE["i"], material_cost=dE["m"], net=-(dE["i"] + dE["m"]) / 2,
                          net_ci=np.percentile(-(bE["i"] + bE["m"]) / 2, [2.5, 97.5]).tolist())
        out[name] = res
    (EV / "conf_cone" / "footprint_net.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
