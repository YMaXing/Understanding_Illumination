#!/usr/bin/env python3
"""Different-material d-pair guard for the region failure-mode analysis (METRICS.md addendum "different-material d
pairs"; ANALYSIS ONLY; TRAIN ONLY; label-free maps, annotation labels only, no grade read). Grader env:

    training/grade.sh tools/region_failure_guard.py
"""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
import region_failure as RF  # noqa: E402
import region_failure_modes as RFM  # noqa: E402


def main():
    st = CM.split_table()
    jobs, meta = [], {}
    for s in RF.train_stems():
        dp = []
        for p in json.loads((CM.METRICS / "annotations" / f"{s}.json").read_text())["pairs"]:
            if p["type"] == "d" and p["material"] == "different":
                kind = "d_L" if p["illumination"] == "same" else "d_unscored"
                dp.append(dict(id=p["id"], A=p["A"], B=p["B"]))
                meta[(s, p["id"])] = dict(kind=kind, group="the38" if st[s]["set"] == "draw54" else "the42", glossy=bool(st[s].get("glossy_pool")))
        if dp:
            jobs.append((s, dp))
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(RFM.one, jobs))
    P = [{**r, **meta[(s, r["id"])]} for s, v in res for r in v["pairs"]]
    n = len(P)
    maps = ["frozen", "X", "cand", "candlink"] + sorted({k[4:] for k in P[0] if k.startswith("rel_V")})
    G = {}
    L = ["# Guard: different-material d pairs put into one group (train, 60 images)", "",
         f"{n} pairs: d_L (same illumination) {sum(p['kind'] == 'd_L' for p in P)}, d_unscored {sum(p['kind'] == 'd_unscored' for p in P)}; "
         f"the 42 {sum(p['group'] == 'the42' for p in P)}, the 38 {sum(p['group'] == 'the38' for p in P)}; on {len(jobs)} images.", "",
         "| map / variant | in one group | share | d_L | d_unscored | the 42 | the 38 | a patch with no group |", "|---|---|---|---|---|---|---|---|"]
    for m in maps:
        same = [p for p in P if p[f"rel_{m}"] == "same"]
        G[m] = dict(n_same=len(same), share=100 * len(same) / n, none=sum(p[f"rel_{m}"] == "none" for p in P))
        L.append(f"| {m} | {len(same)} | {100 * len(same) / n:.1f} % | {sum(p['kind'] == 'd_L' for p in same)} | {sum(p['kind'] == 'd_unscored' for p in same)} | "
                 f"{sum(p['group'] == 'the42' for p in same)} | {sum(p['group'] == 'the38' for p in same)} | {G[m]['none']} |")
    f = [p["feat"] for p in P if "dchi" in p["feat"]]
    dchi = np.array([x["dchi"] for x in f])
    hts = np.array([x["height"] for x in f if x.get("height") is not None])
    L += ["", f"Under the candidate's linking (pairs in two different s2 regions, {len(f)}): dχ median {np.median(dchi):.3f} "
          f"[IQR {np.percentile(dchi, 25):.3f}, {np.percentile(dchi, 75):.3f}]; join height ≤ 0.06: {int((hts <= 0.06).sum())}, ≤ 0.08: {int((hts <= 0.08).sum())}, "
          f"≤ 0.10: {int((hts <= 0.10).sum())} of {len(hts)} eligible; ineligible (a region below A_min 200 or < 20 interior px): "
          f"{sum(not x['eligible'] for x in f)}.",
          f"In one s2 region already under the candidate: {sum(p['rel_cand'] == 'same' for p in P)}; frozen: {sum(p['rel_frozen'] == 'same' for p in P)}.", ""]
    out = RF.OUT / "guard_diffmat.json"
    out.write_text(json.dumps(dict(n=n, maps=G, pairs=P), indent=1, default=float))
    (RF.OUT / "guard_diffmat.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
