#!/usr/bin/env python3
"""Phase 7g addendum 2, item 3: real penumbra widths at every annotated shadow pair (train + val; the 42 and the 38).

    taskset -c 0-3 edge_pipeline/run.sh tools/phase7g_penumbra_pairs.py

Labels v1.1 (outputs/phase4b/labels.json), type i, weight w4. Edge point A + edge_pos·u (u = unit A→B); the profile of
L = importance.lum(img) along u over ±40 px; σ_b by penumbra.fit_sigma. Reports counts and w4-weighted shares per σ_b and
binned, and the share of shadow weight with σ_b ≥ 8. Writes outputs/phase7g/penumbra_pairs.json.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import sources as SRC  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BINS = [(1, 2), (3, 4), (5, 7), (8, 12), (13, 20)]


def _one(job):
    setname, stem, pairs = job
    sys.path.insert(0, str(ROOT.parent / "illumination_edge"))
    import common as IC
    import importance as IM
    from edge_pipeline import adapters as AD
    from edge_pipeline import penumbra as PN
    L = IM.lum(IC.load_rgb(AD.image_inputs(setname, stem)["image"]))
    out = []
    for p in pairs:
        q = p["q"]
        ar, ac, br, bc = q["a_row"], q["a_col"], q["b_row"], q["b_col"]
        ln = float(np.hypot(br - ar, bc - ac))
        if ln == 0:
            continue
        uy, ux = (br - ar) / ln, (bc - ac) / ln
        ey, ex = ar + p["edge_pos"] * uy, ac + p["edge_pos"] * ux
        d, v = PN.profile(L, ey, ex, uy, ux)
        out.append(dict(stem=stem, set=setname, t=p["t"], w4=float(p["w4"]), sigma_b=(PN.fit_sigma(d, v) if d is not None else None)))
    return out


def summarize(rs):
    rs = [r for r in rs if r["sigma_b"] is not None]
    W = sum(r["w4"] for r in rs)
    per = {}
    for r in rs:
        k = int(r["sigma_b"])
        c, w = per.get(k, (0, 0.0))
        per[k] = (c + 1, w + r["w4"])
    binned = {f"{lo}-{hi}": dict(count=sum(c for k, (c, _) in per.items() if lo <= k <= hi),
                                 weight_share=sum(w for k, (_, w) in per.items() if lo <= k <= hi) / W if W else None) for lo, hi in BINS}
    return dict(n=len(rs), weight=W, per_sigma={k: dict(count=c, weight_share=w / W) for k, (c, w) in sorted(per.items())}, binned=binned,
                weight_share_sigma_ge8=sum(r["w4"] for r in rs if r["sigma_b"] >= 8) / W if W else None,
                count_share_sigma_ge8=sum(1 for r in rs if r["sigma_b"] >= 8) / len(rs) if rs else None)


def main():
    lab = json.loads((SRC.OUT / "phase4b" / "labels.json").read_text())
    tab = json.loads((ROOT.parent / "metrics" / "splits" / "split100.json").read_text())["images"]
    rows = tab.values() if isinstance(tab, dict) else tab
    keep = {r["stem"] for r in rows if r["split"] in ("train", "val")}
    setof = {stem: setname for setname, stem in list(SRC.jobs_42()) + list(SRC.jobs_38())}
    jobs = []
    for im in lab["images"]:
        if im["stem"] in keep and im["stem"] in setof:
            pairs = [p for p in im["v11"] if p["type"] == "i"]
            if pairs:
                jobs.append((setof[im["stem"]], im["stem"], pairs))
    with ProcessPoolExecutor(3) as ex:
        res = [r for rr in ex.map(_one, jobs) for r in rr]
    out = dict(all=summarize(res), the_42=summarize([r for r in res if r["set"] != SRC.FRESH_SET]),
               the_38=summarize([r for r in res if r["set"] == SRC.FRESH_SET]), images=len(jobs), pairs=res)
    (SRC.OUT / "phase7g").mkdir(parents=True, exist_ok=True)
    (SRC.OUT / "phase7g" / "penumbra_pairs.json").write_text(json.dumps(out, indent=1))
    for k in ("all", "the_42", "the_38"):
        s = out[k]
        print(k, "n", s["n"], "weight share σ_b ≥ 8: %.3f (count share %.3f)" % (s["weight_share_sigma_ge8"], s["count_share_sigma_ge8"]),
              {b: (v["count"], round(v["weight_share"], 3)) for b, v in s["binned"].items()})


if __name__ == "__main__":
    main()
