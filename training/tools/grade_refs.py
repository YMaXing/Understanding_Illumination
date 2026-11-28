#!/usr/bin/env python3
"""Phase 7 Part D: reference rows, graded on train and val (evaluation only; METRICS.md "Phase 7").

    training/grade.sh tools/grade_refs.py

Rows: trivial (ℓR = ℓI); the existing classic Retinex (metrics/core/retinex.classic_retinex at its configured threshold
0.005, channel_norm); colour Retinex (training/retinex.py) over the registered grid T_Y {0.05, 0.1, 0.2, 0.4} ×
T_ρ {0.005, 0.01, 0.02, 0.04, inf} on train, the lowest train Split selected (ties: larger T_Y, then larger T_ρ) and graded
on val. Each row: headline (Split, ER_i, ER_m, Leak, Long-range with the grader's CIs) and the registered secondaries.
Writes outputs/phase7/refs.json.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import common as CM  # noqa: E402
from training import grade as GR  # noqa: E402
from training import retinex as RX  # noqa: E402

OUT = CM.OUT / "phase7"
GRID = [(ty, tr) for ty in (0.05, 0.1, 0.2, 0.4) for tr in (0.005, 0.01, 0.02, 0.04, float("inf"))]


def row(G, preds, classes, metal):
    res = G.grade(preds)
    rows = GR.pair_rows(res)
    gl = {s for s in G.stems if CM.glossy(s)}
    return dict(headline=GR.headline(res), secondaries=GR.secondaries(rows, G.stems, classes, metal, gl), warnings=res.get("warnings"),
                provenance={k: res["provenance"].get(k) for k in ("annotations_freeze", "config_sha256") if k in res["provenance"]})


def main():
    sys.path.insert(0, str(CM.METRICS))
    from core.retinex import classic_retinex
    classes, metal = GR.m_classes_and_metal(OUT / "m_classes_metal.json")
    G = {sp: GR.grader(sp) for sp in ("train", "val")}
    lI = {sp: {s: G[sp].log_I[s] for s in G[sp].stems} for sp in G}
    R = dict(env=CM.env_record("grader"), trivial={}, classic_retinex={}, colour_retinex=dict(grid={}, selected=None, val=None))
    for sp in G:
        R["trivial"][sp] = row(G[sp], {s: x for s, x in lI[sp].items()}, classes, metal)
        R["classic_retinex"][sp] = row(G[sp], {s: classic_retinex(x, 0.005, "channel_norm") for s, x in lI[sp].items()}, classes, metal)
        print(sp, "trivial Split", R["trivial"][sp]["headline"]["split"]["value"], "classic", R["classic_retinex"][sp]["headline"]["split"]["value"], flush=True)
    for ty, tr in GRID:
        k = f"TY{ty}_Tr{tr}"
        res = G["train"].grade({s: RX.colour_retinex(x, ty, tr) for s, x in lI["train"].items()})
        R["colour_retinex"]["grid"][k] = dict(T_Y=ty, T_rho=tr, train=GR.headline(res))
        print(k, "train Split", R["colour_retinex"]["grid"][k]["train"]["split"]["value"], flush=True)
    best = min(R["colour_retinex"]["grid"].values(), key=lambda v: (v["train"]["split"]["value"], -v["T_Y"], -v["T_rho"]))
    ty, tr = best["T_Y"], best["T_rho"]
    R["colour_retinex"]["selected"] = dict(T_Y=ty, T_rho=tr)
    R["colour_retinex"]["rows"] = {sp: row(G[sp], {s: RX.colour_retinex(x, ty, tr) for s, x in lI[sp].items()}, classes, metal) for sp in G}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "refs.json").write_text(json.dumps(R, indent=1, default=float))
    print(json.dumps({"selected": R["colour_retinex"]["selected"], **{f"colour_{sp}": R["colour_retinex"]["rows"][sp]["headline"]["split"] for sp in G}}, indent=1, default=float))


if __name__ == "__main__":
    main()
