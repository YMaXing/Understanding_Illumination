#!/usr/bin/env python3
"""Report tables, item R (derived): within the 42, glossy vs non-glossy images, per arm: paired DeltaS and
Delta long-range (ER_d_R at tau* 0.30, points) of soft step + confidence (d) and discrete + confidence (c) against
configuration 3, and d - c; on train (13 glossy / 19 non-glossy of the 42), val (4 / 6) and pooled train + val
without 084 (17 / 24).

Read-only. Same sources, image order and bootstrap as I_pooled_splits.py (pipeline_eval paired re-implemented: ratio of
per-image sums, 2000 resamples, default_rng(0), percentile CI). Glossy = the 'glossy' scope image lists in
stage1_rerank60 / stage6 results.json; the 42 = their 'the42' scopes. A validation line reproduces stored values
(val the42_glossy and the42_non_glossy d - cfg3 DeltaS, eval/stage6/tables.md).
"""
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ips", HERE / "I_pooled_splits.py")
I = importlib.util.module_from_spec(spec)
spec.loader.exec_module(I)


def stats(S):
    S = np.asarray(S, float)
    rate = lambda k: S[..., I.col(I.TS, k)] / np.where(S[..., I.col(I.TS, k) + 1] > 0, S[..., I.col(I.TS, k) + 1], np.nan)
    return {"S": 100 * (rate("i") + rate("m")) / 2, "LR": 100 * rate("d_R")}


def paired(rows, x, y, images):
    idx = np.random.default_rng(I.SEED).integers(0, len(images), (I.B, len(images)))
    Ax, Ay = I.per_image(rows[x], images), I.per_image(rows[y], images)
    vx, vy, bx, by = stats(Ax.sum(0)), stats(Ay.sum(0)), stats(Ax[idx].sum(1)), stats(Ay[idx].sum(1))
    return {m: (float(vx[m] - vy[m]), I.ci(bx[m] - by[m])) for m in ("S", "LR")}


def main():
    EV = I.EV
    for k in ("stage1_rerank60/rows.json", "losscheck60/rows.json", "stage6/rows.json",
              "stage1_rerank60/results.json", "stage6/results.json"):
        print(f"input eval/{k} sha256 {I.sha(EV / k)}")
    R1 = json.loads((EV / "stage1_rerank60/rows.json").read_text())
    RL = json.loads((EV / "losscheck60/rows.json").read_text())
    R6 = json.loads((EV / "stage6/rows.json").read_text())
    sc1 = json.loads((EV / "stage1_rerank60/results.json").read_text())["scopes"]
    sc6 = json.loads((EV / "stage6/results.json").read_text())["scopes"]
    train, val = sorted(sc1["train"]["images"]), sorted(sc6["val"]["images"])
    the42 = set(sc1["the42"]["images"]) | set(sc6["the42"]["images"])
    glossy = set(sc1["glossy"]["images"]) | set(sc6["glossy"]["images"])
    rows = {
        "cfg3": {**R1["a_cfg3.snapshot20k"], **{s: R6["cfg3.batch20k"][s] for s in val}},
        "d": {**RL["d_long"], **{s: R6["final.d_long"][s] for s in val}},
        "c": {**R1["c_disc_conf.g_none.r_frozen"], **{s: R6["info.c_long"][s] for s in val}},
    }
    sets = {"train": train, "val (20)": val, "val without 084": [s for s in val if s != I.X084],
            "pooled 79": train + [s for s in val if s != I.X084]}
    f = lambda v: f"{v[0]!r} [{v[1][0]!r}, {v[1][1]!r}]"  # full precision (owner: no rounding)
    vg = [s for s in val if s in the42 and s in glossy]
    vn = [s for s in val if s in the42 and s not in glossy]
    print("validation: val the42_glossy d - cfg3 S (stored +1.10 [-0.27, +1.91]):", f(paired(rows, "d", "cfg3", vg)["S"]))
    print("validation: val the42_non_glossy d - cfg3 S (stored +0.18 [-3.05, +4.33]):", f(paired(rows, "d", "cfg3", vn)["S"]))
    print("| set | images | n | pair | ΔS | Δlong-range |\n|---|---|---|---|---|---|")
    for sn, im in sets.items():
        for gn, sel in (("the 42, glossy", lambda s: s in the42 and s in glossy),
                        ("the 42, non-glossy", lambda s: s in the42 and s not in glossy)):
            ims = [s for s in im if sel(s)]
            if not ims:
                continue
            for x, y in (("d", "cfg3"), ("c", "cfg3"), ("d", "c")):
                p = paired(rows, x, y, ims)
                print(f"| {sn} | {gn} | {len(ims)} | {x} - {y} | {f(p['S'])} | {f(p['LR'])} |")


if __name__ == "__main__":
    main()
