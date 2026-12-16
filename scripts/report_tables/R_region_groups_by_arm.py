#!/usr/bin/env python3
"""Report tables, item R (derived): long-range (d_R) failure rate at tau* 0.30 on the 42's d pairs, split by whether
both patches share a region group in configuration 3's material term (same group / different group / no group), per arm.

Read-only. Region-group labels per pair come from the reflection session's longrange_d_pairs.csv
(reflection-sizing a99ebab, DECISIONS "follow-ups 1-3", SHA-256 prefix f23284051a3efbc6f15d). The arms' pass / fail
per pair come from the pipeline-study grade rows (pipeline_eval, tau* 0.30, eligibility el0.30):
  configuration 3: train eval/stage1_rerank60 a_cfg3.snapshot20k, val eval/stage6 cfg3.batch20k (20k solves)
  d (soft step + confidence): train eval/losscheck60 d_long, val eval/stage6 final.d_long
  c (discrete + confidence):  train eval/stage1_rerank60 c_disc_conf.g_none.r_frozen, val eval/stage6 info.c_long
d and c use frozen regions, i.e. configuration 3's region groups, so the same labels apply to every arm.
The reflection session's own rates use configuration 3's 40k e2e solves; the csv's fail_0.30 column is reported beside
as 'configuration 3 (40k, csv)' to reproduce its published numbers (0 of 49 / 57.0 %; 2 of 127 / 46.5 %).
Scope: all 42 images (train + val, 084 included), as the reflection follow-up's pooled table. Rates only; no CI.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

PROJ = PP.root("project")
EV = PP.root("pipeline_study") / "eval"
CSV = PP.legacy("codebase-reflection") / "training" / "outputs" / "reflection_sizing" / "followups" / "longrange_d_pairs.csv"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    files = [CSV, EV / "stage1_rerank60" / "rows.json", EV / "losscheck60" / "rows.json", EV / "stage6" / "rows.json"]
    for p in files:
        print(f"input {p} sha256 {sha(p)}")
    R1 = json.loads(files[1].read_text())
    RL = json.loads(files[2].read_text())
    R6 = json.loads(files[3].read_text())
    arms = {
        "configuration 3 (20k)": (R1["a_cfg3.snapshot20k"], R6["cfg3.batch20k"]),
        "soft step + confidence": (RL["d_long"], R6["final.d_long"]),
        "discrete + confidence": (R1["c_disc_conf.g_none.r_frozen"], R6["info.c_long"]),
    }
    look = {}
    for name, (tr, va) in arms.items():
        m = {}
        for src in (tr, va):
            for s, L in src.items():
                for r in L:
                    if r["kind"] == "d_R":
                        m[(s, r["id"])] = r
        look[name] = m
    rows = list(csv.DictReader(CSV.open()))
    # counts[(arm, glossy, group)] = [eligible, fail]
    cnt = defaultdict(lambda: [0, 0])
    missing = defaultdict(int)
    for x in rows:
        g = "glossy" if x["glossy"] == "1" else "non-glossy of the 42"
        grp = x["region_group"]
        if x["eligible_0.30"] == "1":
            c = cnt[("configuration 3 (40k, csv)", g, grp)]
            c[0] += 1
            c[1] += int(x["fail_0.30"])
        for name, m in look.items():
            r = m.get((x["image"], x["pair_id"]))
            if r is None:
                missing[name] += 1
                continue
            if r["el0.30"]:
                c = cnt[(name, g, grp)]
                c[0] += 1
                c[1] += int(bool(r["fail0.30"]))
    print("pairs in csv:", len(rows), "| not found in rows per arm:", dict(missing))
    groups = sorted({x["region_group"] for x in rows})
    print("| arm | images | " + " | ".join(f"{g}: fail / eligible (%)" for g in groups) + " | share of failures across groups |")
    print("|---|---|" + "---|" * len(groups) + "---|")
    for name in ["configuration 3 (40k, csv)"] + list(arms):
        for g in ("glossy", "non-glossy of the 42"):
            cells, tot_f = [], 0
            for grp in groups:
                e, f = cnt[(name, g, grp)]
                tot_f += f
                cells.append(f"{f} / {e} ({100 * f / e!r} %)" if e else "0 / 0")
            fd = cnt[(name, g, "different groups")][1]
            print(f"| {name} | {g} | " + " | ".join(cells) + f" | {fd} / {tot_f} ({100 * fd / tot_f!r} %) |")


if __name__ == "__main__":
    main()
