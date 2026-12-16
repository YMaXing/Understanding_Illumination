#!/usr/bin/env python3
"""Section 4, item 4: tables from the metrics baseline run (reports/section4/metrics_baselines/summary.json, written by
run_metrics_s4.py -> metrics/run_metrics.py). Train and val only (the run has no test block: no --test).

    python3 reports/section4/baselines_table.py

Reads (metrics/run_metrics.py summary.json layout):
  summary[split][method].headline["0.1"]["wide"]   Split / Leak / Long-range and ER per kind (core/aggregate.py:headline)
  summary[split][method].ci.ci                     image-bootstrap 95% CIs (core/aggregate.py:bootstrap; B, seed)
  summary[split][method].companions[kind]          mean leaked_frac, mean/median E (core/aggregate.py:companions)
  dense["<split>/<method>"]                        D1-D3 means over images (core/dense.py:diagnostics)
Output: reports/section4/metrics_baselines/tables.md
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
import sys
RUN = HERE / (sys.argv[1] if len(sys.argv) > 1 else "metrics_baselines")
METHODS = ("all_R", "all_L", "blur_L")
SPLITS = ("train", "val")
KINDS = ("i", "m", "s_random", "d_R")


def headline_rows(S):
    out = {}
    for sp in SPLITS:
        for m in METHODS:
            blk = S["summary"][sp][m]
            h = blk["headline"]["0.1"]["wide"]
            ci = blk["ci"]["ci"]
            for k in ("split", "leak", "long_range"):
                out[(m, sp, k)] = dict(value=h[k], lo=ci[k]["lo"], hi=ci[k]["hi"])
            for k in KINDS:
                e = h["ER"][k]
                out[(m, sp, f"ER_{k}")] = dict(value=e["rate"], n=e["n"], k=e["k"], lo=ci[k]["lo"], hi=ci[k]["hi"])
    return out


def f(x):
    return "n/a" if x is None else f"{x:.3f}"


def main():
    S = json.loads((RUN / "summary.json").read_text())
    R = headline_rows(S)
    meta = S["summary"]["train"]["all_R"]["ci"]
    L = ["# Metric baselines, tau = 0.10, widened (headline) rule (reports/section4/baselines_table.py)", "",
         f"Source: {RUN / 'summary.json'}; CIs: image cluster bootstrap B = {meta['B']}, seed {meta['seed']}.", "",
         "## Headline", "", "| split | method | Split [95% CI] | Leak [95% CI] | Long-range [95% CI] |", "|---|---|---|---|---|"]
    for sp in SPLITS:
        for m in METHODS:
            c = [f"{f(R[(m, sp, k)]['value'])} [{f(R[(m, sp, k)]['lo'])}, {f(R[(m, sp, k)]['hi'])}]" for k in ("split", "leak", "long_range")]
            L.append(f"| {sp} | {m} | " + " | ".join(c) + " |")
    L += ["", "## ER per pair kind (k failing / n eligible)", "", "| split | method | " + " | ".join(KINDS) + " |", "|---|---|" + "---|" * len(KINDS)]
    for sp in SPLITS:
        for m in METHODS:
            c = [f"{f(R[(m, sp, f'ER_{k}')]['value'])} ({R[(m, sp, f'ER_{k}')]['k']}/{R[(m, sp, f'ER_{k}')]['n']})" for k in KINDS]
            L.append(f"| {sp} | {m} | " + " | ".join(c) + " |")
    L += ["", "## Mean leaked_frac (E / ||dlI||) and dense diagnostics (mean over images with the map)", "",
          "| split | method | leaked_frac i | leaked_frac m | D1 | D2 | D3 |", "|---|---|---|---|---|---|---|"]
    for sp in SPLITS:
        for m in METHODS:
            comp = S["summary"][sp][m]["companions"]
            dn = S["dense"][f"{sp}/{m}"]
            dd = [dn[k] if isinstance(dn[k], str) else f"{f(dn[k]['mean'])} (n={dn[k]['n_images']})" for k in ("D1", "D2", "D3")]
            L.append(f"| {sp} | {m} | {f(comp['i'].get('leaked_frac_mean'))} | {f(comp['m'].get('leaked_frac_mean'))} | " + " | ".join(dd) + " |")
    (RUN / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
