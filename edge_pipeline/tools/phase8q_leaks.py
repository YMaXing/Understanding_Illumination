#!/usr/bin/env python3
"""Phase 8q step 1 (METRICS.md "Phase 8q (parallel)", "Step 1: smoke test"): full-leak m pairs per train image at τ* 0.30,
for the smoke-test choice. Grader env (the main checkout's metrics project); reads, never writes, the main checkout:
configuration 3's per-image optimum at the frozen cap 20,000 (training/outputs/phase7m/M/iters_cfg3/cap_20000) and Part L's
prediction construction (training/tools/phase7m_Lgrade.py: log I − (x₀·n + x₁·g), n from configuration 3's bundle).

    MAIN=".../codebase"; "$MAIN/training/grade.sh" "$PWD/edge_pipeline/tools/phase8q_leaks.py"

Writes edge_pipeline/outputs/phase8q/leaks.json (this checkout).
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
PREP = HERE.parents[2]
MAIN = PP.legacy("codebase")
sys.path.insert(0, str(MAIN / "training"))
sys.path.insert(0, str(MAIN / "training" / "tools"))
from training import common as CM  # noqa: E402
import phase7l as P7  # noqa: E402
import phase7m_L as ML  # noqa: E402

TS = 0.30
G3 = np.ones(3) / np.sqrt(3)
SNAP = MAIN / "training" / "outputs" / "phase7m" / "M" / "iters_cfg3" / "cap_20000"
OUT = PREP / "edge_pipeline" / "outputs" / "phase8q" / "leaks.json"


def main():
    AG, _, _ = P7._metrics()
    nm, rp, ep, q = ML.CONFIGS[3][0], ML.CONFIGS[3][2], ML.CONFIGS[3][2], ML.CONFIGS[3][4]
    g = P7.grader("train", [TS])
    P = {}
    for s in g.stems:
        x = np.load(SNAP / f"{s}.npz")["x"].astype(np.float64)
        n = ML.read(ep, s)["n"].astype(np.float64)
        P[s] = g.log_I[s] - (x[0][..., None] * n + x[1][..., None] * G3)
    res = g.grade(P)
    rows = [dict(rec=p["rec"], J={TS: P7.J(p, TS)}) for p in res["pairs"] if not p["rec"]["used_in_loss"]]
    full, fail_m, elig_m = Counter(), Counter(), Counter()
    for r in rows:
        if r["rec"]["kind"] != "m" or not AG.elig(r, TS):
            continue
        s = r["rec"]["image"]
        elig_m[s] += 1
        if AG.fails(r, TS):
            fail_m[s] += 1
            if r["J"][TS]["bin_wide"] == "full_leak":
                full[s] += 1
    pooled = AG.bins(rows, TS)["m"]
    out = dict(config=nm, bundle=str(ep), predictions=str(SNAP), tau=TS,
               full_leak_m_tau030={s: int(full[s]) for s in g.stems}, failing_m={s: int(fail_m[s]) for s in g.stems},
               eligible_m={s: int(elig_m[s]) for s in g.stems}, pooled_bins_m=pooled)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    top = sorted(((-v, s) for s, v in full.items()))[:8]
    print("train images", len(g.stems), "| pooled m bins", pooled, "| top", [(s, -v) for v, s in top])


if __name__ == "__main__":
    main()
