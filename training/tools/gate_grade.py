#!/usr/bin/env python3
"""Phase 7b Part B, convergence gate, grading and criteria (grader env; METRICS.md "Phase 7b").

    training/grade.sh tools/gate_grade.py [--workers-planned 3]

Split of the 3 gate images (Grader("train", images = the 3)) for every config at lr 0.01 and 0.003 (a at step 5000), and
at lr 0.01 at the registered rule's stop. Criteria (all required): per run |Δ median a anchored| over steps 4000-5000
< 0.01; per config |Split(lr 0.01) − Split(lr 0.003)| ≤ 0.005 (max per-pixel |Δa| reported); per run plateau (L_5000 ≤
L_1000 and |L_5000 − L_4000| / L_4000 < 1e-3). Projection: 24 configs × 80 images × mean seconds under the registered rule
/ planned concurrent workers. Writes outputs/phase7b/gate.json and prints the verdict.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import common as CM  # noqa: E402
from training import grade as GR  # noqa: E402

OUT = CM.OUT / "phase7b"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers-planned", type=int, default=3)
    a = ap.parse_args()
    R = json.loads((OUT / "gate_run.json").read_text())
    stems, arm = R["stems"], R["arm"]
    if str(CM.METRICS) not in sys.path:
        sys.path.insert(0, str(CM.METRICS))
    from core.api import Grader
    G = Grader("train", images=stems, keep_log_I=True)
    n = {s: CM.read_bundle(arm, s)["isd"] for s in stems}
    split = lambda amap: G.grade({s: GR.pred_from_a(G.log_I[s], amap[s], n[s]) for s in stems})["headline"]["split"]["value"]
    configs = sorted({(r["q"], r["lam"]) for r in R["runs"]})
    out = dict(trivial_split=G.grade({s: G.log_I[s] for s in stems})["headline"]["split"]["value"], configs=[], runs=[])
    for q, lam in configs:
        A = {}
        for lr in (0.01, 0.003):
            d = OUT / "gate" / f"q{q}_lam{lam}_lr{lr}"
            A[lr] = {s: np.load(d / f"{s}.npz") for s in stems}
        sp = {lr: split({s: A[lr][s]["a5000"] for s in stems}) for lr in A}
        sp_rule = split({s: A[0.01][s]["a_rule"] for s in stems})
        da = max(float(np.abs(A[0.01][s]["a5000"] - A[0.003][s]["a5000"]).max()) for s in stems)
        out["configs"].append(dict(q=q, lam=lam, split_lr0_01=sp[0.01], split_lr0_003=sp[0.003], split_diff=abs(sp[0.01] - sp[0.003]),
                                   lr_ok=abs(sp[0.01] - sp[0.003]) <= 0.005, max_abs_da_lr=da, split_rule_stop_lr0_01=sp_rule))
    for r in R["runs"]:
        out["runs"].append(dict({k: r[k] for k in ("stem", "q", "lam", "lr", "rule_step", "seconds_rule", "seconds_5000", "a_med_4000", "a_med_5000",
                                                   "loss_1000", "loss_4000", "loss_5000", "max_abs_da_rule_vs_5000")},
                                a_ok=abs(r["a_med_5000"] - r["a_med_4000"]) < 0.01,
                                plateau_ok=r["loss_5000"] <= r["loss_1000"] and abs(r["loss_5000"] - r["loss_4000"]) / r["loss_4000"] < 1e-3))
    secs = [r["seconds_rule"] for r in R["runs"] if r["lr"] == 0.01]
    proj_h = 24 * 80 * float(np.mean(secs)) / a.workers_planned / 3600
    out["timing"] = dict(seconds_rule_mean=float(np.mean(secs)), seconds_rule_max=float(np.max(secs)), workers_planned=a.workers_planned,
                         projected_hours_C_D=proj_h, projected_hours_C_D_single_worker=proj_h * a.workers_planned)
    out["pass"] = dict(a_stable=all(r["a_ok"] for r in out["runs"]), lr_invariant=all(c["lr_ok"] for c in out["configs"]),
                       plateau=all(r["plateau_ok"] for r in out["runs"]), projection_le_12h=proj_h <= 12)
    out["pass"]["all"] = all(out["pass"].values())
    (OUT / "gate.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(dict(pass_=out["pass"], configs=out["configs"], timing=out["timing"], trivial=out["trivial_split"]), indent=1))
    for r in out["runs"]:
        print(r["stem"], r["q"], r["lam"], r["lr"], "a_ok", r["a_ok"], "plateau", r["plateau_ok"], "da_med %.4f" % (r["a_med_5000"] - r["a_med_4000"]),
              "rule step", r["rule_step"], "rule-vs-5000 max|da|", r["max_abs_da_rule_vs_5000"])


if __name__ == "__main__":
    main()
