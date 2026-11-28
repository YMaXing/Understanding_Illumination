#!/usr/bin/env python3
"""Phase 7, label-free diagnostic (no grader, no labels): does a(x) drift under the registered loss?

    training/run.sh tools/drift_diag.py

For 3 train images (the first three of split100.json's train list), working_default_regions_v1, Adam lr 0.01, a fixed
3000 steps (no early stop), every 100 steps: the median of a over anchored (eligible) pixels and over the other pixels
(band / sky / saturated / small), S, M, total. Variants: the registered loss (q 0.95, stop-gradient anchor) at
λ_m 0.01, 0.1, 1; and, as diagnostics only, q 0.5 with stop-gradient and q 0.95 with the gradient through the anchor
(λ_m 1). Writes outputs/phase7/drift.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import common as CM  # noqa: E402
from training import loss as LS  # noqa: E402
from training import optimize as OP  # noqa: E402

OUT = CM.OUT / "phase7"


def run(T, elig_np, lam, q, anchor_grad, steps=3000, lr=0.01):
    OP.set_deterministic(0)
    a = torch.zeros((1, 1) + tuple(T["log_I"].shape[2:]), device="cuda", requires_grad=True)
    opt = torch.optim.Adam([a], lr=lr)
    rec = []
    for s in range(steps + 1):
        L = LS.total_loss(T["log_I"], a, T["n"], T["w"], T["regions"], T["eligible"], lam, q, anchor_grad)
        if s % 100 == 0:
            am = a.detach()[0, 0].cpu().numpy()
            rec.append(dict(step=s, a_med_anchored=float(np.median(am[elig_np])), a_med_other=float(np.median(am[~elig_np])),
                            a_p01=float(np.percentile(am, 1)), a_p99=float(np.percentile(am, 99)), S=float(L["S"]), M=float(L["M"]),
                            total=float(L["total"])))
        if s == steps:
            break
        opt.zero_grad()
        L["total"].backward()
        opt.step()
    return rec


def main():
    out = {}
    for stem in CM.stems("train")[:3]:
        li = CM.loss_inputs("working_default_regions_v1", stem)
        T = OP.to_tensors(CM.log_I(stem), li, "cuda")
        res = {}
        for lam in (0.01, 0.1, 1.0):
            res[f"registered_q0.95_lam{lam}"] = run(T, li["eligible"], lam, 0.95, False)
        res["diag_q0.5_stopgrad_lam1.0"] = run(T, li["eligible"], 1.0, 0.5, False)
        res["diag_q0.95_anchor_grad_lam1.0"] = run(T, li["eligible"], 1.0, 0.95, True)
        out[stem] = res
        for k, v in res.items():
            print(stem, k, "a_med anchored", [round(r["a_med_anchored"], 2) for r in v[::10]], "other", round(v[-1]["a_med_other"], 2),
                  "S", round(v[-1]["S"], 4), "M", round(v[-1]["M"], 4), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "drift.json").write_text(json.dumps(dict(env=CM.env_record("torch"), runs=out), indent=1))


if __name__ == "__main__":
    main()
