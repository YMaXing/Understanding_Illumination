#!/usr/bin/env python3
"""Phase 7b Part B, convergence gate, optimisation side (torch env; METRICS.md "Phase 7b"). Reads no labels.

    training/run.sh tools/gate_run.py [--arm ARM] [--out SUBDIR]

Phase 7c A3 reruns it with --arm illum_only_regions_v1 --out phase7c/a3 (defaults: the Phase 7b arm and phase7b).

The 3 drift-test train images (acharya_mrudula_048, acharya_mrudula_072, acharya_mrudula_073), working_default_regions_v1,
configs (q 0.95, λ_m 10), (q 0.95, λ_m 0.3), (q 0.5, λ_m 10), Adam lr 0.01 and 0.003, each a fixed 5000 steps from a = 0
(no early stop). Every 100 steps: the median a over anchored pixels and the total loss. At lr 0.01 the step where the
registered rule (|L_t − L_{t−50}| / |L_{t−50}| < 1e-5, cap 3000) first fires is noted and a is saved there; the time to
reach it is the per-image cost under the registered rule. a at step 5000 is saved for every run.
Writes outputs/phase7b/gate/<config>_lr<lr>/<stem>.npz (a5000[, a_rule]) and outputs/phase7b/gate_run.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import common as CM  # noqa: E402
from training import loss as LS  # noqa: E402
from training import optimize as OP  # noqa: E402

OUT = CM.OUT / "phase7b"
STEMS = ["acharya_mrudula_048", "acharya_mrudula_072", "acharya_mrudula_073"]
ARM = "working_default_regions_v1"
CONFIGS = [(0.95, 10.0), (0.95, 0.3), (0.5, 10.0)]
LRS = [0.01, 0.003]


def run(T, elig, q, lam, lr, steps=5000):
    OP.set_deterministic(0)
    a = torch.zeros((1, 1) + tuple(T["log_I"].shape[2:]), device="cuda", requires_grad=True)
    opt = torch.optim.Adam([a], lr=lr)
    hist, traj, rule_step, a_rule, t_rule = [], [], None, None, None
    torch.cuda.synchronize()
    t0 = time.time()
    for s in range(steps):
        opt.zero_grad(set_to_none=True)
        L = LS.total_loss(T["log_I"], a, T["n"], T["w"], T["regions"], T["eligible"], lam, q)
        L["total"].backward()
        opt.step()
        hist.append(float(L["total"].detach()))
        n = s + 1
        if rule_step is None and (n >= 3000 or (n > 50 and abs(hist[-1] - hist[-51]) / max(abs(hist[-51]), 1e-12) < 1e-5)):
            rule_step = n
            torch.cuda.synchronize()
            t_rule = time.time() - t0
            a_rule = a.detach()[0, 0].cpu().numpy().copy()
        if n % 100 == 0:
            am = a.detach()[0, 0].cpu().numpy()
            traj.append(dict(step=n, a_med_anchored=float(np.median(am[elig])), total=hist[-1]))
    torch.cuda.synchronize()
    with torch.no_grad():
        F = LS.total_loss(T["log_I"], a, T["n"], T["w"], T["regions"], T["eligible"], lam, q)
    return dict(a5000=a.detach()[0, 0].cpu().numpy(), a_rule=a_rule, rule_step=rule_step, seconds_rule=t_rule,
                seconds_5000=time.time() - t0, traj=traj, S=float(F["S"]), M=float(F["M"]), total=float(F["total"]))


def main():
    global ARM, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default=ARM)
    ap.add_argument("--out", default="phase7b")
    args = ap.parse_args()
    ARM, OUT = args.arm, CM.OUT / args.out
    if ARM not in CM.ARMS:
        raise SystemExit(f"unknown arm {ARM}")
    R = dict(env=CM.env_record("torch"), stems=STEMS, arm=ARM, runs=[])
    for stem in STEMS:
        li = CM.loss_inputs(ARM, stem)
        T = OP.to_tensors(CM.log_I(stem), li, "cuda")
        for q, lam in CONFIGS:
            for lr in LRS:
                r = run(T, li["eligible"], q, lam, lr)
                d = OUT / "gate" / f"q{q}_lam{lam}_lr{lr}"
                d.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(d / f"{stem}.npz", a5000=r["a5000"].astype(np.float32),
                                    **({"a_rule": r["a_rule"].astype(np.float32)} if lr == 0.01 else {}))
                tr = r["traj"]
                rec = dict(stem=stem, q=q, lam=lam, lr=lr, rule_step=r["rule_step"], seconds_rule=r["seconds_rule"], seconds_5000=r["seconds_5000"],
                           a_med_4000=next(t["a_med_anchored"] for t in tr if t["step"] == 4000), a_med_5000=tr[-1]["a_med_anchored"],
                           loss_1000=next(t["total"] for t in tr if t["step"] == 1000), loss_4000=next(t["total"] for t in tr if t["step"] == 4000),
                           loss_5000=tr[-1]["total"], S=r["S"], M=r["M"], total=r["total"], traj=tr,
                           max_abs_da_rule_vs_5000=float(np.abs(r["a_rule"] - r["a5000"]).max()) if lr == 0.01 else None)
                R["runs"].append(rec)
                print(stem, q, lam, lr, "rule step", rec["rule_step"], "t_rule %.1fs" % rec["seconds_rule"], "a_med 4000/5000 %.4f %.4f" % (rec["a_med_4000"], rec["a_med_5000"]),
                      "loss 1000/4000/5000 %.5f %.5f %.5f" % (rec["loss_1000"], rec["loss_4000"], rec["loss_5000"]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gate_run.json").write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
