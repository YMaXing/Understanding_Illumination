#!/usr/bin/env python3
"""U-Net smoke test. Phase 7 Part E ran it with the placeholder working_default_regions_v1, λ_m 0.1 (not a selection) and
the exposure shift. Phase 7b Part E reruns it with the fixed loss at the pick (--arm --lam --q) and flips only (Phase 7
review ruling 4: the exposure shift is dropped).

    training/run.sh tools/unet_smoke.py --arm ARM --lam L --q Q [--steps 200] [--out phase7b]

Full images at batch 1, cycling through the 60 train images in a seeded order; mixed precision (autocast fp16 for the
network, loss in fp32, GradScaler); Adam lr 1e-4 with a cosine schedule over the run; augmentation: horizontal flip
(p 0.5, applied to log I, n, w, regions and eligibility) only. Seed 0, deterministic algorithms requested.
Run twice; the first-step losses must be identical. After the first run, a(x) for one val image (the first of
split100's val list) is saved for the end-to-end grader call (tools/grade_smoke.py).
Writes outputs/phase7/smoke.json and outputs/phase7/smoke_val_a.npz.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import common as CM  # noqa: E402
from training import loss as LS  # noqa: E402
from training import optimize as OP  # noqa: E402
from training.unet import UNet  # noqa: E402

ARM, LAM, Q = "working_default_regions_v1", 0.1, 0.95       # overridden by the command line
DELTA, ETA = 0.0, 0.0                                        # Phase 7d: --delta 1e-4 --eta 1e-6 (the amended loss)
OUT = CM.OUT / "phase7"


def load(stem, cache):
    if stem not in cache:
        cache[stem] = (CM.log_I(stem).astype(np.float32), CM.loss_inputs(ARM, stem))
    return cache[stem]


def run(steps, seed=0):
    OP.set_deterministic(seed)
    rng = np.random.default_rng(seed)
    dev = "cuda"
    model = UNet().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    scaler = torch.amp.GradScaler("cuda")
    train = CM.stems("train")
    order = [train[i] for i in rng.permutation(len(train))]
    cache, log = {}, []
    torch.cuda.reset_peak_memory_stats()
    for step in range(steps):
        stem = order[step % len(order)]
        lI, li = load(stem, cache)
        flip = bool(rng.random() < 0.5)
        c = 0.0                                               # no exposure shift (ruling 4)
        arrs = dict(lI=lI, n=li["n"], w=li["w"], reg=li["regions"], el=li["eligible"])
        if flip:
            arrs = {k: v[:, ::-1] for k, v in arrs.items()}
        T = OP.to_tensors(arrs["lI"], dict(n=arrs["n"], w=arrs["w"], regions=arrs["reg"], eligible=arrs["el"]), dev)
        x = T["log_I"] - T["log_I"].mean(dim=(2, 3), keepdim=True)
        torch.cuda.synchronize()
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            a = model(x)
        if DELTA or ETA:
            L = LS.amended_total_loss(T["log_I"], a.float(), T["n"], T["w"], T["regions"], T["eligible"], LAM, Q, DELTA, ETA)
        else:
            L = LS.total_loss(T["log_I"], a.float(), T["n"], T["w"], T["regions"], T["eligible"], LAM, Q)
        if not torch.isfinite(L["total"]):
            raise FloatingPointError(f"non-finite loss at step {step}")
        scaler.scale(L["total"]).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        torch.cuda.synchronize()
        log.append(dict(step=step, stem=stem, flip=flip, shift=c, S=float(L["S"]), M=float(L["M"]), total=float(L["total"]),
                        a_median=float(a.detach().float().median()), a_absmax=float(a.detach().float().abs().max()), seconds=time.time() - t0))
    return model, log, torch.cuda.max_memory_allocated() / 2 ** 30


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--arm", default=ARM)
    ap.add_argument("--lam", type=float, default=LAM)
    ap.add_argument("--q", type=float, default=Q)
    ap.add_argument("--out", default="phase7")
    ap.add_argument("--delta", type=float, default=0.0)
    ap.add_argument("--eta", type=float, default=0.0)
    a = ap.parse_args()
    global ARM, LAM, Q, OUT, DELTA, ETA
    ARM, LAM, Q, OUT, DELTA, ETA = a.arm, a.lam, a.q, CM.OUT / a.out, a.delta, a.eta
    t0 = time.time()
    model, log1, mem = run(a.steps)
    wall1 = time.time() - t0
    _, log2, _ = run(1)                                       # determinism: the first step of an independent second run
    val = CM.stems("val")[0]
    lI = CM.log_I(val).astype(np.float32)
    li = CM.loss_inputs(ARM, val)
    model.eval()
    with torch.no_grad():
        x = torch.as_tensor(lI, device="cuda").permute(2, 0, 1)[None]
        av = model(x - x.mean(dim=(2, 3), keepdim=True)).float()[0, 0].cpu().numpy()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "smoke_val_a.npz", a=av.astype(np.float32), stem=val, arm=ARM)
    st = np.array([r["seconds"] for r in log1[1:]])
    S = dict(config=dict(arm=ARM, lam_m=LAM, q=Q, delta=DELTA, eta=ETA, augmentation="horizontal flips only" if a.out != "phase7" else "flips + exposure shift"),
             a_median_first10=[r["a_median"] for r in log1[:10]], a_median_last10=[r["a_median"] for r in log1[-10:]],
             env=CM.env_record("torch"), steps=a.steps, wall_s=wall1, step_time_s=dict(median=float(np.median(st)), p90=float(np.percentile(st, 90))),
             peak_memory_gib=mem, any_nan=False, first_step_loss=[log1[0]["total"], log2[0]["total"]],
             first_step_equal=log1[0]["total"] == log2[0]["total"],
             loss_trend={k: [log1[i][k] for i in range(0, a.steps, max(1, a.steps // 20))] for k in ("total", "S", "M", "a_median", "a_absmax")},
             loss_first10_mean=float(np.mean([r["total"] for r in log1[:10]])), loss_last10_mean=float(np.mean([r["total"] for r in log1[-10:]])),
             val_stem=val, val_a_median=float(np.median(av)), val_a_p01_p99=[float(np.percentile(av, 1)), float(np.percentile(av, 99))], log=log1)
    (OUT / "smoke.json").write_text(json.dumps(S, indent=1))
    print(json.dumps({k: v for k, v in S.items() if k not in ("log", "loss_trend")}, indent=1))
    print("trend total", [round(x, 4) for x in S["loss_trend"]["total"]])
    print("trend a_median", [round(x, 3) for x in S["loss_trend"]["a_median"]])


if __name__ == "__main__":
    main()
