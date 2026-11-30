#!/usr/bin/env python3
"""Phase 7l Part E (torch env; METRICS.md "Phase 7l" Part E and addendum 3): the first U-Net baseline. Reads no labels.

    taskset -c 0-3 training/run.sh tools/phase7l_unet.py train --label flattening_reference [--sigma S]
    taskset -c 0-3 training/run.sh tools/phase7l_unet.py predict --label flattening_reference --step N

The flattening candidate's loss in stop-gradient form: param.amended_total_loss_param (kind an_bg, λ_m 1, q 0.95, δ 1e-4,
η 1e-6; region anchors = the region q-quantile without gradient), illum_only_regions_v1 inputs (group ids, eligible mask).
--sigma S > 0: coarse flattening (the material term on G_σ log R, pd_smooth's normalised Gaussian, in torch).
training/unet.py (5 downsamplings, base 32, cap 512, GroupNorm, SiLU; cout 2, zero-initialised head). Input ℓI minus its
per-image mean. fp16 autocast, loss in fp32, GradScaler; Adam lr 1e-4, cosine over 20,000 steps; batch 1, the 60 train
images in a seeded order re-permuted each pass; horizontal flips p 0.5; seed 0.
Every 1,000 steps: the model is saved and its val predictions (coefficients x = (a, b), log L = a·n + b·g) are written
to outputs/phase7l/unet/<label>/val_<step>/ for the grader-side watcher (tools/phase7l.py unetwatch), with a DONE marker.
predict: coefficients for all 80 at a checkpoint (outputs/phase7l/unet/<label>/final_<step>/), plus each image's loss.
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
from training import param as PR  # noqa: E402
from training import pd_smooth as PS  # noqa: E402
from training.unet import UNet  # noqa: E402

ARM, LAM, Q, DELTA, ETA, KIND = "illum_only_regions_v1", 1.0, 0.95, 1e-4, 1e-6, "an_bg"
STEPS, EVERY, LR = 20000, 1000, 1e-4
OUT = CM.OUT / "phase7l" / "unet"


def load(stem):
    li = CM.loss_inputs(ARM, stem)
    return dict(lI=CM.log_I(stem).astype(np.float32), n=li["n"].astype(np.float32), w=li["w"].astype(np.float32),
                reg=li["regions"].astype(np.int64), el=li["eligible"])


def tensors(d, dev, flip=False):
    arr = {k: (v[:, ::-1] if flip else v) for k, v in d.items()}
    return OP.to_tensors(arr["lI"], dict(n=arr["n"], w=arr["w"], regions=arr["reg"], eligible=arr["el"]), dev)


def smooth_torch(z, el, sigma):
    """G_σ z for z (1, 3, H, W): pd_smooth's normalised Gaussian over the eligible mask (separable, 4σ, zero padding)."""
    m = el.to(z.dtype)[:, None]
    k = PS.kernel1d(sigma, z.dtype, z.device)
    num = PS.conv_sep((z * m)[0], k)[None]
    den = PS.conv_sep(m[0].expand(1, -1, -1).contiguous(), k)[None]
    return num / den.clamp_min(1e-30)


def loss_of(T, coef, sigma):
    if not sigma:
        return PR.amended_total_loss_param(T["log_I"], coef, T["n"], T["w"], T["regions"], T["eligible"], LAM, Q, DELTA, ETA, kind=KIND)
    lL = PR.log_L(coef, T["n"], KIND)
    S = LS.smoothness(lL, T["w"])
    M = LS.material(smooth_torch(T["log_I"] - lL, T["eligible"], sigma), T["regions"], T["eligible"], Q)
    Qd = LS.quadratic_smoothness(lL, T["w"])
    E = PR.eta_term(coef, lL, "coef")
    return dict(S=S, M=M, Q=Qd, E=E, total=S + LAM * M + DELTA * Qd + ETA * E)


def predict(model, d, dev):
    T = tensors(d, dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        coef = model(T["log_I"] - T["log_I"].mean(dim=(2, 3), keepdim=True))
    return T, coef.float()


def cmd_train(a):
    global STEPS, EVERY
    if a.smoke:
        STEPS, EVERY = a.smoke, a.smoke
    OP.set_deterministic(0)
    rng = np.random.default_rng(0)
    dev = "cuda"
    d = OUT / a.label
    d.mkdir(parents=True, exist_ok=True)
    model = UNet(cout=PR.n_out(KIND)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)))
    scaler = torch.amp.GradScaler("cuda")
    train, val = CM.stems("train"), CM.stems("val")
    t_load = time.time()
    data = {s: load(s) for s in train}
    vdata = {s: load(s) for s in val}
    load_s = time.time() - t_load
    torch.cuda.reset_peak_memory_stats()
    log, order, t0 = [], [], time.time()
    step_times = []
    for step in range(1, STEPS + 1):
        if not order:
            order = [train[i] for i in rng.permutation(len(train))]
        stem = order.pop(0)
        flip = bool(rng.random() < 0.5)
        T = tensors(data[stem], dev, flip)
        torch.cuda.synchronize()
        ts = time.time()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            coef = model(T["log_I"] - T["log_I"].mean(dim=(2, 3), keepdim=True))
        L = loss_of(T, coef.float(), a.sigma)
        if not torch.isfinite(L["total"]):
            raise FloatingPointError(f"non-finite loss at step {step}")
        scaler.scale(L["total"]).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        torch.cuda.synchronize()
        step_times.append(time.time() - ts)
        if step % 50 == 0:
            log.append(dict(step=step, stem=stem, flip=flip, total=float(L["total"]), S=float(L["S"]), M=float(L["M"])))
        if step % EVERY == 0:
            model.eval()
            torch.save(model.state_dict(), d / f"ckpt_{step}.pt")
            vd = d / f"val_{step}"
            vd.mkdir(exist_ok=True)
            vl = {}
            for s in val:
                Tv, cv = predict(model, vdata[s], dev)
                np.savez_compressed(vd / f"{s}.npz", x=cv[0].cpu().numpy().astype(np.float32))
                with torch.no_grad():
                    vl[s] = float(loss_of(Tv, cv, a.sigma)["total"])
            (vd / "DONE").write_text(json.dumps(dict(step=step, val_loss=vl)))
            model.train()
            print(f"step {step} loss {(np.mean([r['total'] for r in log[-20:]]) if log else float(L['total'])):.5f} val loss {np.mean(list(vl.values())):.5f} "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
    rec = dict(label=a.label, sigma=a.sigma, steps=STEPS, wall_s=time.time() - t0, load_s=load_s,
               step_time_s=dict(median=float(np.median(step_times)), p90=float(np.percentile(step_times, 90))),
               peak_memory_gib=torch.cuda.max_memory_allocated() / 2 ** 30, env=CM.env_record("torch"), log=log,
               config=dict(arm=ARM, lam_m=LAM, q=Q, delta=DELTA, eta=ETA, kind=KIND, lr=LR, schedule="cosine", batch=1, flips=True, seed=0))
    (d / "train.json").write_text(json.dumps(rec, indent=1, default=float))
    print("done", json.dumps({k: v for k, v in rec.items() if k != "log"}, default=float), flush=True)


def cmd_predict(a):
    dev = "cuda"
    d = OUT / a.label
    model = UNet(cout=PR.n_out(KIND)).to(dev)
    model.load_state_dict(torch.load(d / f"ckpt_{a.step}.pt", map_location=dev))
    model.eval()
    od = d / f"final_{a.step}"
    od.mkdir(exist_ok=True)
    losses = {}
    for s in CM.stems("train") + CM.stems("val"):
        T, c = predict(model, load(s), dev)
        np.savez_compressed(od / f"{s}.npz", x=c[0].cpu().numpy().astype(np.float32))
        with torch.no_grad():
            L = loss_of(T, c, a.sigma)
        losses[s] = float(L["total"])
    (od / "losses.json").write_text(json.dumps(losses, indent=1))
    print("predicted", len(losses), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("--label", required=True)
    p.add_argument("--smoke", type=int, default=0, help="infrastructure check only: N steps, checkpoint at N (not a result)")
    p.add_argument("--sigma", type=float, default=0.0)
    p = sub.add_parser("predict")
    p.add_argument("--label", required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--sigma", type=float, default=0.0)
    a = ap.parse_args()
    dict(train=cmd_train, predict=cmd_predict)[a.cmd](a)


if __name__ == "__main__":
    main()
