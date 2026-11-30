#!/usr/bin/env python3
"""Phase 7m Parts C, B, D (torch env; METRICS.md "Phase 7m, consolidated"): U-Net training by distillation or by the
loss, optionally with guided input channels. Reads no labels.

    taskset -c 0-3 training/run.sh tools/phase7m_unet.py train --label L --mode distill --targets RUNDIR --rp P --ep P --q Q [--guided]
    taskset -c 0-3 training/run.sh tools/phase7m_unet.py train --label L --mode loss --rp P --ep P --q Q [--images six] [--guided --grp P --gep P]
    taskset -c 0-3 training/run.sh tools/phase7m_unet.py predict --label L --step N  (the train run's own settings, from its run.json)

Network, optimiser and schedule as Phase 7l Part E (training/unet.py, cout 2; Adam 1e-4, cosine over 20,000 steps; batch 1;
fp16 autocast, loss in fp32; seed 0; a seeded image order re-permuted each pass; horizontal flips p 0.5).
- distill: targets x = (a, b) of the per-image optima in RUNDIR (train images only); joint Charbonnier sqrt(Δa² + Δb² + ε²) − ε,
  ε 1e-3, mean over a uniformly placed 384 × 384 crop. Input ℓI minus its mean over the crop.
- loss: the flattening loss (param.amended_total_loss_param, a·n + grey, λ_m 1, q, δ 1e-4, η 1e-6) on full images, with
  the loss inputs from --rp (region ids and masks) and --ep (w and isd), as tools/phase7m_L.loss_inputs.
- --guided: extra channels w, the region-boundary map (any 4-neighbour with another region id) and the ISD n, from the
  guided arrays (--grp / --gep; default --rp / --ep). 8 input channels.
Every 1,000 steps: ckpt_<step>.pt and (unless --images six) val coefficients in val_<step>/ with a DONE marker.
predict: coefficients for all 80 in final_<step>/, and losses.json: each image's loss under the run's loss inputs and the
coefficient error against --targets (if the run has them).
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
from training import optimize as OP  # noqa: E402
from training import param as PR  # noqa: E402
from training.unet import UNet  # noqa: E402
import phase7m_L as ML  # noqa: E402

LAM, DELTA, ETA, KIND = 1.0, 1e-4, 1e-6, "an_bg"
STEPS, EVERY, LR, CROP, EPS = 20000, 1000, 1e-4, 384, 1e-3
OUT = CM.OUT / "phase7m" / "unet"
SIX = ["acharya_mrudula_048", "acharya_mrudula_072", "acharya_mrudula_073", "taiwei_cui_075", "taiwei_cui_080", "visaria_keval_037"]


def boundary(reg):
    b = np.zeros(reg.shape, bool)
    b[:, 1:] |= reg[:, 1:] != reg[:, :-1]
    b[:, :-1] |= reg[:, 1:] != reg[:, :-1]
    b[1:, :] |= reg[1:, :] != reg[:-1, :]
    b[:-1, :] |= reg[1:, :] != reg[:-1, :]
    return b


def load(stem, R):
    li = ML.loss_inputs(R["rp"], R["ep"], stem)
    d = dict(lI=CM.log_I(stem).astype(np.float32), n=li["n"].astype(np.float32), w=li["w"].astype(np.float32),
             reg=li["regions"].astype(np.int64), el=li["eligible"])
    if R["guided"]:
        gi = li if (R["grp"], R["gep"]) == (R["rp"], R["ep"]) else ML.loss_inputs(R["grp"], R["gep"], stem)
        d["guide"] = np.concatenate([gi["w"][..., None], boundary(gi["regions"])[..., None], gi["n"]], -1).astype(np.float32)
    if R["targets"]:
        d["x"] = np.load(Path(R["targets"]) / f"{stem}.npz")["x"].astype(np.float32)
    return d


def flipd(d, flip):
    return {k: ((v[..., ::-1] if k == "x" else v[:, ::-1]) if flip else v) for k, v in d.items()}


def net_input(lI, guide, dev):
    """lI (H, W, 3) numpy -> (1, C, H, W): ℓI minus its mean over this input, plus the guided channels."""
    t = torch.from_numpy(np.ascontiguousarray(lI)).to(dev).permute(2, 0, 1)[None]
    t = t - t.mean(dim=(2, 3), keepdim=True)
    if guide is not None:
        t = torch.cat([t, torch.from_numpy(np.ascontiguousarray(guide)).to(dev).permute(2, 0, 1)[None]], 1)
    return t


def loss_tensors(d, dev):
    return OP.to_tensors(np.ascontiguousarray(d["lI"]), dict(n=np.ascontiguousarray(d["n"]), w=np.ascontiguousarray(d["w"]),
                                                              regions=np.ascontiguousarray(d["reg"]), eligible=np.ascontiguousarray(d["el"])), dev)


def flat_loss(T, coef, q):
    return PR.amended_total_loss_param(T["log_I"], coef, T["n"], T["w"], T["regions"], T["eligible"], LAM, q, DELTA, ETA, kind=KIND)


def charb(coef, x):
    d = coef - x
    return (torch.sqrt((d * d).sum(1) + EPS * EPS) - EPS).mean()


def predict_full(model, d, dev):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        coef = model(net_input(d["lI"], d.get("guide"), dev))
    return coef.float()


def run_cfg(a):
    return dict(label=a.label, mode=a.mode, targets=a.targets, rp=str(a.rp), ep=str(a.ep), q=a.q, guided=a.guided,
                grp=str(a.grp or a.rp), gep=str(a.gep or a.ep), images=a.images, steps=STEPS, crop=CROP if a.mode == "distill" else None,
                lr=LR, schedule="cosine", batch=1, flips=True, seed=0, charbonnier_eps=EPS if a.mode == "distill" else None)


def cmd_train(a):
    global STEPS, EVERY
    if a.smoke:
        STEPS, EVERY = a.smoke, a.smoke
    if a.mode == "distill" and not a.targets:
        raise SystemExit("distill needs --targets")
    R = run_cfg(a)
    OP.set_deterministic(0)
    rng = np.random.default_rng(0)
    dev = "cuda"
    d = OUT / a.label
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.json").write_text(json.dumps(R, indent=1))
    model = UNet(cin=8 if a.guided else 3, cout=PR.n_out(KIND)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)))
    scaler = torch.amp.GradScaler("cuda")
    train = SIX if a.images == "six" else CM.stems("train")
    val = [] if a.images == "six" else CM.stems("val")
    t_load = time.time()
    data = {s: load(s, R) for s in train}
    vdata = {s: load(s, dict(R, targets=None)) for s in val}
    load_s = time.time() - t_load
    torch.cuda.reset_peak_memory_stats()
    log, order, t0, step_times = [], [], time.time(), []
    for step in range(1, STEPS + 1):
        if not order:
            order = [train[i] for i in rng.permutation(len(train))]
        stem = order.pop(0)
        flip = bool(rng.random() < 0.5)
        D = flipd(data[stem], flip)
        if a.mode == "distill":
            H, W = D["lI"].shape[:2]
            y0, x0 = int(rng.integers(0, H - CROP + 1)), int(rng.integers(0, W - CROP + 1))
            sl = (slice(y0, y0 + CROP), slice(x0, x0 + CROP))
            inp = net_input(D["lI"][sl], D["guide"][sl] if a.guided else None, dev)
            tgt = torch.from_numpy(np.ascontiguousarray(D["x"][:, sl[0], sl[1]])).to(dev)[None]
        else:
            inp = net_input(D["lI"], D.get("guide"), dev)
            T = loss_tensors(D, dev)
        torch.cuda.synchronize()
        ts = time.time()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            coef = model(inp)
        if a.mode == "distill":
            L = dict(total=charb(coef.float(), tgt))
        else:
            L = flat_loss(T, coef.float(), a.q)
        if not torch.isfinite(L["total"]):
            raise FloatingPointError(f"non-finite loss at step {step}")
        scaler.scale(L["total"]).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        torch.cuda.synchronize()
        step_times.append(time.time() - ts)
        if step % 50 == 0:
            log.append(dict(step=step, stem=stem, flip=flip, **{k: float(v) for k, v in L.items() if k in ("total", "S", "M")}))
        if step % EVERY == 0:
            model.eval()
            torch.save(model.state_dict(), d / f"ckpt_{step}.pt")
            if val:
                vd = d / f"val_{step}"
                vd.mkdir(exist_ok=True)
                for s in val:
                    c = predict_full(model, vdata[s], dev)
                    np.savez_compressed(vd / f"{s}.npz", x=c[0].cpu().numpy().astype(np.float32))
                (vd / "DONE").write_text(json.dumps(dict(step=step)))
            model.train()
            recent = [r["total"] for r in log[-20:]]
            print(f"step {step} loss {np.mean(recent) if recent else float(L['total']):.5f} {(time.time() - t0) / 60:.1f} min", flush=True)
    rec = dict(R, wall_s=time.time() - t0, load_s=load_s, step_time_s=dict(median=float(np.median(step_times)), p90=float(np.percentile(step_times, 90))),
               peak_memory_gib=torch.cuda.max_memory_allocated() / 2 ** 30, env=CM.env_record("torch"), log=log, images_trained=train)
    (d / "train.json").write_text(json.dumps(rec, indent=1, default=float))
    print("done", json.dumps({k: v for k, v in rec.items() if k != "log"}, default=float), flush=True)


def cmd_predict(a):
    dev = "cuda"
    d = OUT / a.label
    R = json.loads((d / "run.json").read_text())
    model = UNet(cin=8 if R["guided"] else 3, cout=PR.n_out(KIND)).to(dev)
    model.load_state_dict(torch.load(d / f"ckpt_{a.step}.pt", map_location=dev))
    model.eval()
    od = d / f"final_{a.step}"
    od.mkdir(exist_ok=True)
    out = {}
    stems = SIX if R["images"] == "six" else CM.stems("train") + CM.stems("val")
    for s in stems:
        D = load(s, R)
        c = predict_full(model, D, dev)
        np.savez_compressed(od / f"{s}.npz", x=c[0].cpu().numpy().astype(np.float32))
        with torch.no_grad():
            L = flat_loss(loss_tensors(D, dev), c, R["q"])
            rec = dict(loss=float(L["total"]), S=float(L["S"]), M=float(L["M"]))
            if "x" in D:
                x = torch.from_numpy(D["x"]).to(dev)[None]
                dd = c - x
                rec.update(charbonnier=float(charb(c, x)), rms_a=float(dd[:, 0].pow(2).mean().sqrt()), rms_b=float(dd[:, 1].pow(2).mean().sqrt()))
        out[s] = rec
    (od / "losses.json").write_text(json.dumps(out, indent=1))
    print("predicted", len(out), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("--label", required=True)
    p.add_argument("--mode", choices=["distill", "loss"], required=True)
    p.add_argument("--targets", default=None)
    p.add_argument("--rp", default=str(ML.BASE))
    p.add_argument("--ep", default=str(ML.BASE))
    p.add_argument("--q", type=float, default=0.95)
    p.add_argument("--guided", action="store_true")
    p.add_argument("--grp", default=None)
    p.add_argument("--gep", default=None)
    p.add_argument("--images", choices=["train", "six"], default="train")
    p.add_argument("--smoke", type=int, default=0, help="infrastructure check only: N steps (not a result)")
    p = sub.add_parser("predict")
    p.add_argument("--label", required=True)
    p.add_argument("--step", type=int, required=True)
    a = ap.parse_args()
    dict(train=cmd_train, predict=cmd_predict)[a.cmd](a)


if __name__ == "__main__":
    main()
