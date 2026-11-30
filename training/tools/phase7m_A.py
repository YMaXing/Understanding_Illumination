#!/usr/bin/env python3
"""Phase 7m Part A (METRICS.md "Phase 7m, consolidated"): the first run's learning curves, from saved outputs (Phase 7l
Part E's run outputs/phase7l/unet/flattening_reference: train.json's log, the DONE val losses, val_grades.json, and the
saved checkpoints).

    taskset -c 0-3 training/run.sh tools/phase7m_A.py infer        # torch env: per checkpoint, coefficients + S, M, total
    taskset -c 0-3 training/grade.sh tools/phase7m_A.py grade      # grader env: per checkpoint, train / val / val-084 Split

infer writes outputs/phase7m/A/ckpt_<step>/ (coefficients for all 80, losses.json, DONE); grade grades each as it
appears and removes the coefficients once graded, then writes outputs/phase7m/A/curves.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402

RUN = CM.OUT / "phase7l" / "unet" / "flattening_reference"
RUN_C = CM.OUT / "phase7l" / "runs" / "C_an_bg__illum_only__lam1"
OUT = CM.OUT / "phase7m" / "A"
STEPS = list(range(1000, 20001, 1000))
X084 = "taiwei_cui_084"


def cmd_infer(a):
    import torch
    import phase7l_unet as U
    from training import param as PR
    from training.unet import UNet
    dev = "cuda"
    stems = CM.stems("train") + CM.stems("val")
    data = {s: U.load(s) for s in stems}
    for step in STEPS:
        d = OUT / f"ckpt_{step}"
        if (d / "DONE").exists() or (d / "GRADED").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        model = UNet(cout=PR.n_out(U.KIND)).to(dev)
        model.load_state_dict(torch.load(RUN / f"ckpt_{step}.pt", map_location=dev))
        model.eval()
        L = {}
        for s in stems:
            T, c = U.predict(model, data[s], dev)
            np.savez_compressed(d / f"{s}.npz", x=c[0].cpu().numpy().astype(np.float32))
            with torch.no_grad():
                r = U.loss_of(T, c, 0.0)
            L[s] = {k: float(r[k]) for k in ("total", "S", "M")}
        (d / "losses.json").write_text(json.dumps(L, indent=1))
        (d / "DONE").write_text("done\n")
        print("inferred", step, flush=True)
        del model
        torch.cuda.empty_cache()


def window_means(log):
    out = {}
    for step in STEPS:
        w = [r for r in log if step - 1000 < r["step"] <= step]
        out[str(step)] = {k: float(np.mean([r[k] for r in w])) for k in ("total", "S", "M")}
    return out


def cmd_grade(a):
    import phase7l as P7
    import phase7m_Lgrade as LG
    import phase7m_unetgrade as UG
    tr = json.loads((RUN / "train.json").read_text())
    vg = json.loads((RUN / "val_grades.json").read_text())
    stems = {sp: CM.stems(sp) for sp in ("train", "val")}
    opt = {s: json.loads((RUN_C / f"{s}.json").read_text()) for sp in stems for s in stems[sp]}
    out = dict(train_loss_window=window_means(tr["log"]), checkpoints={},
               optimum={sp: {k: float(np.mean([opt[s][kk] for s in stems[sp]])) for k, kk in (("total", "P_over_N"), ("S", "S"), ("M", "M"))}
                        for sp in stems},
               optimum_val_no084={k: float(np.mean([opt[s][kk] for s in stems["val"] if s != X084])) for k, kk in (("total", "P_over_N"), ("S", "S"), ("M", "M"))})
    G = {sp: P7.grader(sp, UG.TAUS) for sp in ("train", "val")}
    for step in STEPS:
        d = OUT / f"ckpt_{step}"
        while not (d / "DONE").exists():
            time.sleep(15)
        L = json.loads((d / "losses.json").read_text())
        done_val = json.loads((RUN / f"val_{step}" / "DONE").read_text())["val_loss"]
        rec = dict(train_loss_full={k: float(np.mean([L[s][k] for s in stems["train"]])) for k in ("total", "S", "M")},
                   val_loss={k: float(np.mean([L[s][k] for s in stems["val"]])) for k in ("total", "S", "M")},
                   val_loss_no084={k: float(np.mean([L[s][k] for s in stems["val"] if s != X084])) for k in ("total", "S", "M")},
                   val_total_check_max_abs_diff=float(max(abs(L[s]["total"] - done_val[s]) for s in stems["val"])),
                   saved_val_split={t: vg[str(step)]["summary"]["by_tau"][t]["split"]["value"] for t in ("0.10", "0.30")}, split={})
        for sp, g in G.items():
            rows = UG.rows_of(g.grade(UG.preds(g, d, str(CM.BUNDLES / "illum_only_regions_v1"))))
            rec["split"][sp] = {t: v["split"] for t, v in LG.block(rows, g.stems, g.cfg).items()}
            if sp == "val":
                sub = [r for r in rows if r["rec"]["image"] != X084]
                rec["split"]["val_no084"] = {t: v["split"] for t, v in LG.block(sub, [s for s in g.stems if s != X084], g.cfg).items()}
        out["checkpoints"][str(step)] = rec
        (OUT / "curves.json").write_text(json.dumps(out, indent=1, default=float))
        for s in stems["train"] + stems["val"]:
            (d / f"{s}.npz").unlink()
        (d / "GRADED").write_text("graded\n")
        print("graded", step, "train τ* %.4f val τ* %.4f (saved %.4f)" % (rec["split"]["train"]["0.30"]["value"], rec["split"]["val"]["0.30"]["value"],
                                                                         rec["saved_val_split"]["0.30"]), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["infer", "grade"])
    a = ap.parse_args()
    dict(infer=cmd_infer, grade=cmd_grade)[a.cmd](a)


if __name__ == "__main__":
    main()
