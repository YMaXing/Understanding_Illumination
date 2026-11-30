#!/usr/bin/env python3
"""Phase 7m Parts C, B, D grading (grader env; METRICS.md "Phase 7m, consolidated"). Train + val only.

    taskset -c 0-3 training/grade.sh tools/phase7m_unetgrade.py watch --label L       # val checkpoints at τ 0.10 and τ*
    taskset -c 0-3 training/grade.sh tools/phase7m_unetgrade.py final --label L --step N --opt RUNDIR
    taskset -c 0-3 training/grade.sh tools/phase7m_unetgrade.py six --label L --step N --opt RUNDIR      # Part B

n for log L = a·n + b·g is the isd of the run's loss bundle (--ep in its run.json). watch removes each checkpoint's val
predictions once graded and writes val_grades.json and selection.json (lowest val Split at τ*, all 20; ties to the
earlier step). final: train, val and val without taiwei_cui_084 at τ 0.10 and τ* with CIs, the continuous errors, Leak,
Long-range, the paired Split difference network − optimum, the loss excess over the optimum and the coefficient error.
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
import phase7l as P7  # noqa: E402
import phase7m_L as ML  # noqa: E402
import phase7m_Lgrade as LG  # noqa: E402
import sweep_grade as SG  # noqa: E402

T0, TS = 0.10, 0.30
TAUS = [T0, TS]
G3 = np.ones(3) / np.sqrt(3)
UOUT = CM.OUT / "phase7m" / "unet"
X084 = LG.X084


def preds(g, xdir, ep):
    P = {}
    for s in g.stems:
        x = np.load(Path(xdir) / f"{s}.npz")["x"].astype(np.float64)
        P[s] = g.log_I[s] - (x[0][..., None] * ML.read(ep, s)["n"].astype(np.float64) + x[1][..., None] * G3)
    return P


def rows_of(res):
    return [dict(rec=p["rec"], J={t: P7.J(p, t) for t in TAUS}) for p in res["pairs"] if not p["rec"]["used_in_loss"]]


def continuous(rows):
    out = {}
    for kind, nm in (("i", "shadow_R"), ("m", "material_L"), ("s_random", "leak_R"), ("d_R", "long_range_R")):
        E = [r["rec"]["E"] for r in rows if r["rec"]["kind"] == kind and not r["J"][T0]["exclusions"] and np.isfinite(r["rec"]["E"])]
        out[nm] = dict(median=float(np.median(E)) if E else None, mean=float(np.mean(E)) if E else None, n=len(E))
    return out


def cmd_watch(a):
    d = UOUT / a.label
    R = json.loads((d / "run.json").read_text())
    g = P7.grader("val", TAUS)
    out = {}
    for step in range(1000, 20001, 1000):
        vd = d / f"val_{step}"
        while not (vd / "DONE").exists():
            time.sleep(15)
        rows = rows_of(g.grade(preds(g, vd, R["ep"])))
        out[str(step)] = dict(val=LG.block(rows, g.stems, g.cfg),
                              val_no084=LG.block([r for r in rows if r["rec"]["image"] != X084], [s for s in g.stems if s != X084], g.cfg))
        (d / "val_grades.json").write_text(json.dumps(out, indent=1, default=float))
        for s in g.stems:
            (vd / f"{s}.npz").unlink()
        print(f"step {step} val Split τ0.10 {out[str(step)]['val']['0.10']['split']['value']:.4f} τ* {out[str(step)]['val']['0.30']['split']['value']:.4f}", flush=True)
    best = min(out, key=lambda k: (out[k]["val"]["0.30"]["split"]["value"], int(k)))
    (d / "selection.json").write_text(json.dumps(dict(selected_step=int(best), rule="lowest val Split at tau* (all 20), ties to the earlier step",
                                                       val_split_tau_star={k: v["val"]["0.30"]["split"]["value"] for k, v in out.items()}), indent=1))
    print("selected step", best, flush=True)


def gap(lossd, opt, stems):
    v = []
    for s in stems:
        o = json.loads((Path(opt) / f"{s}.json").read_text())["P_over_N"]
        v.append(lossd[s]["loss"] / o - 1)
    return dict(median=float(np.median(v)), p90=float(np.percentile(v, 90)), n=len(v))


def coef_err(lossd, stems):
    if "charbonnier" not in lossd[stems[0]]:
        return None
    return {k: float(np.mean([lossd[s][k] for s in stems])) for k in ("charbonnier", "rms_a", "rms_b")}


def cmd_final(a):
    d = UOUT / a.label
    R = json.loads((d / "run.json").read_text())
    fd = d / f"final_{a.step}"
    lossd = json.loads((fd / "losses.json").read_text())
    out = dict(label=a.label, step=a.step, run=R, optimum=a.opt, by={}, continuous={}, diff_vs_optimum={}, loss_excess={}, coef_error={})
    for sp in ("train", "val"):
        g = P7.grader(sp, TAUS)
        rn = rows_of(g.grade(preds(g, fd, R["ep"])))
        ro = rows_of(g.grade(preds(g, a.opt, R["ep"])))
        groups = [(sp, lambda r: True, list(g.stems))]
        if sp == "val":
            groups.append(("val_no084", lambda r: r["rec"]["image"] != X084, [s for s in g.stems if s != X084]))
        for lab, keep, imgs in groups:
            sub_n, sub_o = [r for r in rn if keep(r)], [r for r in ro if keep(r)]
            out["by"][lab] = LG.block(sub_n, imgs, g.cfg)
            out["continuous"][lab] = continuous(sub_n)
            out["diff_vs_optimum"][lab] = {f"{t:.2f}": SG.paired_split_diff(LG.diff_rows(sub_n, t), LG.diff_rows(sub_o, t), sorted(imgs), seed=0, B=2000)
                                           for t in TAUS}
            out["loss_excess"][lab] = gap(lossd, a.opt, imgs)
            out["coef_error"][lab] = coef_err(lossd, imgs)
        del g
    (d / f"final_{a.step}.json").write_text(json.dumps(out, indent=1, default=float))
    b = out["by"]
    print(a.label, a.step, "train τ* %.4f val τ* %.4f val-084 τ* %.4f | loss excess train %.3f val %.3f" % (
        b["train"]["0.30"]["split"]["value"], b["val"]["0.30"]["split"]["value"], b["val_no084"]["0.30"]["split"]["value"],
        out["loss_excess"]["train"]["median"], out["loss_excess"]["val"]["median"]), flush=True)


def cmd_six(a):
    import phase7f_grade as FG
    d = UOUT / a.label
    R = json.loads((d / "run.json").read_text())
    fd = d / f"final_{a.step}"
    lossd = json.loads((fd / "losses.json").read_text())
    g = P7.grader("train", TAUS, images=FG.SIX)
    out = dict(label=a.label, step=a.step, images=list(g.stems), per_image={}, by={})
    for nm, xd in (("network", fd), ("optimum", Path(a.opt))):
        rows = rows_of(g.grade(preds(g, xd, R["ep"])))
        out["by"][nm] = LG.block(rows, g.stems, g.cfg)
    for s in g.stems:
        o = json.loads((Path(a.opt) / f"{s}.json").read_text())
        out["per_image"][s] = dict(network=lossd[s]["loss"], optimum=o["P_over_N"], excess=lossd[s]["loss"] / o["P_over_N"] - 1,
                                   network_S=lossd[s]["S"], network_M=lossd[s]["M"], optimum_S=o["S"], optimum_M=o["M"])
    ex = [v["excess"] for v in out["per_image"].values()]
    out["median_excess"] = float(np.median(ex))
    out["reading"] = "capacity or information limits the fit" if out["median_excess"] > 0.10 else "the network reaches within 10% of the optimum"
    (d / f"six_{a.step}.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "by"}, indent=1, default=float), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("watch")
    p.add_argument("--label", required=True)
    for nm in ("final", "six"):
        p = sub.add_parser(nm)
        p.add_argument("--label", required=True)
        p.add_argument("--step", type=int, required=True)
        p.add_argument("--opt", required=True)
    a = ap.parse_args()
    dict(watch=cmd_watch, final=cmd_final, six=cmd_six)[a.cmd](a)


if __name__ == "__main__":
    main()
