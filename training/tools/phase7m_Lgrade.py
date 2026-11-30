#!/usr/bin/env python3
"""Phase 7m Part L grading and selection (grader env; METRICS.md "Phase 7m, consolidated"). Train + val only.

    taskset -c 0-3 training/grade.sh tools/phase7m_Lgrade.py grade --config N      (or --combo R E Q)
    taskset -c 0-3 training/grade.sh tools/phase7m_Lgrade.py select

grade: train and val graders at τ 0.10 and τ*; val also without taiwei_cui_084 (the bootstrap over the 19). Split, ER_i,
ER_m, Leak, Long-range with CIs, the split-fraction bins, convergence; the paired val difference against trivial at τ*
(all 20 and the 19). Writes outputs/phase7m/L/grades/<name>.json. select: the registered rule over the graded configs.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
import phase7l as P7  # noqa: E402
import phase7m_L as ML  # noqa: E402
import sweep_grade as SG  # noqa: E402

T0, TS = 0.10, 0.30
TAUS = [T0, TS]
X084 = "taiwei_cui_084"
G3 = np.ones(3) / np.sqrt(3)
GDIR = ML.OUT / "grades"
KINDS = ("i", "m", "s_random", "d_R")


def run_dir(nm):
    return ML.RUN_C if nm == "base" else ML.OUT / "runs" / nm


def block(rows, images, cfg):
    AG, _, _ = P7._metrics()
    A = cfg["aggregate"]
    out = {}
    for t in TAUS:
        h = AG.headline(rows, t)
        ci = AG.bootstrap(rows, t, set(images), A["bootstrap_n"], A["bootstrap_seed"])["ci"]
        c = lambda k: [ci[k]["lo"], ci[k]["hi"]]
        out[f"{t:.2f}"] = dict(split=dict(value=h["split"], ci=c("split")), leak=dict(value=h["leak"], ci=c("leak")),
                               long_range=dict(value=h["long_range"], ci=c("long_range")),
                               **{f"ER_{k}": dict(value=h["ER"][k]["rate"], n=h["ER"][k].get("n"), ci=c(k)) for k in KINDS},
                               bins=AG.bins(rows, t))
    return out


def diff_rows(rows, t):
    return [dict(image=r["rec"]["image"], kind=r["rec"]["kind"], eligible=not r["J"][t]["exclusions"],
                 fail=bool(not r["J"][t]["exclusions"] and not r["J"][t]["pass_wide"])) for r in rows]


def cmd_grade(a):
    nm, rp, ep, q = ML.spec(a) if (a.config or a.combo) else None
    if a.config == 1:
        nm = "base"
    d = run_dir(nm)
    stems = CM.stems("train") + CM.stems("val")
    if nm != "base" and not (d / "DONE").exists():
        raise SystemExit(f"{nm}: solve not finished")
    conv = [json.loads((d / f"{s}.json").read_text()) for s in stems]
    out = dict(name=nm, config=a.config, combo=a.combo, region_bundle=str(rp), edge_bundle=str(ep), q=q,
               convergence=dict(n=len(conv), converged=sum(bool(c["converged"]) for c in conv),
                                it_median=float(np.median([c["it"] for c in conv])), it_max=int(max(c["it"] for c in conv))),
               by={}, val_diff_vs_trivial={})
    triv = {}
    for sp in ("train", "val"):
        g = P7.grader(sp, TAUS)
        P = {}
        for s in g.stems:
            x = np.load(d / f"{s}.npz")["x"].astype(np.float64)
            n = ML.read(ep, s)["n"].astype(np.float64)
            L = x[0][..., None] * n + x[1][..., None] * G3
            P[s] = g.log_I[s] - L
        res = g.grade(P)
        rows = [dict(rec=p["rec"], J={t: P7.J(p, t) for t in TAUS}) for p in res["pairs"] if not p["rec"]["used_in_loss"]]
        out["by"][sp] = block(rows, g.stems, g.cfg)
        if sp == "val":
            sub = [r for r in rows if r["rec"]["image"] != X084]
            out["by"]["val_no084"] = block(sub, [s for s in g.stems if s != X084], g.cfg)
            res_t = g.grade({s: g.log_I[s] for s in g.stems})
            trows = [dict(rec=p["rec"], J={t: P7.J(p, t) for t in TAUS}) for p in res_t["pairs"] if not p["rec"]["used_in_loss"]]
            for lab, keep in (("all", lambda r: True), ("no084", lambda r: r["rec"]["image"] != X084)):
                imgs = sorted(s for s in g.stems if lab == "all" or s != X084)
                A_ = diff_rows([r for r in rows if keep(r)], TS)
                B_ = diff_rows([r for r in trows if keep(r)], TS)
                out["val_diff_vs_trivial"][lab] = SG.paired_split_diff(A_, B_, imgs, seed=0, B=2000)
            out["val_confirmed"] = bool(out["val_diff_vs_trivial"]["all"]["ci"][1] < 0)
        (GDIR / "rows").mkdir(parents=True, exist_ok=True)
        (GDIR / "rows" / f"{nm}__{sp}.json").write_text(json.dumps({f"{t:.2f}": diff_rows(rows, t) for t in TAUS}))
        del g
    GDIR.mkdir(parents=True, exist_ok=True)
    (GDIR / f"{nm}.json").write_text(json.dumps(out, indent=1, default=float))
    b = out["by"]
    print(nm, "train τ* %.4f | val τ* %.4f | val-084 τ* %.4f | val diff vs trivial %s (no084 %s)" % (
        b["train"]["0.30"]["split"]["value"], b["val"]["0.30"]["split"]["value"], b["val_no084"]["0.30"]["split"]["value"],
        out["val_diff_vs_trivial"]["all"], out["val_diff_vs_trivial"]["no084"]), flush=True)


def load(nm):
    p = GDIR / f"{nm}.json"
    return json.loads(p.read_text()) if p.exists() else None


def cmd_select(a):
    G = {n: load("base" if n == 1 else ML.CONFIGS[n][0]) for n in ML.CONFIGS}
    base = G[1]
    if base is None:
        raise SystemExit("base not graded")
    tr = lambda g: g["by"]["train"]["0.30"]["split"]["value"]
    vx = lambda g: g["by"]["val_no084"]["0.30"]["split"]["value"]
    kept, table = {}, {}
    for n in range(2, 10):
        g = G[n]
        if g is None:
            table[n] = dict(name=ML.CONFIGS[n][0], status="not graded")
            continue
        k = tr(g) <= tr(base) - 0.01 and vx(g) <= vx(base)
        table[n] = dict(name=ML.CONFIGS[n][0], family=ML.CONFIGS[n][1], train=tr(g), train_minus_base=tr(g) - tr(base),
                        val_no084=vx(g), val_no084_minus_base=vx(g) - vx(base), kept=bool(k), val_confirmed=g.get("val_confirmed"))
        if k:
            kept[n] = g
    best = lambda fam: min((n for n in kept if ML.CONFIGS[n][1] == fam), key=lambda n: (tr(kept[n]), n), default=0)
    R, E, Qk = best("region"), best("edge"), 9 in kept
    combo = (R, E, int(Qk))
    singles = [n for n in (R, E) if n] + ([9] if Qk else [])
    out = dict(base=dict(train=tr(base), val_no084=vx(base)), table=table, kept=sorted(kept), best_region=R, best_edge=E,
               q090=Qk, combination=combo, combination_is_single=len(singles) <= 1)
    (GDIR / "selection.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["grade", "select"])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--config", type=int, choices=sorted(ML.CONFIGS))
    g.add_argument("--combo", type=int, nargs=3)
    a = ap.parse_args()
    dict(grade=cmd_grade, select=cmd_select)[a.cmd](a)


if __name__ == "__main__":
    main()
