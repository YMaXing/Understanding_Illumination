#!/usr/bin/env python3
"""Pipeline study, before Stage 2 (DECISIONS.md 2026-12-12 "making the second-derivative terms converge"): diagnosis and
remedies for the hessian, laplacian and mix terms. Outputs under <Project>/pipeline_study/runs/_conv/.

    training/run.sh tools/pipeline_conv.py stops                                  # Stage 1 stop reasons
    training/run.sh tools/pipeline_conv.py diag [--cases ...]                     # 200k gap curves, baseline
    training/run.sh tools/pipeline_conv.py remedy --cases C... --terms T... --combo a,b,c,d [--s S] [--tag TAG]
    training/run.sh tools/pipeline_conv.py plot

Cases: small (tests/test_pd_terms.case(8), 14 × 17), acharya_mrudula_101, acharya_mrudula_113 (configuration 3's
weight, a_cfg3.g_none.r_frozen, registered k). Combo letters: a power-iteration ‖K‖², b diagonal preconditioning,
c warm start from the first-derivative solution, d coarse-to-fine (1/4, 1/2; 1/2 only on the small case).
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from training import common as CM  # noqa: E402
import pipeline_study as PS  # noqa: E402

OUT = PS.RUNS / "_conv"
IMAGES = ("acharya_mrudula_101", "acharya_mrudula_113")
C3_ID = "a_cfg3.g_none.r_frozen"
TERMS = ("hessian", "laplacian", "mix")
CAP = 200000
LEVEL_CAP = 50000
TOL = 1e-3


def _torch():
    import torch
    return torch


# ---------------------------------------------------------------- cases
def small_inputs():
    from test_pd_terms import case
    lI, n, w, reg, el = case(8)
    return dict(lI=lI.transpose(1, 2, 0), n=n.transpose(1, 2, 0), w=w, regions=reg.astype(np.int64), eligible=el)


def image_inputs(stem):
    li = CM.loss_inputs(str(PS.PS_BUNDLES / C3_ID), stem)
    K, IO, cfg = CM.grader_modules()
    lI = IO.load_image(cfg, stem, path=PS.CANON_IMG / stem / "images" / f"{stem}.tif")["lI"]
    return dict(lI=lI, n=li["n"], w=li["w"], regions=li["regions"], eligible=li["eligible"])


def problems(inp, var, k, dev="cuda"):
    torch = _torch()
    from training import pd_terms as PT
    from phase7l_runs import DELTA, ETA, Q
    args = (inp["lI"].transpose(2, 0, 1), inp["n"].transpose(2, 0, 1), inp["w"], inp["regions"], inp["eligible"], Q, 1.0, DELTA, ETA)
    return (PT.TermProblem(*args, variant=var, k=k, device=dev, dtype=torch.float32),
            PT.TermProblem(*args, variant=var, k=k, device=dev))


def small_first():
    """The small case's first-derivative solution (float64 reference, rel gap 1e-6) and k per op, cached."""
    f = OUT / "small_first.npz"
    torch = _torch()
    from training import pd_terms as PT
    if not f.exists():
        inp = small_inputs()
        _, Pg = problems(inp, "first", 1.0, dev="cpu")
        r = PT.solve_ref(Pg, s=0.25, tol=1e-6, cap=400000, check_every=1000)
        L = Pg.Lmap(r["x"])
        ks = {op: PT.scale_k(L, torch.as_tensor(inp["w"]), op)["k"] for op in ("hessian", "laplacian")}
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez(f, x=r["x"].numpy(), ct=r["ct"].numpy(), it=r["it"], gap=r["gap"]["rel"], k_hessian=ks["hessian"], k_laplacian=ks["laplacian"])
    z = np.load(f)
    return dict(x=z["x"], ct=z["ct"], it=int(z["it"]), gap=float(z["gap"]), k=dict(hessian=float(z["k_hessian"]), laplacian=float(z["k_laplacian"])))


def k_of(case, var):
    op = "laplacian" if var == "laplacian" else "hessian"
    if case == "small":
        return small_first()["k"][op]
    return PS.variant_scale(case, op)["k"]


def inputs_of(case):
    return small_inputs() if case == "small" else image_inputs(case)


def warm_of(case, Pg):
    """c: x and ct from the first-derivative solution (small: its reference solve; images: Stage 1 a_cfg3 run)."""
    torch = _torch()
    if case == "small":
        s = small_first()
        return torch.as_tensor(s["x"], device="cuda"), torch.as_tensor(s["ct"], device="cuda")
    z = np.load(PS.RUNS / C3_ID / case / f"{case}_optimum.npz")
    x = torch.as_tensor(z["x"].astype(np.float64), device="cuda")
    c = torch.as_tensor(z["c"].astype(np.float64), device="cuda")
    if c.shape[0] != Pg.R:
        raise SystemExit(f"{case}: stored c has {c.shape[0]} regions, problem {Pg.R}")
    return x, c * torch.sqrt(Pg.Nr)[:, None]


# ---------------------------------------------------------------- coarse-to-fine
def down(inp, f):
    import cv2
    torch = _torch()
    H, W = inp["w"].shape
    H2, W2 = math.ceil(H / f), math.ceil(W / f)
    rs = lambda a, how: cv2.resize(a, (W2, H2), interpolation=how)
    lI = rs(inp["lI"].astype(np.float32), cv2.INTER_AREA).astype(np.float64)
    n = rs(inp["n"].astype(np.float32), cv2.INTER_AREA).astype(np.float64)
    n /= np.linalg.norm(n, axis=-1, keepdims=True).clip(1e-12)
    w = -torch.nn.functional.max_pool2d(-torch.as_tensor(inp["w"], dtype=torch.float64)[None, None], f, stride=f, ceil_mode=True)[0, 0].numpy()
    reg = rs(inp["regions"].astype(np.int32), cv2.INTER_NEAREST).astype(np.int64)
    el = rs(inp["eligible"].astype(np.uint8), cv2.INTER_NEAREST).astype(bool)
    assert w.shape == (H2, W2), (w.shape, H2, W2)
    return dict(lI=lI, n=n.astype(inp["n"].dtype), w=w.astype(inp["w"].dtype), regions=reg, eligible=el)


def carry(x_c, ct_c, Pc, Pf_g):
    """Upsample x bilinearly to Pf_g's shape; c by region id (warm_c where a region is absent at the coarse level)."""
    import cv2
    torch = _torch()
    xs = x_c.cpu().numpy()
    x = np.stack([cv2.resize(xs[i], (Pf_g.W, Pf_g.H), interpolation=cv2.INTER_LINEAR) for i in range(xs.shape[0])])
    cc = (ct_c * Pc.isq[:, None]).cpu().numpy()
    idc = {int(u): i for i, u in enumerate(Pc.uniq.cpu().numpy())}
    wc = (Pf_g.warm_c() * Pf_g.isq[:, None]).cpu().numpy()
    cf = np.stack([cc[idc[int(u)]] if int(u) in idc else wc[j] for j, u in enumerate(Pf_g.uniq.cpu().numpy())])
    return torch.as_tensor(x, device="cuda"), torch.as_tensor(cf, device="cuda") * torch.sqrt(Pf_g.Nr)[:, None]


# ---------------------------------------------------------------- one run
def run(case, var, combo, s, stop=True, cap=CAP, inp=None, keep_x=False, warm=None):
    """warm: None (combo's c: the first-derivative solution of warm_of) or a callable Pg -> (x0, ct0)."""
    inp = inp or inputs_of(case)
    k = k_of(case, var) if var != "first" else 1.0
    wf = warm if warm is not None else ((lambda Pg: warm_of(case, Pg)) if "c" in combo else None)
    rec = solve_inputs(inp, var, k, combo, s, stop=stop, cap=cap, warm=wf, facs=(2,) if case == "small" else (4, 2), keep_x=keep_x)
    rec["case"] = case
    return rec


def solve_inputs(inp, var, k, combo, s, stop=True, cap=CAP, warm=None, facs=(4, 2), keep_x=False, tol=TOL):
    """The registered remedies on one set of inputs (lI, n, w, regions, eligible; channels last). combo letters as above;
    warm: callable Pg -> (x0, ct0) or None."""
    torch = _torch()
    from training import pd_terms as PT
    mode = "pc" if "b" in combo else ("power" if "a" in combo else "bound")
    s_used = s if mode == "pc" else 0.25
    Pf, Pg = problems(inp, var, k)
    rec = dict(variant=var, combo="".join(sorted(combo)) or "-", mode=mode, s=s_used, k=k, cap=cap, H=Pg.H, W=Pg.W, tol=tol)
    x0 = ct0 = None
    levels = []
    t_all = time.time()
    if warm is not None:
        x0, ct0 = warm(Pg)
    if "d" in combo:
        xc = ctc = None
        Pprev = None
        for fct in facs:
            sub = down(inp, fct)
            Pcf, Pcg = problems(sub, var, k)
            if xc is not None:
                x0c, ct0c = carry(xc, ctc, Pprev, Pcg)
            elif x0 is not None:                               # c and d together: the coarsest level starts from the warm x, c
                x0c, ct0c = carry(x0, ct0, Pg, Pcg)
            else:
                x0c, ct0c = None, None
            r = PT.solve_conv(Pcf, Pcg, mode=mode, s=s_used, tol=tol, cap=LEVEL_CAP, x0=x0c, ct0=ct0c, stop=True)
            levels.append(dict(factor=fct, H=Pcg.H, W=Pcg.W, it=r["it"], it_tol=r["it_tol"], gap=r["gap"]["rel"], seconds=r["seconds"],
                               compile_seconds=r["compile_seconds"]))
            xc, ctc, Pprev = r["x"], r["ct"], Pcg
            del Pcf
        x0, ct0 = carry(xc, ctc, Pprev, Pg)
    r = PT.solve_conv(Pf, Pg, mode=mode, s=s_used, tol=tol, cap=cap, x0=x0, ct0=ct0, stop=stop)
    lev_s = sum(l["seconds"] for l in levels)
    rec.update(info={k_: v for k_, v in r["info"].items()}, it=r["it"], it_tol=r["it_tol"], converged=r["converged"], gap_final=r["gap"]["rel"],
               seconds=r["seconds"], seconds_tol=r["seconds_tol"], compile_seconds=r["compile_seconds"], levels=levels,
               level_seconds=lev_s, total_seconds_tol=(r["seconds_tol"] + lev_s) if r["converged"] else None,
               wall_seconds=time.time() - t_all, hist=r["hist"])
    if keep_x:
        rec["_x"], rec["_ct"], rec["_Pg"] = r["x"], r["ct"], Pg
    del Pf
    torch.cuda.empty_cache()
    return rec


def save(rec, sub, name):
    d = OUT / sub
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps({k: v for k, v in rec.items() if not k.startswith("_")}, indent=1, default=float))


# ---------------------------------------------------------------- commands
def cmd_stops(a):
    import glob
    rows = []
    for f in sorted(glob.glob(str(PS.RUNS / "*" / "_status__screen*.json"))):
        d = json.loads(Path(f).read_text())
        for s, v in d["per_image"].items():
            rows.append(dict(arm=Path(f).parent.name, stem=s, it=v["it"], gap_stop=bool(v["converged"]), gap=v["gap_rel"]))
    g = sorted(r["gap"] for r in rows if not r["gap_stop"])
    q = lambda p: g[min(len(g) - 1, int(p * len(g)))]
    res = dict(n=len(rows), gap_stop=sum(r["gap_stop"] for r in rows), cap=sum(not r["gap_stop"] for r in rows),
               gap_stop_rows=[r for r in rows if r["gap_stop"]],
               cap_gap=dict(min=g[0], p25=q(0.25), median=float(np.median(g)), p75=q(0.75), max=g[-1]),
               cap_gap_le_2e3=sum(x <= 2e-3 for x in g), rows=rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stage1_stops.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1, default=float))


def cmd_diag(a):
    for case in a.cases:
        inp = inputs_of(case)
        for var in a.terms:
            f = OUT / "diag" / f"{case}__{var}.json"
            if f.exists():
                continue
            rec = run(case, var, "", 0.25, stop=False, cap=a.cap, inp=inp)
            save(rec, "diag", f"{case}__{var}")
            h = {x["it"]: x["rel"] for x in rec["hist"]}
            print(case, var, "k %.4g" % rec["k"], "normK2 %.4g tau %.3g sigma %.3g" % (rec["info"]["normK2"], rec["info"]["tau"], rec["info"]["sigma"]),
                  "gap 1k %.3g 10k %.3g 100k %.3g 200k %.3g" % tuple(h.get(i, float("nan")) for i in (1000, 10000, 100000, a.cap)),
                  "it_tol", rec["it_tol"], "%.0fs" % rec["seconds"], flush=True)


def cmd_remedy(a):
    combo = set(a.combo.replace(",", "")) - {"-"}
    tag = a.tag or ("".join(sorted(combo)) or "base") + (f"_s{a.s:g}" if "b" in combo else "")
    for case in a.cases:
        inp = inputs_of(case)
        for var in a.terms:
            f = OUT / "remedy" / f"{tag}__{case}__{var}.json"
            if f.exists() and not a.force:
                print("exists", f.name)
                continue
            rec = run(case, var, combo, a.s, stop=True, cap=a.cap, inp=inp)
            save(rec, "remedy", f"{tag}__{case}__{var}")
            print(tag, case, var, "it_tol", rec["it_tol"], "gap %.3g" % rec["gap_final"],
                  "time_tol %s" % (None if rec["total_seconds_tol"] is None else "%.1fs" % rec["total_seconds_tol"]),
                  "levels", [(l["factor"], l["it"], round(l["seconds"], 1)) for l in rec["levels"]], flush=True)


FIXES = {"i": "ac", "ii": "abc", "iii": "abcd"}


def stored_warm(npz):
    """Warm start from a stored solution (x, c in a *_optimum.npz or snapshot .npz)."""
    def f(Pg):
        torch = _torch()
        z = np.load(npz)
        x = torch.as_tensor(z["x"].astype(np.float64), device="cuda")
        c = torch.as_tensor(z["c"].astype(np.float64), device="cuda")
        if c.shape[0] != Pg.R:
            raise SystemExit(f"{npz}: c has {c.shape[0]} regions, problem {Pg.R}")
        return x, c * torch.sqrt(Pg.Nr)[:, None]
    return f


def log_L_of(x, n):
    x = np.asarray(x, np.float64)
    return x[0][..., None] * n.astype(np.float64) + x[1][..., None] * PS.G3


def cmd_checka(a):
    """Check (a): the first-derivative term under the fix's settings, configuration 3's stop rule (gap <= 1e-3 or cap
    20,000), on the parity images; compared with the stored 20k optimum (log L) here, graded by checka-grade."""
    combo = set(FIXES[a.fix])
    d = OUT / "checka" / a.fix
    d.mkdir(parents=True, exist_ok=True)
    res = dict(fix=a.fix, combo=FIXES[a.fix], stop_rule="gap <= 1e-3 or cap 20,000", per_image={})
    for s in PS.PARITY_STEMS:
        li = CM.loss_inputs(str(PS.C3B), s)
        K, IO, cfg = CM.grader_modules()
        lI = IO.load_image(cfg, s, path=PS.CANON_IMG / s / "images" / f"{s}.tif")["lI"]
        inp = dict(lI=lI, n=li["n"], w=li["w"], regions=li["regions"], eligible=li["eligible"])
        warm = stored_warm(PS.RUNS / "parity" / s / f"{s}_optimum.npz") if "c" in combo else None
        rec = solve_inputs(inp, "first", 1.0, combo, 1.0, stop=True, cap=PS.FROZEN_CAP, warm=warm, keep_x=True)
        x = rec["_x"].float().cpu().numpy()
        np.savez_compressed(d / f"{s}.npz", x=x)
        L1 = log_L_of(x, li["n"])
        L0 = log_L_of(np.load(PS.SNAP / f"{s}.npz")["x"], li["n"])
        res["per_image"][s] = dict(it=rec["it"], it_tol=rec["it_tol"], gap=rec["gap_final"], log_L_max_abs=float(np.abs(L1 - L0).max()),
                                   log_L_p999=float(np.quantile(np.abs(L1 - L0), 0.999)), warm=str(PS.RUNS / "parity" / s) if warm else None)
        print(s, res["per_image"][s], flush=True)
    res["log_L_pass"] = all(v["log_L_max_abs"] <= 1e-3 for v in res["per_image"].values())
    (d / "checka_solve.json").write_text(json.dumps(res, indent=1, default=float))


def cmd_checka_grade(a):
    d = OUT / "checka" / a.fix
    stems = list(PS.PARITY_STEMS)
    snap = {r["id"]: r for r in json.loads(PS.SNAP_ROWS.read_text())["rows"] if r["image"] in set(stems)}
    _, rows = PS.grade_rows(lambda s: d / f"{s}.npz", stems)
    F = {r["id"]: r for r in rows}
    keys = [f"{f}_{t}" for f in ("elig", "fail", "bin") for t in ("0.10", "0.30")]
    diff = {i: [k for k in keys if F[i][k] != snap[i][k]] for i in snap if i in F}
    res = dict(fix=a.fix, n=len(F), same_ids=set(F) == set(snap), n_pairs_changed=sum(1 for v in diff.values() if v),
               changed_by_field={k: sum(k in v for v in diff.values()) for k in keys})
    sv = json.loads((d / "checka_solve.json").read_text())
    res["log_L_pass"] = sv["log_L_pass"]
    res["pass"] = bool(res["same_ids"] and res["n_pairs_changed"] == 0 and sv["log_L_pass"])
    (d / "checka_grade.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def cmd_checkb(a):
    """Check (b) on acharya_mrudula_101 (configuration 3's weight): each second-derivative term under the fix, cold
    (the fix without c) against warm (Stage 1 configuration-3 solution); if the cold start misses the gap within the
    cap, two warm starts instead: configuration 3's and arm d's Stage 1 first-derivative solutions (amendment 4, item 4)."""
    combo = set(FIXES[a.fix])
    case = IMAGES[0]
    inp = inputs_of(case)
    li_n = inp["n"]
    d = OUT / "checkb" / a.fix
    d.mkdir(parents=True, exist_ok=True)
    res = dict(fix=a.fix, case=case, per_term={})
    w_c3 = stored_warm(PS.RUNS / C3_ID / case / f"{case}_optimum.npz")
    w_d = stored_warm(PS.RUNS / "d_soft_conf.g_none.r_frozen" / case / f"{case}_optimum.npz")
    for var in a.terms:
        k = k_of(case, var)
        out = {}
        cold = solve_inputs(inp, var, k, combo - {"c"}, 1.0, stop=True, cap=CAP, warm=None, keep_x=True)
        warm = solve_inputs(inp, var, k, combo | {"c"}, 1.0, stop=True, cap=CAP, warm=w_c3, keep_x=True)
        out["cold"] = dict(it=cold["it"], it_tol=cold["it_tol"], gap=cold["gap_final"], levels=cold["levels"])
        out["warm_c3"] = dict(it=warm["it"], it_tol=warm["it_tol"], gap=warm["gap_final"], levels=warm["levels"])
        if cold["converged"]:
            A, B, how = cold, warm, "cold vs warm (configuration 3)"
        else:
            wd = solve_inputs(inp, var, k, combo | {"c"}, 1.0, stop=True, cap=CAP, warm=w_d, keep_x=True)
            out["warm_d"] = dict(it=wd["it"], it_tol=wd["it_tol"], gap=wd["gap_final"], levels=wd["levels"])
            A, B, how = wd, warm, "warm (arm d) vs warm (configuration 3): the cold start missed the gap"
        dl = np.abs(log_L_of(A["_x"].cpu().numpy(), li_n) - log_L_of(B["_x"].cpu().numpy(), li_n))
        out.update(compared=how, both_converged=bool(A["converged"] and B["converged"]), log_L_max_abs=float(dl.max()),
                   log_L_p999=float(np.quantile(dl, 0.999)), log_L_median=float(np.median(dl)))
        out["pass"] = bool(out["both_converged"] and out["log_L_max_abs"] <= 1e-3)
        res["per_term"][var] = out
        print(var, {k_: v for k_, v in out.items() if k_ not in ("cold", "warm_c3", "warm_d")}, flush=True)
    res["pass"] = all(v["pass"] for v in res["per_term"].values())
    (d / "checkb.json").write_text(json.dumps(res, indent=1, default=float))


def cmd_plot(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = sorted((OUT / "diag").glob("*.json"))
    cases = sorted({f.stem.split("__")[0] for f in files}, key=lambda c: (c != "small", c))
    fig, axs = plt.subplots(1, len(cases), figsize=(5.2 * len(cases), 4.2), squeeze=False)
    for ax, case in zip(axs[0], cases):
        for var, col in zip(TERMS + ("first",), ("#1f77b4", "#d62728", "#2ca02c", "#7f7f7f")):
            f = OUT / "diag" / f"{case}__{var}.json"
            if not f.exists():
                continue
            h = json.loads(f.read_text())["hist"]
            ax.loglog([x["it"] for x in h], [max(x["rel"], 1e-12) for x in h], label=var, color=col)
        ax.axhline(TOL, color="k", lw=0.8, ls="--")
        ax.set_title(case)
        ax.set_xlabel("iteration")
        ax.set_ylabel("relative duality gap")
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "diag_gap.png", dpi=120)
    print(OUT / "diag_gap.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stops")
    p = sub.add_parser("diag")
    p.add_argument("--cases", nargs="+", default=["small", *IMAGES])
    p.add_argument("--terms", nargs="+", default=list(TERMS))
    p.add_argument("--cap", type=int, default=CAP)
    p = sub.add_parser("remedy")
    p.add_argument("--cases", nargs="+", required=True)
    p.add_argument("--terms", nargs="+", default=list(TERMS))
    p.add_argument("--combo", required=True)
    p.add_argument("--s", type=float, default=1.0)
    p.add_argument("--cap", type=int, default=CAP)
    p.add_argument("--tag")
    p.add_argument("--force", action="store_true")
    sub.add_parser("plot")
    for nm in ("checka", "checka-grade", "checkb"):
        p = sub.add_parser(nm)
        p.add_argument("--fix", required=True, choices=sorted(FIXES))
        p.add_argument("--terms", nargs="+", default=list(TERMS))
    a = ap.parse_args()
    dict(stops=cmd_stops, diag=cmd_diag, remedy=cmd_remedy, plot=cmd_plot, checka=cmd_checka, checkb=cmd_checkb,
         **{"checka-grade": cmd_checka_grade})[a.cmd](a)


if __name__ == "__main__":
    main()
