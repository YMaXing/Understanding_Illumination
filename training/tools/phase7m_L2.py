#!/usr/bin/env python3
"""Phase 7m Part L2 (METRICS.md "Phase 7m, Part L2", "Part L2 at the frozen cap", "Part L2, addendum 1 / 2"): stage-1
configurations on configuration 3 at the frozen cap 20,000, the conditional stage 2, selection and the report.
Train + val only.

    taskset -c 0-3 training/run.sh   tools/phase7m_L2.py solve --name NAME [--lam 0.5|2]   # torch env, GPU
    taskset -c 0-3 training/grade.sh tools/phase7m_L2.py grade --name NAME [--lam ...]   # grader env
    taskset -c 0-3 training/grade.sh tools/phase7m_L2.py select                          # selection + report

Configurations (stage 1): base = configuration 3's 20k snapshot (training/outputs/phase7m/M/iters_cfg3/cap_20000, not
re-solved); f0.02_b2, f0.05_b1, f0.02_b1 = configuration 3's loss inputs with w at floor f and / or the band at width b
(tools/phase7m_l2_inputs.py, gated); O, S, G, R = the prep bundles (<main>/edge_pipeline/outputs/phase7m_l2/, moved from codebase-prep-l2
bundles/<name>, read in place, read-only; their gate must have passed and the set digest must equal bundles.json's).
Stage 2: λ_m 0.5 and 2 on the best stage-1 configuration (only if the registered trigger fires). Solver: an_bg, q 0.95,
δ 1e-4, η 1e-6, s 0.25, tolerance pd_solver.TOL, cap 20,000, no alternation. Writes training/outputs/phase7m/L2/.
"""

import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PJ  # noqa: E402  (data roots: project_paths.py; PP is pd_param here)
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402

OUT = CM.OUT / "phase7m" / "L2"
C3B = CM.EDGE / "outputs" / "phase7m" / "bundles" / "illum_only_regions_v3_soft_b4_g0.5"
BASE_X = CM.OUT / "phase7m" / "M" / "iters_cfg3" / "cap_20000"
INPUTS = OUT / "inputs"
PREP_L2 = PJ.legacy("codebase-prep-l2") / "edge_pipeline" / "outputs" / "phase7m_l2"
CAP = 20000
X084 = "taiwei_cui_084"
G3 = np.ones(3) / np.sqrt(3)
STAGE1 = ("f0.02_b2", "f0.05_b1", "f0.02_b1", "l2_O_occlusion", "l2_S_score8j", "l2_G_minlen16", "l2_R_glossy")
PREP_NAMES = ("l2_O_occlusion", "l2_S_score8j", "l2_G_minlen16", "l2_R_glossy")
FB = {"f0.02_b2": (True, False), "f0.05_b1": (False, True), "f0.02_b1": (True, True)}


def run_name(name, lam):
    return name if lam == 1.0 else f"{name}__lam{lam:g}"


def bundle_dir(name):
    return PREP_L2 / "bundles" / name if name in PREP_NAMES else C3B


def check_prep(name):
    S = json.loads((PREP_L2 / "bundles.json").read_text())["summary"]
    if not S["pass"][name]:
        raise SystemExit(f"{name}: its bundle gate did not pass")
    import phase7m_L as ML
    stems = CM.stems("train") + CM.stems("val")
    dg = hashlib.sha256("\n".join(sorted(f"{s}:{ML.read(bundle_dir(name), s)['content_hash']}" for s in stems)).encode()).hexdigest()
    if dg != S[name]["sha256_sorted_content_hashes"]:
        raise SystemExit(f"{name}: bundle set digest {dg} differs from bundles.json")
    return dict(digest=dg, bundles_json_sha256=CM.sha256(PREP_L2 / "bundles.json"))


def loss_inputs(name, stem):
    import phase7m_L as ML
    R = ML.read(bundle_dir(name), stem)
    w, masks = R["w"], dict(R["masks"])
    if name in FB:
        z = np.load(INPUTS / f"{stem}.npz")
        if FB[name][0]:
            w = z["w_f0_02"]
        if FB[name][1]:
            masks["band"] = z["band_b1"]
    return dict(w=w, n=R["n"], regions=R["regions"], eligible=ML.eligible(masks), content_hash=R["content_hash"])


def cmd_solve(a):
    import torch
    from training import pd_fast as PF
    from training import pd_param as PP
    from training import pd_solver as PD
    from phase7l_runs import DELTA, ETA, Q, S
    name, lam = a.name, a.lam
    if name == "base":
        raise SystemExit("the base is configuration 3's 20k snapshot; not re-solved")
    if name in FB and not json.loads((INPUTS / "gate.json").read_text())["summary"]["pass"]:
        raise SystemExit("the floor / strip gate has not passed")
    chk = check_prep(name) if name in PREP_NAMES else dict(inputs_gate=CM.sha256(INPUTS / "gate.json"))
    d = OUT / "runs" / run_name(name, lam)
    d.mkdir(parents=True, exist_ok=True)
    (d / "check.json").write_text(json.dumps(dict(check=chk, bundle=str(bundle_dir(name)), lam=lam, cap=CAP), indent=1))
    torch.manual_seed(0)
    env = CM.env_record("torch")
    ss = CM.stems("train") + CM.stems("val")
    for k, stem in enumerate(ss):
        if (d / f"{stem}.json").exists():
            continue
        li = loss_inputs(name, stem)
        args = (CM.log_I(stem).transpose(2, 0, 1), li["n"].transpose(2, 0, 1), li["w"], li["regions"], li["eligible"], Q, lam, DELTA, ETA)
        Pf = PP.ParamProblem(*args, kind="an_bg", device="cuda", dtype=torch.float32)
        Pg = Pp = PP.ParamProblem(*args, kind="an_bg", device="cuda")
        t0 = time.time()
        r = PF.solve("an_bg", Pf, Pg, Pp, li["regions"], s=S, tol=PD.TOL, cap=CAP, alt_every=None, snap=None)
        ob = Pg.objective(r["x"], r["ct"])
        rec = dict(stem=stem, config=name, lam=lam, q=Q, s=S, delta=DELTA, eta=ETA, cap=CAP, it=r["it"], converged=r["converged"],
                   gap_rel=r["gap"]["rel"], P_over_N=ob["total"], seconds=r["seconds"], compile_seconds=r["compile_seconds"],
                   wall=time.time() - t0, content_hash=li["content_hash"], env=env)
        np.savez_compressed(d / f"{stem}.npz", x=r["x"].float().cpu().numpy(), c=(r["ct"] * Pg.isq[:, None]).float().cpu().numpy())
        (d / f"{stem}.json").write_text(json.dumps(rec, indent=1, default=float))
        print(k + 1, len(ss), run_name(name, lam), stem, "it", r["it"], "conv" if r["converged"] else "    ", "gap %.2e" % r["gap"]["rel"],
              "%.0fs" % rec["wall"], flush=True)
        del Pf, Pg, Pp
        torch.cuda.empty_cache()
    (d / "DONE").write_text("done\n")


# ---------------------------------------------------------------- grading
def x_dir(name, lam):
    return BASE_X if name == "base" else OUT / "runs" / run_name(name, lam)


def groups084(val_rows):
    """taiwei_cui_084's four pair groups: n, failures at τ*, median share of the step left in R (1 − α). From the val
    grade's rows (the val grader needs every val image's prediction, so 084 is not graded alone)."""
    import check084_groups as G8
    rows = [r for r in val_rows if r["rec"]["image"] == X084 and r["rec"]["kind"] == "i"]
    out = {}
    for gn in G8.GROUPS:
        R = [r for r in rows if G8.group_of((r["rec"]["ax"] + r["rec"]["bx"]) / 2, (r["rec"]["ay"] + r["rec"]["by"]) / 2) == gn]
        el = [r for r in R if not r["J"][0.30]["exclusions"]]
        left = [1.0 - r["rec"]["alpha"] for r in R if np.isfinite(r["rec"]["alpha"])]
        out[gn] = dict(n=len(R), n_eligible_tstar=len(el), fail_tstar=sum(not r["J"][0.30]["pass_wide"] for r in el),
                       median_left_in_R=float(np.median(left)) if left else None)
    return out


def cmd_grade(a):
    import phase7l as P7
    import phase7m_Lgrade as LG
    import phase7m_unetgrade as UG
    name, lam = a.name, a.lam
    xd = x_dir(name, lam)
    if name != "base" and not (xd / "DONE").exists():
        raise SystemExit(f"{run_name(name, lam)}: solve not finished")
    tab = {r["stem"]: r for r in json.loads(CM.SPLIT_FILE.read_text())["images"]}
    res = dict(name=name, lam=lam, x_dir=str(xd), bundle=str(bundle_dir(name)), grades={}, continuous={}, rows_digest={})
    for sp in ("train", "val"):
        g = P7.grader(sp, [0.10, 0.30])
        P = UG.preds(g, xd, str(bundle_dir(name)))
        rows = UG.rows_of(g.grade(P))
        subsets = {sp: sorted(g.stems)}
        if sp == "val":
            subsets["val_no084"] = sorted(s for s in g.stems if s != X084)
        subsets[f"{sp}_glossy"] = sorted(s for s in g.stems if tab[s]["glossy_pool"])
        subsets[f"{sp}_nonglossy"] = sorted(s for s in g.stems if not tab[s]["glossy_pool"])
        for k, ims in subsets.items():
            sub = [r for r in rows if r["rec"]["image"] in set(ims)]
            res["grades"][k] = LG.block(sub, ims, g.cfg)
            res["continuous"][k] = UG.continuous(sub)
        res[f"diff_rows_{sp}"] = {f"{t:.2f}": LG.diff_rows(rows, t) for t in (0.10, 0.30)}
        if sp == "val":
            res["groups084"] = groups084(rows)
    conv = [json.loads((xd / f"{s}.json").read_text()) for s in CM.stems("train") + CM.stems("val")] if name != "base" else []
    res["convergence"] = dict(n=len(conv), converged=sum(bool(c["converged"]) for c in conv)) if conv else None
    (OUT / "grades").mkdir(parents=True, exist_ok=True)
    (OUT / "grades" / f"{run_name(name, lam)}.json").write_text(json.dumps(res, indent=1, default=float))
    b = res["grades"]
    print(run_name(name, lam), " ".join(f"{k} τ* {b[k]['0.30']['split']['value']:.4f}" for k in ("train", "val", "val_no084")), flush=True)


def split(res, k, t="0.30"):
    return res["grades"][k][t]["split"]["value"]


def cmd_select(a):
    import sweep_grade as SG
    G = {p.stem: json.loads(p.read_text()) for p in sorted((OUT / "grades").glob("*.json"))}
    base = G["base"]
    st1 = [n for n in STAGE1 if n in G]
    missing = [n for n in STAGE1 if n not in G]
    trig = [n for n in st1 if split(G[n], "train") <= split(base, "train") - 0.01]
    best1 = min(st1, key=lambda n: split(G[n], "train")) if st1 else None
    st2 = [n for n in G if "__lam" in n]
    cands = st1 + st2
    pick = min(cands, key=lambda n: split(G[n], "train")) if cands else None
    val_ims = sorted({r["image"] for r in base["diff_rows_val"]["0.30"]})
    D = {}
    for n in cands:
        D[n] = {}
        for st, ims in (("val", val_ims), ("val_no084", [s for s in val_ims if s != X084])):
            sel = lambda R: [r for r in R if r["image"] in set(ims)]
            D[n][st] = SG.paired_split_diff(sel(G[n]["diff_rows_val"]["0.30"]), sel(base["diff_rows_val"]["0.30"]), ims, seed=0, B=2000)
    rule = {}
    if pick:
        d = D[pick]
        rule = dict(pick=pick, train_drop=split(base, "train") - split(G[pick], "train"),
                    train_ok=split(G[pick], "train") <= split(base, "train") - 0.01,
                    val_ci_below_0=bool(d["val"]["ci"][1] < 0), val_no084_ci_below_0=bool(d["val_no084"]["ci"][1] < 0),
                    tau010_not_worse=bool(split(G[pick], "train", "0.10") <= split(base, "train", "0.10")
                                          and split(G[pick], "val", "0.10") <= split(base, "val", "0.10")))
        rule["selected"] = pick if all(rule[k] for k in ("train_ok", "val_ci_below_0", "val_no084_ci_below_0", "tau010_not_worse")) else None
    S = dict(missing_stage1=missing, stage2_trigger=trig, best_stage1=best1, stage2_runs=st2, diffs=D, rule=rule,
             selected=rule.get("selected"), kept="configuration 3" if not rule.get("selected") else None)
    (OUT / "select.json").write_text(json.dumps(S, indent=1, default=float))
    print(json.dumps({k: v for k, v in S.items() if k != "diffs"}, indent=1, default=float))
    report(G, S)


def report(G, S):
    order = ["base"] + [n for n in STAGE1 if n in G] + [n for n in G if "__lam" in n]
    L = ["# Phase 7m Part L2: stage-1 configurations on configuration 3 at cap 20,000", "",
         "Registered in edge_pipeline/docs/METRICS.md (\"Phase 7m, Part L2\", \"Part L2 at the frozen cap\", \"Part L2, addendum 1 / 2\").",
         "Train + val only. Split, ER_i (shadow failures), ER_m (material failures); [95% image-bootstrap CI].", ""]
    for k in ("train", "val", "val_no084", "train_glossy", "train_nonglossy", "val_glossy", "val_nonglossy"):
        L += [f"## {k}", "", "| configuration | Split τ* | ER_i τ* | ER_m τ* | Split 0.10 | ER_i 0.10 | ER_m 0.10 | shadow step left in R (median) | material step in L (median) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for n in order:
            b, c = G[n]["grades"][k], G[n]["continuous"][k]
            f = lambda t, m: f"{b[t][m]['value']:.3f}" if b[t][m]["value"] is not None else "–"
            L.append(f"| {n} | {b['0.30']['split']['value']:.3f} [{b['0.30']['split']['ci'][0]:.3f}, {b['0.30']['split']['ci'][1]:.3f}] | "
                     f"{f('0.30', 'ER_i')} | {f('0.30', 'ER_m')} | {b['0.10']['split']['value']:.3f} | {f('0.10', 'ER_i')} | {f('0.10', 'ER_m')} | "
                     f"{c['shadow_R']['median']:.3f} | {c['material_L']['median']:.3f} |")
        L.append("")
    L += ["## Paired val difference against the base at τ* (configuration − base; 2000 resamples, rng 0)", "",
          "| configuration | all 20 val | without taiwei_cui_084 |", "|---|---|---|"]
    for n, d in S["diffs"].items():
        L.append(f"| {n} | {d['val']['value']:+.4f} [{d['val']['ci'][0]:+.4f}, {d['val']['ci'][1]:+.4f}] | "
                 f"{d['val_no084']['value']:+.4f} [{d['val_no084']['ci'][0]:+.4f}, {d['val_no084']['ci'][1]:+.4f}] |")
    L += ["", "## taiwei_cui_084's four pair groups (n; failures at τ* / eligible; median share of the step left in R)", "",
          "| configuration | " + " | ".join(G["base"]["groups084"]) + " |", "|---|" + "---|" * len(G["base"]["groups084"])]
    for n in order:
        L.append(f"| {n} | " + " | ".join(f"{v['n']}; {v['fail_tstar']} / {v['n_eligible_tstar']}; {v['median_left_in_R']:.2f}"
                                          for v in G[n]["groups084"].values()) + " |")
    L += ["", "## Selection", "", "```", json.dumps({k: v for k, v in S.items() if k != "diffs"}, indent=1, default=float), "```", ""]
    (OUT / "report.md").write_text("\n".join(L))
    print("report.md", CM.sha256(OUT / "report.md"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("solve", "grade", "select"))
    ap.add_argument("--name", default=None, choices=("base",) + STAGE1)
    ap.add_argument("--lam", type=float, default=1.0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dict(solve=cmd_solve, grade=cmd_grade, select=cmd_select)[a.cmd](a)


if __name__ == "__main__":
    main()
