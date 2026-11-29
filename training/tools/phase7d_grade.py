#!/usr/bin/env python3
"""Phase 7d grading, selection, gates, agreement, attribution and representability (grader env; METRICS.md "Phase 7d").

    training/grade.sh tools/phase7d_grade.py stage1          # grade the 18 stage-1 configs; the stage-1 arm
    training/grade.sh tools/phase7d_grade.py stage2_decision # amendment: run stage 2 only if λ_m = 10 wins (Split or R1)
    training/grade.sh tools/phase7d_grade.py agree           # the gate-image agreement for every config with s = 1 runs
    training/grade.sh tools/phase7d_grade.py final           # stage 2, pick, gates, branch, report items, maps
    training/grade.sh tools/phase7d_grade.py pick_agree      # the pick's 80-image agreement (after its s = 1 runs)
    training/grade.sh tools/phase7d_grade.py attribution     # region-error attribution (pick; per arm at the stage-1 λ_m)
    training/grade.sh tools/phase7d_grade.py representability
    training/grade.sh tools/phase7d_grade.py addendum        # R1-R3 (registered after the run; diagnostic only)

Predictions: ℓI (the grader's loader) − a·n (bundle isd). Grader("train") and Grader("val") only. Writes outputs/phase7d/.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
from training import grade as GR  # noqa: E402
import sweep_grade as SG  # noqa: E402  (7b helpers: paired_split_diff, kendall, weight_orders, render)

OUT = CM.OUT / "phase7d"
RUNS = OUT / "runs"
LAMS = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
GATE = ["acharya_mrudula_048", "acharya_mrudula_072", "acharya_mrudula_073"]
_G, _N = {}, {}


def cfg_name(arm, q, lam):
    return f"{arm}__q{q:g}__lam{lam:g}"


def G(split):
    if split not in _G:
        _G[split] = GR.grader(split)
    return _G[split]


def n_of(arm, stem):
    if (arm, stem) not in _N:
        _N[(arm, stem)] = CM.read_bundle(arm, stem)["isd"]
    return _N[(arm, stem)]


def run_dir(arm, q, lam, s=0.25):
    return RUNS / f"s{s:g}" / cfg_name(arm, q, lam)


def compact(res):
    rows = GR.pair_rows(res)
    out = []
    for r, p in zip(rows, res["pairs"]):
        rec = p["rec"]
        out.append(dict({k: r[k] for k in ("image", "id", "kind", "eligible", "fail", "dr_fail", "E", "tolE_wide")},
                        ax=rec["ax"], ay=rec["ay"], ar=rec["ar"], bx=rec["bx"], by=rec["by"], br=rec["br"]))
    return out


def d1(rows):
    out = {}
    for k in ("i", "m"):
        E = np.array([r["E"] for r in rows if r["eligible"] and r["kind"] == k and r["E"] is not None and np.isfinite(r["E"])])
        out[f"E_{k}"] = dict(median=float(np.median(E)), mean=float(E.mean()), n=int(len(E))) if len(E) else None
    return out


def grade_config(arm, q, lam):
    f = OUT / "grades" / f"{cfg_name(arm, q, lam)}.json"
    if f.exists():
        return json.loads(f.read_text())
    d = run_dir(arm, q, lam)
    res = {}
    for sp in ("train", "val"):
        g = G(sp)
        preds = {}
        for s in g.stems:
            meta = json.loads((d / f"{s}.json").read_text())
            if meta["config_hash"] != CM.read_bundle(arm, s)["meta"]["provenance"]["config_hash"]:
                raise SystemExit(f"{s}: config hash differs between the sweep run and the bundle")
            preds[s] = GR.pred_from_a(g.log_I[s], np.load(d / f"{s}.npz")["a"], n_of(arm, s))
        r = g.grade(preds)
        rows = compact(r)
        res[sp] = dict(headline=GR.headline(r), rows=rows, warnings=r.get("warnings"), **d1(rows))
    out = dict(arm=arm, q=q, lam=lam, **res)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, default=float))
    return out


def split_v(g, sp):
    return g[sp]["headline"]["split"]["value"]


def ci_hi(g, sp):
    return g[sp]["headline"]["split"]["ci"][1]


def stage1_cfgs():
    return [(arm, 0.95, lam) for arm in CM.ARMS for lam in LAMS]


def cmd_stage1(a):
    rows = []
    for arm, q, lam in stage1_cfgs():
        g = grade_config(arm, q, lam)
        rows.append(dict(arm=arm, lam=lam, train_split=split_v(g, "train"), train_ci=g["train"]["headline"]["split"]["ci"],
                         val_split=split_v(g, "val")))
        print(arm, lam, "train %.4f %s val %.4f" % (rows[-1]["train_split"], np.round(rows[-1]["train_ci"], 4).tolist(), rows[-1]["val_split"]), flush=True)
    best = min(rows, key=lambda r: (r["train_split"], r["lam"], CM.ARMS.index(r["arm"])))
    (OUT / "stage1.json").write_text(json.dumps(dict(rows=rows, stage1_arm=best["arm"], stage1_lam=best["lam"]), indent=1))
    print("stage-1 arm", best["arm"], "at λ_m", best["lam"])


# ---- agreement (ruling 2) ----
def a_info(a1, a2, g):
    d = a1.astype(np.float64) - a2
    lab = g.ravel()
    cnt = np.bincount(lab)
    mu = np.bincount(lab, d.ravel()) / np.maximum(cnt, 1)
    tot = d.var()
    return dict(sup=float(np.abs(d).max()), p99=float(np.percentile(np.abs(d), 99)),
                share_region_offsets=float((mu[lab] - d.mean()).var() / tot) if tot > 0 else None)


def agreement(arm, q, lam, stems, splits):
    """Loss per image (relative 1e-3) and Split per split (within 0.005) between s 0.25 and s 1."""
    d1_, d2_ = run_dir(arm, q, lam, 0.25), run_dir(arm, q, lam, 1.0)
    per = {}
    for s in stems:
        m1, m2 = json.loads((d1_ / f"{s}.json").read_text()), json.loads((d2_ / f"{s}.json").read_text())
        rel = abs(m2["P_over_N"] - m1["P_over_N"]) / abs(m1["P_over_N"])
        per[s] = dict(loss_rel=rel, loss_ok=rel <= 1e-3, P_s025=m1["P_over_N"], P_s1=m2["P_over_N"], conv_s025=m1["converged"], conv_s1=m2["converged"],
                      **a_info(np.load(d1_ / f"{s}.npz")["a"], np.load(d2_ / f"{s}.npz")["a"], CM.loss_inputs(arm, s)["regions"]))
    sp_out = {}
    for sp, grader, ss in splits:
        v = {}
        for sv, dd in ((0.25, d1_), (1.0, d2_)):
            v[sv] = grader.grade({s: GR.pred_from_a(grader.log_I[s], np.load(dd / f"{s}.npz")["a"], n_of(arm, s)) for s in ss})["headline"]["split"]["value"]
        sp_out[sp] = dict(split_s025=v[0.25], split_s1=v[1.0], diff=abs(v[0.25] - v[1.0]), ok=abs(v[0.25] - v[1.0]) <= 0.005)
    ok = all(x["loss_ok"] for x in per.values()) and all(x["ok"] for x in sp_out.values())
    return dict(config=cfg_name(arm, q, lam), passes=ok, per_image=per, split=sp_out)


def cmd_agree(a):
    if str(CM.METRICS) not in sys.path:
        sys.path.insert(0, str(CM.METRICS))
    from core.api import Grader
    g3 = Grader("train", images=GATE, keep_log_I=True)
    f = OUT / "agree.json"
    A = json.loads(f.read_text()) if f.exists() else {}
    for d in sorted((RUNS / "s1").glob("*")):
        arm, q, lam = d.name.split("__")
        q, lam = float(q[1:]), float(lam[3:])
        if not all((d / f"{s}.json").exists() for s in GATE) or not all((run_dir(arm, q, lam) / f"{s}.json").exists() for s in GATE):
            continue
        r = agreement(arm, q, lam, GATE, [("gate3", g3, GATE)])
        A[r["config"]] = r
        print(r["config"], "PASS" if r["passes"] else "FAIL", {s: "%.1e" % v["loss_rel"] for s, v in r["per_image"].items()},
              "split Δ %.4f" % r["split"]["gate3"]["diff"], "a sup %.2f share_offsets %.2f" % (max(v["sup"] for v in r["per_image"].values()),
              np.mean([v["share_region_offsets"] for v in r["per_image"].values()])), flush=True)
    f.write_text(json.dumps(A, indent=1, default=float))
    fails = [k for k, v in A.items() if not v["passes"]]
    print("configs checked", len(A), "failing", len(fails), fails)


def cmd_pick_agree(a):
    F = json.loads((OUT / "final.json").read_text())
    p = F["pick"]
    r = agreement(p["arm"], p["q"], p["lam"], CM.stems("train") + CM.stems("val"),
                  [("train", G("train"), G("train").stems), ("val", G("val"), G("val").stems)])
    (OUT / "pick_agree.json").write_text(json.dumps(r, indent=1, default=float))
    bad = [s for s, v in r["per_image"].items() if not v["loss_ok"]]
    print(r["config"], "PASS" if r["passes"] else "FAIL", "loss-failing images", len(bad), bad[:10], r["split"])


# ---- final ----
def all_cfgs(arm1):
    return stage1_cfgs() + [(arm1, 0.5, lam) for lam in LAMS]


def tie_key(k, sp, grid):
    return (split_v(grid[k], sp), k[2], 0 if k[1] == 0.95 else 1, CM.ARMS.index(k[0]))


def convergence(cfgs):
    recs = [json.loads(f.read_text()) for k in cfgs for f in sorted(run_dir(*k).glob("*.json"))]
    it = np.array([r["it"] for r in recs])
    sec = np.array([r["seconds"] for r in recs])
    return dict(runs=len(recs), share_tol=float(np.mean([r["converged"] for r in recs])), it_median=float(np.median(it)), it_p90=float(np.percentile(it, 90)),
                seconds_mean=float(sec.mean()), seconds_total_h=float(sec.sum() / 3600), box_hits=int(sum(r["box_hit"] for r in recs)),
                max_objective_rel_diff=float(max(r["objective_rel_diff"] for r in recs)), c_violating_entries=int(sum(r["c_n_violating"] for r in recs)),
                per_config={cfg_name(*k): dict(share_tol=float(np.mean([json.loads(f.read_text())["converged"] for f in run_dir(*k).glob("*.json")])))
                            for k in cfgs})


def cmd_stage2_decision(a):
    """Amendment (registered before stage 2): run stage 2 only if, at the stage-1 arm (q 0.95), the lowest train Split
    or the lowest train R1 Split occurs at λ_m = 10 (ties: the smaller λ_m)."""
    S1 = json.loads((OUT / "stage1.json").read_text())
    arm1 = S1["stage1_arm"]
    st = region_status()
    rows = []
    for lam in LAMS:
        g = grade_config(arm1, 0.95, lam)
        rows.append(dict(lam=lam, train_split=split_v(g, "train"), train_R1_split=r1(g["train"]["rows"], G("train").stems, st)["split"]["value"]))
    lam_split = min(rows, key=lambda r: (r["train_split"], r["lam"]))["lam"]
    lam_r1 = min(rows, key=lambda r: (r["train_R1_split"], r["lam"]))["lam"]
    D = dict(stage1_arm=arm1, rows=rows, lam_split=lam_split, lam_R1=lam_r1, run_stage2=bool(lam_split == 10.0 or lam_r1 == 10.0))
    (OUT / "stage2_decision.json").write_text(json.dumps(D, indent=1, default=float))
    print(json.dumps(D, indent=1, default=float))


def cmd_final(a):
    S1 = json.loads((OUT / "stage1.json").read_text())
    arm1, lam1 = S1["stage1_arm"], S1["stage1_lam"]
    D = json.loads((OUT / "stage2_decision.json").read_text())
    run2 = D["run_stage2"]
    grid = {k: grade_config(*k) for k in (all_cfgs(arm1) if run2 else stage1_cfgs())}
    keys = list(grid)
    pick = min(keys, key=lambda k: tie_key(k, "train", grid))
    best_val = min(keys, key=lambda k: tie_key(k, "val", grid))
    vstems = G("val").stems
    refs = json.loads((CM.OUT / "phase7" / "refs.json").read_text())
    triv_val = G("val").grade({s: G("val").log_I[s] for s in vstems})
    triv_rows = compact(triv_val)
    gate_val = SG.paired_split_diff(grid[pick]["val"]["rows"], triv_rows, vstems)
    gate = dict(train_split=split_v(grid[pick], "train"), train_ci=grid[pick]["train"]["headline"]["split"]["ci"],
                train_ci_upper_below_050=ci_hi(grid[pick], "train") < 0.50, val_minus_trivial=gate_val, val_ci_below_0=gate_val["ci"][1] < 0)
    gate["passes"] = bool(gate["train_ci_upper_below_050"] and gate["val_ci_below_0"])
    conf = SG.paired_split_diff(grid[pick]["val"]["rows"], grid[best_val]["val"]["rows"], vstems)
    confirm = dict(pick=cfg_name(*pick), best_val=cfg_name(*best_val), diff=conf, passes=bool(pick == best_val or conf["ci"][0] <= 0))
    branch = "A" if gate["passes"] and confirm["passes"] else "B"
    classes, metal = GR.m_classes_and_metal(CM.OUT / "phase7" / "m_classes_metal.json")

    def sec(k):
        return {sp: GR.secondaries(grid[k][sp]["rows"], G(sp).stems, classes, metal, {s for s in G(sp).stems if CM.glossy(s)}) for sp in ("train", "val")}
    secondaries = {cfg_name(*pick): sec(pick)} | {cfg_name(arm, 0.95, lam1): sec((arm, 0.95, lam1)) for arm in CM.ARMS}
    wo = SG.weight_orders()

    def dec_order(lam, sp):
        return sorted(CM.ARMS, key=lambda arm: (split_v(grid[(arm, 0.95, lam)], sp), CM.ARMS.index(arm)))
    rank = {f"lam{lam:g}": {f"{k} vs {sp} Split": SG.kendall(v, dec_order(lam, sp)) for k, v in wo.items() for sp in ("train", "val")}
            | {f"order_{sp}": dec_order(lam, sp) for sp in ("train", "val")} for lam in LAMS}
    qcmp = "q deferred to the post-fix sweep" if not run2 else {f"lam{lam:g}": {sp: dict(q095=split_v(grid[(arm1, 0.95, lam)], sp), q05=split_v(grid[(arm1, 0.5, lam)], sp),
                                     diff=SG.paired_split_diff(grid[(arm1, 0.95, lam)][sp]["rows"], grid[(arm1, 0.5, lam)][sp]["rows"], G(sp).stems))
                            for sp in ("train", "val")} for lam in LAMS}
    vis = {}
    for k in [(arm, 0.95, lam1) for arm in CM.ARMS] + [pick]:
        nm = cfg_name(*k)
        vis[nm] = {}
        for s in SG.VISUAL:
            sp = CM.split_table()[s]["split"]
            vis[nm][s] = SG.render(nm, s, np.load(run_dir(*k) / f"{s}.npz")["a"], n_of(k[0], s), G(sp).log_I[s], OUT / "visual" / nm)
    every = {cfg_name(*k): dict(train_ci_upper_below_050=ci_hi(v, "train") < 0.50, train_ci=v["train"]["headline"]["split"]["ci"]) for k, v in grid.items()}
    F = dict(stage1=S1, stage2_decision=D, pick=dict(arm=pick[0], q=pick[1], lam=pick[2], name=cfg_name(*pick)), best_val=cfg_name(*best_val), gate=gate,
             confirmation=confirm, branch=branch, every_config_train_ci_upper_below_050=every,
             grid={cfg_name(*k): dict(arm=k[0], q=k[1], lam=k[2], **{sp: dict(headline=v[sp]["headline"], E_i=v[sp]["E_i"], E_m=v[sp]["E_m"])
                                                                   for sp in ("train", "val")}) for k, v in grid.items()},
             secondaries=secondaries, rank_agreement=rank, weight_orders=wo, q_comparison=qcmp, visual=vis, convergence=convergence(keys),
             refs={nm: {sp: refs[key][sp]["headline"] if nm != "colour_retinex" else refs[key]["rows"][sp]["headline"] for sp in ("train", "val")}
                   for nm, key in (("trivial", "trivial"), ("classic_retinex", "classic_retinex"), ("colour_retinex", "colour_retinex"))})
    (OUT / "final.json").write_text(json.dumps(F, indent=1, default=float))
    print(json.dumps(dict(pick=F["pick"], gate=gate, confirmation=confirm, branch=branch), indent=1, default=float))


# ---- region-error attribution ----
def _region_tools(arm, stem):
    from edge_pipeline.region_eval import end_label
    R = CM.read_bundle(arm, stem)["region"]
    s1, s2 = R["s1_units"], R["s2"]
    labs = np.unique(s2)
    rep = np.full(int(labs.max()) + 1, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(rep, s2.ravel(), s1.ravel().astype(np.int64))
    last = {}
    for row in R["merge_log"]:
        last[(int(min(row[1], row[2])), int(max(row[1], row[2])))] = int(row[4])
    keep = {(int(min(u, v)), int(max(u, v))) for u, v, _, _, k in R["rag"] if k == 1}
    return end_label, s1, s2, rep, last, keep


def _seg(r, H, W):
    T = np.hypot(r["bx"] - r["ax"], r["by"] - r["ay"])
    n = max(int(np.ceil(2 * T)) + 1, 2)
    t = np.linspace(0, 1, n)
    xs = np.clip(np.rint(r["ax"] + t * (r["bx"] - r["ax"])).astype(int), 0, W - 1)
    ys = np.clip(np.rint(r["ay"] + t * (r["by"] - r["ay"])).astype(int), 0, H - 1)
    return ys, xs


def classify(rows, arm):
    """Adds same_region and (i pairs, split) cause in {a, b, c, d} to each row."""
    if str(CM.EDGE) not in sys.path:
        sys.path.insert(0, str(CM.EDGE))
    by_img = {}
    for r in rows:
        by_img.setdefault(r["image"], []).append(r)
    for stem, rs in by_img.items():
        end_label, s1, s2, rep, last, keep = _region_tools(arm, stem)
        H, W = s2.shape
        for r in rs:
            A, B = end_label(s2, r["ay"], r["ax"], r["ar"]), end_label(s2, r["by"], r["bx"], r["br"])
            r["same_region"] = bool(A == B)
            r["cause"] = None
            if A == B or r["kind"] != "i":
                continue
            key = (int(min(rep[A], rep[B])), int(max(rep[A], rep[B])))
            out = last.get(key)
            if out is None:
                r["cause"] = "d"
            elif out == 2:
                r["cause"] = "c"
            elif out == 1:
                ys, xs = _seg(r, H, W)
                L, U = s2[ys, xs], s1[ys, xs]
                hit = False
                for k in range(len(L) - 1):
                    if {int(L[k]), int(L[k + 1])} == {A, B} and (int(min(U[k], U[k + 1])), int(max(U[k], U[k + 1]))) in keep:
                        hit = True
                        break
                r["cause"] = "a" if hit else "b"
            else:
                r["cause"] = "merged?"                     # a merge outcome for two different final regions: should not occur
    return rows


def attribution_of(rows, images, classes):
    key = lambda r: (r["image"], r["id"])
    sel = dict(ER_i_split=lambda r: r["kind"] == "i" and not r["same_region"], ER_i_unsplit=lambda r: r["kind"] == "i" and r["same_region"],
               ER_m_same=lambda r: r["kind"] == "m" and r["same_region"], ER_m_diff=lambda r: r["kind"] == "m" and not r["same_region"],
               ER_m_same_lightness=lambda r: r["kind"] == "m" and r["same_region"] and classes.get(key(r)) == "lightness",
               ER_m_same_chromatic=lambda r: r["kind"] == "m" and r["same_region"] and classes.get(key(r)) == "chromatic")
    for c in "abcd":
        sel[f"ER_i_split_cause_{c}"] = (lambda c: lambda r: r["kind"] == "i" and not r["same_region"] and r["cause"] == c)(c)
    out = {}
    for k, f in sel.items():
        e = GR.er(rows, images, f)
        out[k] = dict(value=e["value"], ci=e["ci"], n=e["n"], k=int(sum(r["fail"] for r in rows if r["eligible"] and f(r))))
    ns = sum(1 for r in rows if r["eligible"] and r["kind"] == "i" and not r["same_region"])
    out["split_cause_share"] = {c: sum(1 for r in rows if r["eligible"] and r["kind"] == "i" and r.get("cause") == c) / max(ns, 1) for c in "abcd"}
    out["unexpected_cause"] = sum(1 for r in rows if r.get("cause") == "merged?")
    return out


def cmd_attribution(a):
    F = json.loads((OUT / "final.json").read_text())
    p = F["pick"]
    lam1 = F["stage1"]["stage1_lam"]
    classes, _ = GR.m_classes_and_metal(CM.OUT / "phase7" / "m_classes_metal.json")
    targets = [("pick", p["arm"], p["q"], p["lam"])] + [(f"{arm} @ stage-1 λ", arm, 0.95, lam1) for arm in CM.ARMS]
    out = {}
    for nm, arm, q, lam in targets:
        g = grade_config(arm, q, lam)
        rows = classify([dict(r) for r in g["train"]["rows"] + g["val"]["rows"]], arm)
        images = CM.stems("train") + CM.stems("val")
        out[f"{nm}: {cfg_name(arm, q, lam)}"] = attribution_of(rows, images, classes)
        A = out[f"{nm}: {cfg_name(arm, q, lam)}"]
        print(nm, cfg_name(arm, q, lam), {k: (v["k"], v["n"], round(v["value"], 3)) for k, v in A.items() if isinstance(v, dict) and "k" in v},
              "shares", {c: round(v, 3) for c, v in A["split_cause_share"].items()}, flush=True)
    (OUT / "attribution.json").write_text(json.dumps(out, indent=1, default=float))


# ---- representability decomposition ----
def cmd_representability(a):
    import phase7c_diag as DG
    g = np.ones(3) / np.sqrt(3)
    per = []
    for sp in ("train", "val"):
        gr = G(sp)
        rows = DG.rows_full(gr.grade({s: n_of(CM.ARMS[0], s).astype(np.float64) for s in gr.stems}))
        for r in rows:
            if r["kind"] != "i" or not r["eligible"]:
                continue
            dI, nA, nB = r["dI"], r["PA_R"], r["PB_R"]
            if not (np.all(np.isfinite(dI)) and np.all(np.isfinite(nA)) and np.all(np.isfinite(nB))):
                continue
            n = DG.unit(DG.unit(nA) + DG.unit(nB))
            r1 = dI - (dI @ n) * n
            gp = g - (g @ n) * n
            gp = gp / np.linalg.norm(gp)
            grey = (dI @ gp) * gp
            r2 = r1 - grey
            st = CM.split_table()[r["image"]]
            per.append(dict(image=r["image"], id=r["id"], kind="i", eligible=True, tolE_wide=r["tolE_wide"], set=st["set"], glossy=bool(st.get("glossy_pool")),
                            r1=DG.cn(r1), r2=DG.cn(r2), grey=DG.cn(grey),
                            f1=DG.cn(r1) > GR.TAU, f2=DG.cn(r2) > GR.TAU, f1w=DG.cn(r1) > r["tolE_wide"], f2w=DG.cn(r2) > r["tolE_wide"], f0=False))
    groups = {"all": lambda p: True, "the 42": lambda p: p["set"] != "draw54", "the 38": lambda p: p["set"] == "draw54",
              "glossy": lambda p: p["glossy"], "non-glossy": lambda p: not p["glossy"]}
    out = {}
    for nm, f in groups.items():
        sub = [p for p in per if f(p)]
        imgs = sorted({p["image"] for p in sub})
        o = dict(n_pairs=len(sub), n_images=len(imgs))
        for key, lab in (("f1", "floor_a_n"), ("f2", "floor_a_n_grey"), ("f0", "floor_free_L"), ("f1w", "floor_a_n_widened"), ("f2w", "floor_a_n_grey_widened")):
            e = GR.er(sub, imgs, lambda r: True, key=key)
            o[lab] = dict(value=e["value"], ci=e["ci"], k=int(sum(p[key] for p in sub)), n=e["n"])
        un = [p for p in sub if p["f1"]]
        q = lambda x: dict(median=float(np.median(x)), p90=float(np.percentile(x, 90))) if len(x) else None
        o["unfixable_a_n"] = dict(n=len(un), grey_part=q([p["grey"] for p in un]), chroma_part=q([p["r2"] for p in un]),
                                  share_fixable_by_grey=float(np.mean([not p["f2"] for p in un])) if un else None)
        out[nm] = o
        print(nm, {k: (v["k"], v["n"], round(v["value"], 3), np.round(v["ci"], 3).tolist()) for k, v in o.items() if isinstance(v, dict) and "k" in v},
              "unfixable", o["unfixable_a_n"], flush=True)
    (OUT / "representability.json").write_text(json.dumps(dict(groups=out, per_pair=per), indent=1, default=float))



# ---- addendum (registered after the run; diagnostic only): R1, R2, R3 ----
def region_status():
    """{(image, id): same_region} for every pair, from the S2 map (identical across arms; checked)."""
    f = OUT / "region_status.json"
    if f.exists():
        return {tuple(k.split("|")): v for k, v in json.loads(f.read_text()).items()}
    for s in CM.stems("train") + CM.stems("val"):
        m = [CM.read_bundle(arm, s)["region"]["s2"] for arm in CM.ARMS]
        if not all(np.array_equal(m[0], x) for x in m[1:]):
            raise SystemExit(f"{s}: S2 maps differ across arms")
    rows = []
    for sp in ("train", "val"):
        rows += compact(G(sp).grade({s: G(sp).log_I[s] for s in G(sp).stems}))
    rows = classify(rows, CM.ARMS[0])
    st = {(r["image"], r["id"]): r["same_region"] for r in rows}
    f.write_text(json.dumps({f"{k[0]}|{k[1]}": v for k, v in st.items()}))
    return st


def ref_rows():
    """Per-pair rows of the reference predictions, re-graded (refs.json holds headlines only); headlines must match."""
    f = OUT / "ref_rows.json"
    if f.exists():
        return json.loads(f.read_text())
    if str(CM.METRICS) not in sys.path:
        sys.path.insert(0, str(CM.METRICS))
    from core.retinex import classic_retinex
    from training import retinex as RX
    refs = json.loads((CM.OUT / "phase7" / "refs.json").read_text())
    sel = refs["colour_retinex"]["selected"]
    out = {}
    for nm in ("trivial", "classic_retinex", "colour_retinex"):
        out[nm] = {}
        for sp in ("train", "val"):
            g = G(sp)
            f_ = {"trivial": lambda x: x, "classic_retinex": lambda x: classic_retinex(x, 0.005, "channel_norm"),
                  "colour_retinex": lambda x: RX.colour_retinex(x, sel["T_Y"], sel["T_rho"])}[nm]
            res = g.grade({s: f_(g.log_I[s]) for s in g.stems})
            want = (refs[nm][sp] if nm != "colour_retinex" else refs[nm]["rows"][sp])["headline"]["split"]["value"]
            got = GR.headline(res)["split"]["value"]
            if abs(got - want) > 1e-12:
                raise SystemExit(f"{nm} {sp}: re-graded Split {got} != refs.json {want}")
            out[nm][sp] = compact(res)
    f.write_text(json.dumps(out, default=float))
    return out


def r1(rows, images, st):
    for r in rows:
        r["same_region"] = st[(r["image"], r["id"])]
    sel = lambda r: (r["kind"] == "i" and r["same_region"]) or (r["kind"] == "m" and not r["same_region"])
    e_i = GR.er(rows, images, lambda r: r["kind"] == "i" and r["same_region"])
    e_m = GR.er(rows, images, lambda r: r["kind"] == "m" and not r["same_region"])
    return dict(split=GR.split_of(rows, images, sel), ER_i=e_i, ER_m=e_m)


def r2(rows, images, st):
    out = {}
    for nm, kind, bad in (("ER_i_split_minus_unsplit", "i", False), ("ER_m_merged_minus_unmerged", "m", True)):
        per = {}
        for r in rows:
            if r["eligible"] and r["kind"] == kind:
                same = st[(r["image"], r["id"])]
                x = per.get(r["image"], [0.0, 0.0, 0.0, 0.0])
                j = 0 if same == bad else 2                   # [error side k, n, other side k, n]
                x[j] += float(r["fail"])
                x[j + 1] += 1.0
                per[r["image"]] = x
        per = {k: tuple(v) for k, v in per.items()}
        v, ci = GR._boot(images, per, lambda s: (s[0] / s[1] - s[2] / s[3]) if s[1] and s[3] else float("nan"))
        tot = np.sum(list(per.values()), axis=0)
        out[nm] = dict(value=v, ci=ci, error_side=dict(k=int(tot[0]), n=int(tot[1])), other_side=dict(k=int(tot[2]), n=int(tot[3])))
    return out


def cmd_addendum(a):
    st = region_status()
    out = dict(configs={}, refs={})
    for f in sorted((OUT / "grades").glob("*.json")):
        g = json.loads(f.read_text())
        nm = f.stem
        out["configs"][nm] = dict(arm=g["arm"], q=g["q"], lam=g["lam"],
                                  **{sp: dict(R1=r1(g[sp]["rows"], G(sp).stems, st), R2=r2(g[sp]["rows"], G(sp).stems, st)) for sp in ("train", "val")})
        c = out["configs"][nm]
        print(nm, "R1 train %.4f %s val %.4f" % (c["train"]["R1"]["split"]["value"], np.round(c["train"]["R1"]["split"]["ci"], 4).tolist(),
              c["val"]["R1"]["split"]["value"]), "R2 train", {k: round(v["value"], 3) for k, v in c["train"]["R2"].items()}, flush=True)
    for nm, sps in ref_rows().items():
        out["refs"][nm] = {sp: dict(R1=r1(sps[sp], G(sp).stems, st), R2=r2(sps[sp], G(sp).stems, st)) for sp in ("train", "val")}
        print(nm, "R1 train %.4f val %.4f" % (out["refs"][nm]["train"]["R1"]["split"]["value"], out["refs"][nm]["val"]["R1"]["split"]["value"]), flush=True)
    r3 = {}
    S1 = json.loads((OUT / "stage1.json").read_text()) if (OUT / "stage1.json").exists() else {}
    for arm in CM.ARMS:
        for q in ((0.95, 0.5) if arm == S1.get("stage1_arm") else (0.95,)):
            cand = [c for c in out["configs"].values() if c["arm"] == arm and c["q"] == q]
            if cand:
                b = min(cand, key=lambda c: (c["train"]["R1"]["split"]["value"], c["lam"]))
                r3[f"{arm} q{q:g}"] = dict(lam=b["lam"], train_R1_split=b["train"]["R1"]["split"], val_R1_split=b["val"]["R1"]["split"])
    out["R3_provisional_lambda_reported_only"] = r3
    print("R3 (reported only, not a selection):", {k: v["lam"] for k, v in r3.items()})
    (OUT / "addendum.json").write_text(json.dumps(out, indent=1, default=float))

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["stage1", "stage2_decision", "agree", "final", "pick_agree", "attribution", "representability", "addendum"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"stage1": cmd_stage1, "stage2_decision": cmd_stage2_decision, "agree": cmd_agree, "final": cmd_final, "pick_agree": cmd_pick_agree, "attribution": cmd_attribution,
     "representability": cmd_representability, "addendum": cmd_addendum}[a.cmd](a)


if __name__ == "__main__":
    main()
