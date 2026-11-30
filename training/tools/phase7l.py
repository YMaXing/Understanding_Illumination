#!/usr/bin/env python3
"""Phase 7l grading (grader env; METRICS.md "Phase 7l"). Train + val only; Grader is never constructed with test=True.

    taskset -c 0-3 training/grade.sh tools/phase7l.py noise                   # Part A: τ* from the trivial row's s_random pairs
    taskset -c 0-3 training/grade.sh tools/phase7l.py oldterm --tau T         # Part B: the 18 Phase 7d stage-1 configs at τ*
    taskset -c 0-3 training/grade.sh tools/phase7l.py model --tau T --name N --runs DIR --arm ARM [--groups]
                                                                              # Parts C/D: one solver run directory, all 80

Values at τ ≠ 0.10 come from the grader's per-pair judge at τ (τ added to thresholds.tau_sweep; thresholds.tau stays 0.10)
and its own aggregation (core.aggregate.headline / bootstrap, B and seed from the config), over the pairs the grader
aggregates (not used_in_loss). Writes outputs/phase7l/.
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
from training import grade as GR  # noqa: E402
from training import matinputs as MI  # noqa: E402
import phase7d_grade as PG  # noqa: E402
import sweep_grade as SG  # noqa: E402

OUT = CM.OUT / "phase7l"
GRID = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
G3 = np.ones(3) / np.sqrt(3)


def _metrics():
    if str(CM.METRICS) not in sys.path:
        sys.path.insert(0, str(CM.METRICS))
    from core import aggregate as AG
    from core import config as K
    from core.api import Grader
    return AG, K, Grader


def grader(split, taus, images=None):
    if split not in ("train", "val"):
        raise CM.SplitRefused(split)
    AG, K, Grader = _metrics()
    cfg = copy.deepcopy(K.load_config())
    if cfg["thresholds"]["tau"] != 0.10:
        raise SystemExit("expected thresholds.tau 0.10")
    cfg["thresholds"]["tau_sweep"] = sorted(set(float(t) for t in taus))
    g = Grader(split, config=cfg, images=images, keep_log_I=True)
    for s in g.stems:
        CM.assert_allowed(s)
    return g


def J(p, t):
    for k in p["J"]:
        if abs(float(k) - t) < 1e-9:
            return p["J"][k]
    raise KeyError(t)


def agg_rows(res, t):
    """Rows as core.aggregate expects them, the τ key normalised to the float t, used_in_loss pairs left out."""
    return [dict(rec=p["rec"], J={t: J(p, t)}) for p in res["pairs"] if not p["rec"]["used_in_loss"]]


def at_tau(res, t, cfg):
    AG, _, _ = _metrics()
    rows = agg_rows(res, t)
    h = AG.headline(rows, t)
    A = cfg["aggregate"]
    ci = AG.bootstrap(rows, t, set(res["images"]), A["bootstrap_n"], A["bootstrap_seed"])["ci"]
    out = dict(split=dict(value=h["split"], ci=[ci["split"]["lo"], ci["split"]["hi"]]),
               leak=dict(value=h["leak"], ci=[ci["leak"]["lo"], ci["leak"]["hi"]]),
               long_range=dict(value=h["long_range"], ci=[ci["long_range"]["lo"], ci["long_range"]["hi"]]))
    for k in ("i", "m", "s_random", "d_R"):
        out[f"ER_{k}"] = dict(value=h["ER"][k]["rate"], k=h["ER"][k].get("k"), n=h["ER"][k].get("n"), ci=[ci[k]["lo"], ci[k]["hi"]])
    return out


def continuous(res):
    out = {}
    for kind, nm in (("i", "shadow_R"), ("m", "material_L"), ("s_random", "leak_R"), ("d_R", "long_range_R")):
        E = [p["rec"]["E"] for p in res["pairs"] if not p["rec"]["used_in_loss"] and p["rec"]["kind"] == kind
             and not J(p, 0.10)["exclusions"] and p["rec"]["E"] is not None and np.isfinite(p["rec"]["E"])]
        out[nm] = dict(median=float(np.median(E)) if E else None, mean=float(np.mean(E)) if E else None, n=len(E))
    return out


def pair_rows(res, t):
    """Rows for sweep_grade.paired_split_diff and training/grade.secondaries at τ t."""
    rows = []
    for p in res["pairs"]:
        rec = p["rec"]
        if rec["used_in_loss"]:
            continue
        j = J(p, t)
        el = not j["exclusions"]
        rows.append(dict(image=rec["image"], id=rec["id"], kind=rec["kind"], eligible=el, fail=bool(el and not j["pass_wide"]),
                         E=rec.get("E"), tolE_wide=j.get("tolE_wide"),
                         dr_fail=bool(el and rec["kind"] == "i" and not (rec.get("E") is not None and np.isfinite(rec["E"]) and rec["E"] <= j["tolE_wide"]))))
    return rows


def glossy(res, taus):
    """Split per τ on the glossy-pool images and the others (the grader's glossy_pool field; headline values, no CIs)."""
    AG, _, _ = _metrics()
    out = {}
    for nm, want in (("glossy", True), ("non_glossy", False)):
        sub = [p for p in res["pairs"] if bool(p["rec"].get("glossy_pool")) == want]
        imgs = sorted({p["rec"]["image"] for p in sub})
        out[nm] = dict(images=len(imgs), **{f"{t:.2f}": (AG.headline(agg_rows(dict(pairs=sub), t), t)["split"] if sub else None) for t in taus})
    return out


def summarise(res, taus, cfg):
    return dict(by_tau={f"{t:.2f}": at_tau(res, t, cfg) for t in taus}, continuous=continuous(res),
                n_used_in_loss=sum(p["rec"]["used_in_loss"] for p in res["pairs"]), glossy=glossy(res, taus))


# ---------------------------------------------------------------- Part A
def cmd_noise(a):
    OUT.mkdir(parents=True, exist_ok=True)
    per = {}
    for sp in ("train", "val"):
        g = grader(sp, GRID)
        res = g.grade({s: g.log_I[s] for s in g.stems})
        per[sp] = [(p["rec"], {t: J(p, t) for t in GRID}) for p in res["pairs"]
                   if p["rec"]["kind"] == "s_random" and not p["rec"]["used_in_loss"]]
        del g
    out = dict(grid=GRID, rule="tau* = smallest grid tau with pass share >= 0.90 (pairs eligible at tau)", by_tau={})
    fixed = None
    for t in GRID:
        row = {}
        for nm, recs in (("all", per["train"] + per["val"]), ("train", per["train"]), ("val", per["val"])):
            el = [(r, j[t]) for r, j in recs if not j[t]["exclusions"]]
            n = len(el)
            ps = sum(bool(j["pass_wide"]) for _, j in el)
            mag = sum(bool(r["E"] is not None and np.isfinite(r["E"]) and r["E"] <= j["tolE_wide"]) for r, j in el)
            prof = sum(bool(r["H"] is None or j["tolH_wide"] is None or (np.isfinite(r["H"]) and r["H"] <= j["tolH_wide"])) for r, j in el)
            row[nm] = dict(n=n, pass_share=ps / n if n else None, magnitude_pass_share=mag / n if n else None,
                           profile_pass_share=prof / n if n else None)
        recs = per["train"] + per["val"]
        el10 = [(r, j) for r, j in recs if not j[0.10]["exclusions"]]
        row["all_fixed_pop_0.10"] = dict(n=len(el10), pass_share=sum(bool(j[t]["pass_wide"]) for _, j in el10) / len(el10))
        row["n_pairs_total"] = len(recs)
        out["by_tau"][f"{t:.2f}"] = row
        print(f"tau {t:.2f}", json.dumps(row), flush=True)

    def first(q):
        for t in GRID:
            if out["by_tau"][f"{t:.2f}"]["all"]["pass_share"] >= q:
                return t
        return None
    out["tau85"], out["tau_star"], out["tau95"] = first(0.85), first(0.90), first(0.95)
    (OUT / "noise.json").write_text(json.dumps(out, indent=1, default=float))
    print("tau85", out["tau85"], "tau*", out["tau_star"], "tau95", out["tau95"])


# ---------------------------------------------------------------- Part B
def grade_preds(make, tau, cfg_cache):
    """make(split, grader) -> {stem: log R}. Returns {split: (res, summary)}."""
    out = {}
    for sp in ("train", "val"):
        if sp not in cfg_cache:
            cfg_cache[sp] = grader(sp, [0.10, tau])
        g = cfg_cache[sp]
        res = g.grade(make(sp, g))
        out[sp] = (res, summarise(res, [0.10, tau], g.cfg))
    return out


def save_rows(name, graded, tau):
    d = OUT / "grades"
    d.mkdir(parents=True, exist_ok=True)
    rec = {sp: dict(summary=s, rows_010=pair_rows(r, 0.10), rows_tau=pair_rows(r, tau)) for sp, (r, s) in graded.items()}
    (d / f"{name}.json").write_text(json.dumps(dict(name=name, tau=tau, **rec), default=float))
    return rec


def load_rows(name):
    return json.loads((OUT / "grades" / f"{name}.json").read_text())


def val_confirm(name, tau):
    A, T = load_rows(name), load_rows("trivial")
    imgs = sorted({r["image"] for r in T["val"]["rows_tau"]})
    return SG.paired_split_diff(A["val"]["rows_tau"], T["val"]["rows_tau"], imgs, seed=0, B=2000)


def tkey(t):
    return f"{t:.2f}"


def cmd_oldterm(a):
    tau = a.tau
    OUT.mkdir(parents=True, exist_ok=True)
    cache = {}
    if not (OUT / "grades" / "trivial.json").exists():
        save_rows("trivial", grade_preds(lambda sp, g: {s: g.log_I[s] for s in g.stems}, tau, cache), tau)
    rows = []
    for arm, q, lam in PG.stage1_cfgs():
        name = PG.cfg_name(arm, q, lam)
        if not (OUT / "grades" / f"{name}.json").exists():
            d = PG.run_dir(arm, q, lam)

            def make(sp, g, d=d, arm=arm):
                P = {}
                for s in g.stems:
                    meta = json.loads((d / f"{s}.json").read_text())
                    if meta["config_hash"] != CM.read_bundle(arm, s)["meta"]["provenance"]["config_hash"]:
                        raise SystemExit(f"{s}: config hash differs between the sweep run and the bundle")
                    P[s] = GR.pred_from_a(g.log_I[s], np.load(d / f"{s}.npz")["a"], PG.n_of(arm, s))
                return P
            save_rows(name, grade_preds(make, tau, cache), tau)
        R = load_rows(name)
        old = json.loads((PG.OUT / "grades" / f"{name}.json").read_text())
        eq = {sp: abs(R[sp]["summary"]["by_tau"]["0.10"]["split"]["value"] - old[sp]["headline"]["split"]["value"]) for sp in ("train", "val")}
        rows.append(dict(name=name, arm=arm, lam=lam, train=R["train"]["summary"], val=R["val"]["summary"], check_010_absdiff=eq))
        print(name, "train τ0.10 %.4f τ* %.4f | val τ0.10 %.4f τ* %.4f | check %s" % (
            R["train"]["summary"]["by_tau"]["0.10"]["split"]["value"], R["train"]["summary"]["by_tau"][tkey(tau)]["split"]["value"],
            R["val"]["summary"]["by_tau"]["0.10"]["split"]["value"], R["val"]["summary"]["by_tau"][tkey(tau)]["split"]["value"], eq), flush=True)
    check_ok = all(max(r["check_010_absdiff"].values()) <= 1e-12 for r in rows)
    T = load_rows("trivial")
    out = dict(tau_star=tau, trivial=dict(train=T["train"]["summary"], val=T["val"]["summary"]), configs=rows, check_010_equal=check_ok)
    if check_ok:
        best = min(rows, key=lambda r: (r["train"]["by_tau"][tkey(tau)]["split"]["value"], r["lam"], CM.ARMS.index(r["arm"])))
        conf = val_confirm(best["name"], tau)
        out |= dict(chosen=best["name"], chosen_arm=best["arm"], chosen_lam=best["lam"], val_diff_vs_trivial=conf,
                    confirmed=bool(conf["ci"][1] < 0))
        print("chosen", best["name"], "val Split(chosen) − Split(trivial) at τ*", conf, "confirmed", out["confirmed"])
    else:
        print("τ 0.10 check FAILED: re-graded Splits differ from Phase 7d")
    (OUT / "oldterm.json").write_text(json.dumps(out, indent=1, default=float))


# ---------------------------------------------------------------- Parts C / D
def cmd_model(a):
    """Grade one solver-run directory (x = coefficients: a, or a and b) on all 80, at 0.10 and τ*; val confirmation."""
    tau = a.tau
    d = Path(a.runs)
    cache = {}

    def xfile(s):
        if a.snap is None:
            return d / f"{s}.npz"
        f = d / "snaps" / f"{s}_it{a.snap}.npz"
        if f.exists():
            return f
        if json.loads((d / f"{s}.json").read_text())["it"] < a.snap:     # stopped at the tolerance before this snapshot
            return d / f"{s}.npz"
        raise SystemExit(f"{s}: no snapshot at {a.snap}")

    def make(sp, g):
        P = {}
        for s in g.stems:
            x = np.load(xfile(s))["x"].astype(np.float64)
            n = PG.n_of(a.arm, s) if a.rule is None else MI.read(a.rule, s)["n"]
            L = x[0][..., None] * n
            if x.shape[0] == 2:
                L = L + x[1][..., None] * G3
            P[s] = g.log_I[s] - L
        return P
    if a.six:                                                    # Part F: the train grader on the 6 Phase 7e images only
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import phase7f_grade as FG
        cache["train"] = grader("train", [0.10, tau], images=FG.SIX)
        r = cache["train"].grade(make("train", cache["train"]))
        out = dict(name=a.name, runs=str(d), snap=a.snap, six=summarise(r, [0.10, tau], cache["train"].cfg))
        (OUT / f"six_{a.name}.json").write_text(json.dumps(out, indent=1, default=float))
        b = out["six"]["by_tau"]
        print(a.name, "six τ0.10 %.4f τ* %.4f | ER_i %.3f / %.3f ER_m %.3f / %.3f | shadow R median %.3f" % (
            b["0.10"]["split"]["value"], b[tkey(tau)]["split"]["value"], b["0.10"]["ER_i"]["value"], b[tkey(tau)]["ER_i"]["value"],
            b["0.10"]["ER_m"]["value"], b[tkey(tau)]["ER_m"]["value"], out["six"]["continuous"]["shadow_R"]["median"]))
        return
    save_rows(a.name, grade_preds(make, tau, cache), tau)
    R = load_rows(a.name)
    conf = val_confirm(a.name, tau)
    out = dict(name=a.name, runs=str(d), train=R["train"]["summary"], val=R["val"]["summary"], val_diff_vs_trivial=conf,
               confirmed=bool(conf["ci"][1] < 0))
    (OUT / f"model_{a.name}.json").write_text(json.dumps(out, indent=1, default=float))
    print(a.name, "train τ0.10 %.4f τ* %.4f | val τ0.10 %.4f τ* %.4f | val diff vs trivial %s" % (
        R["train"]["summary"]["by_tau"]["0.10"]["split"]["value"], R["train"]["summary"]["by_tau"][tkey(tau)]["split"]["value"],
        R["val"]["summary"]["by_tau"]["0.10"]["split"]["value"], R["val"]["summary"]["by_tau"][tkey(tau)]["split"]["value"], conf))


def cmd_compare(a):
    """Addendum: what A changes relative to B (D2 vs D1): Split (paired CI), Leak and Long-range (points), τ 0.10 and τ*."""
    A, B = load_rows(a.a), load_rows(a.b)
    out = dict(a=a.a, b=a.b, tau_star=a.tau)
    for sp in ("train", "val"):
        imgs = sorted({r["image"] for r in B[sp]["rows_tau"]})
        o = {}
        for t, key in ((0.10, "rows_010"), (a.tau, "rows_tau")):
            sa, sb = A[sp]["summary"]["by_tau"][tkey(t)], B[sp]["summary"]["by_tau"][tkey(t)]
            o[tkey(t)] = dict(split_diff=SG.paired_split_diff(A[sp][key], B[sp][key], imgs, seed=0, B=2000),
                              leak_diff=sa["leak"]["value"] - sb["leak"]["value"], long_range_diff=sa["long_range"]["value"] - sb["long_range"]["value"],
                              ER_i_diff=sa["ER_i"]["value"] - sb["ER_i"]["value"], ER_m_diff=sa["ER_m"]["value"] - sb["ER_m"]["value"])
        out[sp] = o
        print(sp, json.dumps(o, default=float))
    (OUT / f"compare_{a.a}_vs_{a.b}.json").write_text(json.dumps(out, indent=1, default=float))


def partG_runs():
    """(name, run directory, matinputs rule) in the registered listing order; None = trivial."""
    R = []
    for m in ("an", "an_bg"):
        for lam in ("0.3", "3", "10"):
            for v in ("i", "ii", "iii"):
                d = CM.OUT / "phase7e" / "runs" / f"{m}__lam{lam}__{v}"
                if d.is_dir():
                    R.append((f"7e {d.name}", d, "illum_only"))
    for rule in ("illum_only", "fpr0.05", "fpr0.1"):
        for lc in ("1", "3", "10"):
            for la, e in (("0", "0"), ("0.1", "0.3"), ("0.1", "0.5"), ("1", "0.3"), ("1", "0.5")):
                d = CM.OUT / "phase7f" / "runs" / f"{rule}__lc{lc}__la{la}__e{e}"
                R.append((f"7f {d.name}", d, rule))
    for rule in ("Va", "Vb", "Va16", "Vb16"):
        for mode in ("clip", "trunc"):
            d = CM.OUT / "phase7g" / "runs" / f"{rule}__D32__{mode}"
            R.append((f"7g {d.name}", d, rule))
    R.append(("trivial", None, None))
    R.append(("flattening reference", OUT / "runs" / "C_an_bg__illum_only__lam1", "illum_only"))
    return R


def cmd_partG(a):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import phase7f_grade as FG
    tau = a.tau
    g = grader("train", [0.10, tau], images=FG.SIX)
    runs = partG_runs()
    if sum(1 for r in runs if r[0].startswith("7e")) != 14 or sum(1 for r in runs if r[0].startswith("7f")) != 45 or sum(1 for r in runs if r[0].startswith("7g")) != 8:
        raise SystemExit("Part G: the registered run counts (14, 45, 8) do not match the saved directories")
    rows = []
    for k, (name, d, rule) in enumerate(runs):
        if d is None:
            P = {s: g.log_I[s] for s in g.stems}
        else:
            P = {}
            for s in g.stems:
                x = np.load(d / f"{s}.npz")["x"].astype(np.float64)
                n = MI.read(rule, s)["n"].astype(np.float64)
                L = x[0][..., None] * n
                if x.shape[0] == 2:
                    L = L + x[1][..., None] * G3
                P[s] = g.log_I[s] - L
        S = summarise(g.grade(P), [0.10, tau], g.cfg)
        rows.append(dict(order=k, name=name, runs=None if d is None else str(d), **S))
        b = S["by_tau"]
        print(name, "τ0.10 %.4f τ* %.4f" % (b["0.10"]["split"]["value"], b[tkey(tau)]["split"]["value"]), flush=True)
    rank = sorted(rows, key=lambda r: (r["by_tau"][tkey(tau)]["split"]["value"], r["by_tau"]["0.10"]["split"]["value"], r["order"]))
    out = dict(tau_star=tau, images=FG.SIX, ranking=[r["name"] for r in rank], rows=rows)
    (OUT / "partG.json").write_text(json.dumps(out, indent=1, default=float))
    print("RANK")
    for i, r in enumerate(rank):
        b = r["by_tau"]
        print(i + 1, r["name"], "τ* %.4f τ0.10 %.4f | ER_i %.3f / %.3f ER_m %.3f / %.3f | shadow R med %.3f material L med %.3f leak med %.3f" % (
            b[tkey(tau)]["split"]["value"], b["0.10"]["split"]["value"], b["0.10"]["ER_i"]["value"], b[tkey(tau)]["ER_i"]["value"],
            b["0.10"]["ER_m"]["value"], b[tkey(tau)]["ER_m"]["value"], r["continuous"]["shadow_R"]["median"], r["continuous"]["material_L"]["median"],
            r["continuous"]["leak_R"]["median"]))


def cmd_unetwatch(a):
    """Part E: grade each checkpoint's val predictions as the trainer writes them (val grader, τ 0.10 and τ*); the
    prediction files are removed once graded. Writes outputs/phase7l/unet/<label>/val_grades.json."""
    import time as _t
    d = OUT / "unet" / a.label
    g = grader("val", [0.10, a.tau])
    n = {s: PG.n_of("illum_only_regions_v1", s).astype(np.float64) for s in g.stems}
    out = {}
    for step in range(1000, 20001, 1000):
        vd = d / f"val_{step}"
        while not (vd / "DONE").exists():
            _t.sleep(15)
        P = {}
        for s in g.stems:
            x = np.load(vd / f"{s}.npz")["x"].astype(np.float64)
            P[s] = g.log_I[s] - (x[0][..., None] * n[s] + x[1][..., None] * G3)
        S = summarise(g.grade(P), [0.10, a.tau], g.cfg)
        out[str(step)] = dict(summary=S, val_loss=json.loads((vd / "DONE").read_text())["val_loss"])
        (d / "val_grades.json").write_text(json.dumps(out, indent=1, default=float))
        for s in g.stems:
            (vd / f"{s}.npz").unlink()
        b = S["by_tau"]
        print(f"step {step} val Split τ0.10 {b['0.10']['split']['value']:.4f} τ* {b[tkey(a.tau)]['split']['value']:.4f}", flush=True)
    best = min(out, key=lambda k: (out[k]["summary"]["by_tau"][tkey(a.tau)]["split"]["value"], int(k)))
    (d / "selection.json").write_text(json.dumps(dict(selected_step=int(best), rule="lowest val Split at tau*, ties to the earlier step",
                                                       val_split_tau_star={k: v["summary"]["by_tau"][tkey(a.tau)]["split"]["value"] for k, v in out.items()}), indent=1))
    print("selected step", best, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("unetwatch")
    p.add_argument("--tau", type=float, required=True)
    p.add_argument("--label", required=True)
    p = sub.add_parser("partG")
    p.add_argument("--tau", type=float, required=True)
    p = sub.add_parser("compare")
    p.add_argument("--tau", type=float, required=True)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    sub.add_parser("noise")
    p = sub.add_parser("oldterm")
    p.add_argument("--tau", type=float, required=True)
    p = sub.add_parser("model")
    p.add_argument("--tau", type=float, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--runs", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--rule", default=None, help="matinputs rule whose bundle isd is n (D1, D2: Vb)")
    p.add_argument("--snap", type=int, default=None, help="grade the snapshot at this iteration (runs/snaps/<stem>_it<N>.npz)")
    p.add_argument("--six", action="store_true", help="Part F: the train grader on the 6 Phase 7e images only")
    a = ap.parse_args()
    dict(noise=cmd_noise, oldterm=cmd_oldterm, model=cmd_model, compare=cmd_compare, partG=cmd_partG, unetwatch=cmd_unetwatch)[a.cmd](a)


if __name__ == "__main__":
    main()
