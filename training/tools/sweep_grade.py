#!/usr/bin/env python3
"""Phase 7b sweep grading, selection, confirmation and report (grader env; METRICS.md "Phase 7" and "Phase 7b").

    training/grade.sh tools/sweep_grade.py stage1     # grade the 18 stage-1 configs; pick the stage-1 arm
    training/grade.sh tools/sweep_grade.py final      # grade stage 2; final pick, confirmation, report, maps

Predictions: ℓI (the grader's loader) − a·n (bundle isd). Every config is graded with Grader("train") and Grader("val")
(never test); headline and compact per-pair rows are cached in outputs/phase7b/grades/<config>.json.
  stage-1 arm  the lowest train Split among the 18 q 0.95 configs (ties: smaller λ_m)
  final pick   the lowest train Split over all 24 (ties: smaller λ_m, then q 0.95)
  confirmation the paired image-bootstrap (val, 2000, default_rng(0)) 95% CI of Split(pick) − Split(best val config)
               includes 0 or lies below it
  report       full grid; secondaries at the pick and per arm at the stage-1 λ_m; trivial / Retinex rows; rank agreement
               (Kendall τ over the 3 arms; weight-level order from edge_pipeline/outputs/phase7/ab.json, merged and
               contour, the 42 and the 38; decomposition order by train and val Split) at the stage-1 λ_m and per λ_m;
               q comparison per λ_m with paired CIs; visual-set maps (raw a, L, R); convergence statistics and timing.
Writes outputs/phase7b/stage1.json, final.json, report.md, visual/.
"""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import common as CM  # noqa: E402
from training import grade as GR  # noqa: E402

OUT = CM.OUT / "phase7b"
LAMS = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
VISUAL = ["visaria_keval_037", "amir_adnan_071", "acharya_mrudula_073", "gade_surabhi_008", "visaria_keval_094", "taiwei_cui_097",
          "visaria_keval_036"]
_G, _N = {}, {}


def cfg_name(arm, q, lam):
    return f"{arm}__q{q}__lam{lam}"


def G(split):
    if split not in _G:
        _G[split] = GR.grader(split)
    return _G[split]


def n_of(arm, stem):
    if (arm, stem) not in _N:
        _N[(arm, stem)] = CM.read_bundle(arm, stem)["isd"]
    return _N[(arm, stem)]


def grade_config(arm, q, lam):
    f = OUT / "grades" / f"{cfg_name(arm, q, lam)}.json"
    if f.exists():
        return json.loads(f.read_text())
    d = OUT / "sweep" / cfg_name(arm, q, lam)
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
        rows = [{k: x[k] for k in ("image", "id", "kind", "eligible", "fail", "dr_fail", "E")} for x in GR.pair_rows(r)]
        res[sp] = dict(headline=GR.headline(r), rows=rows, warnings=r.get("warnings"))
    out = dict(arm=arm, q=q, lam=lam, **res)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, default=float))
    return out


def split_v(g, sp):
    return g[sp]["headline"]["split"]["value"]


def paired_split_diff(rA, rB, images, seed=0, B=2000):
    """Split(A) − Split(B) on the same eligible pairs, paired image bootstrap."""
    def per(rows):
        P = {s: [0.0, 0.0, 0.0, 0.0] for s in images}
        for r in rows:
            if r["eligible"] and r["kind"] in ("i", "m"):
                j = 0 if r["kind"] == "i" else 2
                P[r["image"]][j] += float(r["fail"])
                P[r["image"]][j + 1] += 1.0
        return np.array([P[s] for s in images])
    A, Bm = per(rA), per(rB)
    if not np.array_equal(A[:, [1, 3]], Bm[:, [1, 3]]):
        raise SystemExit("eligible pairs differ between configs")
    sp = lambda X: (X[..., 0] / X[..., 1] + X[..., 2] / X[..., 3]) / 2
    idx = np.random.default_rng(seed).integers(0, len(images), (B, len(images)))
    v = float(sp(A.sum(0)) - sp(Bm.sum(0)))
    bs = sp(A[idx].sum(1)) - sp(Bm[idx].sum(1))
    return dict(value=v, ci=np.percentile(bs, [2.5, 97.5]).tolist())


def kendall(order_a, order_b):
    """Kendall τ between two rankings (lists of arms, best first)."""
    ra, rb = {x: i for i, x in enumerate(order_a)}, {x: i for i, x in enumerate(order_b)}
    pairs = list(combinations(order_a, 2))
    s = sum(np.sign(ra[x] - ra[y]) * np.sign(rb[x] - rb[y]) for x, y in pairs)
    return float(s / len(pairs))


def weight_orders():
    """Arm order (best first) by weight-level D(0.25) (pass/fail, weighted) from the Phase 7 three-arm A/B."""
    S = json.loads((CM.EDGE / "outputs" / "phase7" / "ab.json").read_text())["summary"]
    out = {}
    for nm in ("the 42", "the 38"):
        for rule in ("merged", "contour"):
            wins = {a: 0 for a in CM.ARMS}
            for cmp_, C in S[nm]["comparisons"].items():
                A, B = cmp_.split(" − ")
                d = C[rule]["delta"]["D_pf_0.25"]["w"]["value"]
                wins[A if d > 0 else B] += 1
            out[f"{nm} {rule}"] = sorted(CM.ARMS, key=lambda a: -wins[a])
    return out


def cmd_stage1(a):
    rows = []
    for arm in CM.ARMS:
        for lam in LAMS:
            g = grade_config(arm, 0.95, lam)
            rows.append(dict(arm=arm, lam=lam, train_split=split_v(g, "train"), val_split=split_v(g, "val")))
            print(arm, lam, "train", rows[-1]["train_split"], "val", rows[-1]["val_split"], flush=True)
    best = min(rows, key=lambda r: (r["train_split"], r["lam"]))
    (OUT / "stage1.json").write_text(json.dumps(dict(rows=rows, stage1_arm=best["arm"], stage1_lam=best["lam"]), indent=1))
    print("stage-1 arm", best["arm"], "at λ_m", best["lam"])


def render(cfg, stem, a_map, n, lI, outdir):
    import cv2
    outdir.mkdir(parents=True, exist_ok=True)
    tone = lambda x: (np.clip(x / max(np.percentile(x, 99.5), 1e-12), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    L = np.exp(a_map[..., None] * n)
    R = np.exp(lI - a_map[..., None] * n)
    cv2.imwrite(str(outdir / f"{stem}_L.png"), cv2.cvtColor(tone(L), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(outdir / f"{stem}_R.png"), cv2.cvtColor(tone(R), cv2.COLOR_RGB2BGR))
    lo, hi = float(a_map.min()), float(a_map.max())
    an = ((a_map - lo) / max(hi - lo, 1e-12) * 255).astype(np.uint8)
    cv2.imwrite(str(outdir / f"{stem}_a.png"), cv2.applyColorMap(an, cv2.COLORMAP_VIRIDIS))
    return dict(a_min=lo, a_max=hi, a_median=float(np.median(a_map)))


def cmd_final(a):
    S1 = json.loads((OUT / "stage1.json").read_text())
    arm1, lam1 = S1["stage1_arm"], S1["stage1_lam"]
    grid = {}
    for arm in CM.ARMS:
        for lam in LAMS:
            grid[(arm, 0.95, lam)] = grade_config(arm, 0.95, lam)
    for lam in LAMS:
        grid[(arm1, 0.5, lam)] = grade_config(arm1, 0.5, lam)
    keys = list(grid)
    pick = min(keys, key=lambda k: (split_v(grid[k], "train"), k[2], 0 if k[1] == 0.95 else 1))
    best_val = min(keys, key=lambda k: (split_v(grid[k], "val"), k[2], 0 if k[1] == 0.95 else 1))
    vstems = G("val").stems
    conf = paired_split_diff(grid[pick]["val"]["rows"], grid[best_val]["val"]["rows"], vstems)
    confirm = dict(pick=cfg_name(*pick), best_val=cfg_name(*best_val), diff=conf, passes=(pick == best_val) or conf["ci"][0] <= 0)
    classes, metal = GR.m_classes_and_metal(CM.OUT / "phase7" / "m_classes_metal.json")
    def sec(k):
        out = {}
        for sp in ("train", "val"):
            g = G(sp)
            out[sp] = GR.secondaries(grid[k][sp]["rows"], g.stems, classes, metal, {s for s in g.stems if CM.glossy(s)})
        return out
    secondaries = {cfg_name(*pick): sec(pick)} | {cfg_name(arm, 0.95, lam1): sec((arm, 0.95, lam1)) for arm in CM.ARMS}
    wo = weight_orders()
    def dec_order(lam, sp):
        return sorted(CM.ARMS, key=lambda arm: (split_v(grid[(arm, 0.95, lam)], sp), CM.ARMS.index(arm)))
    rank = {f"lam{lam}": {f"{k} vs {sp} Split": kendall(v, dec_order(lam, sp)) for k, v in wo.items() for sp in ("train", "val")}
            | {f"order_{sp}": dec_order(lam, sp) for sp in ("train", "val")} for lam in LAMS}
    qcmp = {}
    for lam in LAMS:
        qcmp[f"lam{lam}"] = {sp: dict(q095=split_v(grid[(arm1, 0.95, lam)], sp), q05=split_v(grid[(arm1, 0.5, lam)], sp),
                                      diff=paired_split_diff(grid[(arm1, 0.95, lam)][sp]["rows"], grid[(arm1, 0.5, lam)][sp]["rows"], G(sp).stems))
                             for sp in ("train", "val")}
    refs = json.loads((CM.OUT / "phase7" / "refs.json").read_text())
    vis = {}
    for k in [(arm, 0.95, lam1) for arm in CM.ARMS] + [pick]:
        nm = cfg_name(*k)
        vis[nm] = {}
        for s in VISUAL:
            sp = CM.split_table()[s]["split"]
            am = np.load(OUT / "sweep" / nm / f"{s}.npz")["a"]
            vis[nm][s] = render(nm, s, am, n_of(k[0], s), G(sp).log_I[s], OUT / "visual" / nm)
    conv = {}
    for st in (1, 2):
        f = OUT / f"sweep_stage{st}.json"
        if f.exists():
            conv[f"stage{st}"] = json.loads(f.read_text())["summary"]
    F = dict(stage1=S1, pick=dict(arm=pick[0], q=pick[1], lam=pick[2], name=cfg_name(*pick)), confirmation=confirm,
             grid={cfg_name(*k): dict(arm=k[0], q=k[1], lam=k[2], train=v["train"]["headline"], val=v["val"]["headline"]) for k, v in grid.items()},
             secondaries=secondaries, rank_agreement=rank, weight_orders=wo, q_comparison=qcmp, visual=vis, convergence=conv,
             refs={nm: {sp: refs[key][sp]["headline"] if nm != "colour_retinex" else refs[key]["rows"][sp]["headline"] for sp in ("train", "val")}
                   for nm, key in (("trivial", "trivial"), ("classic_retinex", "classic_retinex"), ("colour_retinex", "colour_retinex"))})
    (OUT / "final.json").write_text(json.dumps(F, indent=1, default=float))
    print(json.dumps(dict(pick=F["pick"], confirmation=confirm), indent=1, default=float))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["stage1", "final"])
    a = ap.parse_args()
    {"stage1": cmd_stage1, "final": cmd_final}[a.cmd](a)


if __name__ == "__main__":
    main()
