#!/usr/bin/env python3
"""Phase 7j Part D grading (grader env; METRICS.md "Phase 7j").

    taskset -c 0-3 training/grade.sh tools/phase7j_grade.py

Per configuration (nb, light, comb) on the 6 images: the Phase 7h scorecard and Split at τ .10/.15/.20/.30 (the grader with
tau_sweep), the Phase 7i classes for failing shadow pairs (class 5 = the sample dropped), the material relaxed × pass/fail
table, and the override on annotated coinciding (b) pairs. Positive signal: the best 6-image Split at τ 0.10 < 0.50.
Writes outputs/phase7j/six.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
from training import matinputs as MI  # noqa: E402
from training import strips as ST  # noqa: E402
from training import patches7j as P7J  # noqa: E402
import phase7d_grade as PG  # noqa: E402
import phase7f_grade as FG  # noqa: E402
import phase7h as H7  # noqa: E402

OUT = CM.OUT / "phase7j"
SIX = FG.SIX
RULES = ["nb", "light", "comb"]


def cn(v):
    return float(np.sqrt(np.mean(np.square(v))))


def classes(rule, R_all, res, edge):
    rows = []
    for s in SIX:
        b = MI.read(rule, s)
        H, W = b["w"].shape
        smp = np.load(OUT / "runs" / rule / f"{s}_samples.npz")
        used = smp["omega"] > 0
        th = MI.theta(s, b["w"].shape)
        inp = ST.inputs_from_bundle(b, {}, th)
        big = np.full(len(inp["contour_len"]), 10 ** 9)
        cy, cx, _, _, cid = P7J.points(inp["step_mask"], b["w"], inp["contour_map"], big, th)        # all contour lengths
        ctree = cKDTree(np.c_[cy, cx]) if len(cy) else None
        sidx = {(int(a), int(c)): i for i, (a, c) in enumerate(zip(smp["cy"], smp["cx"]))}
        m = ST.evidence(inp["pmat"])
        g = b["graph"]
        pm = g["p_mat"] >= 0.5
        pm_tree = cKDTree(np.c_[g["rr"][pm], g["cc"][pm]]) if pm.any() else None
        pm_cid = g["step_contour_id"][pm]
        R = R_all[s]
        Rf = np.concatenate([R.reshape(-1, 3), np.zeros((1, 3))], 0)
        for p in res["pairs"]:
            rec = p["rec"]
            j = p["J"][0.1] if 0.1 in p["J"] else p["J"]["0.1"]
            if rec["image"] != s or rec["kind"] != "i" or j["headline"] is None:
                continue
            lp = edge.get((s, rec["id"]))
            if lp is None:
                continue
            q = lp["q"]
            a_, b_ = np.array([q["a_row"], q["a_col"]]), np.array([q["b_row"], q["b_col"]])
            u = (b_ - a_) / max(np.linalg.norm(b_ - a_), 1e-9)
            e = a_ + lp["edge_pos"] * u
            er, ec = int(np.clip(round(e[0]), 0, H - 1)), int(np.clip(round(e[1]), 0, W - 1))
            o = dict(image=s, id=rec["id"], passed=bool(j["pass"]), E=float(rec["E"]))
            if b["w"][max(er - 1, 0):er + 2, max(ec - 1, 0):ec + 2].min() >= 1.0:
                o["cls"] = 1
            else:
                dd, k = ctree.query([er, ec]) if ctree is not None else (np.inf, None)
                if not np.isfinite(dd) or dd > 3.0:
                    o["cls"] = 2
                else:
                    y, x, c = int(cy[k]), int(cx[k]), int(cid[k])
                    i = sidx.get((y, x))
                    if inp["contour_len"][c] < P7J.MIN_CONTOUR:
                        o["cls"] = 3
                    elif i is None or smp["dropped"][i]:
                        o["cls"] = 5
                    elif smp["omega"][i] < 0.1:
                        o["cls"] = 4
                        mm = float(m[y, x])
                        if mm >= 0.5:
                            hits = pm_tree.query_ball_point([y, x], 2.0) if pm_tree is not None else []
                            o["sub"] = "material on the contour" if any(pm_cid[h] == c for h in hits) else "material near the contour"
                        else:
                            o["sub"] = "low relaxation strength"
                    else:
                        step = cn(Rf[smp["ip"][i]].mean(0) - Rf[smp["im"][i]].mean(0))
                        o["cls"] = 6 if step > 0.10 else 7
                        o["sample_step"] = step
                        o["override"] = bool(smp["override"][i])
            rows.append(o)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    G = H7.grader("train", SIX)
    lab = json.loads((CM.EDGE / "outputs" / "phase4b" / "labels.json").read_text())
    edge = {(im["stem"], f"t={p['t']}"): p for im in lab["images"] for p in im["v11"]}
    st = PG.region_status()
    from training import grade as GRm
    gr, metal = GRm.m_classes_and_metal(CM.OUT / "phase7" / "m_classes_metal.json")
    out = dict(configs={})
    triv = G.grade({s: G.log_I[s] for s in SIX})
    out["trivial"] = H7.scorecard(triv)
    for rule in RULES:
        if not all((OUT / "runs" / rule / f"{s}.json").exists() for s in SIX):
            print(rule, "incomplete; skipped", flush=True)
            continue
        X = {s: np.load(OUT / "runs" / rule / f"{s}.npz")["x"].astype(np.float64) for s in SIX}
        R_all = {s: G.log_I[s] - FG.Img(rule, s, G.log_I[s]).logL(X[s]) for s in SIX}
        res = G.grade(R_all)
        sc = H7.scorecard(res)
        cl = classes(rule, R_all, res, edge)
        fail = [r for r in cl if not r["passed"]]
        E2 = sum(r["E"] ** 2 for r in fail) or 1.0
        ctab = {}
        for c in range(1, 8):
            sub = [r for r in fail if r["cls"] == c]
            subs = {}
            for r in sub:
                subs[r.get("sub")] = subs.get(r.get("sub"), 0) + 1
            ctab[str(c)] = dict(n=len(sub), share_pairs=len(sub) / max(len(fail), 1), share_energy=sum(r["E"] ** 2 for r in sub) / E2, sub=subs)
        ev = FG.evaluate(rule, X, SIX, {"six": (FG.grader(SIX), SIX)}, st, gr, metal)["six"]
        # coinciding (b) pairs and the override
        bp = []
        for p in res["pairs"]:
            rec = p["rec"]
            j = p["J"][0.1] if 0.1 in p["J"] else p["J"]["0.1"]
            if rec["kind"] != "b" or rec["invalid"] or j["low_snr"]:
                continue
            s = rec["image"]
            lp = edge.get((s, rec["id"]))
            smp = np.load(OUT / "runs" / rule / f"{s}_samples.npz")
            used = smp["omega"] > 0
            o = dict(image=s, id=rec["id"], both_step=bool(j["both_step"]), applied=False, override=False)
            if lp is not None and used.any():
                q = lp["q"]
                a_, b_ = np.array([q["a_row"], q["a_col"]]), np.array([q["b_row"], q["b_col"]])
                u = (b_ - a_) / max(np.linalg.norm(b_ - a_), 1e-9)
                e = a_ + lp["edge_pos"] * u
                tr = cKDTree(np.c_[smp["cy"][used], smp["cx"][used]])
                dd, k = tr.query(e)
                if dd <= 3.0:
                    o["applied"] = True
                    o["override"] = bool(smp["override"][used][k])
            bp.append(o)
        bsum = dict(n=len(bp), continuity_applied=sum(o["applied"] for o in bp), via_override=sum(o["override"] for o in bp),
                    both_step_all=sum(o["both_step"] for o in bp), both_step_override=sum(o["both_step"] for o in bp if o["override"]),
                    both_step_no_override=sum(o["both_step"] for o in bp if not o["override"]))
        recs = [json.loads((OUT / "runs" / rule / f"{s}.json").read_text()) for s in SIX]
        out["configs"][rule] = dict(scorecard=sc, classes=ctab, n_fail_shadow=len(fail), material_table=ev["edge_label_vs_outcome"]["m"],
                                    failure_shapes_m=ev["failure_shapes_m"], strata=ev["strata"], coinciding=bsum,
                                    samples={k: sum(r["samples"][k] for r in recs) for k in ("total", "used", "dropped", "override")},
                                    tol_met=sum(r["converged"] for r in recs))
        b10 = sc["by_tau"]["0.1"]["split"]
        print(rule, "Split τ", {t: round(v["split"], 3) for t, v in sc["by_tau"].items()}, "| shadow R med %.3f | material L med %.3f" % (
            sc["shadow_R"]["median"], sc["material_L"]["median"]), "| classes", {k: (v["n"], round(v["share_energy"], 2)) for k, v in ctab.items()},
              "| coinciding", bsum, "| samples", out["configs"][rule]["samples"], flush=True)
    if out["configs"]:
        best = min(out["configs"], key=lambda k: out["configs"][k]["scorecard"]["by_tau"]["0.1"]["split"])
        out["best"] = best
        out["positive_signal"] = bool(out["configs"][best]["scorecard"]["by_tau"]["0.1"]["split"] < 0.50)
        print("best", best, out["configs"][best]["scorecard"]["by_tau"]["0.1"]["split"], "positive signal", out["positive_signal"])
    (OUT / "six.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
