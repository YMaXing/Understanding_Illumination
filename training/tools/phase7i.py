#!/usr/bin/env python3
"""Phase 7i (grader env; METRICS.md "Phase 7i"): why continuity does not act at failing shadow edges. Diagnostic only.

    taskset -c 0-3 training/grade.sh tools/phase7i.py

Best region-clipped Phase 7g configuration (Vb__D32__clip). Sample points rebuilt with training/training/strips.py and
checked against the saved records. Writes outputs/phase7i/phase7i.json.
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
import phase7f_grade as FG  # noqa: E402

OUT = CM.OUT / "phase7i"
SIX = FG.SIX
RULE, CFG = "Vb", "Vb__D32__clip"
SIDE = CM.EDGE / "outputs" / "phase7g" / "sigma" / "illum_only_regions_v1_scorerelax_fpr0.1_adaptive"
T5 = 1.3204
SCORE_TAG = "score_lightness@1.0.0-phase8f:lightness_edge"


def cn(v):
    return float(np.sqrt(np.mean(np.square(v))))


def J10(p):
    J = p["J"]
    return J[0.1] if 0.1 in J else J["0.1"] if "0.1" in J else J[min(J, key=lambda k: abs(float(k) - 0.1))]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if str(CM.METRICS) not in sys.path:
        sys.path.insert(0, str(CM.METRICS))
    from core.api import Grader
    G = Grader("train", images=SIX, keep_log_I=True)
    run = CM.OUT / "phase7g" / "runs" / CFG
    lab = json.loads((CM.EDGE / "outputs" / "phase4b" / "labels.json").read_text())
    edge = {(im["stem"], f"t={p['t']}"): p for im in lab["images"] for p in im["v11"]}
    recs, check = [], {}
    Rall = {}
    for s in SIX:
        x = np.load(run / f"{s}.npz")["x"].astype(np.float64)
        Rall[s] = G.log_I[s] - FG.Img(RULE, s, G.log_I[s]).logL(x)
    res_all = G.grade(Rall)
    for s in SIX:
        b = MI.read(RULE, s)
        R = Rall[s]
        H, W = R.shape[:2]
        cutoff = {int(k): float(v) + 2.0 for k, v in json.loads((SIDE / f"{s}.json").read_text())["r"].items()}
        th = MI.theta(s, b["w"].shape)
        inp = ST.inputs_from_bundle(b, cutoff, th)
        smp = ST.samples(inp, 32, "clip", extrapolate=True)
        z = np.load(run / f"{s}_samples.npz")
        check[s] = bool(np.array_equal(z["cy"], smp["cy"]) and np.array_equal(z["kind"], smp["kind"]) and np.allclose(z["omega"], smp["omega"]))
        # candidate points on all contour lengths
        cand = ST.base_points(inp["step_mask"], b["w"], inp["contour_map"], np.full(len(inp["contour_len"]), 10 ** 9), th)
        ctree = cKDTree(np.c_[cand["cy"], cand["cx"]]) if len(cand["cy"]) else None
        sidx = {(int(a), int(c)): i for i, (a, c) in enumerate(zip(smp["cy"], smp["cx"]))}
        m = ST.evidence(inp["pmat"])
        g = b["graph"]
        prov = json.loads(str(g["meta"]))["prov_table"]
        score_idx = prov.index(SCORE_TAG) if SCORE_TAG in prov else -1
        st_nodes = np.c_[g["rr"][g["src_step"]], g["cc"][g["src_step"]]]
        st_tree = cKDTree(st_nodes) if len(st_nodes) else None
        pm = g["p_mat"] >= 0.5
        pm_tree = cKDTree(np.c_[g["rr"][pm], g["cc"][pm]]) if pm.any() else None
        pm_score = (g["prov_p_mat"][pm] == score_idx)
        pm_cid = g["step_contour_id"][pm]
        flagged = {int(r["contour_id"]) - 1: float(r["info"]["score"]) for r in json.loads((MI.RULES[RULE] / f"{s}.json").read_text())["resolver_log"]
                   if r["module"] == "score_lightness"}
        Rf = np.concatenate([R.reshape(-1, 3), np.zeros((1, 3))], 0)
        for p in res_all["pairs"]:
            rec, j = p["rec"], J10(p)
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
            out = dict(image=s, id=rec["id"], passed=bool(j["pass"]), E=float(rec["E"]), tol=float(j["tolE_wide"]))
            wmin = float(b["w"][max(er - 1, 0):er + 2, max(ec - 1, 0):ec + 2].min())
            cls, sub, contour = None, None, None
            if wmin >= 1.0:
                cls = 1
                near_st = st_tree.query_ball_point([er, ec], 3.0) if st_tree is not None else []
                if not near_st:
                    sub = "no step response"
                else:
                    sub = "other"
                    if pm_tree is not None:
                        hits = set()
                        for k in near_st:
                            hits.update(pm_tree.query_ball_point(st_nodes[k], 2.0))
                        if any(pm_score[h] for h in hits):
                            sub = "score rule"
                        elif hits:
                            sub = "material evidence"
            else:
                d, k = ctree.query([er, ec]) if ctree is not None else (np.inf, None)
                if not np.isfinite(d) or d > 3.0:
                    cls = 2
                else:
                    cy, cx, contour = int(cand["cy"][k]), int(cand["cx"][k]), int(cand["contour"][k])
                    if inp["contour_len"][contour] < ST.MIN_CONTOUR:
                        cls = 3
                    else:
                        r_ = float(np.clip((1 - b["w"][cy, cx]) / 0.95, 0, 1))
                        mm = float(m[cy, cx])
                        i = sidx.get((cy, cx))
                        if r_ * (1 - mm) < 0.1:
                            cls = 4
                            if mm >= 0.5:
                                hits = pm_tree.query_ball_point([cy, cx], 2.0) if pm_tree is not None else []
                                sub = "material evidence, on the contour" if any(pm_cid[h] == contour for h in hits) else "material evidence, near the contour"
                            else:
                                sub = "low relaxation strength"
                        elif i is None:
                            cls, sub = 5, "not sampled"
                        elif smp["kind"][i] == "fallback":
                            cls = 5
                            both = smp["n_plus"][i] >= ST.MIN_PIX and smp["n_minus"][i] >= ST.MIN_PIX
                            sub = ("start regions differ" if both else "strip blocked") + (", patch applied" if smp["omega"][i] > 0 else ", no patch")
                        elif smp["omega"][i] < 0.1:
                            cls, sub = 5, "short strips"
                        else:
                            step = cn(smp["wp"][i] @ Rf[smp["ip"][i]] - smp["wm"][i] @ Rf[smp["im"][i]])
                            out["sample_step"] = step
                            cls = 6 if step > 0.10 else 7
            out.update(cls=cls, sub=sub, contour=contour)
            if contour is not None:
                long_ = inp["contour_len"][contour] >= ST.MIN_CONTOUR
                sc = flagged.get(contour)
                out["shadow_like_5pct"] = None if not long_ else (sc is None or sc < T5)
            recs.append(out)
    names = {1: "unrelaxed", 2: "no sample point", 3: "short contour", 4: "low weight", 5: "strips blocked / fallback", 6: "too weak", 7: "offset / satisfied"}

    def table(rs):
        n = max(len(rs), 1)
        E2 = sum(r["E"] ** 2 for r in rs) or 1.0
        T = {}
        for c in range(1, 8):
            sub = [r for r in rs if r["cls"] == c]
            subs = {}
            for r in sub:
                subs[r["sub"]] = subs.get(r["sub"], 0) + 1
            sl = [r["shadow_like_5pct"] for r in sub if "shadow_like_5pct" in r]
            T[f"{c} {names[c]}"] = dict(n=len(sub), share_pairs=len(sub) / n, share_energy=sum(r["E"] ** 2 for r in sub) / E2, sub_reasons=subs,
                                        shadow_like_5pct=dict(yes=sum(v is True for v in sl), no=sum(v is False for v in sl), not_scored=sum(v is None for v in sl)))
        return dict(n=len(rs), classes=T)
    fail = [r for r in recs if not r["passed"]]
    pas = [r for r in recs if r["passed"]]
    O = dict(config=CFG, samples_rebuilt_equal=check, failing=table(fail), passing=table(pas), per_pair=recs)
    (OUT / "phase7i.json").write_text(json.dumps(O, indent=1, default=float))
    print("rebuild check", check)
    for nm, T in (("FAILING", O["failing"]), ("PASSING", O["passing"])):
        print(nm, T["n"])
        for k, v in T["classes"].items():
            print("  %-28s n %3d  pairs %.3f  energy %.3f  %s  shadow-like %s" % (k, v["n"], v["share_pairs"], v["share_energy"], v["sub_reasons"], v["shadow_like_5pct"]))


if __name__ == "__main__":
    main()
