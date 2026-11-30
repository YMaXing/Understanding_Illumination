#!/usr/bin/env python3
"""Phase 7h diagnostics (grader env; METRICS.md "Phase 7h"). Existing outputs only; no solver run.

    taskset -c 0-3 training/grade.sh tools/phase7h.py

Grader("train", images = the 6) with the default config and thresholds.tau_sweep = [0.10, 0.15, 0.20, 0.30] (headline τ
0.10): every pass / fail / eligibility is the grader's own judge. Writes outputs/phase7h/phase7h.json.
"""

import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
import phase7f_grade as FG  # noqa: E402

OUT = CM.OUT / "phase7h"
SIX = FG.SIX
TAUS = [0.10, 0.15, 0.20, 0.30]
G3 = np.ones(3) / np.sqrt(3)


def cn(v):
    return float(np.sqrt(np.mean(np.square(v))))


def unit(v):
    return v / np.linalg.norm(v)


def J_at(p, t):
    J = p["J"]
    for k in (t, str(t), f"{t:.2f}", f"{t:.1f}"):
        if k in J:
            return J[k]
    return J[min(J, key=lambda k: abs(float(k) - t))]


def config():
    if str(CM.METRICS) not in sys.path:
        sys.path.insert(0, str(CM.METRICS))
    from core import config as K
    cfg = copy.deepcopy(K.load_config())
    cfg["thresholds"]["tau_sweep"] = list(TAUS)
    return cfg


def grader(split, images=None):
    if str(CM.METRICS) not in sys.path:
        sys.path.insert(0, str(CM.METRICS))
    from core.api import Grader
    return Grader(split, config=config(), images=images, keep_log_I=True)


def scorecard(res):
    out = {}
    for kind, nm in (("i", "shadow_R"), ("m", "material_L"), ("s_random", "leak_R"), ("d_R", "long_range_R")):
        E = [p["rec"]["E"] for p in res["pairs"] if p["rec"]["kind"] == kind and J_at(p, 0.10)["headline"] is not None
             and p["rec"]["E"] is not None and np.isfinite(p["rec"]["E"])]
        out[nm] = dict(median=float(np.median(E)) if E else None, mean=float(np.mean(E)) if E else None, n=len(E))
    out["by_tau"] = {}
    for t in TAUS:
        rate = {}
        for kind in ("i", "m"):
            el = [J_at(p, t) for p in res["pairs"] if p["rec"]["kind"] == kind and J_at(p, t)["headline"] is not None]
            rate[kind] = dict(n=len(el), pass_rate=(sum(bool(j["pass"]) for j in el) / len(el)) if el else None)
        sp = ((1 - rate["i"]["pass_rate"]) + (1 - rate["m"]["pass_rate"])) / 2 if rate["i"]["n"] and rate["m"]["n"] else None
        out["by_tau"][str(t)] = dict(shadow_pass=rate["i"], material_pass=rate["m"], split=sp)
    return out


def noise_floor(res):
    out = {}
    for t in TAUS:
        el = [(p["rec"], J_at(p, t)) for p in res["pairs"] if p["rec"]["kind"] == "s_random" and J_at(p, t)["headline"] is not None]
        n = len(el)
        out[str(t)] = dict(n=n, share_E_gt_tau=(sum(r["E"] > t for r, _ in el) / n) if n else None,
                           grader_fail_rate=(sum(not j["pass"] for _, j in el) / n) if n else None)
    return out


def runs():
    R = {"trivial": None}
    for d in sorted((CM.OUT / "phase7g" / "runs").glob("*")):
        if d.is_dir():
            R[f"7g {d.name}"] = (d.name.split("__")[0], d)
    for lam in (3, 10):
        R[f"old term λ_m {lam}"] = ("illum_only", CM.OUT / "phase7e" / "runs" / f"an_bg__lam{lam}__i")
    return R


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    G = grader("train", SIX)
    out = dict(taus=TAUS, configs={}, noise_floor={})
    preds = {}
    for name, v in runs().items():
        if v is None:
            P = {s: G.log_I[s] for s in SIX}
        else:
            rule, d = v
            P = {s: G.log_I[s] - FG.Img(rule, s, G.log_I[s]).logL(np.load(d / f"{s}.npz")["x"].astype(np.float64)) for s in SIX}
        preds[name] = P
        res = G.grade(P)
        out["configs"][name] = scorecard(res)
        if name == "trivial":
            out["noise_floor"]["six"] = noise_floor(res)
        c = out["configs"][name]
        print(name, "| shadow R med %.3f mean %.3f | material L med %.3f mean %.3f | leak %.3f lr %.3f | Split by τ %s" % (
            c["shadow_R"]["median"], c["shadow_R"]["mean"], c["material_L"]["median"], c["material_L"]["mean"], c["leak_R"]["median"],
            c["long_range_R"]["median"], {t: round(v["split"], 3) for t, v in c["by_tau"].items()}), flush=True)
    # noise floor on all 80 (trivial)
    for sp in ("train", "val"):
        g = grader(sp)
        out["noise_floor"][sp] = noise_floor(g.grade({s: g.log_I[s] for s in g.stems}))
        del g
    print("noise floor", json.dumps(out["noise_floor"]), flush=True)
    # anatomy, best region-clipped configuration
    six = json.loads((CM.OUT / "phase7g" / "six.json").read_text())
    best = min((k for k in six["configs"] if k.endswith("__clip")), key=lambda k: six["configs"][k]["headline"]["split"]["value"])
    out["anatomy_config"] = best
    rule = best.split("__")[0]
    res = G.grade(preds[f"7g {best}"])
    res_n = G.grade({s: FG.Img(rule, s, G.log_I[s]).n for s in SIX})
    nmed = {(p["rec"]["image"], p["rec"]["id"]): (np.array(p["rec"]["PA_R"]), np.array(p["rec"]["PB_R"])) for p in res_n["pairs"]}
    lab = json.loads((CM.EDGE / "outputs" / "phase4b" / "labels.json").read_text())
    edge = {(im["stem"], f"t={p['t']}"): p for im in lab["images"] for p in im["v11"]}
    rows = []
    for p in res["pairs"]:
        rec, j = p["rec"], J_at(p, 0.10)
        if rec["kind"] != "i" or j["headline"] is None or j["pass"]:
            continue
        s = rec["image"]
        R = preds[f"7g {best}"][s]
        H, W = R.shape[:2]
        lp = edge.get((s, rec["id"]))
        if lp is None:
            continue
        q = lp["q"]
        a, b = np.array([q["a_row"], q["a_col"]]), np.array([q["b_row"], q["b_col"]])
        u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        e = a + lp["edge_pos"] * u

        def pmed(c):
            r, cc = int(round(c[0])), int(round(c[1]))
            P_ = R[max(r - 2, 0):min(r + 3, H), max(cc - 2, 0):min(cc + 3, W)].reshape(-1, 3)
            return np.median(P_, 0)
        mA, mB = pmed(e - 4 * u), pmed(e + 4 * u)
        PA, PB = np.array(rec["PA_R"]), np.array(rec["PB_R"])
        bvec = mB - mA
        cvec = (PB - mB) - (PA - mA)
        dI = np.array(rec["dI"])
        nA, nB = nmed[(s, rec["id"])]
        nh = unit(unit(nA) + unit(nB))
        gp = unit(G3 - (G3 @ nh) * nh)
        r2 = dI - (dI @ nh) * nh - (dI @ gp) * gp
        fE = not (np.isfinite(rec["E"]) and rec["E"] <= j["tolE_wide"])
        fH = rec["H"] is not None and np.isfinite(rec["H"]) and j["tolH_wide"] is not None and rec["H"] > j["tolH_wide"]
        rows.append(dict(image=s, id=rec["id"], E=rec["E"], tolE=j["tolE_wide"], a=cn(r2), b=cn(bvec), c=cn(cvec),
                         sum_check=float(np.abs(bvec + cvec - (PB - PA)).max()), fail_mag=bool(fE), fail_prof=bool(fH),
                         b2=float(np.sum(bvec ** 2)), c2=float(np.sum(cvec ** 2))))
    n = len(rows)
    tb, tc = sum(r["b2"] for r in rows), sum(r["c2"] for r in rows)
    med = lambda k: float(np.median([r[k] for r in rows])) if rows else None
    out["anatomy"] = dict(n_failing=n, energy_share_b=tb / (tb + tc) if n else None, energy_share_c=tc / (tb + tc) if n else None,
                          share_pairs_b_gt_c=sum(r["b"] > r["c"] for r in rows) / n if n else None,
                          median=dict(E=med("E"), a=med("a"), b=med("b"), c=med("c")),
                          share_a_alone_exceeds_tol=sum(r["a"] > r["tolE"] for r in rows) / n if n else None,
                          share_b_exceeds_tol=sum(r["b"] > r["tolE"] for r in rows) / n if n else None,
                          share_c_exceeds_tol=sum(r["c"] > r["tolE"] for r in rows) / n if n else None,
                          test=dict(magnitude_only=sum(r["fail_mag"] and not r["fail_prof"] for r in rows) / n if n else None,
                                    profile_only=sum(r["fail_prof"] and not r["fail_mag"] for r in rows) / n if n else None,
                                    both=sum(r["fail_mag"] and r["fail_prof"] for r in rows) / n if n else None),
                          max_sum_check=max((r["sum_check"] for r in rows), default=None), per_pair=rows)
    print("anatomy", best, json.dumps({k: v for k, v in out["anatomy"].items() if k != "per_pair"}), flush=True)
    (OUT / "phase7h.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
