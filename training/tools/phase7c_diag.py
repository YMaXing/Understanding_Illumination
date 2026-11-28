#!/usr/bin/env python3
"""Phase 7c diagnostics, grader side (grader env; METRICS.md "Phase 7c" and "Phase 7c, Part D"). No label is used for
any choice: these are reported measurements only.

    training/grade.sh tools/phase7c_diag.py ncand                    # build the Part C n candidates (cache)
    training/grade.sh tools/phase7c_diag.py a1 --gate SUBDIR --arm ARM --tag TAG
    training/grade.sh tools/phase7c_diag.py a2 [--n bundle img lp]   # A2 constant-a test, angles, spread; D2 ceilings

Writes outputs/phase7c/<a1_TAG | a2_KIND>.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import common as CM  # noqa: E402
from training import grade as GR  # noqa: E402
from training import ncand as NC  # noqa: E402

OUT = CM.OUT / "phase7c"
GATE_STEMS = ["acharya_mrudula_048", "acharya_mrudula_072", "acharya_mrudula_073"]
CONFIGS = [(0.95, 10.0), (0.95, 0.3), (0.5, 10.0)]
A0 = (-0.5, -1.0, -2.0)


def cn(v):
    return float(np.sqrt(np.mean(np.square(v))))


def unit(v):
    return v / np.linalg.norm(v)


def rows_full(res):
    """GR.pair_rows plus the per-pair vectors needed here."""
    rows = GR.pair_rows(res)
    for r, p in zip(rows, res["pairs"]):
        rec = p["rec"]
        r.update(dI=np.array(rec["dI"], float), PA_R=np.array(rec["PA_R"], float), PB_R=np.array(rec["PB_R"], float),
                 ax=rec["ax"], ay=rec["ay"], bx=rec["bx"], by=rec["by"])
    return rows


def d1(rows, images=None):
    """Median and mean E over eligible i and m pairs (pooled)."""
    out = {}
    for k in ("i", "m"):
        E = np.array([r["E"] for r in rows if r["eligible"] and r["kind"] == k and (images is None or r["image"] in images)
                      and r["E"] is not None and np.isfinite(r["E"])])
        out[f"E_{k}"] = dict(median=float(np.median(E)) if len(E) else None, mean=float(E.mean()) if len(E) else None, n=int(len(E)))
    return out


def per_image(rows, images):
    out = {}
    for s in images:
        d = {}
        for k in ("i", "m"):
            el = [r for r in rows if r["image"] == s and r["eligible"] and r["kind"] == k]
            d[f"ER_{k}"] = (sum(r["fail"] for r in el) / len(el)) if el else None
            d[f"n_{k}"] = len(el)
        d["split"] = (d["ER_i"] + d["ER_m"]) / 2 if d["ER_i"] is not None and d["ER_m"] is not None else None
        d.update(d1(rows, {s}))
        out[s] = d
    return out


def summary(res, rows, images):
    h = GR.headline(res)
    return dict(split=h["split"], ER_i=h["ER_i"], ER_m=h["ER_m"], **d1(rows), per_image=per_image(rows, images))


def cmd_ncand(_):
    man = {}
    for s in CM.stems("train") + CM.stems("val"):
        man[s] = NC.build(s)
        print(s, man[s]["img"], "lp min |raw| %.3f" % man[s]["lp_min_norm_before"], flush=True)
    (NC.CACHE / "manifest.json").write_text(json.dumps(man, indent=1))


def cmd_a1(a):
    if str(CM.METRICS) not in sys.path:
        sys.path.insert(0, str(CM.METRICS))
    from core.api import Grader
    G = Grader("train", images=GATE_STEMS, keep_log_I=True)
    n = {s: CM.read_bundle(a.arm, s)["isd"] for s in GATE_STEMS}
    res = G.grade({s: G.log_I[s] for s in GATE_STEMS})
    out = dict(gate=a.gate, arm=a.arm, stems=GATE_STEMS, trivial=summary(res, rows_full(res), GATE_STEMS), runs=[])
    for q, lam in CONFIGS:
        for lr in (0.01, 0.003):
            d = CM.OUT / a.gate / f"q{q}_lam{lam}_lr{lr}"
            amap = {s: np.load(d / f"{s}.npz")["a5000"] for s in GATE_STEMS}
            res = G.grade({s: GR.pred_from_a(G.log_I[s], amap[s], n[s]) for s in GATE_STEMS})
            rec = dict(q=q, lam=lam, lr=lr, **summary(res, rows_full(res), GATE_STEMS))
            out["runs"].append(rec)
            print(q, lam, lr, "split %.4f ER_i %.4f ER_m %.4f" % (rec["split"]["value"], rec["ER_i"]["value"], rec["ER_m"]["value"]),
                  {s: round(v["split"], 3) if v["split"] is not None else None for s, v in rec["per_image"].items()}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"a1_{a.tag}.json").write_text(json.dumps(out, indent=1, default=float))


def angle_deg(u, v):
    c = float(np.dot(unit(u), unit(v)))
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def qtl(x):
    x = np.asarray(x, float)
    return dict(n=int(len(x)), **({f"p{p}": float(np.percentile(x, p)) for p in (10, 50, 90, 99)} if len(x) else {}))


def cmd_a2(a):
    for kind in a.n:
        out = dict(n_kind=kind, a0=list(A0), splits={})
        d2_rows, spread = [], {}
        for split in ("train", "val"):
            G = GR.grader(split)
            stems = list(G.stems)
            N = {s: NC.n_map(kind, s).astype(np.float64) for s in stems}
            S = {}
            t0 = time.time()
            res = G.grade({s: G.log_I[s] for s in stems})
            S["trivial"] = dict(summary(res, rows_full(res), stems), seconds=time.time() - t0)
            for a0 in A0:
                res = G.grade({s: G.log_I[s] - a0 * N[s] for s in stems})
                S[f"a0={a0}"] = summary(res, rows_full(res), stems)
                print(kind, split, a0, "split %.4f ER_i %.4f ER_m %.4f" % (S[f"a0={a0}"]["split"]["value"], S[f"a0={a0}"]["ER_i"]["value"],
                                                                         S[f"a0={a0}"]["ER_m"]["value"]), S[f"a0={a0}"]["E_i"], S[f"a0={a0}"]["E_m"], flush=True)
            # the n map graded as a prediction: PA_R / PB_R are n's patch medians over the grader's own patch pixels
            nrows = rows_full(G.grade(N))
            ang = {"i": [], "m": [], "s_random": []}
            for r in nrows:
                if r["kind"] in ang and np.all(np.isfinite(r["PA_R"])) and np.all(np.isfinite(r["PB_R"])):
                    ang[r["kind"]].append(angle_deg(r["PA_R"], r["PB_R"]))
                if r["kind"] == "i":
                    d2_rows.append(r)
            S["end_angle_deg"] = {k: qtl(v) for k, v in ang.items()}
            for s in stems:
                v = N[s].reshape(-1, 3)
                m = unit(v.mean(0))
                th = np.degrees(np.arccos(np.clip(v @ m / np.linalg.norm(v, axis=1), -1, 1)))
                spread[s] = dict(median=float(np.median(th)), p95=float(np.percentile(th, 95)))
            out["splits"][split] = S
            del G
        out["spread_per_image"] = spread
        out["spread_over_images"] = dict(median=qtl([v["median"] for v in spread.values()]), p95=qtl([v["p95"] for v in spread.values()]))
        out["D2"] = d2(d2_rows)
        print(kind, "angles", {sp: out["splits"][sp]["end_angle_deg"] for sp in out["splits"]}, flush=True)
        print(kind, "spread", out["spread_over_images"], flush=True)
        print(kind, "D2", json.dumps({k: v for k, v in out["D2"].items() if k != "per_pair"}), flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"a2_{kind}.json").write_text(json.dumps(out, indent=1, default=float))


def d2(rows):
    """Representability ceiling on ER_i under a·n (METRICS.md Part D, D2)."""
    per = []
    for r in rows:
        if not (np.all(np.isfinite(r["PA_R"])) and np.all(np.isfinite(r["PB_R"])) and np.all(np.isfinite(r["dI"]))):
            continue
        dI, nA, nB = r["dI"], r["PA_R"], r["PB_R"]
        nh = unit(unit(nA) + unit(nB))
        rho1 = cn(dI - (dI @ nh) * nh)
        M = np.stack([nA, nB], 1)
        coef, *_ = np.linalg.lstsq(M, dI, rcond=None)
        rho2 = cn(dI - M @ coef)
        # the same fit with |a_A|, |a_B| ≤ 5 (a box on the coefficients; the 2-D span is near-degenerate when n_A ≈ n_B)
        best = rho1
        for aA in np.linspace(-5, 5, 201):
            aB = np.clip(float((dI + aA * nA) @ nB / (nB @ nB)), -5, 5)
            best = min(best, cn(dI - (aB * nB - aA * nA)))
        per.append(dict(image=r["image"], id=r["id"], eligible=r["eligible"], tolE_wide=r["tolE_wide"], rho_proj=rho1, rho_span=rho2,
                        span_coef_absmax=float(np.abs(coef).max()), rho_span_box5=best,
                        fail_span_box5_wide=bool(r["eligible"] and best > r["tolE_wide"]),
                        fail_proj_wide=bool(r["eligible"] and rho1 > r["tolE_wide"]), fail_proj_plain=bool(r["eligible"] and rho1 > GR.TAU),
                        fail_span_wide=bool(r["eligible"] and rho2 > r["tolE_wide"]), fail_free_L=False, kind="i"))
    images = sorted({p["image"] for p in per})
    out = dict(n_i_all=len(per), n_i_eligible=sum(p["eligible"] for p in per), images=len(images))
    for key in ("fail_proj_wide", "fail_proj_plain", "fail_span_wide", "fail_span_box5_wide", "fail_free_L"):
        e = GR.er(per, images, lambda r: True, key=key)
        k = sum(p[key] for p in per if p["eligible"])
        out[key] = dict(value=e["value"], ci=e["ci"], k=int(k), n=e["n"])
        for sp in ("train", "val"):
            sub = [p for p in per if CM.split_table()[p["image"]]["split"] == sp]
            if sub:
                out[key][sp] = sum(p[key] for p in sub if p["eligible"]) / max(1, sum(p["eligible"] for p in sub))
    el = [p for p in per if p["eligible"]]
    out["rho_proj_eligible"] = qtl([p["rho_proj"] for p in el])
    out["rho_span_eligible"] = qtl([p["rho_span"] for p in el])
    out["span_coef_absmax_eligible"] = qtl([p["span_coef_absmax"] for p in el])
    out["rho_span_box5_eligible"] = qtl([p["rho_span_box5"] for p in el])
    out["per_pair"] = per
    return out


def cmd_d2(a):
    """D2 only (grades the n map itself, one call per split): rewrites the D2 block of outputs/phase7c/a2_<kind>.json."""
    for kind in a.n:
        rows = []
        for split in ("train", "val"):
            G = GR.grader(split)
            rows += [r for r in rows_full(G.grade({s: NC.n_map(kind, s).astype(np.float64) for s in G.stems})) if r["kind"] == "i"]
            del G
        p = OUT / f"a2_{kind}.json"
        out = json.loads(p.read_text())
        out["D2"] = d2(rows)
        p.write_text(json.dumps(out, indent=1, default=float))
        print(kind, "D2", json.dumps({k: v for k, v in out["D2"].items() if k != "per_pair"}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ncand")
    p = sub.add_parser("a1")
    p.add_argument("--gate", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--tag", required=True)
    p = sub.add_parser("a2")
    p.add_argument("--n", nargs="+", default=list(NC.KINDS), choices=NC.KINDS)
    p = sub.add_parser("d2")
    p.add_argument("--n", nargs="+", default=list(NC.KINDS), choices=NC.KINDS)
    a = ap.parse_args()
    {"ncand": cmd_ncand, "a1": cmd_a1, "a2": cmd_a2, "d2": cmd_d2}[a.cmd](a)


if __name__ == "__main__":
    main()
