#!/usr/bin/env python3
"""Image-recalibrated ISD and texture continuity (METRICS.md "Image-recalibrated ISD and texture continuity").
log_chromaticity env:

    illumination_edge/run.sh isd_texture_run.py emp [--workers 16]   # item 1, label-free: isd_emp.json (opens no labels)
    illumination_edge/run.sh isd_texture_run.py run [--workers 16]   # items 2-8 (labelled)
    illumination_edge/run.sh isd_texture_run.py tables
"""

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr

import common as C
import signed_lightness_run as SLR
import sobel_base_run as SBR

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from edges import isd_recal as IR   # noqa: E402
from edges import sobel_base as SB  # noqa: E402
from edges import texture as TX     # noqa: E402

OUT = C.OUT / "isd_texture"
SLP = C.OUT / "signed_lightness" / "pairs.jsonl"
G = np.ones(3) / np.sqrt(3)
PROFILE = ("log_r", "beta", "log_q", "abs_log_q")
MODELS = {"colour": ("log_theta", "log_dperp"), "recal": ("log_theta_emp", "log_dperp_emp"),
          "colour+texture": ("log_theta", "log_dperp", "T_E", "T_O"),
          "recal+texture+profile": ("log_theta_emp", "log_dperp_emp", "T_E", "T_O") + PROFILE,
          "local recal": ("log_theta_loc", "log_dperp_loc")}
THR = (0.0, 0.01, 0.02, 0.03, 0.05)


def load(stem):
    c7 = SB.read_cache(SBR.CACHE, stem, 7)[0]
    img = SB.load_rgb(SBR.img_path(stem))
    nmap = SB.load_isd(SBR.isd_path(stem), img.shape).astype(np.float64)
    nmap /= np.linalg.norm(nmap, axis=-1, keepdims=True)
    return c7, img, nmap


# ================================================================ item 1 (label-free)
def emp_one(job):
    cv2.setNumThreads(1)
    setname, stem = job
    c7, img, nmap = load(stem)
    d, w, rows, cols = IR.candidates(c7["v"], nmap)
    n_med = IR.unit(np.median(nmap.reshape(-1, 3), axis=0))
    m, it, ok = IR.mean_shift(d, w, n_med)
    a_med, a_emp = IR.angle_deg(n_med, G), IR.angle_deg(m, G)
    moved = IR.angle_deg(m, n_med)
    modes, cy, cx, info = IR.local_modes(d, w, rows, cols, nmap.shape[:2], m)
    return dict(stem=stem, set=setname, n_med=n_med.tolist(), n_emp=m.tolist(), iterations=it, converged_ok=ok, n_cand=int(len(d)),
                angle_emp_med=moved, alpha_med=a_med, alpha_emp=a_emp, rel_density=IR.relative_density(d, w, m),
                flag_moved=moved > 5, flag_grey=(a_med - a_emp) > a_med / 2, tile_modes=modes.tolist(), cy=cy.tolist(), cx=cx.tolist(),
                tiles=info, n_tiles_own=sum(t["own"] for t in info),
                max_tile_angle=max(IR.angle_deg(mm, m) for mm in modes.reshape(-1, 3)))


def emp(workers):
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = {r["stem"]: r for r in ex.map(emp_one, SBR.jobs())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "isd_emp.json").write_text(json.dumps(recs, indent=1))
    a = np.array([r["angle_emp_med"] for r in recs.values()])
    print(f"n_emp: moved median {np.median(a):.2f} deg, max {a.max():.2f}; flags moved {sum(r['flag_moved'] for r in recs.values())}, "
          f"toward grey {sum(r['flag_grey'] for r in recs.values())}; no-support {sum(not r['converged_ok'] for r in recs.values())}")


# ================================================================ labelled
def run_one(job):
    cv2.setNumThreads(1)
    stem, rows, E = job
    c7, img, nmap = load(stem)
    b = TX.brightness(SB.log_image(img))
    gw = np.load(SBR.S6 / "inputs" / "geom" / f"{stem}.npz")["w"].astype(np.float32)
    n_emp = np.array(E["n_emp"])
    modes, cy, cx = np.array(E["tile_modes"]), np.array(E["cy"]), np.array(E["cx"])
    out = []
    iv, inm, iloc, iw = [], [], [], []
    for r in rows:
        y, x = r["at"]
        v = c7["v"][y, x].astype(np.float64)
        nloc = IR.local_at(modes, cy, cx, [y], [x])[0]
        th_e, dp_e = IR.theta_dperp(v, n_emp)
        th_l, dp_l = IR.theta_dperp(v, nloc)
        tx = TX.features(b, y, x, float(c7["e_angle"][y, x]))
        o = dict(image=stem, id=r["id"], theta_emp=float(th_e), dperp_emp=float(dp_e), theta_loc=float(th_l), dperp_loc=float(dp_l),
                 geom_w=float(gw[y, x]), **tx)
        out.append(o)
        if r["type"] == "i":
            s = np.sign(v @ nmap[y, x]) or 1.0
            vm = float(np.linalg.norm(v))
            iv.append(s * v)
            iw.append(vm)
            inm.append(vm * nmap[y, x])
            iloc.append(vm * nloc)
    val = None
    if iv:
        ni = IR.unit(np.sum(iv, 0))
        val = dict(n_i=len(iv), ang_med=IR.angle_deg(E["n_med"], ni), ang_map_at_i=IR.angle_deg(np.sum(inm, 0), ni),
                   ang_emp=IR.angle_deg(n_emp, ni), ang_local=IR.angle_deg(np.sum(iloc, 0), ni), alpha_i=IR.angle_deg(ni, G))
    return stem, out, val


def logf(x):
    return float(np.log(x)) if x > 0 and np.isfinite(x) else float("nan")


def run(workers):
    E = json.loads((OUT / "isd_emp.json").read_text())
    rows = [json.loads(l) for l in open(SLP)]
    by = {}
    for r in rows:
        by.setdefault(r["image"], []).append(r)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res_img = list(ex.map(run_one, [(s, rr, E[s]) for s, rr in by.items()]))
    extra = {(o["image"], o["id"]): o for _, out, _ in res_img for o in out}
    vals = {s: v for s, _, v in res_img}
    for r in rows:
        r.update(extra[(r["image"], r["id"])])
        r["log_theta_emp"], r["log_dperp_emp"] = logf(r["theta_emp"]), logf(r["dperp_emp"])
        r["log_theta_loc"], r["log_dperp_loc"] = logf(r["theta_loc"]), logf(r["dperp_loc"])
        r["covered"] = r["geom_w"] < 0.5
        r["dark_mean"] = min(r["mean_l"], r["mean_r"])
    J = SBR.jobs()
    split = SBR.split_map()
    gl = {x["stem"]: x["glossy_pool"] for x in json.loads(SBR.SPLIT.read_text())["images"]}
    s42 = [s for n, s in J if n != "draw54"]
    s38 = [s for n, s in J if n == "draw54"]
    allst = s42 + s38
    val = [s for s in allst if split[s] == "val"]
    scopes = {"the42": s42, "the38": s38, "train": [s for s in allst if split[s] == "train"], "val": val,
              "val_without_084": [s for s in val if s != "taiwei_cui_084"], "all80": allst}
    rows_of = lambda st: [r for r in rows if r["image"] in set(st)]
    train_rows = [r for r in rows_of(scopes["train"]) if r["type"] in ("i", "m")]
    models = {k: SLR.fit(train_rows, f) for k, f in MODELS.items()}
    res = dict(models=models)
    prev_union = sorted(set(MODELS["colour"] + PROFILE))
    res["reproduce"] = SLR.evaluate({"colour": models["colour"]}, rows_of(val), val, prev_union)["models"]["colour"]
    union = sorted({f for f in sum(MODELS.values(), ())})
    ev = {"train (in-sample)": scopes["train"], "val": val, "val_without_084": scopes["val_without_084"],
          "val_and_42": [s for s in val if s in s42], "val_and_38": [s for s in val if s in s38]}
    res["eval"] = {k: dict(all=SLR.evaluate(models, rows_of(st), st, union), strict=SLR.evaluate(models, [r for r in rows_of(st) if r["strict"]], st, union))
                   for k, st in ev.items()}
    res["n_nonfinite"] = {f: sum(not np.isfinite(r[f]) for r in rows if r["type"] in ("i", "m")) for f in union}
    # univariate (strict subset)
    res["univariate"] = {}
    for sc, st in scopes.items():
        S = [r for r in rows_of(st) if r["strict"]]
        e = {"-theta": SLR.auc_ci(S, st, "theta", -1.0), "-theta_emp": SLR.auc_ci(S, st, "theta_emp", -1.0),
             "-theta_loc": SLR.auc_ci(S, st, "theta_loc", -1.0)}
        for part, f in (("steps", lambda r: r["beta"] < 0.5), ("bands", lambda r: r["beta"] >= 0.5)):
            P = [r for r in S if f(r)]
            e[f"-T_E {part}"] = SLR.auc_ci(P, st, "T_E", -1.0)
            e[f"-T_O {part}"] = SLR.auc_ci(P, st, "T_O", -1.0)
        res["univariate"][sc] = e
    # geometry overlap; noise check
    res["geometry"] = {sc: {w: {t: dict(n=len(R), covered=float(np.mean([r["covered"] for r in R])) if R else None)
                                for t in ("i", "m", "b") for R in [[r for r in rows_of(st) if r["type"] == t and (w == "all" or r["strict"])]]}
                            for w in ("all", "strict")} for sc, st in scopes.items()}
    res["noise_check"] = {}
    for sc, st in scopes.items():
        P = [(r["T_E"], r["dark_mean"]) for r in rows_of(st) if r["type"] == "i" and np.isfinite(r["T_E"])]
        res["noise_check"][sc] = dict(n=len(P), spearman=float(spearmanr(*zip(*P)).statistic))
    # ISD table and validation
    tab = []
    for s in allst:
        e = E[s]
        tab.append(dict(stem=s, set=e["set"], split=split[s], glossy=gl[s], angle_emp_med=e["angle_emp_med"], alpha_med=e["alpha_med"],
                        alpha_emp=e["alpha_emp"], n_cand=e["n_cand"], rel_density=e["rel_density"], flag_moved=e["flag_moved"],
                        flag_grey=e["flag_grey"], n_tiles_own=e["n_tiles_own"], n_tiles=len(e["tiles"]), max_tile_angle=e["max_tile_angle"],
                        val=vals.get(s)))
    res["isd_table"] = tab
    res["isd_validation"] = {}
    for sc, st in scopes.items():
        V = [vals[s] for s in st if vals.get(s)]
        res["isd_validation"][sc] = dict(n=len(V), **{k: float(np.median([v[k] for v in V])) for k in ("ang_med", "ang_map_at_i", "ang_emp", "ang_local")},
                                         emp_closer=int(sum(v["ang_emp"] < v["ang_map_at_i"] for v in V)))
    # spot checks and 084 groups
    keep = ("image", "id", "type", "theta", "theta_emp", "theta_loc", "T_E", "T_O", "E_l", "E_r", "mean_l", "mean_r", "geom_w", "covered", "beta", "strict")
    res["spot"] = [{k: r[k] for k in keep} for st, ids in SLR.SPOT_IDS.items() for i in ids for r in rows if r["image"] == st and r["id"] == i]
    g = {}
    for grp in ("upper rail line", "wall cast shadow"):
        for t in ("i", "m"):
            R = [r for r in rows if r["image"] == "taiwei_cui_084" and r["type"] == t and SBR.group_of(r["mx"], r["my"]) == grp]
            if R:
                g[f"{grp} / {t}"] = dict(n=len(R), covered=float(np.mean([r["covered"] for r in R])), strict=float(np.mean([r["strict"] for r in R])),
                                         **{f: [float(np.percentile([r[f] for r in R if np.isfinite(r[f])], p)) for p in (25, 50, 75)]
                                            for f in ("theta", "theta_emp", "theta_loc", "T_E", "T_O")})
    res["g084"] = g
    res["isd_084"] = dict(vals.get("taiwei_cui_084"), **{k: E["taiwei_cui_084"][k] for k in ("angle_emp_med", "alpha_med", "alpha_emp", "n_cand",
                                                                                             "rel_density", "n_tiles_own", "max_tile_angle")})
    with open(OUT / "pairs.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("reproduce colour val AUC:", res["reproduce"]["auc"])


# ================================================================ tables
def f3(x, d=3):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def cis(c):
    return "—" if not c else f"[{c[0]:+.3f}, {c[1]:+.3f}]"


def tables():
    R = json.loads((OUT / "results.json").read_text())
    L = [f"Reproduce: colour val AUC on the previous evaluation set {R['reproduce']['auc']:.5f}", "",
         f"Non-finite features (i + m pairs): {R['n_nonfinite']}", "", "## Decision summary", "",
         "| comparison | eval | n i / m | Δ | CI | " + " | ".join(f"t={t}" for t in THR) + " |", "|---|---|---|---|---|" + "---|" * len(THR)]
    for lab, mk in (("A recal − colour", "recal"), ("B colour+texture − colour", "colour+texture")):
        for ek, w, tag in (("val", "strict", "co-primary"), ("val", "all", "secondary"), ("val_without_084", "strict", "co-primary −084"),
                           ("val_without_084", "all", "secondary −084")):
            e = R["eval"][ek][w]
            d = e["minus_colour"][mk]
            L.append(f"| {lab} ({tag}) | {ek} {w} | {e['n_i']} / {e['n_m']} | {d['diff']:+.4f} | {cis(d['ci'])} | " + " | ".join(
                f"{'Y' if d['thresholds'][str(t)]['point_ge'] else 'n'}/{'Y' if d['thresholds'][str(t)]['ci_low_ge'] else 'n'}/{d['thresholds'][str(t)]['share_ge']:.2f}"
                for t in THR) + " |")
    L += ["", "## AUC table", "", "| eval | pairs | n i / m | " + " | ".join(MODELS) + " | " + " | ".join(f"{m} − colour" for m in MODELS if m != "colour") + " |",
          "|---|---|---|" + "---|" * (2 * len(MODELS) - 1)]
    for k, e in R["eval"].items():
        for w in ("all", "strict"):
            x = e[w]
            L.append(f"| {k} | {w} | {x['n_i']} / {x['n_m']} | " + " | ".join(f"{x['models'][m]['auc']:.3f} {cis(x['models'][m]['ci'])}" for m in MODELS)
                     + " | " + " | ".join(f"{x['minus_colour'][m]['diff']:+.3f} {cis(x['minus_colour'][m]['ci'])}" for m in MODELS if m != "colour") + " |")
    L += ["", "## ISD validation (median angles in degrees to the i-pair ISD)", "",
          "| scope | images | map median | map at i points | n_emp | local | n_emp closer than map-at-i |", "|---|---|---|---|---|---|---|"]
    for sc, e in R["isd_validation"].items():
        L.append(f"| {sc} | {e['n']} | {e['ang_med']:.2f} | {e['ang_map_at_i']:.2f} | {e['ang_emp']:.2f} | {e['ang_local']:.2f} | {e['emp_closer']} |")
    L += ["", "## Per-image ISD", "", "| image | split | G | ∠(emp, map) | α map | α emp | candidates | rel density | flags | tiles own | max tile ∠ | n_i | ∠ map-at-i | ∠ emp | ∠ local | α i-pair |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in R["isd_table"]:
        v = t["val"] or {}
        fl = ("moved " if t["flag_moved"] else "") + ("GREY" if t["flag_grey"] else "")
        L.append(f"| {t['stem']} | {t['split']} | {'G' if t['glossy'] else ''} | {t['angle_emp_med']:.2f} | {t['alpha_med']:.2f} | {t['alpha_emp']:.2f} | "
                 f"{t['n_cand']} | {t['rel_density']:.1f} | {fl} | {t['n_tiles_own']}/{t['n_tiles']} | {t['max_tile_angle']:.1f} | {v.get('n_i', 0)} | "
                 f"{f3(v.get('ang_map_at_i'), 2)} | {f3(v.get('ang_emp'), 2)} | {f3(v.get('ang_local'), 2)} | {f3(v.get('alpha_i'), 2)} |")
    L += ["", "## Univariate AUCs on the strict subset (i positive)", "", "| scope | " + " | ".join(R["univariate"]["val"]) + " |",
          "|---|" + "---|" * len(R["univariate"]["val"])]
    for sc, e in R["univariate"].items():
        L.append(f"| {sc} | " + " | ".join(f"{f3(x['auc'])} {cis(x.get('ci'))} ({x['n_i']}/{x['n_m']})" for x in e.values()) + " |")
    L += ["", "## Geometry-covered fraction (w < 0.5 at x)", "", "| scope | pairs | i (n) | m (n) | b (n) |", "|---|---|---|---|---|"]
    for sc, e in R["geometry"].items():
        for w, x in e.items():
            L.append(f"| {sc} | {w} | " + " | ".join(f"{f3(x[t]['covered'])} ({x[t]['n']})" for t in ("i", "m", "b")) + " |")
    L += ["", "Noise check, Spearman(T_E, darker window mean b) on i pairs: " + "; ".join(f"{sc} {e['spearman']:+.3f} (n {e['n']})" for sc, e in R["noise_check"].items())]
    for k in ("colour", "recal", "colour+texture", "recal+texture+profile"):
        m = R["models"][k]
        L += ["", f"## Coefficients: {k} (n {m['n']}, dropped {m['n_dropped']})", "", "| feature | mean | SD | std | orig |", "|---|---|---|---|---|"]
        for i, f in enumerate(m["features"]):
            L.append(f"| {f} | {m['mean'][i]:.3f} | {m['sd'][i]:.3f} | {m['coef_std'][i]:+.3f} | {m['coef_orig'][i]:+.4f} |")
        L.append(f"| intercept | | | {m['intercept_std']:+.3f} | {m['intercept_orig']:+.4f} |")
    L += ["", "## Spot checks", "", "| image | id | type | θ° | θ_emp° | θ_loc° | T_E | T_O | E l / r | mean b l / r | geom w | covered |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in R["spot"]:
        L.append(f"| {r['image'][-3:]} | {r['id']} | {r['type']} | {np.degrees(r['theta']):.2f} | {np.degrees(r['theta_emp']):.2f} | {np.degrees(r['theta_loc']):.2f} | "
                 f"{f3(r['T_E'], 2)} | {f3(r['T_O'], 2)} | {r['E_l']:.3f} / {r['E_r']:.3f} | {r['mean_l']:.2f} / {r['mean_r']:.2f} | {r['geom_w']:.2f} | {r['covered']} |")
    L += ["", "| 084 group / type | n | covered | strict | θ° q25/50/75 | θ_emp° | θ_loc° | T_E | T_O |", "|---|---|---|---|---|---|---|---|---|"]
    for k, x in R["g084"].items():
        dg = lambda v: "/".join(f"{np.degrees(a):.1f}" for a in v)
        pl = lambda v: "/".join(f"{a:.2f}" for a in v)
        L.append(f"| {k} | {x['n']} | {x['covered']:.2f} | {x['strict']:.2f} | {dg(x['theta'])} | {dg(x['theta_emp'])} | {dg(x['theta_loc'])} | {pl(x['T_E'])} | {pl(x['T_O'])} |")
    L += ["", f"084 ISD: {R['isd_084']}"]
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("written", OUT / "tables.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["emp", "run", "tables"])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    {"emp": lambda: emp(a.workers), "run": lambda: run(a.workers), "tables": tables}[a.cmd]()


if __name__ == "__main__":
    main()
