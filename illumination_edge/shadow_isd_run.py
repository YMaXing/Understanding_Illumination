#!/usr/bin/env python3
"""Shadow-selective ISD recalibration (METRICS.md "Shadow-selective ISD recalibration"). log_chromaticity env:

    illumination_edge/run.sh shadow_isd_run.py est [--workers 16]   # items 1-2, label-free: shadow_isd.json (no labels)
    illumination_edge/run.sh shadow_isd_run.py run [--workers 16]   # items 3-6 (labelled)
    illumination_edge/run.sh shadow_isd_run.py tables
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
from edges import edge_profile as EP   # noqa: E402
from edges import isd_recal as IR      # noqa: E402
from edges import shadow_isd as SI     # noqa: E402
from edges import sobel_base as SB     # noqa: E402

OUT = C.OUT / "shadow_isd"
PREV = C.OUT / "isd_texture"
V2 = C.OUT / "edge_profile_v2"
MAX_CENTRES = 20000
MODELS = {"colour": ("log_theta", "log_dperp"), "selective": ("log_theta_sel", "log_dperp_sel"),
          "2D": ("log_theta_2d", "log_dperp_2d"), "local": ("log_theta_loc", "log_dperp_loc"),
          "global": ("log_theta_glob", "log_dperp_glob"), "colour+depth": ("log_theta", "log_dperp", "log_q_sel", "abs_log_q_sel")}
THR = (0.0, 0.01, 0.02, 0.03, 0.05)
LOCK = ("gade_surabhi_003", "visaria_keval_094", "amir_adnan_005")


def load(stem):
    M = {k: SB.read_cache(SBR.CACHE, stem, k)[0] for k in (3, 7, 9)}
    img = SB.load_rgb(SBR.img_path(stem))
    nmap = SB.load_isd(SBR.isd_path(stem), img.shape).astype(np.float64)
    nmap /= np.linalg.norm(nmap, axis=-1, keepdims=True)
    return M, SB.log_image(img), nmap


def ratio(M, rows, cols):
    v3, v9 = M[3]["vmag"][rows, cols].astype(np.float64), M[9]["vmag"][rows, cols].astype(np.float64)
    return np.divide(v3, v9, out=np.full(len(v3), np.nan), where=v9 > 0)


# ================================================================ items 1-2 (label-free)
def est_one(job):
    cv2.setNumThreads(1)
    setname, stem = job
    M, logI, nmap = load(stem)
    n_map = IR.unit(np.median(nmap.reshape(-1, 3), axis=0))
    cen = SI.edge_centres(M[7]["vmag"], M[7]["e_angle"])
    rows, cols = np.nonzero(cen)
    n_centres = int(len(rows))
    if n_centres > MAX_CENTRES:
        k = np.sort(np.random.default_rng(0).choice(n_centres, MAX_CENTRES, replace=False))
        rows, cols = rows[k], cols[k]
    P = EP.sample_profiles(logI, rows, cols, M[7]["e_angle"][rows, cols])
    f = SI.filters(P, nmap[rows, cols], ratio(M, rows, cols))
    F5 = SI.in_cone(f["dhat"], n_map)
    c1 = f["F1"]
    c2 = c1 & f["F2"]
    c3 = c2 & f["F3"]
    c4 = c3 & f["F4"]
    c5 = c4 & F5
    delta = f["delta"][c5]
    w = f["s"][c5] * np.linalg.norm(delta, axis=1)
    e3 = SI.estimate(delta, w, n_map)
    e2 = SI.estimate_2d(f["dhat"][c5], w, n_map)
    # local variant
    H, W = nmap.shape[:2]
    ys, xs = IR.tile_starts(H), IR.tile_starts(W)
    cr, cc = rows[c5], cols[c5]
    n_img = np.array(e3["n_sel"])
    modes = np.zeros((len(ys), len(xs), 3))
    tiles = []
    for i, y0 in enumerate(ys):
        for j, x0 in enumerate(xs):
            sel = (cr >= y0) & (cr < y0 + IR.TILE) & (cc >= x0) & (cc < x0 + IR.TILE)
            d = n_img
            own = False
            if e3["fallback"] != "map near grey" and sel.sum() >= SI.MIN_CAND:
                et = SI.estimate(delta[sel], w[sel], n_map, start=e3["M"])
                if et["fallback"] is None:
                    d, own = np.array(et["n_sel"]), True
            modes[i, j] = IR.unit(d)
            tiles.append(dict(y0=y0, x0=x0, n=int(sel.sum()), own=own))
    cy = [y + (min(IR.TILE, H) - 1) / 2 for y in ys]
    cx = [x + (min(IR.TILE, W) - 1) / 2 for x in xs]
    return dict(stem=stem, set=setname, n_map=n_map.tolist(), alpha_map=IR.angle_deg(n_map, SI.G), n_centres=n_centres,
                n_sampled=int(len(rows)), counts=dict(F1=int(c1.sum()), F2=int(c2.sum()), F3=int(c3.sum()), F4=int(c4.sum()), F5=int(c5.sum())),
                weight_sum=float(w.sum()), est3=e3, correction_deg=IR.angle_deg(n_map, e3["n_sel"]),
                raw_deg=IR.angle_deg(n_map, e3["n_sel_raw"]) if e3["n_sel_raw"] else None,
                est2=e2, correction2_deg=IR.angle_deg(n_map, e2["n_sel"]), tile_modes=modes.tolist(), cy=cy, cx=cx, tiles=tiles,
                n_tiles_own=sum(t["own"] for t in tiles))


def est(workers):
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = {r["stem"]: r for r in ex.map(est_one, SBR.jobs())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "shadow_isd.json").write_text(json.dumps(recs, indent=1))
    fb = {}
    for r in recs.values():
        fb[r["est3"]["fallback"]] = fb.get(r["est3"]["fallback"], 0) + 1
    cor = [r["correction_deg"] for r in recs.values() if r["est3"]["fallback"] is None]
    print("fallbacks:", fb, "| corrections applied:", len(cor), "median %.2f deg" % (np.median(cor) if cor else np.nan),
          "| median candidates", np.median([r["counts"]["F5"] for r in recs.values()]))


# ================================================================ labelled
def run_one(job):
    cv2.setNumThreads(1)
    stem, rows, E = job
    M, logI, nmap = load(stem)
    n_map = np.array(E["n_map"])
    R3 = SI.rotation(n_map, E["est3"]["n_sel"])
    R2 = SI.rotation(n_map, E["est2"]["n_sel"])
    n_glob = IR.unit(E["est3"]["n_sel"])
    modes, cy, cx = np.array(E["tile_modes"]), np.array(E["cy"]), np.array(E["cx"])
    cen = SI.edge_centres(M[7]["vmag"], M[7]["e_angle"])
    pr = np.array([r["at"][0] for r in rows])
    pc = np.array([r["at"][1] for r in rows])
    P = EP.sample_profiles(logI, pr, pc, M[7]["e_angle"][pr, pc])
    f = SI.filters(P, nmap[pr, pc], ratio(M, pr, pc))
    F5 = SI.in_cone(f["dhat"], n_map)
    out, iv, acc = [], [], {k: [] for k in ("map", "sel", "2d", "loc")}
    for i, r in enumerate(rows):
        y, x = r["at"]
        v = M[7]["v"][y, x].astype(np.float64)
        nx = nmap[y, x]
        nloc_dir = IR.local_at(modes, cy, cx, [y], [x])[0]
        refs = {"sel": R3 @ nx, "2d": R2 @ nx, "loc": SI.rotation(n_map, nloc_dir) @ nx, "glob": n_glob}
        o = dict(image=stem, id=r["id"], centre=bool(cen[y, x]), F1=bool(f["F1"][i]), F2=bool(f["F2"][i]), F3=bool(f["F3"][i]),
                 F4=bool(f["F4"][i]), F5=bool(F5[i]), s=float(f["s"][i]))
        for k, n in refs.items():
            th, dp = IR.theta_dperp(v, n)
            o[f"theta_{k}"], o[f"dperp_{k}"] = float(th), float(dp)
        out.append(o)
        if r["type"] == "i":
            sg = np.sign(v @ nx) or 1.0
            vm = float(np.linalg.norm(v))
            iv.append(sg * v)
            acc["map"].append(vm * nx)
            acc["sel"].append(vm * refs["sel"])
            acc["2d"].append(vm * refs["2d"])
            acc["loc"].append(vm * refs["loc"])
    val = None
    if iv:
        ni = IR.unit(np.sum(iv, 0))
        val = dict(n_i=len(iv), ang_map=IR.angle_deg(n_map, ni), ang_sel=IR.angle_deg(E["est3"]["n_sel"], ni),
                   ang_2d=IR.angle_deg(E["est2"]["n_sel"], ni), ang_loc=IR.angle_deg(np.sum(acc["loc"], 0), ni),
                   ang_map_px=IR.angle_deg(np.sum(acc["map"], 0), ni), ang_sel_px=IR.angle_deg(np.sum(acc["sel"], 0), ni), n_i_vec=ni.tolist())
    return stem, out, val


def logf(x):
    return float(np.log(x)) if x > 0 and np.isfinite(x) else float("nan")


def run(workers):
    E = json.loads((OUT / "shadow_isd.json").read_text())
    rows = [json.loads(l) for l in open(PREV / "pairs.jsonl")]
    by = {}
    for r in rows:
        by.setdefault(r["image"], []).append(r)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res_img = list(ex.map(run_one, [(s, rr, E[s]) for s, rr in by.items()]))
    extra = {(o["image"], o["id"]): o for _, out, _ in res_img for o in out}
    vals = {s: v for s, _, v in res_img}
    dtab = {t["stem"]: t for t in json.loads((V2 / "results.json").read_text())["dtable"]}
    for r in rows:
        r.update(extra[(r["image"], r["id"])])
        for k in ("sel", "2d", "loc", "glob"):
            r[f"log_theta_{k}"], r[f"log_dperp_{k}"] = logf(r[f"theta_{k}"]), logf(r[f"dperp_{k}"])
        D = E[r["image"]]["est3"]["D_sel"]
        D = D if np.isfinite(D) else dtab[r["image"]]["D_old"]
        r["q_sel"] = r["c"] / D
        r["log_q_sel"] = logf(r["q_sel"])
        r["abs_log_q_sel"] = abs(r["log_q_sel"])
        r["applied"] = E[r["image"]]["est3"]["fallback"] is None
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
    union = sorted({f for f in sum(MODELS.values(), ())})
    res = dict(models=models, reproduce=SLR.evaluate({"colour": models["colour"]}, rows_of(val), val,
                                                     sorted(set(MODELS["colour"]) | {"log_r", "beta", "log_q", "abs_log_q"}))["models"]["colour"])
    ev = {"train (in-sample)": scopes["train"], "val": val, "val_without_084": scopes["val_without_084"],
          "val_and_42": [s for s in val if s in s42], "val_and_38": [s for s in val if s in s38]}
    res["eval"] = {k: dict(all=SLR.evaluate(models, rows_of(st), st, union), strict=SLR.evaluate(models, [r for r in rows_of(st) if r["strict"]], st, union))
                   for k, st in ev.items()}
    off = {s for s in allst if vals.get(s) and vals[s]["ang_map"] > 3}
    two = {k: models[k] for k in ("colour", "selective")}
    res["map_split"] = {}
    for lab, st in (("map off (> 3 deg)", [s for s in val if s in off]), ("map ok", [s for s in val if s not in off])):
        res["map_split"][lab] = dict(stems=st, all=SLR.evaluate(two, rows_of(st), st, union) if st else None)
    # selectivity
    res["selectivity"] = {}
    for sc, st in scopes.items():
        e = {}
        for t in ("i", "m", "b"):
            R = [r for r in rows_of(st) if r["type"] == t]
            casc = {"centre": [r["centre"] for r in R]}
            casc["+F1"] = [a and r["F1"] for a, r in zip(casc["centre"], R)]
            casc["+F2"] = [a and r["F2"] for a, r in zip(casc["+F1"], R)]
            casc["+F3"] = [a and r["F3"] for a, r in zip(casc["+F2"], R)]
            casc["+F4 (info)"] = [a and r["F4"] for a, r in zip(casc["+F3"], R)]
            casc["+F5 (info)"] = [a and r["F5"] for a, r in zip(casc["+F4 (info)"], R)]
            e[t] = dict(n=len(R), **{k: float(np.mean(v)) for k, v in casc.items()},
                        soft_weighted=float(np.mean([r["s"] * a for r, a in zip(R, casc["+F3"])])),
                        soft_weighted_cones=float(np.mean([r["s"] * a for r, a in zip(R, casc["+F5 (info)"])])))
        res["selectivity"][sc] = e
    # ISD error
    res["isd_error"] = {}
    for sc, st in scopes.items():
        V = [(s, vals[s]) for s in st if vals.get(s)]
        e = dict(n=len(V))
        for k in ("ang_map", "ang_sel", "ang_2d", "ang_loc"):
            e[k] = float(np.median([v[k] for _, v in V]))
        for grp, VV in (("all", V), ("map off", [x for x in V if x[0] in off]), ("map ok", [x for x in V if x[0] not in off])):
            e[grp] = dict(n=len(VV), **{k: dict(median=float(np.median([v[k] for _, v in VV])) if VV else None,
                                                improved=int(sum(v[k] < v["ang_map"] - 1e-9 for _, v in VV)),
                                                worsened=int(sum(v[k] > v["ang_map"] + 1e-9 for _, v in VV)))
                                            for k in ("ang_sel", "ang_2d", "ang_loc")}, map_median=float(np.median([v["ang_map"] for _, v in VV])) if VV else None)
        res["isd_error"][sc] = e
    # depth validation
    res["depth"] = {}
    for sc, st in scopes.items():
        T = [(dtab[s], E[s]["est3"]["D_sel"]) for s in st if dtab[s]["n_i"] > 0 and np.isfinite(E[s]["est3"]["D_sel"])]
        e = dict(n=len(T))
        for ref in ("m_i", "p75_i"):
            for lab, get in (("D_sel", lambda t: t[1]), ("D_old", lambda t: t[0]["D_old"])):
                d = np.array([get(t) for t in T])
                rr = np.array([t[0][ref] for t in T])
                e[f"{lab}_vs_{ref}"] = dict(spearman=float(spearmanr(d, rr).statistic) if len(T) > 2 else None,
                                           median_ratio=float(np.median(d / rr)) if len(T) else None)
        res["depth"][sc] = e
    # per-image table
    emp = json.loads((PREV / "isd_emp.json").read_text())
    res["table"] = [dict(stem=s, set=E[s]["set"], split=split[s], glossy=gl[s], alpha_map=E[s]["alpha_map"], n_centres=E[s]["n_centres"],
                         counts=E[s]["counts"], fallback=E[s]["est3"]["fallback"], correction=E[s]["correction_deg"], raw=E[s]["raw_deg"],
                         share=E[s]["est3"]["share"], n_inliers=E[s]["est3"]["n_inliers"], D_sel=E[s]["est3"]["D_sel"],
                         fallback2=E[s]["est2"]["fallback"], correction2=E[s]["correction2_deg"], tiles_own=E[s]["n_tiles_own"],
                         n_tiles=len(E[s]["tiles"]), n_map=E[s]["n_map"], n_sel=E[s]["est3"]["n_sel"], val=vals.get(s),
                         ang_emp_prev=IR.angle_deg(emp[s]["n_emp"], vals[s]["n_i_vec"]) if vals.get(s) else None) for s in allst]
    # spot checks
    keep = ("image", "id", "type", "theta", "theta_sel", "theta_loc", "theta_2d", "theta_glob", "applied", "centre", "F1", "F2", "F3", "F4", "F5", "s")
    res["spot"] = [{k: r[k] for k in keep} | {"fallback": E[r["image"]]["est3"]["fallback"]} for st, ids in SLR.SPOT_IDS.items() for i in ids
                   for r in rows if r["image"] == st and r["id"] == i]
    g = {}
    for grp in ("upper rail line", "wall cast shadow"):
        for t in ("i", "m"):
            R = [r for r in rows if r["image"] == "taiwei_cui_084" and r["type"] == t and SBR.group_of(r["mx"], r["my"]) == grp]
            if R:
                g[f"{grp} / {t}"] = dict(n=len(R), **{f: [float(np.degrees(np.percentile([r[f] for r in R], p))) for p in (25, 50, 75)]
                                                      for f in ("theta", "theta_sel", "theta_loc", "theta_2d")})
    res["g084"] = g
    res["lock"] = {s: next(t for t in res["table"] if t["stem"] == s) for s in LOCK + ("taiwei_cui_084",)}
    with open(OUT / "pairs.jsonl", "w") as fo:
        for r in rows:
            fo.write(json.dumps(r) + "\n")
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("reproduce colour val AUC:", res["reproduce"]["auc"])


# ================================================================ tables
def f3(x, d=3):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def cis(c):
    return "—" if not c else f"[{c[0]:+.3f}, {c[1]:+.3f}]"


def tables():
    R = json.loads((OUT / "results.json").read_text())
    L = [f"Reproduce: colour val AUC {R['reproduce']['auc']:.5f}", "", "## Decision summary: selective − colour", "",
         "| comparison | eval | n i / m | Δ | CI | " + " | ".join(f"t={t}" for t in THR) + " |", "|---|---|---|---|---|" + "---|" * len(THR)]
    for lab, ek, w in (("PRIMARY", "val", "all"), ("secondary", "val", "strict"), ("primary −084", "val_without_084", "all"),
                       ("secondary −084", "val_without_084", "strict")):
        e = R["eval"][ek][w]
        d = e["minus_colour"]["selective"]
        L.append(f"| {lab} | {ek} {w} | {e['n_i']} / {e['n_m']} | {d['diff']:+.4f} | {cis(d['ci'])} | " + " | ".join(
            f"{'Y' if d['thresholds'][str(t)]['point_ge'] else 'n'}/{'Y' if d['thresholds'][str(t)]['ci_low_ge'] else 'n'}/{d['thresholds'][str(t)]['share_ge']:.2f}" for t in THR) + " |")
    L += ["", "Map-quality split (val, all pairs): " + "; ".join(
        f"{k}: {len(x['stems'])} images, " + ("—" if not x["all"] or "minus_colour" not in x["all"] else
                                            f"n {x['all']['n_i']}/{x['all']['n_m']}, colour {x['all']['models']['colour']['auc']:.3f}, Δ {x['all']['minus_colour']['selective']['diff']:+.4f} {cis(x['all']['minus_colour']['selective']['ci'])}")
        for k, x in R["map_split"].items()), "", "## AUC table", "",
        "| eval | pairs | n i / m | " + " | ".join(MODELS) + " | " + " | ".join(f"{m} − colour" for m in MODELS if m != "colour") + " |",
        "|---|---|---|" + "---|" * (2 * len(MODELS) - 1)]
    for k, e in R["eval"].items():
        for w in ("all", "strict"):
            x = e[w]
            L.append(f"| {k} | {w} | {x['n_i']} / {x['n_m']} | " + " | ".join(f"{x['models'][m]['auc']:.3f}" for m in MODELS) + " | "
                     + " | ".join(f"{x['minus_colour'][m]['diff']:+.3f} {cis(x['minus_colour'][m]['ci'])}" for m in MODELS if m != "colour") + " |")
    L += ["", "## Candidate selectivity at the pairs' argmax (cascade pass shares)", "",
          "| scope | type | n | centre | +F1 | +F2 | +F3 | soft-weighted (F3) | +F4 (info) | +F5 (info) | soft-weighted (F5) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for sc, e in R["selectivity"].items():
        for t, x in e.items():
            L.append(f"| {sc} | {t} | {x['n']} | {x['centre']:.3f} | {x['+F1']:.3f} | {x['+F2']:.3f} | {x['+F3']:.3f} | {x['soft_weighted']:.3f} | "
                     f"{x['+F4 (info)']:.3f} | {x['+F5 (info)']:.3f} | {x['soft_weighted_cones']:.3f} |")
    L += ["", "## ISD error: median angle to the i-pair ISD (deg); improved / worsened vs map", "",
          "| scope | group | images | map | selective (imp/wor) | 2D (imp/wor) | local (imp/wor) |", "|---|---|---|---|---|---|---|"]
    for sc, e in R["isd_error"].items():
        for grp in ("all", "map off", "map ok"):
            x = e[grp]
            if not x["n"]:
                L.append(f"| {sc} | {grp} | 0 | | | | |")
                continue
            c = lambda k: f"{x[k]['median']:.2f} ({x[k]['improved']}/{x[k]['worsened']})"
            L.append(f"| {sc} | {grp} | {x['n']} | {x['map_median']:.2f} | {c('ang_sel')} | {c('ang_2d')} | {c('ang_loc')} |")
    L += ["", "## Full-shadow depth (images with a correction)", "", "| scope | n | D_sel vs i median | D_old vs i median | D_sel vs i P75 | D_old vs i P75 |", "|---|---|---|---|---|---|"]
    for sc, e in R["depth"].items():
        c = lambda k: "—" if e[k]["spearman"] is None else f"{e[k]['spearman']:.3f} / {e[k]['median_ratio']:.2f}"
        L.append(f"| {sc} | {e['n']} | {c('D_sel_vs_m_i')} | {c('D_old_vs_m_i')} | {c('D_sel_vs_p75_i')} | {c('D_old_vs_p75_i')} |")
    L += ["", "## Per-image", "", "| image | split | G | α map | centres | F1/F2/F3/F4/F5 | inliers | share | fallback | correction ° (raw) | D_sel | 2D ° | tiles own | ∠ map | ∠ sel | ∠ 2D | ∠ local | ∠ emp (prev) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in R["table"]:
        v = t["val"] or {}
        c = t["counts"]
        L.append(f"| {t['stem']} | {t['split']} | {'G' if t['glossy'] else ''} | {t['alpha_map']:.2f} | {t['n_centres']} | {c['F1']}/{c['F2']}/{c['F3']}/{c['F4']}/{c['F5']} | "
                 f"{t['n_inliers']} | {t['share']:.2f} | {t['fallback'] or '—'} | {t['correction']:.2f} ({f3(t['raw'], 2)}) | {f3(t['D_sel'], 2)} | {t['correction2']:.2f} | "
                 f"{t['tiles_own']}/{t['n_tiles']} | {f3(v.get('ang_map'), 2)} | {f3(v.get('ang_sel'), 2)} | {f3(v.get('ang_2d'), 2)} | {f3(v.get('ang_loc'), 2)} | {f3(t['ang_emp_prev'], 2)} |")
    for k in ("colour", "selective"):
        m = R["models"][k]
        L += ["", f"Coefficients {k}: " + ", ".join(f"{f} {c:+.3f} (orig {o:+.4f})" for f, c, o in zip(m["features"], m["coef_std"], m["coef_orig"]))
              + f", intercept {m['intercept_std']:+.3f} (orig {m['intercept_orig']:+.4f})"]
    L += ["", "## Spot checks", "", "| image | id | type | θ map° | θ_sel° | θ_loc° | θ_2D° | correction | centre / F1 F2 F3 F4 F5 | s |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in R["spot"]:
        L.append(f"| {r['image'][-3:]} | {r['id']} | {r['type']} | {np.degrees(r['theta']):.2f} | {np.degrees(r['theta_sel']):.2f} | {np.degrees(r['theta_loc']):.2f} | "
                 f"{np.degrees(r['theta_2d']):.2f} | {'applied' if r['applied'] else r['fallback']} | {int(r['centre'])} / {int(r['F1'])} {int(r['F2'])} {int(r['F3'])} {int(r['F4'])} {int(r['F5'])} | {r['s']:.2f} |")
    L += ["", "| 084 group / type | n | θ map° q25/50/75 | θ_sel° | θ_loc° | θ_2D° |", "|---|---|---|---|---|---|"]
    for k, x in R["g084"].items():
        dg = lambda v: "/".join(f"{a:.1f}" for a in v)
        L.append(f"| {k} | {x['n']} | {dg(x['theta'])} | {dg(x['theta_sel'])} | {dg(x['theta_loc'])} | {dg(x['theta_2d'])} |")
    L += ["", "| image | fallback | correction ° | ∠ map | ∠ emp (prev) | ∠ sel | ∠ 2D | ∠ local |", "|---|---|---|---|---|---|---|---|"]
    for s, t in R["lock"].items():
        v = t["val"] or {}
        L.append(f"| {s} | {t['fallback'] or 'applied'} | {t['correction']:.2f} | {f3(v.get('ang_map'), 2)} | {f3(t['ang_emp_prev'], 2)} | {f3(v.get('ang_sel'), 2)} | "
                 f"{f3(v.get('ang_2d'), 2)} | {f3(v.get('ang_loc'), 2)} |")
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("written", OUT / "tables.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["est", "run", "tables"])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    {"est": lambda: est(a.workers), "run": lambda: run(a.workers), "tables": tables}[a.cmd]()


if __name__ == "__main__":
    main()
