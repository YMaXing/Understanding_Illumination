#!/usr/bin/env python3
"""Edge-profile cue, rerun (METRICS.md "Edge-profile cue, rerun"). log_chromaticity env:

    illumination_edge/run.sh edge_profile_v2.py dpeak [--workers 16]   # item 1, label-free: dpeak.json (opens no labels)
    illumination_edge/run.sh edge_profile_v2.py run [--workers 16]     # items 1 (validation, adoption), 2-5 (labelled)
    illumination_edge/run.sh edge_profile_v2.py tables

OpenCV and numpy only on image data.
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
import edge_profile_run as EPR
import sobel_base_run as SBR

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from edges import edge_profile as EP   # noqa: E402
from edges import sobel_base as SB     # noqa: E402

OUT = C.OUT / "edge_profile_v2"
V1 = C.OUT / "edge_profile"
COLOUR = ("log_theta", "log_dperp")
PROFILE = ("log_r", "beta", "log_q", "abs_log_q")
MODELS = {"colour": COLOUR, "profile": PROFILE, "combined": COLOUR + PROFILE}
TOLS = (1.25, 1.5, 2.0)
GREY = np.ones(3) / np.sqrt(3)


# ================================================================ item 1 (label-free)
def dpeak_one(job):
    cv2.setNumThreads(1)
    setname, stem = job
    img = SB.load_rgb(SBR.img_path(stem))
    logI = SB.log_image(img)
    isd = SB.load_isd(SBR.isd_path(stem), img.shape)
    c7 = SB.read_cache(SBR.CACHE, stem, 7)[0]
    c, w, cut = EP.candidates(logI, isd, c7)
    return dict(stem=stem, set=setname, D_old=EP.weighted_quantile(c, w, 0.75), cos_cutoff=cut, **EP.d_peak(c, w))


def dpeak(workers):
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = {r["stem"]: r for r in ex.map(dpeak_one, SBR.jobs())}
    old = json.loads((V1 / "dfull.json").read_text())
    bad = [s for s in recs if recs[s]["D_old"] != old[s]["D_full"] or recs[s]["n"] + recs[s]["n_dropped"] != old[s]["n_cand"]]
    if bad:
        raise SystemExit(f"gate: the recomputed old estimator differs from dfull.json on {bad}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dpeak.json").write_text(json.dumps(recs, indent=1))
    v = np.array([r["D_peak"] for r in recs.values()])
    print(f"gate ok (80 / 80); D_peak median {np.nanmedian(v):.3f}, range {np.nanmin(v):.3f}-{np.nanmax(v):.3f}; "
          f"prominence median {np.median([r['prominence'] for r in recs.values()]):.2f}")


# ================================================================ labelled
def boot_idx(n):
    return np.random.default_rng(0).integers(0, n, (2000, n))


def ci(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None


def validation(tab, scopes):
    out = {}
    for sc, stems in scopes.items():
        T = [tab[s] for s in stems if tab[s]["n_i"] > 0]
        e = dict(n=len(T))
        for est in ("D_old", "D_peak"):
            d = np.array([t[est] for t in T])
            for ref in ("m_i", "p75_i"):
                r = np.array([t[ref] for t in T])
                e[f"{est}_vs_{ref}"] = dict(spearman=float(spearmanr(d, r).statistic), median_ratio=float(np.median(d / r)))
        out[sc] = e
    return out


def fit(rows, feats):
    X = np.array([[r[f] for f in feats] for r in rows], float)
    y = np.array([r["type"] == "i" for r in rows], float)
    ok = np.isfinite(X).all(1)
    X, y = X[ok], y[ok]
    mu, sd = X.mean(0), X.std(0)
    w, b = EPR.fit_logreg((X - mu) / sd, y)
    return dict(features=list(feats), n=int(len(y)), n_dropped=int((~ok).sum()), mean=mu.tolist(), sd=sd.tolist(),
                coef_std=w.tolist(), intercept_std=float(b), coef_orig=(w / sd).tolist(),
                intercept_orig=float(b - (w * mu / sd).sum()))


def score(m, rows):
    X = np.array([[r[f] for f in m["features"]] for r in rows], float)
    return ((X - np.array(m["mean"])) / np.array(m["sd"])) @ np.array(m["coef_std"]) + m["intercept_std"]


def model_eval(models, rows, stems):
    allf = MODELS["combined"]
    R = [r for r in rows if r["type"] in ("i", "m") and all(np.isfinite(r[f]) for f in allf)]
    y = np.array([r["type"] == "i" for r in R])
    img = np.array([stems.index(r["image"]) for r in R])
    S = {k: score(m, R) for k, m in models.items()}
    out = dict(n_i=int(y.sum()), n_m=int((~y).sum()), n_dropped=sum(r["type"] in ("i", "m") for r in rows) - len(R))
    if y.all() or not y.any():
        return out
    pt = {k: SBR.auc(s[y], s[~y]) for k, s in S.items()}
    bs = {k: [] for k in S}
    diff = []
    by = [np.flatnonzero(img == j) for j in range(len(stems))]
    for b in boot_idx(len(stems)):
        ix = np.concatenate([by[j] for j in b])
        yy = y[ix]
        if yy.all() or not yy.any():
            continue
        a = {k: SBR.auc(s[ix][yy], s[ix][~yy]) for k, s in S.items()}
        for k in S:
            bs[k].append(a[k])
        diff.append(a["combined"] - a["colour"])
    out.update({k: dict(auc=pt[k], ci=ci(bs[k])) for k in S})
    out["combined_minus_colour"] = dict(diff=pt["combined"] - pt["colour"], ci=ci(diff))
    return out


def auc_ci(rows, stems, key, sign):
    I = [(r["image"], sign * r[key]) for r in rows if r["type"] == "i" and np.isfinite(r[key])]
    M = [(r["image"], sign * r[key]) for r in rows if r["type"] == "m" and np.isfinite(r[key])]
    a = SBR.auc([v for _, v in I], [v for _, v in M])
    if a is None:
        return dict(auc=None, n_i=len(I), n_m=len(M))
    pi = {s: [v for t, v in I if t == s] for s in stems}
    pm = {s: [v for t, v in M if t == s] for s in stems}
    bs = [SBR.auc([v for j in b for v in pi[stems[j]]], [v for j in b for v in pm[stems[j]]]) for b in boot_idx(len(stems))]
    return dict(auc=a, ci=ci(bs), n_i=len(I), n_m=len(M))


def thin(r):
    return np.isfinite(r["beta"]) and r["beta"] >= 0.5 and np.isfinite(r["W"]) and r["W"] <= 8 and not r["W_cens"]


def consistent(r, t):
    return r["pol"] == -1 and np.isfinite(r["q"]) and 1 / t <= r["q"] <= t


def band_rules(rows, stems):
    Ti = [r for r in rows if r["type"] == "i" and thin(r)]
    Tm = [r for r in rows if r["type"] == "m" and thin(r)]
    out = dict(n_i=len(Ti), n_m=len(Tm), tol={})
    for t in TOLS:
        ci_ = [consistent(r, t) for r in Ti]
        cm = [consistent(r, t) for r in Tm]
        e = dict(frac_i_consistent=float(np.mean(ci_)) if Ti else None, frac_m_consistent=float(np.mean(cm)) if Tm else None,
                 rules={"no band prior": dict(recall_i=1.0, catch_m=0.0), "ungated band prior": dict(recall_i=0.0, catch_m=1.0),
                        "gated band prior": dict(recall_i=float(np.mean(ci_)) if Ti else None,
                                                 catch_m=float(1 - np.mean(cm)) if Tm else None)})
        if t == 1.5:
            gi = {s: [consistent(r, t) for r in Ti if r["image"] == s] for s in stems}
            gm = {s: [consistent(r, t) for r in Tm if r["image"] == s] for s in stems}
            rec, cat = [], []
            for b in boot_idx(len(stems)):
                a = [v for j in b for v in gi[stems[j]]]
                c = [v for j in b for v in gm[stems[j]]]
                rec.append(np.mean(a) if a else np.nan)
                cat.append(1 - np.mean(c) if c else np.nan)
            e["gated_ci"] = dict(recall_i=ci(rec), catch_m=ci(cat))
        out["tol"][str(t)] = e
    return out


def run(workers):
    dp = json.loads((OUT / "dpeak.json").read_text())
    J = SBR.jobs()
    split = SBR.split_map()
    s42 = [s for n, s in J if n != "draw54"]
    s38 = [s for n, s in J if n == "draw54"]
    allst = s42 + s38
    val = [s for s in allst if split[s] == "val"]
    scopes = {"the42": s42, "the38": s38, "train": [s for s in allst if split[s] == "train"], "val": val,
              "val_without_084": [s for s in val if s != "taiwei_cui_084"], "all80": allst}
    at7, sbr = {}, {}
    with open(SBR.OUT / "pairs.jsonl") as f:
        for line in f:
            r = json.loads(line)
            at7.setdefault(r["image"], {})[r["id"]] = r["at7"]
            sbr[(r["image"], r["id"])] = r
    # pass 1: the i-pair references (labelled), with D_old so that the descriptors are computed once
    jobs = [(n, s, dp[s]["D_old"], at7.get(s, {})) for n, s in J]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = {r["stem"]: r for r in ex.map(EPR.pairs_one, jobs)}
    tab = {}
    for s in allst:
        d = [v["diff"] for v in recs[s]["val"] if v["diff"] is not None]
        tab[s] = dict(stem=s, set=recs[s]["rows"][0]["set"] if recs[s]["rows"] else None, split=split[s], n_i=len(d),
                      m_i=float(np.median(d)) if d else None, p75_i=float(np.percentile(d, 75)) if d else None,
                      D_old=dp[s]["D_old"], D_peak=dp[s]["D_peak"], prominence=dp[s]["prominence"], n_cand=dp[s]["n"])
    res = dict(scope_stems=scopes, validation=validation(tab, scopes), dtable=list(tab.values()))
    worst = {}
    for est in ("D_old", "D_peak"):
        T = sorted([t for t in tab.values() if t["n_i"] > 0], key=lambda t: -abs(np.log(t[est] / t["m_i"])))
        worst[est] = [dict(stem=t["stem"], n_i=t["n_i"], est=t[est], m_i=t["m_i"], ratio=t[est] / t["m_i"]) for t in T[:5]]
    res["worst"] = worst
    tr = res["validation"]["train"]
    sp_ok = tr["D_peak_vs_m_i"]["spearman"] >= tr["D_old_vs_m_i"]["spearman"]
    ratio_ok = 0.8 <= tr["D_peak_vs_m_i"]["median_ratio"] <= 1.25
    adopted = "D_peak" if (sp_ok and ratio_ok) else "D_old"
    res["adoption"] = dict(spearman_ok=sp_ok, ratio_ok=ratio_ok, adopted=adopted)
    # gate: descriptors equal the first run's
    old = {}
    with open(V1 / "pairs.jsonl") as f:
        for line in f:
            r = json.loads(line)
            old[(r["image"], r["id"])] = r
    n_bad = 0
    for s in allst:
        for r in recs[s]["rows"]:
            o = old[(s, r["id"])]
            for k in ("c", "beta", "W", "w_e", "r", "pol", "cos7", "L", "R"):
                if not (r[k] == o[k] or (np.isnan(r[k]) and np.isnan(o[k]))):
                    n_bad += 1
    if n_bad:
        raise SystemExit(f"gate: {n_bad} descriptor values differ from the first run")
    # enrich with the adopted D and colour features
    iso = json.loads((SBR.OUT / "parity" / "build.json").read_text())["images"]
    alpha = {}
    for s in allst:
        nb = np.array(iso[s]["parity"]["isd_mean"])
        nb /= np.linalg.norm(nb)
        alpha[s] = float(np.arccos(np.clip(nb @ GREY, -1, 1)))
    for s in allst:
        D = dp[s][adopted]
        for r in recs[s]["rows"]:
            r["q"] = r["c"] / D
            EPR.enrich(r)
            sb = sbr[(s, r["id"])]
            r["theta"] = float(np.arctan2(sb["dperp7"], sb["dpar7"]))
            r["alpha"] = alpha[s]
            r["log_theta"] = float(np.log(r["theta"])) if r["theta"] > 0 else float("nan")
            r["log_dperp"] = float(np.log(sb["dperp7"])) if sb["dperp7"] > 0 else float("nan")
            r["strict"] = r["theta"] <= r["alpha"]
            r["split"] = split[s]
            r["D_adopted"] = D
    rows_of = lambda st: [r for s in st for r in recs[s]["rows"]]
    # item 2
    train_rows = [r for r in rows_of(scopes["train"]) if r["type"] in ("i", "m")]
    models = {k: fit(train_rows, f) for k, f in MODELS.items()}
    ev = {"train (in-sample)": scopes["train"], "val": val, "val_without_084": scopes["val_without_084"],
          "val_and_42": [s for s in val if s in s42], "val_and_38": [s for s in val if s in s38]}
    res["models"] = models
    res["model_eval"] = {k: dict(all=model_eval(models, rows_of(st), st),
                                 strict=model_eval(models, [r for r in rows_of(st) if r["strict"]], st)) for k, st in ev.items()}
    res["strict_share"] = {sc: {t: float(np.mean([r["strict"] for r in rows_of(st) if r["type"] == t]))
                                for t in ("i", "m", "b")} for sc, st in scopes.items()}
    res["b_medians"] = {sc: {f: float(np.nanmedian([r[f] for r in rows_of(st) if r["type"] == "b"]))
                             for f in ("theta", "log_dperp", "r", "beta", "q")} | {"n": sum(r["type"] == "b" for r in rows_of(st))}
                        for sc, st in scopes.items()}
    # item 3
    res["softness"] = {}
    for sc, st in scopes.items():
        R = [r for r in rows_of(st) if r["type"] in ("i", "m")]
        Rb = rows_of(st)
        ok = lambda X: [(a, b) for a, b in X if np.isfinite(a) and np.isfinite(b)]
        p1 = ok([(r["log_r"], r["beta"]) for r in R])
        p2 = ok([(r["log_r"], r["beta"]) for r in Rb])
        res["softness"][sc] = dict(spearman_logr_beta=float(spearmanr(*zip(*p1)).statistic),
                                   spearman_with_b=float(spearmanr(*zip(*p2)).statistic),
                                   steps=auc_ci([r for r in R if r["beta"] < 0.5], st, "r", -1.0),
                                   bands=auc_ci([r for r in R if r["beta"] >= 0.5], st, "r", -1.0))
    # item 4
    res["band_rules"] = {sc: band_rules(rows_of(st), st) for sc, st in scopes.items()}
    # item 5
    sp = OUT / "spot"
    sp.mkdir(parents=True, exist_ok=True)
    spot = []
    for stem, ids in EPR.SPOT.items():
        for r in recs[stem]["rows"]:
            if r["id"] in ids:
                rr = dict(r, D_full=r["D_adopted"], note=EPR.SPOT_NOTE[r["id"]], consistent_1_5=consistent(r, 1.5), thin=thin(r))
                pth = sp / f"{stem}_{r['id'].replace('=', '')}.png"
                cv2.imwrite(str(pth), EPR.profile_plot(rr, recs[stem]["prof"][r["id"]]["p"]))
                spot.append(dict(rr, plot=str(pth)))
    g84 = [dict(r, D_full=r["D_adopted"], group=SBR.group_of(r["mx"], r["my"])) for r in recs["taiwei_cui_084"]["rows"]]
    g84 = [r for r in g84 if r["group"] == "upper rail line" and r["type"] in ("i", "m")]
    grids, summ = {}, {}
    for t in ("i", "m"):
        R = sorted([r for r in g84 if r["type"] == t], key=lambda r: r["mx"])
        tiles = [EPR.profile_plot(r, recs["taiwei_cui_084"]["prof"][r["id"]]["p"], 320, 210, small=True) for r in R]
        while len(tiles) % 6:
            tiles.append(np.full((210, 320, 3), 255, np.uint8))
        pth = sp / f"taiwei_cui_084_upper_rail_line_{t}.png"
        cv2.imwrite(str(pth), np.concatenate([np.concatenate(tiles[i:i + 6], 1) for i in range(0, len(tiles), 6)], 0))
        grids[t] = str(pth)
        summ[t] = dict(n=len(R), pol_neg=float(np.mean([r["pol"] == -1 for r in R])), thin=float(np.mean([thin(r) for r in R])),
                       consistent_1_5=float(np.mean([consistent(r, 1.5) for r in R])),
                       thin_and_consistent=float(np.mean([thin(r) and consistent(r, 1.5) for r in R])),
                       q=[float(np.percentile([r["q"] for r in R], p)) for p in (25, 50, 75)],
                       r=float(np.median([r["r"] for r in R])), theta_deg=float(np.degrees(np.median([r["theta"] for r in R]))),
                       strict=float(np.mean([r["strict"] for r in R])))
    res["spot"] = dict(named=spot, g084_summary=summ, g084_grids=grids)
    with open(OUT / "pairs.jsonl", "w") as f:
        for s in allst:
            for r in recs[s]["rows"]:
                f.write(json.dumps(r) + "\n")
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("adopted:", adopted, res["adoption"])


# ================================================================ tables
def f3(x, d=3):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def cis(c):
    return "—" if not c else f"[{c[0]:.3f}, {c[1]:.3f}]"


def tables():
    R = json.loads((OUT / "results.json").read_text())
    L = ["## Item 1: estimator validation (Spearman / median ratio)", "",
         "| scope | n | old vs median | old vs P75 | peak vs median | peak vs P75 |", "|---|---|---|---|---|---|"]
    for sc, e in R["validation"].items():
        c = lambda k: f"{e[k]['spearman']:.3f} / {e[k]['median_ratio']:.2f}"
        L.append(f"| {sc} | {e['n']} | {c('D_old_vs_m_i')} | {c('D_old_vs_p75_i')} | {c('D_peak_vs_m_i')} | {c('D_peak_vs_p75_i')} |")
    L += ["", f"Adoption (train): {R['adoption']}", ""]
    for est, W in R["worst"].items():
        L += [f"Worst five, {est}: " + "; ".join(f"{w['stem']} {w['est']:.2f} vs {w['m_i']:.2f} (×{w['ratio']:.2f}, n_i {w['n_i']})" for w in W), ""]
    L += ["| image | split | n_i | i median | i P75 | D_old | D_peak | prominence | candidates |", "|---|---|---|---|---|---|---|---|---|"]
    for t in R["dtable"]:
        L.append(f"| {t['stem']} | {t['split']} | {t['n_i']} | {f3(t['m_i'],2)} | {f3(t['p75_i'],2)} | {t['D_old']:.2f} | {t['D_peak']:.2f} | "
                 f"{t['prominence']:.2f} | {t['n_cand']} |")
    L += ["", "## Item 2: models (AUC [CI]); combined − colour [paired CI]", "",
          "| eval | pairs | n i / m | colour | profile | combined | combined − colour |", "|---|---|---|---|---|---|---|"]
    for k, e in R["model_eval"].items():
        for which in ("all", "strict"):
            x = e[which]
            if "colour" not in x:
                L.append(f"| {k} | {which} | {x['n_i']} / {x['n_m']} | — | — | — | — |")
                continue
            L.append(f"| {k} | {which} | {x['n_i']} / {x['n_m']} | {x['colour']['auc']:.3f} {cis(x['colour']['ci'])} | "
                     f"{x['profile']['auc']:.3f} {cis(x['profile']['ci'])} | {x['combined']['auc']:.3f} {cis(x['combined']['ci'])} | "
                     f"{x['combined_minus_colour']['diff']:+.3f} {cis(x['combined_minus_colour']['ci'])} |")
    m = R["models"]["combined"]
    L += ["", f"Combined model (train n {m['n']}, dropped {m['n_dropped']})", "", "| feature | mean | SD | coef std | coef orig |", "|---|---|---|---|---|"]
    for i, f in enumerate(m["features"]):
        L.append(f"| {f} | {m['mean'][i]:.3f} | {m['sd'][i]:.3f} | {m['coef_std'][i]:+.3f} | {m['coef_orig'][i]:+.4f} |")
    L.append(f"| intercept | | | {m['intercept_std']:+.3f} | {m['intercept_orig']:+.4f} |")
    for k in ("colour", "profile"):
        mm = R["models"][k]
        L.append(f"\n{k} model: n {mm['n']}, dropped {mm['n_dropped']}, coef std " + ", ".join(f"{f} {c:+.3f}" for f, c in zip(mm["features"], mm["coef_std"])))
    L += ["", "Strict-subset share (θ ≤ α): " + "; ".join(f"{sc} i {e['i']:.3f} m {e['m']:.3f} b {e['b']:.3f}" for sc, e in R["strict_share"].items()), "",
          "b medians: " + "; ".join(f"{sc} (n {e['n']}): θ {np.degrees(e['theta']):.1f}°, r {e['r']:.2f}, β {e['beta']:.2f}, q {e['q']:.2f}" for sc, e in R["b_medians"].items())]
    L += ["", "## Item 3: softness", "", "| scope | ρ(log r, β) i+m | with b | −r AUC steps (n i/m) | −r AUC bands (n i/m) |", "|---|---|---|---|---|"]
    for sc, e in R["softness"].items():
        L.append(f"| {sc} | {e['spearman_logr_beta']:+.3f} | {e['spearman_with_b']:+.3f} | {f3(e['steps']['auc'])} {cis(e['steps'].get('ci'))} "
                 f"({e['steps']['n_i']}/{e['steps']['n_m']}) | {f3(e['bands']['auc'])} {cis(e['bands'].get('ci'))} ({e['bands']['n_i']}/{e['bands']['n_m']}) |")
    L += ["", "## Item 4: thin bands, three rules", "",
          "| scope | tol | thin i / m | i consistent | m consistent | gated recall i [CI] | gated catch m [CI] |", "|---|---|---|---|---|---|---|"]
    for sc, e in R["band_rules"].items():
        for t, x in e["tol"].items():
            g = x["rules"]["gated band prior"]
            cc = x.get("gated_ci", {})
            L.append(f"| {sc} | {t} | {e['n_i']} / {e['n_m']} | {f3(x['frac_i_consistent'],2)} | {f3(x['frac_m_consistent'],2)} | "
                     f"{f3(g['recall_i'],2)} {cis(cc.get('recall_i'))} | {f3(g['catch_m'],2)} {cis(cc.get('catch_m'))} |")
    L += ["", "(no band prior: recall 1, catch 0; ungated: recall 0, catch 1, in every scope)", "",
          "## Item 5: spot checks", "", "| image | id | type | note | θ° | α° | β | pol | W | w_e | c | D | q | r | thin | consistent 1.5 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in R["spot"]["named"]:
        L.append(f"| {r['image'][-3:]} | {r['id']} | {r['type']} | {r['note']} | {np.degrees(r['theta']):.2f} | {np.degrees(r['alpha']):.2f} | "
                 f"{r['beta']:.2f} | {r['pol']:+.0f} | {r['W']:.1f}{'+' if r['W_cens'] else ''} | {r['w_e']:.1f} | {r['c']:.3f} | "
                 f"{r['D_adopted']:.3f} | {r['q']:.2f} | {r['r']:.2f} | {r['thin']} | {r['consistent_1_5']} |")
    L += ["", "| 084 upper rail line | n | pol −1 | thin | consistent 1.5 | thin & consistent | q q25/q50/q75 | r q50 | θ° q50 | strict |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for t, x in R["spot"]["g084_summary"].items():
        L.append(f"| {t} | {x['n']} | {x['pol_neg']:.2f} | {x['thin']:.2f} | {x['consistent_1_5']:.2f} | {x['thin_and_consistent']:.2f} | "
                 f"{x['q'][0]:.2f}/{x['q'][1]:.2f}/{x['q'][2]:.2f} | {x['r']:.2f} | {x['theta_deg']:.2f} | {x['strict']:.2f} |")
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("written", OUT / "tables.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dpeak", "run", "tables"])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if a.cmd == "dpeak":
        dpeak(a.workers)
    elif a.cmd == "run":
        run(a.workers)
    else:
        tables()


if __name__ == "__main__":
    main()
