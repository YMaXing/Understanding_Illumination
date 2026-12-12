#!/usr/bin/env python3
"""Signed lightness cue (METRICS.md "Signed lightness cue on the Sobel-base caches"). log_chromaticity env:

    illumination_edge/run.sh signed_lightness_run.py run [--workers 16]
    illumination_edge/run.sh signed_lightness_run.py tables

Reads the rerun's pairs (outputs/edge_profile_v2/pairs.jsonl), the Sobel-base k = 7 caches and the ISD maps. OpenCV and
numpy only on image data.
"""

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import common as C
import edge_profile_run as EPR
import sobel_base_run as SBR

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from edges import signed_lightness as SL   # noqa: E402
from edges import sobel_base as SB         # noqa: E402

OUT = C.OUT / "signed_lightness"
V2 = C.OUT / "edge_profile_v2"
S_TAN = np.arange(-3.0, 3.0 + 1e-9, 0.5)
MODELS = {"colour": ("log_theta", "log_dperp"),
          "colour+signed": ("log_theta", "log_dperp", "ell_c", "c_out"),
          "interaction": ("log_theta", "log_dperp", "ell_c", "c_out", "log_r", "beta", "log_q", "abs_log_q", "logr_1mb",
                          "pol_beta", "alq_1mb")}
TAN_MODELS = {"colour": ("log_theta_t", "log_dperp_t"), "colour+signed": ("log_theta_t", "log_dperp_t", "ell_t_c", "c_out_t")}
THR = (0.0, 0.01, 0.02, 0.03, 0.05)
QS = (5, 10, 25, 50, 75, 90, 95)
SPOT_IDS = {"taiwei_cui_075": ["t=1794166422173", "t=1794166444532", "t=1794171635191", "t=1794171617879", "t=1794171590032",
                               "t=1794171588342", "t=1794166135247"],
            "taiwei_cui_070": ["t=1794176887209", "t=1794165897383"]}


def colour_of(vbar, n):
    vbar, n = np.asarray(vbar, float), np.asarray(n, float)
    vn = vbar @ n
    dperp = float(np.linalg.norm(vbar - vn * n))
    return float(np.arctan2(dperp, abs(vn))), dperp


def image_one(job):
    cv2.setNumThreads(1)
    stem, rows = job
    c7 = SB.read_cache(SBR.CACHE, stem, 7)[0]
    img = SB.load_rgb(SBR.img_path(stem))
    isd = SB.load_isd(SBR.isd_path(stem), img.shape).astype(np.float64)
    isd /= np.linalg.norm(isd, axis=-1, keepdims=True)
    alpha_px = np.arccos(np.clip(isd @ SL.G, -1, 1))
    v = np.ascontiguousarray(c7["v"], np.float32)
    vm = np.ascontiguousarray(c7["vmag"], np.float32)
    out = []
    for r in rows:
        y, x = r["at"]
        n = isd[y, x]
        vx = c7["v"][y, x].astype(np.float64)
        f = SL.features(vx, n)
        th, dp = colour_of(vx, n)
        a = float(c7["e_angle"][y, x])
        X = (x - S_TAN * np.sin(a)).astype(np.float32)[None, :]
        Y = (y + S_TAN * np.cos(a)).astype(np.float32)[None, :]
        vs = cv2.remap(v, X, Y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)[0].astype(np.float64)
        ws = cv2.remap(vm, X, Y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)[0].astype(np.float64)
        sg = np.sign(vs @ n)
        sg[sg == 0] = 1
        vbar = (ws[:, None] * sg[:, None] * vs).sum(0) / ws.sum() if ws.sum() > 0 else np.zeros(3)
        ft = SL.features(vbar, n)
        tht, dpt = colour_of(vbar, n)
        out.append(dict(image=stem, id=r["id"], alpha_px=float(f["alpha"]), ell=float(f["ell"]), c_out=float(f["c_out"]),
                        theta_check=th, dperp_check=dp, ell_t=float(ft["ell"]), c_out_t=float(ft["c_out"]), theta_t=tht, dperp_t=dpt))
    return stem, out, float(np.median(alpha_px))


def ci(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None


def fit(rows, feats):
    X = np.array([[r[f] for f in feats] for r in rows], float)
    y = np.array([r["type"] == "i" for r in rows], float)
    ok = np.isfinite(X).all(1)
    X, y = X[ok], y[ok]
    mu, sd = X.mean(0), X.std(0)
    w, b = EPR.fit_logreg((X - mu) / sd, y)
    return dict(features=list(feats), n=int(len(y)), n_dropped=int((~ok).sum()), mean=mu.tolist(), sd=sd.tolist(), coef_std=w.tolist(),
                intercept_std=float(b), coef_orig=(w / sd).tolist(), intercept_orig=float(b - (w * mu / sd).sum()))


def score(m, rows):
    X = np.array([[r[f] for f in m["features"]] for r in rows], float)
    return ((X - np.array(m["mean"])) / np.array(m["sd"])) @ np.array(m["coef_std"]) + m["intercept_std"]


def evaluate(models, rows, stems, union):
    R = [r for r in rows if r["type"] in ("i", "m") and all(np.isfinite(r[f]) for f in union)]
    y = np.array([r["type"] == "i" for r in R])
    out = dict(n_i=int(y.sum()), n_m=int((~y).sum()), n_dropped=sum(r["type"] in ("i", "m") for r in rows) - len(R))
    if y.all() or not y.any():
        return out
    S = {k: score(m, R) for k, m in models.items()}
    idx_of = {s: i for i, s in enumerate(stems)}
    img = np.array([idx_of[r["image"]] for r in R])
    by = [np.flatnonzero(img == j) for j in range(len(stems))]
    pt = {k: SBR.auc(s[y], s[~y]) for k, s in S.items()}
    bs = {k: [] for k in S}
    for b in np.random.default_rng(0).integers(0, len(stems), (2000, len(stems))):
        ix = np.concatenate([by[j] for j in b])
        yy = y[ix]
        if yy.all() or not yy.any():
            continue
        for k, s in S.items():
            bs[k].append(SBR.auc(s[ix][yy], s[ix][~yy]))
    out["models"] = {k: dict(auc=pt[k], ci=ci(bs[k])) for k in S}
    out["minus_colour"] = {}
    for k in S:
        if k == "colour":
            continue
        d = np.array(bs[k]) - np.array(bs["colour"])
        out["minus_colour"][k] = dict(diff=pt[k] - pt["colour"], ci=ci(d), n_boot=len(d),
                                      thresholds={str(t): dict(point_ge=bool(pt[k] - pt["colour"] >= t), ci_low_ge=bool(ci(d)[0] >= t),
                                                               share_ge=float(np.mean(d >= t))) for t in THR})
    return out


def auc_ci(rows, stems, key, sign):
    I = [(r["image"], sign * r[key]) for r in rows if r["type"] == "i" and np.isfinite(r[key])]
    M = [(r["image"], sign * r[key]) for r in rows if r["type"] == "m" and np.isfinite(r[key])]
    a = SBR.auc([v for _, v in I], [v for _, v in M])
    if a is None:
        return dict(auc=None, n_i=len(I), n_m=len(M))
    pi = {s: [v for t, v in I if t == s] for s in stems}
    pm = {s: [v for t, v in M if t == s] for s in stems}
    bs = [SBR.auc([v for j in b for v in pi[stems[j]]], [v for j in b for v in pm[stems[j]]])
          for b in np.random.default_rng(0).integers(0, len(stems), (2000, len(stems)))]
    return dict(auc=a, ci=ci(bs), n_i=len(I), n_m=len(M))


def quant(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    return {f"q{q}": float(np.percentile(v, q)) for q in QS} if len(v) else None


def run(workers):
    rows = [json.loads(l) for l in open(V2 / "pairs.jsonl")]
    by = {}
    for r in rows:
        by.setdefault(r["image"], []).append(r)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res_img = list(ex.map(image_one, list(by.items())))
    extra = {(o["image"], o["id"]): o for _, out, _ in res_img for o in out}
    alpha_med = {s: a for s, _, a in res_img}
    nan_frame = 0
    max_dth = 0.0
    for r in rows:
        e = extra[(r["image"], r["id"])]
        r.update(e)
        max_dth = max(max_dth, abs(e["theta_check"] - r["theta"]))
        nan_frame += not np.isfinite(e["ell"])
        r["ell_c"] = float(np.clip(r["ell"], -3, 3)) if np.isfinite(r["ell"]) else float("nan")
        r["ell_t_c"] = float(np.clip(r["ell_t"], -3, 3)) if np.isfinite(r["ell_t"]) else float("nan")
        r["logr_1mb"] = r["log_r"] * (1 - r["beta"])
        r["pol_beta"] = r["pol"] * r["beta"]
        r["alq_1mb"] = r["abs_log_q"] * (1 - r["beta"])
        r["log_theta_t"] = float(np.log(r["theta_t"])) if r["theta_t"] > 0 else float("nan")
        r["log_dperp_t"] = float(np.log(r["dperp_t"])) if r["dperp_t"] > 0 else float("nan")
    if max_dth > 1e-6:
        raise SystemExit(f"gate: theta recomputed from the cache differs from the rerun's by {max_dth}")
    J = SBR.jobs()
    split = SBR.split_map()
    s42 = [s for n, s in J if n != "draw54"]
    s38 = [s for n, s in J if n == "draw54"]
    allst = s42 + s38
    val = [s for s in allst if split[s] == "val"]
    scopes = {"the42": s42, "the38": s38, "train": [s for s in allst if split[s] == "train"], "val": val,
              "val_without_084": [s for s in val if s != "taiwei_cui_084"], "all80": allst}
    rows_of = lambda st: [r for r in rows if r["image"] in set(st)]
    train_rows = [r for r in rows_of(scopes["train"]) if r["type"] in ("i", "m")]
    models = {k: fit(train_rows, f) for k, f in MODELS.items()}
    union = sorted({f for f in sum(MODELS.values(), ())})
    ev = {"train (in-sample)": scopes["train"], "val": val, "val_without_084": scopes["val_without_084"],
          "val_and_42": [s for s in val if s in s42], "val_and_38": [s for s in val if s in s38]}
    res = dict(n_frame_nan=nan_frame, theta_gate_max_abs=max_dth, models=models, alpha_median=alpha_med,
               clipped={t: float(np.mean([abs(r["ell"]) > 3 for r in rows if r["type"] == t and np.isfinite(r["ell"])]))
                        for t in ("i", "m", "b")})
    res["eval"] = {k: dict(all=evaluate(models, rows_of(st), st, union),
                           strict=evaluate(models, [r for r in rows_of(st) if r["strict"]], st, union)) for k, st in ev.items()}
    res["univariate_strict"] = {sc: {"-ell": auc_ci([r for r in rows_of(st) if r["strict"]], st, "ell", -1.0),
                                     "-c_out": auc_ci([r for r in rows_of(st) if r["strict"]], st, "c_out", -1.0)}
                                for sc, st in scopes.items()}
    res["ell_quantiles"] = {sc: {w: {t: dict(n=len(R), nan=int(sum(not np.isfinite(r["ell"]) for r in R)),
                                             outside3=float(np.mean([abs(r["ell"]) > 3 for r in R if np.isfinite(r["ell"])])) if R else None,
                                             q=quant([r["ell"] for r in R]), c_out=quant([r["c_out"] for r in R]))
                                     for t in ("i", "m", "b") for R in [[r for r in rows_of(st) if r["type"] == t and (w == "all" or r["strict"])]]}
                                 for w in ("all", "strict")} for sc, st in scopes.items()}
    # alpha terciles (per-image median of per-pixel alpha, all 80)
    med = np.array([alpha_med[s] for s in allst])
    c1, c2 = np.percentile(med, [100 / 3, 200 / 3])
    terc = {s: int(alpha_med[s] > c1) + int(alpha_med[s] > c2) for s in allst}
    res["alpha_terciles"] = dict(cuts_deg=[float(np.degrees(c1)), float(np.degrees(c2))], by={})
    for t in range(3):
        st = [s for s in val if terc[s] == t]
        two = {k: models[k] for k in ("colour", "colour+signed")}
        res["alpha_terciles"]["by"][str(t)] = dict(n_val_images=len(st), stems=st,
                                                   alpha_deg_range=[float(np.degrees(min(alpha_med[s] for s in st))), float(np.degrees(max(alpha_med[s] for s in st)))] if st else None,
                                                   all=evaluate(two, rows_of(st), st, union) if st else None,
                                                   strict=evaluate(two, [r for r in rows_of(st) if r["strict"]], st, union) if st else None)
    # tangent-averaged variant
    tmodels = {k: fit(train_rows, f) for k, f in TAN_MODELS.items()}
    tunion = sorted({f for f in sum(TAN_MODELS.values(), ())})
    res["tangent"] = dict(models=tmodels, eval={k: dict(all=evaluate(tmodels, rows_of(st), st, tunion),
                                                        strict=evaluate(tmodels, [r for r in rows_of(st) if r["strict"]], st, tunion))
                                               for k, st in ev.items()})
    # spot checks
    keep = ("image", "id", "type", "alpha_px", "alpha", "theta", "ell", "c_out", "ell_t", "c_out_t", "theta_t", "cos7", "beta", "pol", "q")
    res["spot"] = [{k: r[k] for k in keep} for st, ids in SPOT_IDS.items() for i in ids for r in rows if r["image"] == st and r["id"] == i]
    g = [r for r in rows if r["image"] == "taiwei_cui_084" and r["type"] in ("i", "m") and SBR.group_of(r["mx"], r["my"]) == "upper rail line"]
    res["g084"] = {t: dict(n=sum(r["type"] == t for r in g), **{f: [float(np.percentile([r[f] for r in g if r["type"] == t], p)) for p in (25, 50, 75)]
                                                              for f in ("alpha_px", "theta", "ell", "c_out", "ell_t")})
                   for t in ("i", "m")}
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "pairs.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("colour val AUC (all):", res["eval"]["val"]["all"]["models"]["colour"]["auc"])


def f3(x, d=3):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def cis(c):
    return "—" if not c else f"[{c[0]:+.3f}, {c[1]:+.3f}]"


def tables():
    R = json.loads((OUT / "results.json").read_text())
    L = [f"frame NaN: {R['n_frame_nan']}; θ gate max |Δ| {R['theta_gate_max_abs']:.2e}; |ℓ| > 3 share: {R['clipped']}", "",
         "## Decision summary: Δ = colour+signed − colour", "",
         "| comparison | eval | n i / m | Δ | CI | " + " | ".join(f"t={t}: point / CI-low / share" for t in THR) + " |",
         "|---|---|---|---|---|" + "---|" * len(THR)]
    for lab, ek, w in (("PRIMARY", "val", "strict"), ("secondary", "val", "all"), ("primary, −084", "val_without_084", "strict"),
                       ("secondary, −084", "val_without_084", "all")):
        e = R["eval"][ek][w]
        d = e["minus_colour"]["colour+signed"]
        L.append(f"| {lab} | {ek} {w} | {e['n_i']} / {e['n_m']} | {d['diff']:+.4f} | {cis(d['ci'])} | " + " | ".join(
            f"{'Y' if d['thresholds'][str(t)]['point_ge'] else 'n'} / {'Y' if d['thresholds'][str(t)]['ci_low_ge'] else 'n'} / {d['thresholds'][str(t)]['share_ge']:.3f}"
            for t in THR) + " |")
    L += ["", "## AUC table (CI) and model − colour (paired CI)", "",
          "| eval | pairs | n i / m | colour | colour+signed | interaction | signed − colour | interaction − colour |", "|---|---|---|---|---|---|---|---|"]
    for k, e in R["eval"].items():
        for w in ("all", "strict"):
            x = e[w]
            m, d = x["models"], x["minus_colour"]
            L.append(f"| {k} | {w} | {x['n_i']} / {x['n_m']} | " + " | ".join(f"{m[mm]['auc']:.3f} {cis(m[mm]['ci'])}" for mm in MODELS)
                     + f" | {d['colour+signed']['diff']:+.3f} {cis(d['colour+signed']['ci'])} | {d['interaction']['diff']:+.3f} {cis(d['interaction']['ci'])} |")
    L += ["", "## Univariate on the strict subset (i positive)", "", "| scope | −ℓ AUC (n i/m) | −c_out AUC |", "|---|---|---|"]
    for sc, e in R["univariate_strict"].items():
        L.append(f"| {sc} | {f3(e['-ell']['auc'])} {cis(e['-ell'].get('ci'))} ({e['-ell']['n_i']}/{e['-ell']['n_m']}) | {f3(e['-c_out']['auc'])} {cis(e['-c_out'].get('ci'))} |")
    L += ["", "## ℓ quantiles (unclipped)", "", "| scope | pairs | type | n | NaN | |ℓ|>3 | " + " | ".join(f"q{q}" for q in QS) + " | c_out q50 |",
          "|---|---|---|---|---|---|" + "---|" * len(QS) + "---|"]
    for sc, e in R["ell_quantiles"].items():
        for w, ee in e.items():
            for t, x in ee.items():
                if not x["q"]:
                    continue
                L.append(f"| {sc} | {w} | {t} | {x['n']} | {x['nan']} | {x['outside3']:.3f} | " + " | ".join(f"{x['q'][f'q{q}']:.2f}" for q in QS) + f" | {x['c_out']['q50']:.3f} |")
    at = R["alpha_terciles"]
    L += ["", f"## α terciles (cuts {at['cuts_deg'][0]:.2f}°, {at['cuts_deg'][1]:.2f}°): Δ = colour+signed − colour on val", "",
          "| tercile | val images | α range ° | all: n i/m, Δ [CI] | strict: n i/m, Δ [CI] |", "|---|---|---|---|---|"]
    for t, x in at["by"].items():
        cell = lambda e: "—" if not e or "minus_colour" not in e else f"{e['n_i']}/{e['n_m']}, {e['minus_colour']['colour+signed']['diff']:+.3f} {cis(e['minus_colour']['colour+signed']['ci'])}"
        L.append(f"| {t} | {x['n_val_images']} | {x['alpha_deg_range'][0]:.1f}–{x['alpha_deg_range'][1]:.1f} | {cell(x['all'])} | {cell(x['strict'])} |")
    for k in ("colour", "colour+signed"):
        m = R["models"][k]
        L += ["", f"## Coefficients: {k} (train n {m['n']}, dropped {m['n_dropped']})", "", "| feature | mean | SD | std | orig |", "|---|---|---|---|---|"]
        for i, f in enumerate(m["features"]):
            L.append(f"| {f} | {m['mean'][i]:.3f} | {m['sd'][i]:.3f} | {m['coef_std'][i]:+.3f} | {m['coef_orig'][i]:+.4f} |")
        L.append(f"| intercept | | | {m['intercept_std']:+.3f} | {m['intercept_orig']:+.4f} |")
    m = R["models"]["interaction"]
    L.append("\ninteraction (information): " + ", ".join(f"{f} {c:+.3f}" for f, c in zip(m["features"], m["coef_std"])))
    L += ["", "## Tangent-averaged variant", "", "| eval | pairs | n i / m | colour_t | colour+signed_t | Δ [CI] |", "|---|---|---|---|---|---|"]
    for k, e in R["tangent"]["eval"].items():
        for w in ("all", "strict"):
            x = e[w]
            L.append(f"| {k} | {w} | {x['n_i']} / {x['n_m']} | {x['models']['colour']['auc']:.3f} | {x['models']['colour+signed']['auc']:.3f} | "
                     f"{x['minus_colour']['colour+signed']['diff']:+.3f} {cis(x['minus_colour']['colour+signed']['ci'])} |")
    L += ["", "## Spot checks", "", "| image | id | type | α px ° | α img ° | θ ° | ℓ | c_out | ℓ tangent | c_out tangent | β | pol | q |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in R["spot"]:
        L.append(f"| {r['image'][-3:]} | {r['id']} | {r['type']} | {np.degrees(r['alpha_px']):.2f} | {np.degrees(r['alpha']):.2f} | {np.degrees(r['theta']):.2f} | "
                 f"{r['ell']:+.2f} | {r['c_out']:.3f} | {r['ell_t']:+.2f} | {r['c_out_t']:.3f} | {r['beta']:.2f} | {r['pol']:+.0f} | {r['q']:.2f} |")
    L += ["", "| 084 upper rail line | n | α px ° q25/50/75 | θ ° | ℓ | c_out | ℓ tangent |", "|---|---|---|---|---|---|---|"]
    for t, x in R["g084"].items():
        fm = lambda v, deg=False: "/".join(f"{np.degrees(a) if deg else a:.2f}" for a in v)
        L.append(f"| {t} | {x['n']} | {fm(x['alpha_px'], True)} | {fm(x['theta'], True)} | {fm(x['ell'])} | {fm(x['c_out'])} | {fm(x['ell_t'])} |")
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("written", OUT / "tables.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "tables"])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    run(a.workers) if a.cmd == "run" else tables()


if __name__ == "__main__":
    main()
