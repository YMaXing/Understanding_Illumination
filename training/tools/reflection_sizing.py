#!/usr/bin/env python3
"""Reflection / gloss sizing (METRICS.md "Reflection / gloss sizing"; ANALYSIS ONLY). Grader env, CPU:

    training/grade.sh tools/reflection_sizing.py grade      # configuration 3 on all80 through pipeline_eval.grade; sanity
    training/grade.sh tools/reflection_sizing.py analyze    # subsets, ceiling, mechanism, per-image, Stage 1 by subset
    training/grade.sh tools/reflection_sizing.py dms        # DMS46 agreement (no score)
    training/grade.sh tools/reflection_sizing.py kit        # labelling kit for the 17 glossy images (labels nothing)

Reads only: configuration 3's cached optimum (training checkout), the pipeline study's manifests and Stage 1 rows,
the Phase 7 metal / glass cache, configuration 3's stored pair relaxation, the DMS46 maps and the Phase 8i PNGs.
Writes only training/outputs/reflection_sizing/ in this worktree. Never test: the grader refuses it, and every stem is
checked against split100 (train / val).
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
import pipeline_eval as PE  # noqa: E402

PROJ = PP.root("project")  # project folder (project_paths.py)
OUT = CM.OUT / "reflection_sizing"
RUN = "configuration_3_e2e"          # no manifest of this name: the hash check is base_hash_check() below
REF_S1 = "a_cfg3.g_none.r_frozen"     # Stage 1 reference (the GPU session's 20k solve)
CFG3_DIR = PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M" / "e2e_cfg3"
METAL = PP.legacy("codebase") / "training" / "outputs" / "phase7" / "m_classes_metal.json"
METAL_SHA = "07b5cea63b51eeeef2880bee7a117748bbe5e6ce94686312b3b25ebf6ead413f"
VERD = PP.legacy("codebase-pipeline") / "edge_pipeline" / "outputs" / "pipeline_study" / "weights" / "export_pairs.json"
VERD_SHA = "52c3bd0bea58ea45da73845f35818527925eed04c98894e2f3ed87f3b803b3f0"
STAGE1 = PE.SHARED / "eval" / "stage1" / "rows.json"
DMS = PP.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs" / "phase8j" / "ext" / "dms46"
PNG = PP.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs" / "phase8i" / "sam" / "png"
ANN = CM.METRICS / "annotations"
B, SEED = 10000, 0
TS, T0 = 0.30, 0.10
TAUS = (TS, T0)
KINDS = ("i", "m", "s_random", "d_R")
RHO = 0.5
X084 = "taiwei_cui_084"
DMS_SET = {18: "Glass", 22: "Metal", 23: "Mirror"}          # model label k = taxonomy index dms46[k] (inference.py)
SANITY = {"val": 0.355, "val_without_084": 0.347}
SUBSETS = ("all", "non_glossy", "glossy", "glossy_metal_glass", "glossy_other", "metal_glass_any")
SUB_NAME = {"all": "all pairs", "non_glossy": "pairs on non-glossy images", "glossy": "pairs on glossy images",
            "glossy_metal_glass": "metal / glass pairs on glossy images", "glossy_other": "other pairs on glossy images",
            "metal_glass_any": "metal / glass pairs on any image"}
VERDICTS = {"i": ("handled correctly", "missed illumination boundary"), "m": ("handled correctly", "wrongly relaxed")}


def sha(p):
    return CM.sha256(p)


def tv_stems():
    st = CM.split_table()
    stems = json.loads(PE.SETS.read_text())["sets"]["all80"]
    for s in stems:
        CM.assert_allowed(s)
        if st[s]["split"] not in ("train", "val"):
            raise SystemExit(f"{s}: not train / val")
    return stems


# ---------------------------------------------------------------- grade + sanity
def cmd_grade(a):
    PE.RUN_DIRS[RUN] = CFG3_DIR
    stems = tv_stems()
    hc = base_hash_check(stems)
    rows, checks = PE.grade([RUN], stems, PE.SHARED / "runs", "all80")
    rec = checks[RUN]
    caps = sorted({str(v.get("cap")) for k, v in rec.items() if not k.startswith("_")})
    hash_ok = {k: v.get("bundle_hash_ok") for k, v in rec.items() if not k.startswith("_")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rows_cfg3.json").write_text(json.dumps(rows[RUN]))
    (OUT / "grade_checks.json").write_text(json.dumps(dict(base_hash_check=hc, caps=caps, n_images=len(hash_ok),
                                                           bundle_hash_ok=sorted(set(map(str, hash_ok.values()))),
                                                           warnings=rec.get("_warnings"), files={k: v["file"] for k, v in rec.items() if not k.startswith("_")}), indent=1))
    sanity(rows[RUN])


def base_hash_check(stems):
    """Each e2e_cfg3 solve's content hash equals the canonical configuration-3 bundle's, as recorded in the pipeline
    study's a_cfg3.g_none.r_frozen bundle (meta pipeline_study.base.content_hash; that bundle's own hash differs by its
    added meta block only)."""
    bad = []
    for s in stems:
        rec = json.loads((CFG3_DIR / s / f"{s}_optimum.json").read_text())
        b = json.loads((PE.SHARED / "bundles" / REF_S1 / f"{s}.json").read_text())
        if rec["content_hash"] != b["pipeline_study"]["base"]["content_hash"] or not (CFG3_DIR / s / f"{s}_optimum.npz").exists():
            bad.append(s)
    if bad:
        raise SystemExit(f"e2e_cfg3 solves whose content hash is not configuration 3's canonical bundle: {bad}")
    return dict(n=len(stems), all_equal=True)


def sanity(rows):
    st = CM.split_table()
    val = [s for s in rows if st[s]["split"] == "val"]
    got = {}
    for nm, sc in (("val", val), ("val_without_084", [s for s in val if s != X084])):
        got[nm] = float(PE.stats(PE.per_image(rows, sc).sum(0))[f"Split@{TS:.2f}"])
    ok = all(round(got[k], 3) == v for k, v in SANITY.items())
    res = dict(expected=SANITY, got=got, passed=ok,
               source_expected="DECISIONS.md 2026-11-30 Phase 7m Part L (configuration 3, Part L optima, cap 40,000)",
               source_got=f"pipeline_eval.grade on {CFG3_DIR} (Part M e2e_cfg3, cap 40,000)")
    (OUT / "sanity.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    if not ok:
        raise SystemExit("SANITY FAILED: configuration 3's val split error does not reproduce; stop")


# ---------------------------------------------------------------- pair table
def load_pairs():
    rows = json.loads((OUT / "rows_cfg3.json").read_text())
    if not json.loads((OUT / "sanity.json").read_text())["passed"]:
        raise SystemExit("sanity not passed")
    st = CM.split_table()
    if sha(METAL) != METAL_SHA or sha(VERD) != VERD_SHA:
        raise SystemExit("an input's SHA-256 differs from the registered one")
    metal = {tuple(k.split("|")) for k in json.loads(METAL.read_text())["metal"]}
    verd = json.loads(VERD.read_text())
    P = []
    for s, R in rows.items():
        g = bool(st[s].get("glossy_pool"))
        vd = {r["id"]: r for r in verd[s]["a_cfg3"]}
        ann = {p["id"]: p for p in json.loads((ANN / f"{s}.json").read_text())["pairs"]}
        for r in R:
            if r["id"] not in ann:
                raise SystemExit(f"{s} {r['id']}: not in the annotation file")
            p = ann[r["id"]]
            v = vd.get(r["id"])
            k = r["kind"]
            base = k[0] if k[0] in "imbsd" else k
            verdict = None
            if v is not None and base in VERDICTS:
                relaxed = v["value"] >= RHO
                verdict = VERDICTS[base][0] if (relaxed == (base == "i")) else VERDICTS[base][1]
            P.append(dict(image=s, id=r["id"], kind=k, type=p["type"], split=st[s]["split"],
                          group="the38" if st[s]["set"] == "draw54" else "the42", glossy=g, metal_glass=(s, r["id"]) in metal,
                          relaxation=None if v is None else v["value"], verdict=verdict,
                          A=p["A"], B=p["B"], **{f"el{t:.2f}": r[f"el{t:.2f}"] for t in TAUS}, **{f"fail{t:.2f}": r[f"fail{t:.2f}"] for t in TAUS}))
    return P


def in_subset(p, sub):
    return dict(all=True, non_glossy=not p["glossy"], glossy=p["glossy"], glossy_metal_glass=p["glossy"] and p["metal_glass"],
                glossy_other=p["glossy"] and not p["metal_glass"], metal_glass_any=p["metal_glass"])[sub]


# ---------------------------------------------------------------- per-image feature matrix and bootstrap
def features(P, images):
    """Columns: (sub, τ, kind, 'fail' | 'el'); ('mech', τ, kind, verdict, mg) failing counts on glossy images;
    ('nimg', sub, τ) = 1 if the image has an eligible pair of the subset."""
    by = {s: [] for s in images}
    for p in P:
        if p["image"] in by:
            by[p["image"]].append(p)
    cols = []
    for sub in SUBSETS:
        for t in TAUS:
            for k in KINDS:
                cols += [(sub, t, k, "fail"), (sub, t, k, "el")]
            cols.append(("nimg", sub, t))
    for t in TAUS:
        for k in ("i", "m"):
            for v in (*VERDICTS[k], None):
                for mg in (True, False):
                    cols.append(("mech", t, k, v, mg))
    ix = {c: j for j, c in enumerate(cols)}
    A = np.zeros((len(images), len(cols)))
    for n, s in enumerate(images):
        for p in by[s]:
            for t in TAUS:
                el, fl = p[f"el{t:.2f}"], p[f"fail{t:.2f}"]
                if not el or p["kind"] not in KINDS:
                    continue
                for sub in SUBSETS:
                    if in_subset(p, sub):
                        A[n, ix[(sub, t, p["kind"], "el")]] += 1
                        A[n, ix[(sub, t, p["kind"], "fail")]] += fl
                        A[n, ix[("nimg", sub, t)]] = 1
                if fl and p["glossy"] and p["kind"] in ("i", "m"):
                    A[n, ix[("mech", t, p["kind"], p["verdict"], p["metal_glass"])]] += 1
    return A, ix


def counts_matrix(n):
    idx = np.random.default_rng(SEED).integers(0, n, (B, n))
    C = np.zeros((B, n))
    for b in range(B):
        C[b] = np.bincount(idx[b], minlength=n)
    return C


def div(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def metrics(S, ix):
    """S: (..., F) summed counts. Returns {name: array}."""
    g = lambda *c: S[..., ix[c]]
    out = {}
    for t in TAUS:
        eli, elm = g("all", t, "i", "el"), g("all", t, "m", "el")
        fai, fam = g("all", t, "i", "fail"), g("all", t, "m", "fail")
        for sub in SUBSETS:
            er = {k: div(g(sub, t, k, "fail"), g(sub, t, k, "el")) for k in KINDS}
            pre = f"{sub}@{t:.2f}"
            out[f"{pre}|split"] = 50 * (er["i"] + er["m"])
            out[f"{pre}|leak"] = 100 * er["s_random"]
            out[f"{pre}|long_range"] = 100 * er["d_R"]
            out[f"{pre}|ER_i"] = 100 * er["i"]
            out[f"{pre}|ER_m"] = 100 * er["m"]
            for k in KINDS:
                out[f"{pre}|share_{k}"] = 100 * div(g(sub, t, k, "fail"), g("all", t, k, "fail"))
            gain = 50 * (div(g(sub, t, "i", "fail"), eli) + div(g(sub, t, "m", "fail"), elm))
            out[f"{pre}|gain"] = gain
            out[f"{pre}|ceiling"] = 50 * (div(fai - g(sub, t, "i", "fail"), eli) + div(fam - g(sub, t, "m", "fail"), elm))
        for nm in ("split", "leak", "long_range", "ER_i", "ER_m", "gain"):
            out[f"glossy_minus_non_glossy@{t:.2f}|{nm}"] = out[f"glossy@{t:.2f}|{nm}"] - out[f"non_glossy@{t:.2f}|{nm}"]
        tot = 0
        hand = 0
        for k, den in (("i", eli), ("m", elm)):
            for v in (*VERDICTS[k], None):
                for mg in (True, False):
                    w = 50 * div(g("mech", t, k, v, mg), den)
                    out[f"mech@{t:.2f}|{k}|{v}|{'metal_glass' if mg else 'other'}"] = w
                    tot = tot + w
                    if v == "handled correctly":
                        hand = hand + w
        out[f"mech@{t:.2f}|total"] = tot
        out[f"mech@{t:.2f}|share_handled"] = 100 * div(hand, tot)
    return out


def ci(x):
    x = np.asarray(x, float)
    f = x[np.isfinite(x)]
    return ([float(v) for v in np.percentile(f, [2.5, 97.5])] if len(f) else [None, None]), int(len(x) - len(f))


def scope_result(P, images):
    A, ix = features(P, images)
    v = metrics(A.sum(0), ix)
    bt = metrics(counts_matrix(len(images)) @ A, ix)
    res = {}
    for k in v:
        c, dropped = ci(bt[k])
        res[k] = dict(value=None if not np.isfinite(v[k]) else float(v[k]), ci=c, dropped=dropped)
    n = {}
    for sub in SUBSETS:
        for t in TAUS:
            n[f"{sub}@{t:.2f}"] = dict(images=int(A[:, ix[("nimg", sub, t)]].sum()),
                                       **{k: int(A[:, ix[(sub, t, k, "el")]].sum()) for k in KINDS},
                                       **{f"fail_{k}": int(A[:, ix[(sub, t, k, "fail")]].sum()) for k in KINDS})
    mech_n = {f"{t:.2f}|{k}|{v_}|{'metal_glass' if mg else 'other'}": int(A[:, ix[("mech", t, k, v_, mg)]].sum())
              for t in TAUS for k in ("i", "m") for v_ in (*VERDICTS[k], None) for mg in (True, False)}
    return dict(n_images=len(images), images=images, values=res, n=n, mech_n=mech_n)


def scopes(P):
    st = CM.split_table()
    allim = sorted({p["image"] for p in P})
    val = [s for s in allim if st[s]["split"] == "val"]
    g = lambda s: "the38" if st[s]["set"] == "draw54" else "the42"
    sc = {}
    for nm, base in (("val", val), ("pooled", allim)):
        for grp in ("all80", "the42", "the38"):
            ims = base if grp == "all80" else [s for s in base if g(s) == grp]
            sc[f"{nm}|{grp}"] = ims
            sc[f"{nm}|{grp}|without_084"] = [s for s in ims if s != X084]
    return sc


# ---------------------------------------------------------------- Stage 1 by subset
def stage1(path, out_name):
    R = json.loads(Path(path).read_text())
    st = CM.split_table()
    ref, arms = REF_S1, ("d_soft_conf.g_none.r_frozen", "e_sobel_cont.g_none.r_frozen")
    ims = sorted(s for s in R[ref] if st[s]["split"] == "train")
    g = lambda s: "the38" if st[s]["set"] == "draw54" else "the42"
    cells = {}
    for grp in ("the42", "the38", "all"):
        for gl in ("glossy", "non_glossy", "all"):
            cells[(grp, gl)] = [s for s in ims if (grp == "all" or g(s) == grp) and (gl == "all" or bool(st[s].get("glossy_pool")) == (gl == "glossy"))]
    out = []
    for (grp, gl), cim in cells.items():
        row = dict(group=grp, images_of=gl, n_images=len(cim), few=len(cim) < 5, images=cim)
        if not cim:
            row["n/a"] = "no image"
            out.append(row)
            continue
        C = counts_matrix(len(cim))
        Aref = PE.per_image(R[ref], cim)
        sref, bref = PE.stats(Aref.sum(0))["S"], PE.stats(C @ Aref)["S"]
        row["S_ref"] = float(sref)
        row["n_i"], row["n_m"] = int(Aref[:, PE.col(TS, "i") + 1].sum()), int(Aref[:, PE.col(TS, "m") + 1].sum())
        for a in arms:
            Aa = PE.per_image(R[a], cim)
            if not np.array_equal(Aa[:, 1::2][:, :len(PE.TAUS) * len(PE.KINDS)], Aref[:, 1::2][:, :len(PE.TAUS) * len(PE.KINDS)]):
                raise SystemExit("eligible pairs differ between arm and reference")
            sa, ba = PE.stats(Aa.sum(0))["S"], PE.stats(C @ Aa)["S"]
            c, dr = ci(ba - bref)
            row[a] = dict(S=float(sa), dS=float(sa - sref), ci=c, dropped=dr)
        out.append(row)
    (OUT / f"{out_name}.json").write_text(json.dumps(dict(source=str(path), sha256=sha(path), cells=out), indent=1))
    return out


# ---------------------------------------------------------------- report helpers
def f1(d, nd=1, sign=False):
    if d is None or d["value"] is None:
        return "n/a"
    s = f"{d['value']:+.{nd}f}" if sign else f"{d['value']:.{nd}f}"
    if d["ci"][0] is not None:
        s += f" [{d['ci'][0]:+.{nd}f}, {d['ci'][1]:+.{nd}f}]" if sign else f" [{d['ci'][0]:.{nd}f}, {d['ci'][1]:.{nd}f}]"
    return s


SCOPE_NAME = {"val|all80": "val, all 80", "val|all80|without_084": "val, all 80, without 084", "val|the42": "val, the 42",
              "val|the42|without_084": "val, the 42, without 084", "val|the38": "val, the 38", "val|the38|without_084": "val, the 38, without 084 (= with)",
              "pooled|all80": "train + val, all 80 (descriptive)", "pooled|all80|without_084": "train + val, all 80, without 084 (descriptive)",
              "pooled|the42": "train + val, the 42 (descriptive)", "pooled|the42|without_084": "train + val, the 42, without 084 (descriptive)",
              "pooled|the38": "train + val, the 38 (descriptive)", "pooled|the38|without_084": "train + val, the 38, without 084 (descriptive)"}


def cmd_analyze(a):
    P = load_pairs()
    OUT.mkdir(parents=True, exist_ok=True)
    # join check (Part 0 e)
    ev = [p for p in P if p["kind"] in ("i", "m") and (p["el0.30"] or p["el0.10"])]
    join = dict(eligible_i_m=len(ev), with_verdict=sum(p["verdict"] is not None for p in ev),
                failing_tau_star_without_verdict=sum(p["verdict"] is None and p["fail0.30"] for p in ev))
    with open(OUT / "pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "pair_id", "kind", "split", "group", "glossy", "metal_glass", "relaxation", "edge_verdict",
                    "eligible_0.30", "fail_0.30", "eligible_0.10", "fail_0.10"])
        for p in P:
            w.writerow([p["image"], p["id"], p["kind"], p["split"], p["group"], int(p["glossy"]), int(p["metal_glass"]),
                        "" if p["relaxation"] is None else f"{p['relaxation']:.6f}", p["verdict"] or "",
                        int(p["el0.30"]), int(p["fail0.30"]), int(p["el0.10"]), int(p["fail0.10"])])
    SC = scopes(P)
    res = {nm: scope_result(P, ims) for nm, ims in SC.items()}
    # per-image table (17 glossy; pooled scope denominators)
    pooled = res["pooled|all80"]
    den = {t: (pooled["n"][f"all@{t:.2f}"]["i"], pooled["n"][f"all@{t:.2f}"]["m"]) for t in TAUS}
    st = CM.split_table()
    gl = sorted({p["image"] for p in P if p["glossy"]})
    per_img = []
    for s in gl:
        ps = [p for p in P if p["image"] == s]
        r = dict(image=s, split=st[s]["split"], set=st[s]["set"])
        for t in TAUS:
            ni, nm_ = den[t]
            el = lambda k: sum(1 for p in ps if p["kind"] == k and p[f"el{t:.2f}"])
            fl = lambda k, f=lambda p: True: [p for p in ps if p["kind"] == k and p[f"fail{t:.2f}"] and f(p)]
            r[f"n_i@{t:.2f}"], r[f"n_m@{t:.2f}"] = el("i"), el("m")
            r[f"fail_i@{t:.2f}"], r[f"fail_m@{t:.2f}"] = len(fl("i")), len(fl("m"))
            r[f"fail_mg@{t:.2f}"] = len(fl("i", lambda p: p["metal_glass"])) + len(fl("m", lambda p: p["metal_glass"]))
            r[f"weight@{t:.2f}"] = 50 * (len(fl("i")) / ni + len(fl("m")) / nm_)
            r[f"weight_handled@{t:.2f}"] = 50 * (len(fl("i", lambda p: p["verdict"] == "handled correctly")) / ni
                                                 + len(fl("m", lambda p: p["verdict"] == "handled correctly")) / nm_)
            r[f"weight_missed@{t:.2f}"] = 50 * len(fl("i", lambda p: p["verdict"] == "missed illumination boundary")) / ni
            r[f"weight_wrongly@{t:.2f}"] = 50 * len(fl("m", lambda p: p["verdict"] == "wrongly relaxed")) / nm_
            ER = lambda k: (len(fl(k)) / el(k)) if el(k) else None
            r[f"split@{t:.2f}"] = None if (ER("i") is None or ER("m") is None) else 50 * (ER("i") + ER("m"))
        per_img.append(r)
    per_img.sort(key=lambda r: -r[f"weight@{TS:.2f}"])
    # bar
    bv = res["val|all80|without_084"]["values"]
    bar = dict(scope="val, all 80, without 084", gain=bv[f"glossy@{TS:.2f}|gain"], share_handled=bv[f"mech@{TS:.2f}|share_handled"])
    bar["gain_ok"] = bar["gain"]["value"] is not None and bar["gain"]["value"] >= 3
    bar["handled_ok"] = bar["share_handled"]["value"] is not None and bar["share_handled"]["value"] > 50
    bar["recommend_reflection_layer"] = bool(bar["gain_ok"] and bar["handled_ok"])
    bar["beside"] = {nm: dict(gain=res[nm]["values"][f"glossy@{TS:.2f}|gain"], share_handled=res[nm]["values"][f"mech@{TS:.2f}|share_handled"])
                     for nm in ("val|all80", "val|the42", "val|the42|without_084")}
    s1 = stage1(a.stage1_rows, a.stage1_name)
    # information (not registered): how often configuration 3's weight relaxes i / m pairs, by glossy and pass / fail
    ctx = {}
    for scope in ("val", "pooled"):
        for k in ("i", "m"):
            for g in (True, False):
                for fl in (False, True):
                    q = [p for p in P if (scope == "pooled" or p["split"] == scope) and p["kind"] == k and p["glossy"] == g
                         and p["el0.30"] and p["fail0.30"] == fl]
                    ctx[f"{scope}|{k}|{'glossy' if g else 'non_glossy'}|{'fail' if fl else 'pass'}"] = [sum(p["relaxation"] >= RHO for p in q), len(q)]
    R = dict(join=join, scopes=res, per_image=per_img, bar=bar, stage1=s1, relaxed_context=ctx, seed=SEED, resamples=B, rho=RHO,
             inputs={str(METAL): METAL_SHA, str(VERD): VERD_SHA, "rows_cfg3.json": sha(OUT / "rows_cfg3.json")})
    (OUT / "results.json").write_text(json.dumps(R, indent=1, default=float))
    write_csvs(R)
    (OUT / "report.md").write_text(report(R))
    print(report(R))


def write_csvs(R):
    with open(OUT / "errors.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scope", "subset", "tau", "metric", "value", "ci_low", "ci_high", "dropped_resamples", "n_images", "n_i", "n_m", "n_s_random", "n_d_R", "few_images"])
        for sc, r in R["scopes"].items():
            for t in TAUS:
                for sub in (*SUBSETS, "glossy_minus_non_glossy"):
                    n = r["n"].get(f"{sub}@{t:.2f}", r["n"][f"glossy@{t:.2f}"])
                    for m in ("split", "leak", "long_range", "ER_i", "ER_m", "gain", "ceiling", *[f"share_{k}" for k in KINDS]):
                        d = r["values"].get(f"{sub}@{t:.2f}|{m}")
                        if d is None:
                            continue
                        w.writerow([sc, sub, t, m, d["value"], *d["ci"], d["dropped"], n["images"], n["i"], n["m"], n["s_random"], n["d_R"], int(n["images"] < 5)])
    with open(OUT / "mechanism.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scope", "tau", "kind", "edge_verdict", "pairs", "n_failing", "failing_weight_points", "ci_low", "ci_high"])
        for sc, r in R["scopes"].items():
            for t in TAUS:
                for k in ("i", "m"):
                    for v in (*VERDICTS[k], None):
                        for mg in ("metal_glass", "other"):
                            d = r["values"][f"mech@{t:.2f}|{k}|{v}|{mg}"]
                            w.writerow([sc, t, k, v or "no verdict", mg, r["mech_n"][f"{t:.2f}|{k}|{v}|{mg}"], d["value"], *d["ci"]])
    with open(OUT / "glossy_images.csv", "w", newline="") as f:
        w = csv.writer(f)
        keys = list(R["per_image"][0].keys())
        w.writerow(keys)
        for r in R["per_image"]:
            w.writerow([r[k] for k in keys])
    with open(OUT / "stage1_by_subset.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "images_of", "n_images", "few_images", "S_configuration_3", "arm", "S_arm", "dS", "ci_low", "ci_high"])
        for c in R["stage1"]:
            for a in ("d_soft_conf.g_none.r_frozen", "e_sobel_cont.g_none.r_frozen"):
                if a in c:
                    w.writerow([c["group"], c["images_of"], c["n_images"], int(c["few"]), c["S_ref"], a, c[a]["S"], c[a]["dS"], *c[a]["ci"]])


def report(R):
    V = lambda sc: R["scopes"][sc]
    few = lambda sc, sub, t: " †" if V(sc)["n"][f"{sub}@{t:.2f}"]["images"] < 5 else ""
    L = ["# Reflection / gloss sizing: configuration 3 (analysis only)", "",
         "Points = 100 × rate. 95% percentile image bootstrap, 10,000 resamples, seed 0. † = fewer than 5 images. "
         "n/a = no eligible pair of a needed kind. Failing weight = share of the scope's split error (points).", "",
         f"Edge verdict join: {R['join']}", ""]
    for t in TAUS:
        L += [f"## Table 1{'a' if t == TS else 'b'}: errors per subset, τ {t:.2f} (points [95% CI])", "",
              "| scope | subset | images | pairs i / m / s / d | split error | leak error | long-range error | i failure rate | m failure rate |",
              "|---|---|---|---|---|---|---|---|---|"]
        for sc in R["scopes"]:
            for sub in SUBSETS:
                n = V(sc)["n"][f"{sub}@{t:.2f}"]
                g = lambda m: f1(V(sc)["values"][f"{sub}@{t:.2f}|{m}"])
                L.append(f"| {SCOPE_NAME[sc]} | {SUB_NAME[sub]} | {n['images']}{few(sc, sub, t)} | {n['i']} / {n['m']} / {n['s_random']} / {n['d_R']} | "
                         f"{g('split')} | {g('leak')} | {g('long_range')} | {g('ER_i')} | {g('ER_m')} |")
            g = lambda m: f1(V(sc)["values"][f"glossy_minus_non_glossy@{t:.2f}|{m}"], sign=True)
            L.append(f"| {SCOPE_NAME[sc]} | glossy − non-glossy | | | {g('split')} | {g('leak')} | {g('long_range')} | {g('ER_i')} | {g('ER_m')} |")
        L.append("")
    L += ["## Table 2: share of val failures per pair type, and ceiling gain (points [95% CI])", ""]
    for t in TAUS:
        L += [f"### τ {t:.2f}", "", "| scope | subset | images | share of failing i | share of failing m | share of failing s | share of failing d | ceiling split | gain |",
              "|---|---|---|---|---|---|---|---|---|"]
        for sc in [s for s in R["scopes"] if s.startswith("val")]:
            for sub in SUBSETS[1:]:
                g = lambda m: f1(V(sc)["values"][f"{sub}@{t:.2f}|{m}"])
                n = V(sc)["n"][f"{sub}@{t:.2f}"]
                L.append(f"| {SCOPE_NAME[sc]} | {SUB_NAME[sub]} | {n['images']}{few(sc, sub, t)} | {g('share_i')} | {g('share_m')} | {g('share_s_random')} | "
                         f"{g('share_d_R')} | {g('ceiling')} | {g('gain')} |")
        L.append("")
    L += ["## Table 3: failing weight of i and m pairs on glossy images, by edge verdict (points of split error [95% CI]; pairs)", ""]
    for t in TAUS:
        L += [f"### τ {t:.2f}", "", "| scope | type | edge verdict | metal / glass | other | total glossy failing weight | share handled correctly |", "|---|---|---|---|---|---|---|"]
        for sc in R["scopes"]:
            v = V(sc)["values"]
            first = True
            for k in ("i", "m"):
                for vd in (*VERDICTS[k], None):
                    c = lambda mg: f"{f1(v[f'mech@{t:.2f}|{k}|{vd}|{mg}'], 2)} ({V(sc)['mech_n'][f'{t:.2f}|{k}|{vd}|{mg}']})"
                    if vd is None and not any(V(sc)["mech_n"][f"{t:.2f}|{k}|None|{mg}"] for mg in ("metal_glass", "other")):
                        continue
                    L.append(f"| {SCOPE_NAME[sc]} | {k} | {vd or 'no verdict'} | {c('metal_glass')} | {c('other')} | "
                             + (f"{f1(v[f'mech@{t:.2f}|total'], 2)} | {f1(v[f'mech@{t:.2f}|share_handled'])} % |" if first else " | |"))
                    first = False
        L.append("")
    L += ["## Table 4: the 17 glossy images, sorted by failing weight (τ* 0.30; weights in points of the pooled train + val split error)", "",
          "| image | split | eligible i / m | failing i / m | of which metal / glass | image split error | failing weight | handled correctly | missed illumination boundary | wrongly relaxed |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in R["per_image"]:
        sp = "n/a" if r["split@0.30"] is None else f"{r['split@0.30']:.1f}"
        L.append(f"| {r['image']} | {r['split']} | {r['n_i@0.30']} / {r['n_m@0.30']} | {r['fail_i@0.30']} / {r['fail_m@0.30']} | {r['fail_mg@0.30']} | {sp} | "
                 f"{r['weight@0.30']:.2f} | {r['weight_handled@0.30']:.2f} | {r['weight_missed@0.30']:.2f} | {r['weight_wrongly@0.30']:.2f} |")
    b = R["bar"]
    L += ["", "## Reflection-layer bar (val, all 80, without 084; τ*)", "",
          f"- Ceiling gain of pairs on glossy images: {f1(b['gain'], 2)} points (bar ≥ 3): {'met' if b['gain_ok'] else 'not met'}.",
          f"- Share of glossy failing weight on edges handled correctly: {f1(b['share_handled'])} % (bar > 50 %): {'met' if b['handled_ok'] else 'not met'}.",
          f"- **Recommend a reflection layer: {'yes' if b['recommend_reflection_layer'] else 'no'}.**"]
    for nm, d in b["beside"].items():
        L.append(f"- Beside it, {SCOPE_NAME[nm]}: gain {f1(d['gain'], 2)}; share handled correctly {f1(d['share_handled'])} %.")
    L += ["", "## Information (not registered): share of eligible pairs that configuration 3's weight relaxes (≥ 0.5), τ*", "",
          "| scope | type | images of | passing pairs relaxed | failing pairs relaxed |", "|---|---|---|---|---|"]
    for key in [k for k in R["relaxed_context"] if k.endswith("|pass")]:
        sc, k, g, _ = key.split("|")
        a_, b_ = R["relaxed_context"][key], R["relaxed_context"][key.replace("|pass", "|fail")]
        pc = lambda v: f"{v[0]} / {v[1]} ({100 * v[0] / v[1]:.1f} %)" if v[1] else "n/a"
        L.append(f"| {sc} | {k} | {g.replace('_', '-')} | {pc(a_)} | {pc(b_)} |")
    L += ["", "## Table 5: Stage 1 arms by subset (train, screening rows; ΔS = arm − configuration 3, points [95% paired CI])", "",
          "| group | images | n images | S configuration 3 | ΔS soft step + confidence (d) | ΔS Sobel continuous (e) |", "|---|---|---|---|---|---|"]
    for c in R["stage1"]:
        if "S_ref" not in c:
            L.append(f"| {c['group']} | {c['images_of']} | 0 | n/a | n/a | n/a |")
            continue
        g = lambda a: f1(dict(value=c[a]["dS"], ci=c[a]["ci"]), 2, True)
        L.append(f"| {c['group']} | {c['images_of']} | {c['n_images']}{' †' if c['few'] else ''} | {c['S_ref']:.2f} | "
                 f"{g('d_soft_conf.g_none.r_frozen')} | {g('e_sobel_cont.g_none.r_frozen')} |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- DMS46 agreement
def patch_class(lab, e):
    H, W = lab.shape
    r, x, y = int(e["r"]), int(e["x"]), int(e["y"])
    ys, xs = slice(max(y - r, 0), min(y + r + 1, H)), slice(max(x - r, 0), min(x + r + 1, W))
    v = lab[ys, xs].ravel()
    return int(np.bincount(v).argmax()) if v.size else None


def cmd_dms(a):
    P = load_pairs()
    st = CM.split_table()
    lab = {}
    rows = []
    for p in P:
        s = p["image"]
        if s not in lab:
            with np.load(DMS / f"{s}.npz") as z:
                lab[s] = z["label"]
        ca, cb = patch_class(lab[s], p["A"]), patch_class(lab[s], p["B"])
        p["dms_A"], p["dms_B"] = ca, cb
        p["dms_flag"] = (ca in DMS_SET) or (cb in DMS_SET)
        rows.append(p)
    res = {}
    for scope in ("train", "val", "pooled"):
        sel = [p for p in rows if scope == "pooled" or p["split"] == scope]
        for grp, f in (("glossy images", lambda p: p["glossy"]), ("the 38", lambda p: p["group"] == "the38")):
            g = [p for p in sel if f(p)]
            for lab_, h in (("metal / glass-labelled", lambda p: p["metal_glass"]), ("other", lambda p: not p["metal_glass"])):
                q = [p for p in g if h(p)]
                res[f"{scope}|{grp}|{lab_}"] = dict(n=len(q), flagged=sum(p["dms_flag"] for p in q),
                                                    share=(100 * sum(p["dms_flag"] for p in q) / len(q)) if q else None,
                                                    images=len({p["image"] for p in q}),
                                                    by_type={t: [sum(p["dms_flag"] for p in q if p["type"] == t), sum(1 for p in q if p["type"] == t)] for t in "imbsd"})
    with open(OUT / "dms46_pairs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "pair_id", "kind", "split", "group", "glossy", "metal_glass", "dms_class_A", "dms_class_B", "dms_flag"])
        for p in rows:
            w.writerow([p["image"], p["id"], p["kind"], p["split"], p["group"], int(p["glossy"]), int(p["metal_glass"]), p["dms_A"], p["dms_B"], int(p["dms_flag"])])
    (OUT / "dms46.json").write_text(json.dumps(dict(classes=DMS_SET, results=res), indent=1))
    L = ["## DMS46 agreement (DMS-flagged = either patch's majority class is Glass, Metal or Mirror; no score)", "",
         "| scope | images of | pairs | n pairs | images | DMS-flagged | share flagged | flagged / n by type i, m, b, s, d |", "|---|---|---|---|---|---|---|---|"]
    for k, d in res.items():
        sc, grp, lab_ = k.split("|")
        sh = "n/a" if d["share"] is None else f"{d['share']:.1f} %"
        bt = ", ".join(f"{t} {v[0]}/{v[1]}" for t, v in d["by_type"].items() if v[1])
        L.append(f"| {sc} | {grp} | {lab_} | {d['n']} | {d['images']}{' †' if 0 < d['images'] < 5 else ''} | {d['flagged']} | {sh} | {bt} |")
    (OUT / "dms46.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- labelling kit
def _kit_one(job):
    import cv2
    cv2.setNumThreads(1)
    n, p, out = job
    img = cv2.imread(str(PNG / f"{p['image']}.png"), cv2.IMREAD_COLOR)
    H, W = img.shape[:2]
    sc = 720.0 / max(H, W)
    ov = cv2.resize(img, (round(W * sc), round(H * sc)), interpolation=cv2.INTER_AREA)
    col = {"A": (0, 255, 255), "B": (255, 0, 255)}
    for e in ("A", "B"):
        x, y, r = p[e]["x"], p[e]["y"], p[e]["r"]
        cx, cy = round(x * sc), round(y * sc)
        h = max(round((r + 0.5) * sc), 2)
        cv2.rectangle(ov, (cx - h, cy - h), (cx + h, cy + h), col[e], 1)
        cv2.circle(ov, (cx, cy), 14, col[e], 1, cv2.LINE_AA)
        cv2.putText(ov, e, (cx + 16, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col[e], 1, cv2.LINE_AA)
    crops = []
    CS = 300
    for e in ("A", "B"):
        x, y, r = p[e]["x"], p[e]["y"], p[e]["r"]
        hw = max(6 * (r + 1), 24)
        pad = cv2.copyMakeBorder(img, hw, hw, hw, hw, cv2.BORDER_CONSTANT, value=(128, 128, 128))
        c = pad[y: y + 2 * hw + 1, x: x + 2 * hw + 1]
        z = CS / c.shape[0]
        c = cv2.resize(c, (CS, CS), interpolation=cv2.INTER_NEAREST)
        a0, a1 = round((hw - r) * z), round((hw + r + 1) * z) - 1
        cv2.rectangle(c, (a0 - 1, a0 - 1), (a1 + 1, a1 + 1), col[e], 1)
        cv2.putText(c, f"{e} (x{z:.1f})", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col[e], 1, cv2.LINE_AA)
        crops.append(c)
    gap = np.full((CS, 12, 3), 40, np.uint8)
    row = np.concatenate([crops[0], gap, crops[1]], 1)
    Wt = max(ov.shape[1], row.shape[1])
    padw = lambda m: np.concatenate([m, np.full((m.shape[0], Wt - m.shape[1], 3), 40, np.uint8)], 1) if m.shape[1] < Wt else m
    head = np.full((26, Wt, 3), 40, np.uint8)
    cv2.putText(head, f"item {n:04d}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    sheet = np.concatenate([head, padw(ov), np.full((10, Wt, 3), 40, np.uint8), padw(row)], 0)
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    return n


def cmd_kit(a):
    from concurrent.futures import ProcessPoolExecutor
    P = [p for p in load_pairs() if p["glossy"]]
    P.sort(key=lambda p: (p["image"], p["id"]))
    order = np.random.default_rng(20261212).permutation(len(P))
    kd = OUT / "label_kit"
    (kd / "items").mkdir(parents=True, exist_ok=True)
    jobs = [(n + 1, P[j], kd / "items" / f"item_{n + 1:04d}.png") for n, j in enumerate(order)]
    with ProcessPoolExecutor(min(a.workers, 4)) as ex:
        done = list(ex.map(_kit_one, jobs, chunksize=16))
    with open(kd / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "image", "pair_id", "reflection_visible"])
        for n, p, o in jobs:
            w.writerow([f"items/{o.name}", p["image"], p["id"], ""])
    (kd / "README.md").write_text(
        "# Labelling kit: reflection visible in either patch\n\n"
        "Protocol: METRICS.md \"Reflection / gloss sizing\" §9. For each item, fill reflection_visible in labels.csv with\n"
        "yes / no / unsure. **Yes** = any part of either patch (A or B, the outlined squares) shows a reflected image, or a\n"
        "specular highlight a matte surface would not show. Unsure pairs are reported both ways.\n\n"
        "Each item: the whole image (tone-mapped) with both patches outlined and ringed, then an enlarged crop around each\n"
        "patch with the patch outlined. Items are in shuffled order; no pass / fail, pair type or other mark is shown.\n")
    print(json.dumps(dict(items=len(done), images=len({p["image"] for p in P}), folder=str(kd)), indent=1))


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("grade")
    an = sp.add_parser("analyze")
    an.add_argument("--stage1-rows", type=Path, default=STAGE1)
    an.add_argument("--stage1-name", default="stage1_by_subset_screen12")
    sp.add_parser("dms")
    k = sp.add_parser("kit")
    k.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    dict(grade=cmd_grade, analyze=cmd_analyze, dms=cmd_dms, kit=cmd_kit)[a.cmd](a)


if __name__ == "__main__":
    main()
