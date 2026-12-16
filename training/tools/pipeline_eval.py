#!/usr/bin/env python3
"""Pipeline study, Stage 0: the evaluation tool run after each GPU stage (METRICS.md "Pipeline study, Stage 0",
"Evaluation tool"). Grader env, CPU only:

    training/grade.sh tools/pipeline_eval.py --stage stage1 --set screen12 --runs a_cfg3.g_none.r_frozen b_disc_cand.g_none.r_frozen ... \
        [--ref a_cfg3.g_none.r_frozen] [--runs-root <Project>/pipeline_study/runs] [--out DIR] [--bundle RUN=DIR ...]

Per run (a folder runs/<run>/ holding, per image, e2e_solve's <stem>_optimum.npz (log_R, log_L) in <stem>/ or directly,
or <stem>_R.tiff + <stem>_L.tiff): the grader (metrics/, Grader(split, images=...), never test) at τ 0.10 and τ* 0.30,
widened rule, pairs not used_in_loss; log L is passed to the grader, which refuses it unless log L = ℓI − log R.

Readouts per scope (train, val, val without 084, the 42, the 38, glossy, non-glossy; whichever the image set covers):
  ranking scalar S = 100 × Split at τ* (Split = (ER_i + ER_m) / 2, eligible pairs at τ*); lower is better;
  beside it S_eq = 100 × mean(ER_i, ER_m, ER_s_random, ER_d_R) at τ* (equal weight per scored pair type; information);
  guard: an arm is flagged when any continuous error (mean E of i, m, s_random, d_R; mean leaked fraction of i, m) is
  worse than configuration 3's with the paired CI entirely above 0, even when S improves;
  per pair type: ER_i, ER_m, Leak (s_random), Long-range (d_R) at τ* and τ 0.10, with n;
  continuous (τ 0.10 eligibility): median and mean E per type, and the mean leaked fraction E / ‖ΔℓI‖ for i and m;
  95% image-bootstrap CIs (2000 resamples, numpy default_rng(0); ratio of per-image sums); paired differences against the
  reference (configuration 3) and against the stage's best (lowest train S), on the same resampled images.
Stage rule (information here; the decision is the owner's): carry the top 2 by train S, plus a third within 0.5 points
of the second. Panels (reflectance, illumination, weight) for the panel images in every run.
The run's <stem>_optimum.json content_hash must equal the bundle manifest's (when both exist).
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
import phase7l as P7  # noqa: E402

PROJECT = PP.root("project")  # project folder (project_paths.py)
SHARED = PP.root("pipeline_study")
SETS = CM.CODEBASE / "edge_pipeline" / "configs" / "pipeline_study" / "imagesets.json"
T0, TS = 0.10, 0.30
TAUS = (T0, TS)
KINDS = ("i", "m", "s_random", "d_R")
X084 = "taiwei_cui_084"
B, SEED = 2000, 0
REF = "a_cfg3.g_none.r_frozen"
EXPL_MARKER = "20a8691eac4b07f0c340ceb70b64e369ca4b7ea8e6c9aab3dbbc2bac431ee001"   # DECISIONS ba0d300 / 8a8a0eb
EXPL_LOOK = "ee8b665ca4bb3d8532ba4bd5efc4ba5d38034d46de931c2a524ba5ceaacd3dcd"
EXPL_RUNS = ("a_cfg3.g_none.r_frozen", "c_fuse_q02_step.g_none.r_frozen", "c_fcomb_q02_step.g_none.r_frozen",
             "c_fcomb_q05_step.g_none.r_frozen", "e_step_r05_k08.g_none.r_frozen")
EXPL_LABEL = "exploratory, post-look; not part of the registered test result; cannot change the final candidate"
RUN_DIRS = {}
GUARD = ("meanE_i", "meanE_m", "meanE_s_random", "meanE_d_R", "leakfrac_i", "leakfrac_m")
# The three headline errors in points (100 x rate; S is already in points). Split ranks.
HEADLINE3 = {"split": ("S", 1.0), "leak": (f"ER_s_random@{TS:.2f}", 100.0), "long_range": (f"ER_d_R@{TS:.2f}", 100.0)}
# Tolerance rule (owner, 2026-12-12): one rule for every guarded metric, in points (100 x the metric's own units; S as
# is). Blocked only if the lower bound of the paired 95% CI of the worsening (run - reference) exceeds MARGIN.
MARGIN, MARGINS_INFO = 0.5, (0.25, 1.0)
CONT_GUARD = {k: (k, 100.0) for k in GUARD}
STAGE_KINDS = {
    "weights": dict(stages="1-3 (weights, loss term, geometry)", guarded={"leak": HEADLINE3["leak"], **CONT_GUARD}, long_range="report"),
    "regions": dict(stages="4 (regions and linking)", guarded={"split": HEADLINE3["split"], **CONT_GUARD}, long_range="coprimary"),
    "cross": dict(stages="5 (cross-check)", guarded={"leak": HEADLINE3["leak"], **CONT_GUARD}, long_range="if_regions_differ"),
    "confirm": dict(stages="6 (confirmation)", guarded={"leak": HEADLINE3["leak"], **CONT_GUARD}, long_range="if_regions_differ"),
}


def region_variant(run):
    """The run's region variant from its bundle id (<arm>.g_<geom>.r_<regions>); ceiling_contour_weight is r_frozen."""
    return run.rsplit(".r_", 1)[1] if ".r_" in run else "frozen"


def tolerance(d, scale):
    """Tolerance rule on a paired difference d = {value, ci} (run - reference; higher = worse)."""
    v = d["value"] * scale
    lo, hi = (None, None) if d["ci"][0] is None else (d["ci"][0] * scale, d["ci"][1] * scale)
    blocked = lambda m: bool(lo is not None and lo > m)
    return dict(value=v, ci=[lo, hi], blocked=blocked(MARGIN), **{f"passes_at_{m}": not blocked(m) for m in (*MARGINS_INFO, MARGIN)})
# The research session's region bundles failed their gate ("not gated"): excluded from every stage (owner, 2026-12-12).
EXCLUDED = {"ceiling_contour"}
SET_ALIAS = {"screen12": ("screen12", "screen")}     # ceiling_contour_weight's flags use the owner's name "screen"


# ---------------------------------------------------------------- inputs
def _first(paths):
    return next((p for p in paths if p.exists()), None)


def load_run(run_dir: Path, stem: str):
    """(log_R float64, log_L float64 or None, solve record or None, source)."""
    d = run_dir
    npz = _first([d / stem / f"{stem}_optimum.npz", d / f"{stem}_optimum.npz", d / stem / "optimum.npz"])
    rec_p = _first([d / stem / f"{stem}_optimum.json", d / f"{stem}_optimum.json"])
    rec = json.loads(rec_p.read_text()) if rec_p else None
    if npz is not None:
        with np.load(npz) as z:
            if "log_R" in z.files:
                return z["log_R"].astype(np.float64), (z["log_L"].astype(np.float64) if "log_L" in z.files else None), rec, str(npz)
    import cv2
    rp = _first([d / stem / f"{stem}_R.tiff", d / f"{stem}_R.tiff"])
    lp = _first([d / stem / f"{stem}_L.tiff", d / f"{stem}_L.tiff"])
    if rp is None:
        raise SystemExit(f"{d}: no outputs for {stem}")
    rd = lambda p: np.log(cv2.imread(str(p), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float64))
    return rd(rp), (rd(lp) if lp else None), rec, str(rp)


# Configuration 3's stored 20k snapshot as a run (owner, Stage 1 re-rank): coefficients x only; log L = x0 n + x1 g with
# n the configuration-3 bundle's isd, log R = ℓI − log L (as Part L / L2 graded it). Files pinned by snapshot_60.json.
SNAPSHOT_RUN = "a_cfg3.snapshot20k"
SNAPSHOT = dict(dir=PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M" / "iters_cfg3" / "cap_20000",
                bundle=SHARED / "bundles" / "a_cfg3.g_none.r_frozen", manifest=SHARED / "manifests" / "snapshot_60.json", cap=20000)
G3 = np.ones(3) / np.sqrt(3)


def load_snapshot(stem, lI):
    m = json.loads(SNAPSHOT["manifest"].read_text())
    f = SNAPSHOT["dir"] / f"{stem}.npz"
    if m["files"].get(stem) != CM.sha256(f):
        raise SystemExit(f"{f}: not the snapshot file pinned in snapshot_60.json")
    x = np.load(f)["x"].astype(np.float64)
    n = CM.bundle_reader().read_bundle(SNAPSHOT["bundle"], stem)["isd"].astype(np.float64)
    L = x[0][..., None] * n + x[1][..., None] * G3
    return lI - L, L, dict(cap=SNAPSHOT["cap"], source="stored 20k snapshot"), str(f)


def bundle_dir_of(run, override):
    if run in override:
        return Path(override[run])
    return SHARED / "bundles" / run


def manifest_hashes(run, setname):
    for nm in SET_ALIAS.get(setname, (setname,)):
        p = SHARED / "manifests" / f"{run}__{nm}.json"
        if p.exists():
            return json.loads(p.read_text())["content_hashes"]
    return None


# ---------------------------------------------------------------- grading
def test_grader(taus, images):
    """The single test look only (DECISIONS, test-look grading path): P7.grader's config and checks, with the metrics
    package's own test switch Grader('test', test=True). Reached only through main's --test-look gate."""
    import copy
    AG, K, Grader = P7._metrics()
    cfg = copy.deepcopy(K.load_config())
    if cfg["thresholds"]["tau"] != 0.10:
        raise SystemExit("expected thresholds.tau 0.10")
    cfg["thresholds"]["tau_sweep"] = sorted(set(float(t) for t in taus))
    return Grader("test", config=cfg, test=True, images=images, keep_log_I=True)


def grade(runs, stems, root, setname, test_look=False):
    """{run: {stem: [rows]}} with rows per pair: kind, id, eligible/fail per τ, E, nI."""
    st = CM.split_table()
    out, checks = {r: {} for r in runs}, {r: {} for r in runs}
    for split in (("test",) if test_look else ("train", "val")):
        ss = [s for s in stems if st[s]["split"] == split]
        if not ss:
            continue
        G = test_grader(list(TAUS), ss) if test_look else P7.grader(split, list(TAUS), images=ss)
        for run in runs:
            P, L, src = {}, {}, {}
            man = manifest_hashes(run, setname)
            for s in G.stems:
                lR, lL, rec, f = (load_snapshot(s, G.log_I[s]) if run == SNAPSHOT_RUN else load_run(RUN_DIRS.get(run, root / run), s))
                P[s] = lR
                if lL is not None:
                    L[s] = lL
                ok = None if (man is None or rec is None) else (rec.get("content_hash") == man.get(s))
                src[s] = dict(file=f, bundle_hash_ok=ok, it=None if rec is None else rec.get("it"),
                              converged=None if rec is None else rec.get("converged"), cap=None if rec is None else rec.get("cap"))
                if ok is False:
                    raise SystemExit(f"{run}/{s}: solved bundle content hash differs from the manifest")
            res = G.grade(P, log_L=L or None)
            for p in res["pairs"]:
                rec = p["rec"]
                if rec["used_in_loss"]:
                    continue
                row = dict(id=rec["id"], kind=rec["kind"], E=rec.get("E"), nI=rec.get("nI"), alpha=rec.get("alpha"))
                for t in TAUS:
                    j = P7.J(p, t)
                    el = not j["exclusions"]
                    row[f"el{t:.2f}"], row[f"fail{t:.2f}"] = el, bool(el and not j["pass_wide"])
                out[run].setdefault(rec["image"], []).append(row)
            checks[run].update(src)
            if res["warnings"]:
                checks[run]["_warnings"] = res["warnings"]
        del G
    return out, checks


# ---------------------------------------------------------------- aggregation (per-image sums, paired bootstrap)
def per_image(rows_by_img, images):
    """Array (n_images, F): per τ and kind [fail, eligible]; continuous [ΣE, n] per kind and [Σ leaked fraction, n] for
    i and m at τ 0.10 eligibility."""
    F = []
    for s in images:
        v = []
        R = rows_by_img.get(s, [])
        for t in TAUS:
            for k in KINDS:
                v += [sum(r[f"fail{t:.2f}"] for r in R if r["kind"] == k), sum(r[f"el{t:.2f}"] for r in R if r["kind"] == k)]
        for k in KINDS:
            E = [r["E"] for r in R if r["kind"] == k and r[f"el{T0:.2f}"] and r["E"] is not None and np.isfinite(r["E"])]
            v += [float(np.sum(E)), len(E)]
        for k in ("i", "m"):
            lf = [r["E"] / r["nI"] for r in R if r["kind"] == k and r[f"el{T0:.2f}"] and r["E"] is not None and r["nI"]
                  and np.isfinite(r["E"]) and np.isfinite(r["nI"]) and r["nI"] > 0]
            v += [float(np.sum(lf)), len(lf)]
        F.append(v)
    return np.array(F, float)


def col(t, k):
    return (TAUS.index(t) * len(KINDS) + KINDS.index(k)) * 2


NC = len(TAUS) * len(KINDS) * 2


def stats(S):
    """Readouts from a summed vector S (or a (..., F) array)."""
    S = np.asarray(S, float)
    rate = lambda t, k: S[..., col(t, k)] / np.where(S[..., col(t, k) + 1] > 0, S[..., col(t, k) + 1], np.nan)
    out = {}
    for t in TAUS:
        for k in KINDS:
            out[f"ER_{k}@{t:.2f}"] = rate(t, k)
        out[f"Split@{t:.2f}"] = (rate(t, "i") + rate(t, "m")) / 2
    out["S"] = 100 * out[f"Split@{TS:.2f}"]
    # equal weight per scored pair type (information beside S; S ranks): mean of the four headline kinds' error rates
    for t in TAUS:
        out[f"Seq@{t:.2f}"] = 100 * np.mean(np.stack([rate(t, k) for k in KINDS]), axis=0)
    for j, k in enumerate(KINDS):
        a = NC + 2 * j
        out[f"meanE_{k}"] = S[..., a] / np.where(S[..., a + 1] > 0, S[..., a + 1], np.nan)
    for j, k in enumerate(("i", "m")):
        a = NC + 2 * len(KINDS) + 2 * j
        out[f"leakfrac_{k}"] = S[..., a] / np.where(S[..., a + 1] > 0, S[..., a + 1], np.nan)
    return out


def median_E(rows_by_img, images):
    out = {}
    for k in KINDS:
        E = [r["E"] for s in images for r in rows_by_img.get(s, []) if r["kind"] == k and r[f"el{T0:.2f}"]
             and r["E"] is not None and np.isfinite(r["E"])]
        out[f"medianE_{k}"] = float(np.median(E)) if E else None
    return out


def ci(x):
    x = x[np.isfinite(x)]
    return np.percentile(x, [2.5, 97.5]).tolist() if len(x) else [None, None]


def scope_block(rows, runs, images, ref, best, kind="weights"):
    idx = np.random.default_rng(SEED).integers(0, len(images), (B, len(images)))
    A = {r: per_image(rows[r], images) for r in runs}
    el = {r: A[r][:, [col(t, k) + 1 for t in TAUS for k in KINDS]] for r in runs}
    for r in runs:
        if not np.array_equal(el[r], el[runs[0]]):
            raise SystemExit(f"eligible pairs differ between {r} and {runs[0]}")
    out = dict(images=images, n_images=len(images), runs={})
    boots = {r: stats(A[r][idx].sum(1)) for r in runs}
    for r in runs:
        v = stats(A[r].sum(0))
        blk = {k: dict(value=float(v[k]), ci=ci(boots[r][k])) for k in v}
        blk["n"] = {f"{k}@{t:.2f}": int(A[r][:, col(t, k) + 1].sum()) for t in TAUS for k in KINDS}
        blk.update(median_E(rows[r], images))
        for lab, other in (("vs_ref", ref), ("vs_best", best)):
            if other is None or other not in runs or other == r:
                continue
            vo = stats(A[other].sum(0))
            blk[lab] = {k: dict(value=float(v[k] - vo[k]), ci=ci(boots[r][k] - boots[other][k]))
                        for k in ("S", f"Seq@{TS:.2f}", f"ER_i@{TS:.2f}", f"ER_m@{TS:.2f}", f"ER_s_random@{TS:.2f}",
                                  f"ER_d_R@{TS:.2f}", f"Split@{T0:.2f}") + GUARD}
            blk[lab]["against"] = other
            blk[f"headline_{lab}"] = {h: dict(value=blk[lab][m]["value"] * sc,
                                              ci=[None if c is None else c * sc for c in blk[lab][m]["ci"]])
                                       for h, (m, sc) in HEADLINE3.items()}
            if lab == "vs_ref":
                # zero-margin flags (the 8bb7cd7 guard; information since the tolerance rule)
                blk["guard_flags"] = [k for k in GUARD if blk[lab][k]["ci"][0] is not None and blk[lab][k]["ci"][0] > 0]
                spec = STAGE_KINDS[kind]
                blk["tolerance"] = {g: tolerance(blk[lab][m], sc) for g, (m, sc) in spec["guarded"].items()}
                blk["blocked_by"] = [g for g, t in blk["tolerance"].items() if t["blocked"]]
                lr = blk["headline_vs_ref"]["long_range"]
                blk["long_range_improves"] = bool(lr["ci"][1] is not None and lr["ci"][1] < 0)
                if spec["long_range"] == "if_regions_differ":
                    if region_variant(r) != region_variant(other):
                        blk["long_range_rule"] = "regions differ: long-range must improve (CI excluding 0)"
                        if not blk["long_range_improves"]:
                            blk["blocked_by"].append("long_range_not_improved")
                    else:
                        blk["long_range_rule"] = "regions as the reference: long-range under the tolerance rule"
                        blk["tolerance"]["long_range"] = tolerance(blk[lab][HEADLINE3["long_range"][0]], HEADLINE3["long_range"][1])
                        if blk["tolerance"]["long_range"]["blocked"]:
                            blk["blocked_by"].append("long_range")
        out["runs"][r] = blk
    return out


def paired(rows, x, y, images):
    """Paired differences x − y (same resampled images as scope_block) for S, S_eq and the three headline errors."""
    idx = np.random.default_rng(SEED).integers(0, len(images), (B, len(images)))
    Ax, Ay = per_image(rows[x], images), per_image(rows[y], images)
    vx, vy, bx, by = stats(Ax.sum(0)), stats(Ay.sum(0)), stats(Ax[idx].sum(1)), stats(Ay[idx].sum(1))
    out = {}
    for h, (m, sc_) in {**HEADLINE3, "S_eq": (f"Seq@{TS:.2f}", 1.0), "ER_i": (f"ER_i@{TS:.2f}", 100.0),
                        "ER_m": (f"ER_m@{TS:.2f}", 100.0), "meanE_i": ("meanE_i", 100.0)}.items():
        out[h] = dict(value=float(vx[m] - vy[m]) * sc_, ci=[None if c is None else c * sc_ for c in ci(bx[m] - by[m])])
    return out


def per_image_S(rows, runs, images, ref):
    """Per image: S = 100 × (ER_i + ER_m) / 2 at τ* over that image's eligible pairs (n/a without i or m), and ΔS vs ref."""
    out = {}
    for s in images:
        rec = {}
        for r in runs:
            A = per_image(rows[r], [s])[0]
            ni, nm = A[col(TS, "i") + 1], A[col(TS, "m") + 1]
            rec[r] = None if not (ni and nm) else 100 * (A[col(TS, "i")] / ni + A[col(TS, "m")] / nm) / 2
        out[s] = dict(S=rec, dS={r: (None if rec[r] is None or rec[ref] is None else rec[r] - rec[ref]) for r in runs if r != ref})
    return out


def scopes(images):
    st = CM.split_table()
    g = lambda s: "the38" if st[s]["set"] == "draw54" else "the42"
    sc = {"train": [s for s in images if st[s]["split"] == "train"], "val": [s for s in images if st[s]["split"] == "val"]}
    sc["val_without_084"] = [s for s in sc["val"] if s != X084]
    for k in ("the42", "the38"):
        sc[k] = [s for s in images if g(s) == k]
    sc["glossy"] = [s for s in images if st[s].get("glossy_pool")]
    sc["non_glossy"] = [s for s in images if not st[s].get("glossy_pool")]
    if "taiwei_cui_075" in sc["train"]:      # information only (owner, exploratory linking amendment)
        sc["train_without_075"] = [s for s in sc["train"] if s != "taiwei_cui_075"]
    sc["the42_glossy"] = [s for s in sc["the42"] if st[s].get("glossy_pool")]
    sc["the42_non_glossy"] = [s for s in sc["the42"] if not st[s].get("glossy_pool")]
    if X084 in images:
        sc["taiwei_cui_084"] = [X084]
    sc["test"] = [s for s in images if st[s]["split"] == "test"]      # the single test look only
    return {k: v for k, v in sc.items() if v}


def stage_rule(order, S):
    """Top 2 by train S, plus a third within 0.5 points of the second (information)."""
    carry = order[:2]
    if len(order) > 2 and S[order[2]] - S[order[1]] <= 0.5:
        carry.append(order[2])
    return carry


# ---------------------------------------------------------------- panels
def disp(x):
    x = np.exp(np.asarray(x, np.float64))
    p = np.percentile(x[np.isfinite(x)], 99) or 1.0
    return (255 * np.clip(x / p, 0, 1) ** (1 / 2.2)).astype(np.uint8)


def panels(runs, stems, root, outdir, bundle_override):
    import cv2
    spec = __import__("importlib.util").util.spec_from_file_location("bundle_reader", CM.EDGE / "edge_pipeline" / "bundle_reader.py")
    BRm = __import__("importlib.util").util.module_from_spec(spec)
    spec.loader.exec_module(BRm)
    outdir.mkdir(parents=True, exist_ok=True)
    made = []
    for s in stems:
        rows = []
        for r in runs:
            try:
                lR, lL, _, _ = load_run(root / r, s)
            except SystemExit:
                continue
            if lL is None:
                lL = CM.grader_modules()[1].load_image(CM.grader_modules()[2], s)["lI"] - lR
            bd = bundle_dir_of(r, bundle_override)
            w = BRm.read_bundle(bd, s)["w"] if (bd / f"{s}.npz").exists() else np.ones(lR.shape[:2], np.float32)
            wv = cv2.cvtColor((255 * (w - 0.05) / 0.95).clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
            tiles = [disp(lR), disp(lL), wv]
            row = np.concatenate([cv2.resize(t, (t.shape[1] // 2, t.shape[0] // 2), interpolation=cv2.INTER_AREA) for t in tiles], 1)
            lab = row.copy()
            cv2.putText(lab, r, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
            rows.append(lab)
        if rows:
            p = outdir / f"{s}.png"
            cv2.imwrite(str(p), np.concatenate(rows, 0)[..., ::-1])
            made.append(str(p))
    return made


# ---------------------------------------------------------------- tables
def fmt(b, k, nd=3):
    v = b[k]["value"]
    c = b[k]["ci"]
    if v is None or not np.isfinite(v):
        return "–"
    return f"{v:.{nd}f} [{c[0]:.{nd}f}, {c[1]:.{nd}f}]" if c[0] is not None else f"{v:.{nd}f}"


def tables(res):
    L = [f"# Pipeline study {res['stage']}: evaluation ({res['set']})", "",
         "S = 100 × Split at τ* 0.30, Split = (ER_i + ER_m) / 2 (ranks; lower is better). S_eq = 100 × mean(ER_i, ER_m, "
         "Leak, Long-range) at τ* (equal weight per scored pair type; information). 95% image-bootstrap CIs (2000, rng 0). "
         "Continuous errors at τ 0.10 eligibility.", "", f"Caps: {res.get('caps')}", ""]
    for sc, blk in res["scopes"].items():
        L += [f"## {sc} ({blk['n_images']} images)", "",
              "| run | S | S_eq | ER_i τ* | ER_m τ* | Leak τ* | Long-range τ* | Split 0.10 | median E i / m / s / d | mean E i | mean E m | mean E s | mean E d | leaked i | leaked m |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r, b in blk["runs"].items():
            me = lambda k: "–" if b[k] is None else f"{b[k]:.3f}"
            L.append(f"| {r} | {fmt(b, 'S', 2)} | {fmt(b, 'Seq@0.30', 2)} | {fmt(b, 'ER_i@0.30')} | {fmt(b, 'ER_m@0.30')} | "
                     f"{fmt(b, 'ER_s_random@0.30')} | {fmt(b, 'ER_d_R@0.30')} | {fmt(b, 'Split@0.10')} | "
                     f"{me('medianE_i')} / {me('medianE_m')} / {me('medianE_s_random')} / {me('medianE_d_R')} | "
                     f"{fmt(b, 'meanE_i')} | {fmt(b, 'meanE_m')} | {fmt(b, 'meanE_s_random')} | {fmt(b, 'meanE_d_R')} | "
                     f"{fmt(b, 'leakfrac_i')} | {fmt(b, 'leakfrac_m')} |")
        L.append("")
        for lab in ("vs_ref", "vs_best"):
            rr = [(r, b[lab], b.get("guard_flags")) for r, b in blk["runs"].items() if lab in b]
            if rr:
                L += [f"Paired difference {lab} (run − {rr[0][1]['against']}):", "",
                      "| run | ΔS | ΔS_eq | ΔER_i τ* | ΔER_m τ* | ΔLeak τ* | ΔLong-range τ* | ΔSplit 0.10 | Δ mean E i | Δ mean E m | "
                      "Δ mean E s | Δ mean E d | Δ leaked i | Δ leaked m |" + (" guard flags |" if lab == "vs_ref" else ""),
                      "|---|" + "---|" * (13 + (lab == "vs_ref"))]
                for r, d, g in rr:
                    L.append(f"| {r} | {fmt(d, 'S', 2)} | {fmt(d, 'Seq@0.30', 2)} | {fmt(d, 'ER_i@0.30')} | {fmt(d, 'ER_m@0.30')} | "
                             f"{fmt(d, 'ER_s_random@0.30')} | {fmt(d, 'ER_d_R@0.30')} | {fmt(d, 'Split@0.10')} | {fmt(d, 'meanE_i')} | "
                             f"{fmt(d, 'meanE_m')} | {fmt(d, 'meanE_s_random')} | {fmt(d, 'meanE_d_R')} | {fmt(d, 'leakfrac_i')} | "
                             f"{fmt(d, 'leakfrac_m')} |" + (f" {', '.join(g) if g else 'none'} |" if lab == "vs_ref" else ""))
                L.append("")
    for sc, blk in res["scopes"].items():
        L += [f"### {sc}: the three headline errors (points, τ* 0.30) and the tolerance rule (margin {res.get('margin')})", "",
              "| run | split | leak | long-range | Δsplit vs ref | Δleak vs ref | Δlong-range vs ref | Δsplit vs best | Δleak vs best | Δlong-range vs best | blocked by | long-range improves |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        pt = lambda d: "–" if d is None or d["value"] is None or not np.isfinite(d["value"]) else (
            f"{d['value']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]" if d["ci"][0] is not None else f"{d['value']:+.2f}")
        for r, b in blk["runs"].items():
            hv = {h: b[m]["value"] * sc_ for h, (m, sc_) in HEADLINE3.items()}
            hr, hb = b.get("headline_vs_ref", {}), b.get("headline_vs_best", {})
            L.append(f"| {r} | {hv['split']:.2f} | {hv['leak']:.2f} | {hv['long_range']:.2f} | " +
                     " | ".join(pt(hr.get(h)) for h in HEADLINE3) + " | " + " | ".join(pt(hb.get(h)) for h in HEADLINE3) +
                     f" | {', '.join(b.get('blocked_by', [])) or ('–' if r == res['ref'] else 'none')} | "
                     f"{b.get('long_range_improves', '–')} |")
        L.append("")
        tl = [(r, b["tolerance"]) for r, b in blk["runs"].items() if "tolerance" in b]
        if tl:
            L += ["| run | guarded metric | worsening (points) [95% CI] | blocked at 0.5 | passes at 0.25 | passes at 1.0 |", "|---|---|---|---|---|---|"]
            for r, t in tl:
                for g, x in t.items():
                    L.append(f"| {r} | {g} | {pt(x)} | {x['blocked']} | {x['passes_at_0.25']} | {x['passes_at_1.0']} |")
            L.append("")
    L += ["### ΔS split into ΔER_i and ΔER_m against the reference (points at τ*; paired 95% CI; ΔS = ½ ΔER_i + ½ ΔER_m)", "",
          "| scope | run | ΔS | ΔER_i (shadow failures) | ΔER_m (material failures) |", "|---|---|---|---|---|"]
    for sc, blk in res["scopes"].items():
        for r, b in blk["runs"].items():
            d = b.get("vs_ref")
            if not d:
                continue
            p_ = lambda k, f=1.0: (f"{f * d[k]['value']:+.2f} [{f * d[k]['ci'][0]:+.2f}, {f * d[k]['ci'][1]:+.2f}]"
                                  if d[k]["ci"][0] is not None and np.isfinite(d[k]["value"]) else "–")
            L.append(f"| {sc} | {r} | {p_('S')} | {p_(f'ER_i@{TS:.2f}', 100.0)} | {p_(f'ER_m@{TS:.2f}', 100.0)} |")
    L.append("")
    for nm, byscope in res.get("compare", {}).items():
        L += [f"### Paired comparison {nm} (points; 95% CI; mean E i in 100 × log units)", "",
              "| scope | ΔS | ΔS_eq | Δleak | Δlong-range | ΔER_i | ΔER_m | Δ mean E i (shadow residual) |", "|---|---|---|---|---|---|---|---|"]
        for sc, d in byscope.items():
            pt = lambda x: f"{x['value']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]" if x["ci"][0] is not None and np.isfinite(x["value"]) else "–"
            L.append(f"| {sc} | {pt(d['split'])} | {pt(d['S_eq'])} | {pt(d['leak'])} | {pt(d['long_range'])} | {pt(d['ER_i'])} | "
                     f"{pt(d['ER_m'])} | {pt(d['meanE_i'])} |")
        L.append("")
    if res.get("per_image_S"):
        rr = [r for r in res["runs"] if r != res["ref"]]
        L += ["### Per-image ΔS against the reference (points; S per image = 100 × (ER_i + ER_m) / 2 at τ*)", "",
              "| image | S ref | " + " | ".join(f"Δ {r}" for r in rr) + " |", "|---|---|" + "---|" * len(rr)]
        f2 = lambda v: "–" if v is None else f"{v:+.1f}"
        for s, v in res["per_image_S"].items():
            L.append(f"| {s} | {'–' if v['S'][res['ref']] is None else format(v['S'][res['ref']], '.1f')} | " + " | ".join(f2(v["dS"][r]) for r in rr) + " |")
        L.append("")
    if res.get("stage_rule"):
        sr = res["stage_rule"]
        L += [f"Stage rule (train S): order {sr['order']}; carried {sr['carry']} (information; the decision is the owner's).",
              f"Blocked on train by the tolerance rule (margin {res.get('margin')}): {sr.get('blocked_train')}",
              f"Zero-margin flags on train (information): {sr.get('guard_train')}",
              *([f"Stage 4 rule: {sr['stage4']}"] if "stage4" in sr else []), ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--set", required=True, help="an image set of imagesets.json (screen12, panel4, all80)")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--ref", default=REF)
    ap.add_argument("--runs-root", type=Path, default=SHARED / "runs")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--bundle", nargs="*", default=[], help="RUN=DIR: bundle folder for a run's weight panel")
    ap.add_argument("--stems", nargs="*", help="override the set's images (tests)")
    ap.add_argument("--no-panels", action="store_true")
    ap.add_argument("--compare", nargs="*", default=[], help="X=Y: paired differences X − Y per scope")
    ap.add_argument("--run-dir", nargs="*", default=[], help="RUN=DIR: read a run from DIR instead of runs/RUN")
    ap.add_argument("--allow-mixed-cap", action="store_true", help="tests only: runs solved at different caps")
    ap.add_argument("--stage-kind", choices=sorted(STAGE_KINDS), default="weights",
                    help="weights: stages 1-3; regions: stage 4; cross: stage 5; confirm: stage 6")
    ap.add_argument("--test-look", action="store_true",
                    help="the single test look (end-of-study protocol): exactly the 20 test stems, --out required, once")
    ap.add_argument("--test-exploratory", action="store_true",
                    help="post-look exploratory step arms only (DECISIONS 8a8a0eb): needs the committed look, once")
    a = ap.parse_args()
    RUN_DIRS.update({k: Path(v) for k, v in (x.split("=", 1) for x in a.run_dir)})
    bad = [r for r in a.runs if r in EXCLUDED]
    if bad:
        raise SystemExit(f"{bad}: excluded from every stage (region bundles that failed their gate)")
    sets = json.loads(SETS.read_text())["sets"]
    stems = a.stems or sets[a.set]
    if a.test_exploratory:
        # DECISIONS 8a8a0eb: the look must be done; exact test stems; fixed --out, once; five runs only.
        import hashlib
        h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
        EV = SHARED / "eval"
        if not (EV / "TEST_LOOK_STARTED").exists() or h(EV / "TEST_LOOK_STARTED") != EXPL_MARKER or h(EV / "test_look" / "results.json") != EXPL_LOOK:
            raise SystemExit("--test-exploratory: the single look's marker / results are not the committed ones: refused")
        test_set = sorted(s for s, r in CM.split_table().items() if r["split"] == "test")
        if sorted(set(stems)) != test_set or len(stems) != len(test_set):
            raise SystemExit("--test-exploratory: the stems must be exactly the test split's images: refused")
        if a.out is None or a.out.resolve() != (EV / "test_steparms_exploratory").resolve() or a.out.exists() or not a.no_panels:
            raise SystemExit("--test-exploratory: --out must be eval/test_steparms_exploratory, new, with --no-panels: refused")
        if sorted(a.runs) != sorted(EXPL_RUNS):
            raise SystemExit(f"--test-exploratory: runs must be {EXPL_RUNS}: refused")
        a.out.mkdir(parents=True)
    elif a.test_look:
        # Gate, checked before any grader exists: the exact test set, an explicit --out, and no earlier look there.
        test_set = sorted(s for s, r in CM.split_table().items() if r["split"] == "test")
        if sorted(set(stems)) != test_set or len(stems) != len(test_set):
            raise SystemExit("--test-look: the stems must be exactly the test split's images: refused")
        if a.out is None or a.no_panels is False:
            raise SystemExit("--test-look: needs --out and --no-panels: refused")
        marker = SHARED / "eval" / "TEST_LOOK_STARTED"         # one place, whatever --out is
        try:
            with open(marker, "x") as f:
                f.write(json.dumps(dict(started=__import__("time").strftime("%Y-%m-%dT%H:%M:%S"), out=str(a.out), runs=a.runs)) + "\n")
        except FileExistsError:
            raise SystemExit(f"--test-look: {marker} exists; the test look is taken once: refused")
        a.out.mkdir(parents=True, exist_ok=True)
    else:
        for s in stems:
            CM.assert_allowed(s)
    out = a.out or SHARED / "eval" / a.stage
    rows, checks = grade(a.runs, stems, a.runs_root, a.set, test_look=a.test_look or a.test_exploratory)
    if a.test_exploratory:
        look = json.loads((SHARED / "eval" / "test_look" / "rows.json").read_text())
        same = {r: json.dumps(rows[r], sort_keys=True) == json.dumps(look[r], sort_keys=True) for r in ("a_cfg3.g_none.r_frozen", "c_fuse_q02_step.g_none.r_frozen")}
        if not all(same.values()):
            (a.out / "WITHHELD.json").write_text(json.dumps(dict(consistency=same), indent=1))
            raise SystemExit(f"--test-exploratory: re-graded reference rows differ from the look's {same}; scores withheld")
    caps = {r: sorted({str(v.get("cap")) for k, v in checks[r].items() if not k.startswith("_")}) for r in a.runs}
    known = {c for v in caps.values() for c in v if c != "None"}
    if len(known) > 1 and not a.allow_mixed_cap:
        raise SystemExit(f"runs were solved at different caps: {caps}")
    sc = scopes(stems)
    tr = sc.get("train", stems)
    S_tr = {r: float(stats(per_image(rows[r], tr).sum(0))["S"]) for r in a.runs}
    order = sorted(a.runs, key=lambda r: (S_tr[r], a.runs.index(r)))
    best = order[0]
    res = dict(stage=a.stage, set=a.set, runs=a.runs, ref=a.ref, best_by_train_S=best, train_S=S_tr, caps=caps,
               stage_rule=dict(order=order, carry=stage_rule(order, S_tr)), checks=checks,
               stage_kind=a.stage_kind, stage_kind_spec={k: (v if k != "guarded" else sorted(v)) for k, v in STAGE_KINDS[a.stage_kind].items()},
               margin=MARGIN, scopes={k: scope_block(rows, a.runs, v, a.ref, best, a.stage_kind) for k, v in sc.items()})
    if "train" in res["scopes"]:
        T = res["scopes"]["train"]["runs"]
        res["stage_rule"]["guard_train"] = {r: b.get("guard_flags", []) for r, b in T.items() if r != a.ref}
        res["stage_rule"]["blocked_train"] = {r: b.get("blocked_by", []) for r, b in T.items() if r != a.ref}
        if a.stage_kind == "regions":
            q = [r for r, b in T.items() if r != a.ref and b.get("long_range_improves") and "split" not in b.get("blocked_by", [])]
            q = sorted(q, key=lambda r: (T[r][HEADLINE3["long_range"][0]]["value"], a.runs.index(r)))
            res["stage_rule"]["stage4"] = dict(qualifying=q, winner=q[0] if q else a.ref,
                                               rule="long-range improves vs the reference (CI excluding 0) and split passes the tolerance rule; best long-range wins; else the reference stays")
    res["per_image_S"] = per_image_S(rows, a.runs, stems, a.ref)
    res["compare"] = {}
    for pr in a.compare:
        x, y = pr.split("=")
        res["compare"][f"{x} - {y}"] = {k: paired(rows, x, y, v) for k, v in sc.items()}
    out.mkdir(parents=True, exist_ok=True)
    if not a.no_panels:
        pan = [s for s in sets["panel4"] if s in stems]
        res["panels"] = panels(a.runs, pan, a.runs_root, out / "panels", dict(x.split("=", 1) for x in a.bundle))
    if a.test_exploratory:
        res["label"] = EXPL_LABEL
        res["consistency_with_look"] = "configuration 3 and c_fuse_q02_step rows equal the look's rows.json exactly"
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "rows.json").write_text(json.dumps(rows))
    (out / "tables.md").write_text((f"**{EXPL_LABEL}**\n\n" if a.test_exploratory else "") + tables(res))
    print(tables(res))


if __name__ == "__main__":
    main()
