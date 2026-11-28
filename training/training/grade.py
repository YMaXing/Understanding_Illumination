"""Decomposition-level grading (METRICS.md "Phase 7"): runs in the grader's own uv env (training/grade.sh). metrics/ is
imported read-only; Grader is never constructed with test=True.

    G = grader("train")                     # core.api.Grader, keep_log_I (the grader's own ℓI)
    res = G.grade({stem: ℓI − a·n})          # predictions as log R
    headline(res); rows = pair_rows(res); secondaries(rows, ...)
"""

from __future__ import annotations

import json
import sys

import numpy as np

from . import common as CM

TAU = 0.10


def grader(split: str):
    if split not in ("train", "val"):
        raise CM.SplitRefused(f"split {split!r}: train and val only; test is never graded here")
    if str(CM.METRICS) not in sys.path:
        sys.path.insert(0, str(CM.METRICS))
    from core.api import Grader
    G = Grader(split, keep_log_I=True)
    for s in G.stems:
        CM.assert_allowed(s)
    return G


def pred_from_a(lI: np.ndarray, a: np.ndarray, n: np.ndarray) -> np.ndarray:
    """log R = ℓI − a·n (float64)."""
    return np.asarray(lI, np.float64) - np.asarray(a, np.float64)[..., None] * np.asarray(n, np.float64)


def headline(res: dict) -> dict:
    h = res["headline"]
    out = {}
    for k in ("split", "leak", "long_range"):
        out[k] = dict(value=h[k]["value"], ci=h[k].get("ci"))
    for k in ("i", "m", "s_random", "d_R"):
        e = h["ER"][k]
        out[f"ER_{k}"] = dict(value=e.get("rate"), ci=e.get("ci"), k=e.get("k"), n=e.get("n"))
    return out


def pair_rows(res: dict) -> list[dict]:
    rows = []
    for p in res["pairs"]:
        rec, J = p["rec"], p["J"]
        j = J[TAU] if TAU in J else J[str(TAU)] if str(TAU) in J else J[min(J, key=lambda t: abs(float(t) - TAU))]
        rows.append(dict(image=rec["image"], id=rec["id"], kind=rec["kind"], eligible=j["headline"] is not None,
                         fail=(j["headline"] is not None and not j["pass"]), E=rec.get("E"), tolE_wide=j.get("tolE_wide"),
                         dr_fail=(j["headline"] is not None and rec["kind"] == "i" and not (rec.get("E") is not None and np.isfinite(rec["E"]) and rec["E"] <= j["tolE_wide"]))))
    return rows


def _boot(images, per_image, stat, seed=0, B=2000):
    """per_image: {stem: tuple of sums}; stat(sum tuple) -> value. Image bootstrap over the given images."""
    idx = np.random.default_rng(seed).integers(0, len(images), (B, len(images)))
    A = np.array([per_image.get(s, (0.0,) * len(next(iter(per_image.values())))) for s in images], float) if per_image else None
    if A is None or not len(A):
        return float("nan"), [float("nan")] * 2
    val = stat(A.sum(0))
    bs = np.array([stat(A[r].sum(0)) for r in idx])
    bs = bs[np.isfinite(bs)]
    return float(val), (np.percentile(bs, [2.5, 97.5]).tolist() if len(bs) else [float("nan")] * 2)


def er(rows, images, sel, key="fail"):
    """ER over eligible rows passing sel: (value, CI)."""
    per = {}
    for r in rows:
        if r["eligible"] and sel(r):
            f, n = per.get(r["image"], (0.0, 0.0))
            per[r["image"]] = (f + float(r[key]), n + 1.0)
    if not per:
        return dict(value=float("nan"), ci=[float("nan")] * 2, n=0)
    v, c = _boot(images, per, lambda s: s[0] / s[1] if s[1] else float("nan"))
    return dict(value=v, ci=c, n=int(sum(x[1] for x in per.values())))


def split_of(rows, images, sel):
    per = {}
    for r in rows:
        if r["eligible"] and sel(r) and r["kind"] in ("i", "m"):
            fi, ni, fm, nm = per.get(r["image"], (0.0, 0.0, 0.0, 0.0))
            if r["kind"] == "i":
                fi, ni = fi + r["fail"], ni + 1
            else:
                fm, nm = fm + r["fail"], nm + 1
            per[r["image"]] = (fi, ni, fm, nm)
    if not per:
        return dict(value=float("nan"), ci=[float("nan")] * 2)
    v, c = _boot(images, per, lambda s: (s[0] / s[1] + s[2] / s[3]) / 2 if s[1] and s[3] else float("nan"))
    return dict(value=v, ci=c)


def mean_E(rows, images):
    per = {}
    for r in rows:
        if r["eligible"] and r["kind"] == "i" and r["E"] is not None and np.isfinite(r["E"]):
            s, n = per.get(r["image"], (0.0, 0.0))
            per[r["image"]] = (s + r["E"], n + 1)
    v, c = _boot(images, per, lambda s: s[0] / s[1] if s[1] else float("nan"))
    return dict(value=v, ci=c)


def secondaries(rows, images, m_class: dict, metal: set, glossy: set) -> dict:
    key = lambda r: (r["image"], r["id"])
    out = dict(
        dr_only_i=er(rows, images, lambda r: r["kind"] == "i", key="dr_fail"), mean_E_i=mean_E(rows, images),
        ER_m_lightness=er(rows, images, lambda r: r["kind"] == "m" and m_class.get(key(r)) == "lightness"),
        ER_m_chromatic=er(rows, images, lambda r: r["kind"] == "m" and m_class.get(key(r)) == "chromatic"),
        check_ER_i=er(rows, images, lambda r: r["kind"] == "i"), check_ER_m=er(rows, images, lambda r: r["kind"] == "m"))
    for nm, f in (("glossy", lambda r: r["image"] in glossy), ("non_glossy", lambda r: r["image"] not in glossy)):
        sub = [s for s in images if (s in glossy) == (nm == "glossy")]
        out[nm] = dict(images=len(sub), split=split_of(rows, sub, f),
                       ER_i=er(rows, sub, lambda r, f=f: f(r) and r["kind"] == "i"), ER_m=er(rows, sub, lambda r, f=f: f(r) and r["kind"] == "m"))
    out["metal_glass"] = {k: er(rows, images, lambda r, k=k: key(r) in metal and r["kind"] == k) for k in ("i", "m", "s_random", "d_R")}
    return out


def m_classes_and_metal(cache_path) -> tuple[dict, set]:
    """Study 1 classes for v1.1 m pairs (edge_pipeline.labels.angle_classes) and metal / glass marks, keyed (stem, "t=<t>").
    Computed once (in this env, through edge_pipeline) and cached."""
    if cache_path.exists():
        d = json.loads(cache_path.read_text())
        return {tuple(k.split("|")): v for k, v in d["classes"].items()}, {tuple(k.split("|")) for k in d["metal"]}
    sys.path.insert(0, str(CM.EDGE))
    from edge_pipeline import labels as LB
    from edge_pipeline import sources as SRC
    L = json.loads((CM.EDGE / "outputs" / "phase4b" / "labels.json").read_text())
    classes = {}
    for r in L["images"]:
        m = [p for p in r["v11"] if p["type"] == "m"]
        ang = LB.angle_classes(r["set"], r["stem"], m)
        for p in m:
            classes[(r["stem"], "t=" + p["t"])] = ang[p["t"]][1]
    metal = set()
    for f in (SRC.IE / "glossy_dev" / "strata" / "bare_metal.json", SRC.IE / "glossy_dev" / "strata" / "glass_side.json",
              SRC.IE / "glossy_confirm" / "strata" / "bare_metal.json", SRC.IE / "glossy_confirm" / "strata" / "glass_side.json"):
        for p in json.loads(f.read_text()).get("pairs", []):
            if isinstance(p, dict) and "image" in p:
                metal.add((p["image"], f"t={p['t']}"))
    key = json.loads((SRC.IE_OUT / "precision_char" / "key.json").read_text())["key"]
    rev = json.loads((SRC.IE_OUT / "precision_char" / "review" / "exports" / "precision_review_dev_2026-11-24T19-05-40.json").read_text())["rec"]
    for rid, v in rev.items():
        if v.get("metal_glass") == "yes" and rid in key:
            metal.add((key[rid]["image"], f"t={key[rid]['t']}"))
    metal = {k for k in metal if CM.split_table().get(k[0], {}).get("split") in ("train", "val")}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(dict(classes={"|".join(k): v for k, v in classes.items()}, metal=sorted("|".join(k) for k in metal)), indent=1))
    return classes, metal
