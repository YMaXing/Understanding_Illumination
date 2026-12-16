#!/usr/bin/env python3
"""Report tables, item R (derived; owner ruling 4e): within the 42, glossy minus non-glossy split error (S) and
long-range error (d_R failure rate), tau* 0.30, points, for each arm separately: configuration 3 (20k pipeline-study
solves), soft step + confidence, discrete + confidence; and configuration 3 at 40k (the reflection session's solves).

Method = the reflection session's follow-up 1 (training/tools/reflection_followups.py and reflection_sizing.py @
reflection-sizing a99ebab, copied here): unpaired across images; one image bootstrap over the scope's images in sorted
order (10,000 resamples, numpy default_rng(0).integers, counts matrix), ratio of per-group sums, percentile 2.5 / 97.5
over the finite resamples. These per-arm differences come from this script, not from the original analysis (which
reported configuration 3 at 40k only).

Gate: on the reflection session's own rows (rows_cfg3.json, configuration 3 40k) the script reproduces DECISIONS
bf3f69f (reflection-sizing): val without 084 split -11.3 [-31.7, +4.7], long-range +3.8 [-29.4, +38.1]; train + val
split -1.2 [-10.4, +7.6], long-range +15.4 [+3.4, +27.9]; read at full precision from followups.json.

Inputs (SHA-256 printed and checked against committed records):
  codebase-reflection/training/outputs/reflection_sizing/rows_cfg3.json      (a99ebab DECISIONS prefix 478eee4558f28ae65ffa)
  codebase-reflection/training/outputs/reflection_sizing/glossy_images.csv   (prefix dcf054038fc455930e91)
  codebase-reflection/training/outputs/reflection_sizing/followups/followups.json (prefix 843822e20f2dceefbea3)
  pipeline_study eval rows / results as in I_pooled_splits.py (pipeline-study DECISIONS prefixes)

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python R_gloss_diff_by_arm.py
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

PROJ = PP.root("project")
RS = PP.legacy("codebase-reflection") / "training" / "outputs" / "reflection_sizing"
EV = PP.root("pipeline_study") / "eval"
EXPECT = {RS / "rows_cfg3.json": "478eee4558f28ae65ffa", RS / "glossy_images.csv": "dcf054038fc455930e91",
          RS / "followups" / "followups.json": "843822e20f2dceefbea3",
          EV / "stage1_rerank60/rows.json": "b8c726ef5bd7e31b46d8", EV / "losscheck60/rows.json": "23ee889e5be2e4b5441c",
          EV / "stage6/rows.json": "ad5f1244ab888099d93d", EV / "stage1_rerank60/results.json": "64087bd3e99c3f5aa01f",
          EV / "stage6/results.json": "0cbee1117ae97fe52dc5"}
B, SEED, TS = 10000, 0, 0.30
X084 = "taiwei_cui_084"


def counts_matrix(n):  # reflection_sizing.counts_matrix @ a99ebab
    idx = np.random.default_rng(SEED).integers(0, n, (B, n))
    C = np.zeros((B, n))
    for b in range(B):
        C[b] = np.bincount(idx[b], minlength=n)
    return C


def div(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def ci(x):  # reflection_sizing.ci @ a99ebab
    x = np.asarray(x, float)
    f = x[np.isfinite(x)]
    return ([float(v) for v in np.percentile(f, [2.5, 97.5])] if len(f) else [None, None]), int(len(x) - len(f))


COLS = [(g, k, w) for g in ("glossy", "non") for k in ("i", "m", "d_R") for w in ("el", "fail")]


def features(rows, images, glossy):
    A = np.zeros((len(images), len(COLS)))
    for n, s in enumerate(images):
        g = "glossy" if s in glossy else "non"
        for r in rows[s]:
            if r["kind"] not in ("i", "m", "d_R") or not r[f"el{TS:.2f}"]:
                continue
            A[n, COLS.index((g, r["kind"], "el"))] += 1
            A[n, COLS.index((g, r["kind"], "fail"))] += float(bool(r[f"fail{TS:.2f}"]))
    return A


def metrics(S):
    g = lambda *c: S[..., COLS.index(c)]
    er = {(gr, k): div(g(gr, k, "fail"), g(gr, k, "el")) for gr in ("glossy", "non") for k in ("i", "m", "d_R")}
    out = {}
    for gr in ("glossy", "non"):
        out[f"{gr}|split"] = 50 * (er[(gr, "i")] + er[(gr, "m")])
        out[f"{gr}|long_range"] = 100 * er[(gr, "d_R")]
    for m in ("split", "long_range"):
        out[f"diff|{m}"] = out[f"glossy|{m}"] - out[f"non|{m}"]
    return out


def result(rows, images, glossy):
    A = features(rows, images, glossy)
    v = metrics(A.sum(0))
    bt = metrics(counts_matrix(len(images)) @ A)
    return {k: (float(v[k]), *ci(bt[k])) for k in v}, sum(s in glossy for s in images), sum(s not in glossy for s in images)


def main():
    for p, e in EXPECT.items():
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        assert h.startswith(e), (p, h, e)
        print(f"input {p} sha256 {h}")
    R1 = json.loads((EV / "stage1_rerank60/rows.json").read_text())
    RL = json.loads((EV / "losscheck60/rows.json").read_text())
    R6 = json.loads((EV / "stage6/rows.json").read_text())
    sc1 = json.loads((EV / "stage1_rerank60/results.json").read_text())["scopes"]
    sc6 = json.loads((EV / "stage6/results.json").read_text())["scopes"]
    train, val = sorted(sc1["train"]["images"]), sorted(sc6["val"]["images"])
    the42 = set(sc1["the42"]["images"]) | set(sc6["the42"]["images"])
    glossy = set(sc1["glossy"]["images"]) | set(sc6["glossy"]["images"])
    gl_csv = {r["image"] for r in csv.DictReader(open(RS / "glossy_images.csv"))}
    assert gl_csv == glossy and len(glossy) == 17 and glossy <= the42 and len(the42) == 42, "glossy / 42 lists differ"
    print("check OK glossy list (17) equals reflection glossy_images.csv; all glossy in the 42 (42)")
    rows = {
        "configuration 3 (40k, reflection session)": json.loads((RS / "rows_cfg3.json").read_text()),
        "configuration 3 (20k)": {**R1["a_cfg3.snapshot20k"], **{s: R6["cfg3.batch20k"][s] for s in val}},
        "soft step + confidence": {**RL["d_long"], **{s: R6["final.d_long"][s] for s in val}},
        "discrete + confidence": {**R1["c_disc_conf.g_none.r_frozen"], **{s: R6["info.c_long"][s] for s in val}},
    }
    scopes = {"val without 084": sorted(s for s in val if s in the42 and s != X084),
              "val (20)": sorted(s for s in val if s in the42),
              "train": sorted(s for s in train if s in the42),
              "train + val (all 42; descriptive)": sorted(s for s in train + val if s in the42),
              "pooled train + val without 084 (41 of the 42)": sorted(s for s in train + val if s in the42 and s != X084)}
    # ---- gate on the reflection session's own rows
    fu = json.loads((RS / "followups" / "followups.json").read_text())["part1"]["within42"]
    for scope, key in (("val without 084", "the 42, val without 084"), ("train + val (all 42; descriptive)", "the 42, train + val (descriptive)")):
        mine, _, _ = result(rows["configuration 3 (40k, reflection session)"], scopes[scope], glossy)
        st = fu[key]["diff@0.3"]
        for m in ("split", "long_range"):
            a, b = mine[f"diff|{m}"], st[m]
            ok = abs(a[0] - b["value"]) < 1e-9 and all(abs(x - y) < 1e-9 for x, y in zip(a[1], b["ci"]))
            print(f"gate {'OK ' if ok else 'FAIL'} {scope} {m}: mine {a[0]!r} {a[1]} | followups.json {b['value']!r} {b['ci']}")
            assert ok
    # ---- per arm
    print("\n| arm | scope | glossy / non-glossy images | split glossy | split non-glossy | Δsplit glossy − non-glossy [CI] | long-range glossy | long-range non-glossy | Δlong-range [CI] |")
    print("|---|---|---|---|---|---|---|---|---|")
    for arm, R in rows.items():
        for scope, ims in scopes.items():
            if arm.startswith("configuration 3 (40k") and not all(s in R for s in ims):
                continue
            v, ng, nn = result(R, ims, glossy)
            f = lambda t: f"{t[0]!r} [{t[1][0]!r}, {t[1][1]!r}]" + (f" ({t[2]} resamples dropped)" if t[2] else "")
            print(f"| {arm} | {scope} | {ng} / {nn} | {v['glossy|split'][0]!r} | {v['non|split'][0]!r} | {f(v['diff|split'])} | "
                  f"{v['glossy|long_range'][0]!r} | {v['non|long_range'][0]!r} | {f(v['diff|long_range'])} |")


if __name__ == "__main__":
    main()
