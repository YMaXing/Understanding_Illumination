#!/usr/bin/env python3
"""Report tables, item I (derived): paired d - configuration 3, c - configuration 3 and d - c with the
DeltaS / DeltaER_i / DeltaER_m split, on scopes whose split is not stored in a committed table:
train 60 and its 42 / 38 (d - c split), pooled 79 (60 train + 19 val without taiwei_cui_084), and its 42 / 38 parts.

Read-only. Re-implements pipeline_eval.per_image / stats / paired (training/tools/pipeline_eval.py @ d05f4ac):
ratio of per-image sums, 2000 image-bootstrap resamples, numpy default_rng(0), percentile 95% CI; image order as
pooled_rule.py (sorted train + sorted val without 084). Sources (as pooled_rule.py @ d05f4ac):
  cfg3: train eval/stage1_rerank60 a_cfg3.snapshot20k, val eval/stage6 cfg3.batch20k
  d:    train eval/losscheck60 d_long,                   val eval/stage6 final.d_long
  c:    train eval/stage1_rerank60 c_disc_conf...,       val eval/stage6 info.c_long
Scope image lists (the 42 / the 38) from the scopes in stage1_rerank60 / stage6 results.json.
A validation line reproduces stored values (pooled d - cfg3, train d - c) before anything is printed.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import hashlib
import json
from pathlib import Path

import numpy as np

EV = PP.root("pipeline_study") / "eval"
T0, TS = 0.10, 0.30
TAUS = (T0, TS)
KINDS = ("i", "m", "s_random", "d_R")
B, SEED = 2000, 0
X084 = "taiwei_cui_084"


def per_image(rows_by_img, images):
    F = []
    for s in images:
        v = []
        R = rows_by_img.get(s, [])
        for t in TAUS:
            for k in KINDS:
                v += [sum(r[f"fail{t:.2f}"] for r in R if r["kind"] == k), sum(r[f"el{t:.2f}"] for r in R if r["kind"] == k)]
        F.append(v)
    return np.array(F, float)


def col(t, k):
    return (TAUS.index(t) * len(KINDS) + KINDS.index(k)) * 2


def stats(S):
    S = np.asarray(S, float)
    rate = lambda t, k: S[..., col(t, k)] / np.where(S[..., col(t, k) + 1] > 0, S[..., col(t, k) + 1], np.nan)
    return {"S": 100 * (rate(TS, "i") + rate(TS, "m")) / 2, "ER_i": 100 * rate(TS, "i"), "ER_m": 100 * rate(TS, "m")}


def ci(x):
    x = x[np.isfinite(x)]
    return np.percentile(x, [2.5, 97.5]).tolist()


def paired(rows, x, y, images):
    idx = np.random.default_rng(SEED).integers(0, len(images), (B, len(images)))
    Ax, Ay = per_image(rows[x], images), per_image(rows[y], images)
    vx, vy, bx, by = stats(Ax.sum(0)), stats(Ay.sum(0)), stats(Ax[idx].sum(1)), stats(Ay[idx].sum(1))
    return {m: (float(vx[m] - vy[m]), ci(bx[m] - by[m])) for m in ("S", "ER_i", "ER_m")}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    files = {k: EV / k / "rows.json" for k in ("stage1_rerank60", "losscheck60", "stage6")}
    files.update({k + "_results": EV / k / "results.json" for k in ("stage1_rerank60", "stage6")})
    for k, p in files.items():
        print(f"input {p.relative_to(EV.parent)} sha256 {sha(p)}")
    R1 = json.loads(files["stage1_rerank60"].read_text())
    RL = json.loads(files["losscheck60"].read_text())
    R6 = json.loads(files["stage6"].read_text())
    sc1 = json.loads(files["stage1_rerank60_results"].read_text())["scopes"]
    sc6 = json.loads(files["stage6_results"].read_text())["scopes"]
    train = sorted(sc1["train"]["images"])
    val = sorted(sc6["val"]["images"])
    v19 = [s for s in val if s != X084]
    pooled = train + v19
    the42 = set(sc1["the42"]["images"]) | set(sc6["the42"]["images"])
    the38 = set(sc1["the38"]["images"]) | set(sc6["the38"]["images"])
    rows = {
        "cfg3": {**R1["a_cfg3.snapshot20k"], **{s: R6["cfg3.batch20k"][s] for s in val}},
        "d": {**RL["d_long"], **{s: R6["final.d_long"][s] for s in val}},
        "c": {**R1["c_disc_conf.g_none.r_frozen"], **{s: R6["info.c_long"][s] for s in val}},
    }
    scopes = {"train60": train, "train60_the42": [s for s in train if s in the42], "train60_the38": [s for s in train if s in the38],
              "pooled79": pooled,
              "pooled79_the42": [s for s in pooled if s in the42], "pooled79_the38": [s for s in pooled if s in the38],
              "val_without_084 (check)": v19}
    f = lambda v: f"{v[0]!r} [{v[1][0]!r}, {v[1][1]!r}]"  # full precision (owner: no rounding)
    print("validation: pooled79 d - cfg3 S (stored -3.40 [-5.37, -1.59]):", f(paired(rows, "d", "cfg3", pooled)["S"]))
    print("validation: train60 d - c S (stored -1.70 [-3.09, -0.37]):", f(paired(rows, "d", "c", train)["S"]))
    print("| pair | scope | n | ΔS | ΔER_i | ΔER_m |\n|---|---|---|---|---|---|")
    for x, y in (("d", "cfg3"), ("c", "cfg3"), ("d", "c")):
        for sc, im in scopes.items():
            p = paired(rows, x, y, im)
            print(f"| {x} - {y} | {sc} | {len(im)} | {f(p['S'])} | {f(p['ER_i'])} | {f(p['ER_m'])} |")


if __name__ == "__main__":
    main()
