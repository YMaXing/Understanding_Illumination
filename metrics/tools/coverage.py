#!/usr/bin/env python3
"""Pair counts per type per data split against the per-image targets (config annotate.targets), with exhausted
marks. Read-only.

    metrics/run.sh tools/coverage.py [--far 0.5] [--test] [--zeros] [--ci]

Types: i, m, b, s_random (random-pool s), d (all d) and d_sm_di (d with material same and illumination different:
target share >= d_same_material_diff_illum_min_frac of d). Targets are the lower ends of ranges (s_random, d: 12).
An image meets a type's target when its count reaches it or the type is marked exhausted on it. "Far below": a
count under --far x target (default 0.5) on an image without an exhausted mark for that type. Test is shown only
with --test (the counts are not results, but the rule keeps test out of view unless asked).
--zeros: every val / test image with a zero-count type and no exhausted mark (implies --test for the listing).
--ci: implied 95% CI half-widths per headline type on val and test at the baselines' observed VAL error rates. Val is
graded in process (core/api.py) with the configured baselines; test is never graded: its eligible count is its
annotation count x the val eligible fraction of the type. Half-width = 1.96 sqrt(deff p (1 - p) / n), with the
design effect deff (image clustering) of each type estimated on val from the non-degenerate blur_L baseline
(bootstrap CI half-width / binomial half-width, squared; >= 1). A top-up is suggested where a half-width > --hw-max.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import config as K  # noqa: E402

TYPES = ("i", "m", "b", "s_random", "d")


def counts(f):
    c = Counter()
    for p in f["pairs"]:
        t = p["type"]
        if t == "s":
            c[f"s_{p.get('pool')}"] += 1
        else:
            c[t] += 1
        if t == "d" and p.get("material") == "same" and p.get("illumination") == "different":
            c["d_sm_di"] += 1
        if t == "d" and p.get("material") == "same" and p.get("illumination") in ("same", "different"):
            c["d_R_ann"] += 1                            # same-material d with both labels set (Long-range kind)
    return c


def target(T, k):
    v = T[k]
    return v[0] if isinstance(v, list) else v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--far", type=float, default=0.5)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--zeros", action="store_true")
    ap.add_argument("--ci", action="store_true")
    ap.add_argument("--hw-max", type=float, default=0.05)
    a = ap.parse_args()
    if a.zeros or a.ci:
        a.test = True
    cfg = K.load_config()
    T = cfg["annotate"]["targets"]
    ann = K.repo_path(cfg["paths"]["annotations"])
    splits = ["train", "val"] + (["test"] if a.test else [])
    per = {sp: [] for sp in splits}
    hidden = 0
    for s in K.all_stems(cfg):
        f = json.loads((ann / f"{s}.json").read_text(encoding="utf-8"))
        if f["split"] not in per:
            hidden += 1
            continue
        per[f["split"]].append(dict(stem=s, set=f["set"], assigned_to=f.get("assigned_to"), c=counts(f),
                                    exhausted=sorted((f.get("exhausted") or {})), n_targeted=counts(f)["s_targeted"]))
    frac = T["d_same_material_diff_illum_min_frac"]
    print("# Pair coverage against the per-image targets\n")
    print(f"Targets per image: i {T['i']}, m {T['m']}, b {T['b']}, random s {T['s_random']}, d {T['d']} "
          f"(>= {frac:.0%} same material / different illumination). Met = count >= target or exhausted. "
          f"Far below = < {a.far:g} x target, not exhausted." + (f" Test: {hidden} images not shown (--test)." if hidden else "") + "\n")
    print("| split | images | type | pairs | per image (median) | target total | images met (exhausted) | far below |")
    print("|---|---|---|---|---|---|---|---|")
    far_all = []
    for sp in splits:
        rows = per[sp]
        for k in TYPES:
            tg = target(T, k)
            v = sorted(r["c"][k] for r in rows)
            ex = [r for r in rows if k in r["exhausted"]]
            met = [r for r in rows if r["c"][k] >= tg or k in r["exhausted"]]
            far = [r for r in rows if r["c"][k] < a.far * tg and k not in r["exhausted"]]
            far_all += [(sp, k, r["stem"], r["c"][k], tg, r["assigned_to"]) for r in far]
            print(f"| {sp} | {len(rows)} | {k} | {sum(v)} | {v[len(v) // 2] if v else 0} | {tg * len(rows)} | "
                  f"{len(met)} ({len(ex)}) | {len(far)} |")
        d = sum(r["c"]["d"] for r in rows)
        dd = sum(r["c"]["d_sm_di"] for r in rows)
        low = [r["stem"] for r in rows if r["c"]["d"] and r["c"]["d_sm_di"] / r["c"]["d"] < frac]
        print(f"| {sp} | {len(rows)} | d same-material / different-light | {dd} ({dd / d:.0%} of d) | | >= {frac:.0%} | "
              f"{len(rows) - len(low)} | {len(low)} under {frac:.0%} |" if d else f"| {sp} | {len(rows)} | d share | n/a: 0 d pairs | | | | |")
        nt = sum(r["n_targeted"] for r in rows)
        print(f"| {sp} | {len(rows)} | s_targeted (no target; maintainer) | {nt} | | | | |")
    print("\n## Exhausted marks\n")
    for sp in splits:
        for r in per[sp]:
            if r["exhausted"]:
                print(f"- {sp} {r['stem']} ({r['assigned_to']}): " + ", ".join(f"{k} ({r['c'][k]} pairs)" for k in r["exhausted"]))
    print("\n## Far below target\n")
    if not far_all:
        print("none")
    for sp, k, s, n, tg, who in far_all:
        print(f"- {sp} {s} ({who}): {k} {n} of {tg}")


    if a.zeros:
        zeros(per, splits)
    if a.ci:
        ci_table(cfg, per, a.hw_max)


ZERO_TYPES = ("i", "m", "b", "s_random", "d", "d_sm_di")


def zeros(per, splits):
    print("\n## Zero-count types without an exhausted mark (val and test)\n")
    print("| split | image | annotator | zero types | counts i / m / b / s_random / d (d same-material, different light) |")
    print("|---|---|---|---|---|")
    for sp in ("val", "test"):
        for r in per.get(sp, []):
            z = [k for k in ZERO_TYPES if r["c"][k] == 0 and (k if k != "d_sm_di" else "d") not in r["exhausted"]]
            if z:
                c = r["c"]
                print(f"| {sp} | {r['stem']} | {r['assigned_to']} | {', '.join(z)} | {c['i']} / {c['m']} / {c['b']} / "
                      f"{c['s_random']} / {c['d']} ({c['d_sm_di']}) |")


def ci_table(cfg, per, hw_max):
    import math
    import warnings
    import numpy as np
    from core import api as API
    from core import baselines as BL
    kinds = (("i", "i"), ("m", "m"), ("s_random", "s_random"), ("d_R", "d"))
    g = API.Grader("val", cfg, keep_log_I=True)
    res = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", API.PredictionRangeWarning)
        for m in cfg["baselines"]["names"]:
            res[m] = g.grade({s: BL.predict(m, g.log_I[s], cfg) for s in g.stems})
    tau = g.tau
    elig = {k: res[next(iter(res))]["summary"]["headline"][tau]["wide"]["ER"][k]["n"] for k, _ in kinds}
    ann = {sp: {k: sum(r["c"][ck] if k != "d_R" else r["c"]["d_R_ann"] for r in per[sp]) for k, ck in kinds} for sp in ("val", "test")}
    deff = {}
    for k, _ in kinds:
        e = res["blur_L"]["headline"]["ER"][k]
        n, p = e["n"], e["rate"]
        binom = 1.96 * math.sqrt(p * (1 - p) / n) if n and p not in (None, 0, 1) else None
        lo, hi = e["ci"]
        boot = (hi - lo) / 2 if lo is not None else None
        deff[k] = max(1.0, (boot / binom) ** 2) if binom and boot else 1.0
    print("\n## Implied 95% CI half-widths at the baselines' val error rates\n")
    print(f"tau {tau}; deff from blur_L on val. n = eligible pairs (val: graded; test: annotation count x val eligible fraction).\n")
    print("| type | val n (annotated) | test n (annotated) | deff | " + " | ".join(f"{m}: val ER / hw val / hw test" for m in res) + " |")
    print("|---|---|---|---|" + "---|" * len(res))
    flags = []
    for k, _ in kinds:
        fr = elig[k] / ann["val"][k] if ann["val"][k] else 0
        nt = ann["test"][k] * fr
        cells = []
        for m, r in res.items():
            p = r["headline"]["ER"][k]["rate"]
            if p is None:
                cells.append("n/a")
                continue
            hv = 1.96 * math.sqrt(deff[k] * p * (1 - p) / elig[k]) if elig[k] else float("nan")
            ht = 1.96 * math.sqrt(deff[k] * p * (1 - p) / nt) if nt else float("nan")
            cells.append(f"{p:.3f} / {hv:.3f} / {ht:.3f}")
            for sp, h in (("val", hv), ("test", ht)):
                if h > hw_max:
                    flags.append((k, sp, m, p, h))
        print(f"| {k} | {elig[k]} ({ann['val'][k]}) | {nt:.0f} ({ann['test'][k]}) | {deff[k]:.2f} | " + " | ".join(cells) + " |")
    worst = {k: 1.96 * math.sqrt(deff[k] * 0.25 / elig[k]) for k, _ in kinds if elig[k]}
    print("\nFor reference, at p = 0.5 (a model in mid-range), val half-width: " +
          ", ".join(f"{k} {v:.3f}" for k, v in worst.items()))
    print("\nHalf-widths above %.2f at the baselines' rates: " % hw_max + ("none" if not flags else
          "; ".join(f"{k} {sp} ({m}, ER {p:.3f}): {h:.3f}" for k, sp, m, p, h in flags)))


if __name__ == "__main__":
    main()
