#!/usr/bin/env python3
"""Pair counts per type per data split against the per-image targets (config annotate.targets), with exhausted
marks. Read-only.

    metrics/run.sh tools/coverage.py [--far 0.5] [--test]

Types: i, m, b, s_random (random-pool s), d (all d) and d_sm_di (d with material same and illumination different:
target share >= d_same_material_diff_illum_min_frac of d). Targets are the lower ends of ranges (s_random, d: 12).
An image meets a type's target when its count reaches it or the type is marked exhausted on it. "Far below": a
count under --far x target (default 0.5) on an image without an exhausted mark for that type. Test is shown only
with --test (the counts are not results, but the rule keeps test out of view unless asked).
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
    return c


def target(T, k):
    v = T[k]
    return v[0] if isinstance(v, list) else v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--far", type=float, default=0.5)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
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


if __name__ == "__main__":
    main()
