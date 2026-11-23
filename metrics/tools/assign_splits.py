#!/usr/bin/env python3
"""Assign the 100 images to train / val / test = 60 / 20 / 20 (owner, Checkpoint 5), stratified by annotator group
(A: the 46 migrated images; B: the 54 drawn ones) and by glossy-pool membership. Deterministic; no hand-picking.
Provenance groups in --no-test-group (default: dev, owner 2026-11-23: the 25 dev images go to train / val only)
get no test images.

    metrics/run.sh tools/assign_splits.py [--seed 20261118] [--no-test-group dev ...] [--apply]

Allocation: per stratum, the ideal counts n * (0.6, 0.2, 0.2) are floored, then the remaining units go to the
(stratum, split) cells with the largest fractional parts, subject to each stratum's size and each split's global
total (60 / 20 / 20); ties break by stratum order, then split order. A no-test stratum's ideal is n * (0.75, 0.25, 0)
(train : val kept at 3 : 1) and its test cell is closed; the other strata share the remaining totals in proportion
to their size (ideal n * remaining_k / n_others). Within a stratum, the stems sorted by name are permuted with numpy
default_rng(seed + stratum index) and taken in order: train, val, test. Strata are (annotator group, glossy pool,
test allowed), sorted, so the stratum indices (and seeds) are unchanged where no group is barred from test.
Writes metrics/splits/split100.json (tracked; the record of the previous assignment and every moved image is kept
in it). --apply also writes each image file's `split` field (only that field; nothing else in the file changes).
tools/upgrade_schema_1_1.py and tools/init_images.py read the record.
"""

import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import config as K  # noqa: E402

SPLITS = ("train", "val", "test")
FRAC = (0.6, 0.2, 0.2)


def allocate(sizes, totals, no_test=()):
    """Integer allocation with row sums = sizes and column sums = totals, closest to the proportional ideal.
    Strata (row indices) in no_test get no test units (ideal n * (0.75, 0.25, 0); the test cell is closed)."""
    S = len(sizes)
    no_test = set(no_test)
    if not no_test:
        ideal = [[n * f for f in FRAC] for n in sizes]
    else:
        tv = FRAC[0] + FRAC[1]
        fixed = {s: [sizes[s] * FRAC[0] / tv, sizes[s] * FRAC[1] / tv, 0.0] for s in no_test}
        rest = [totals[k] - sum(r[k] for r in fixed.values()) for k in range(3)]
        n_rest = sum(sizes[s] for s in range(S) if s not in no_test)
        ideal = [fixed[s] if s in no_test else [sizes[s] * rest[k] / n_rest for k in range(3)] for s in range(S)]
    cnt = [[math.floor(x) for x in row] for row in ideal]
    rrem = [sizes[s] - sum(cnt[s]) for s in range(S)]
    crem = [totals[k] - sum(cnt[s][k] for s in range(S)) for k in range(3)]
    cells = sorted(((ideal[s][k] - cnt[s][k], -s, -k, s, k) for s in range(S) for k in range(3)), reverse=True)
    for _, _, _, s, k in cells:
        if rrem[s] > 0 and crem[k] > 0 and not (s in no_test and k == 2):
            cnt[s][k] += 1
            rrem[s] -= 1
            crem[k] -= 1
    if any(rrem) or any(crem):
        raise SystemExit(f"allocation failed: rows {rrem}, columns {crem}")
    return cnt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=20261118)
    ap.add_argument("--no-test-group", action="append", default=None,
                    help="provenance group with no test images (repeatable; default: dev)")
    ap.add_argument("--apply", action="store_true", help="also write each image file's split field")
    a = ap.parse_args()
    no_test_groups = sorted(set(a.no_test_group if a.no_test_group is not None else ["dev"]))
    cfg = K.load_config()
    glossy = K.glossy_pool(cfg)
    stems = K.all_stems(cfg)
    if len(stems) != 100 or len(set(stems)) != 100:
        raise SystemExit(f"expected 100 distinct images, found {len(set(stems))}")
    bad = [g for g in no_test_groups if g not in cfg["aggregate"]["provenance_groups"]]
    if bad:
        raise SystemExit(f"unknown provenance group(s): {bad}")
    strata = {}
    for s in stems:
        st = K.image_set(cfg, s)
        key = (K.annotator_group(cfg, st), "glossy" if s in glossy else "non-glossy",
               "no test" if K.group_of(cfg, st) in no_test_groups else "test allowed")
        strata.setdefault(key, []).append(s)
    keys = sorted(strata)
    n = len(stems)
    totals = [round(n * f) for f in FRAC]
    cnt = allocate([len(strata[k]) for k in keys], totals, no_test=[i for i, k in enumerate(keys) if k[2] == "no test"])
    assign, table = {}, []
    for si, k in enumerate(keys):
        st = sorted(strata[k])
        order = [st[i] for i in np.random.default_rng(a.seed + si).permutation(len(st))]
        c = cnt[si]
        for j, s in enumerate(order):
            assign[s] = SPLITS[0] if j < c[0] else (SPLITS[1] if j < c[0] + c[1] else SPLITS[2])
        table.append(dict(annotator_group=k[0], glossy=k[1], test_policy=k[2], n=len(st), **dict(zip(SPLITS, c))))
    images = [dict(stem=s, split=assign[s], set=K.image_set(cfg, s), provenance_group=K.group_of(cfg, K.image_set(cfg, s)),
                   annotator_group=K.annotator_group(cfg, K.image_set(cfg, s)), glossy_pool=s in glossy) for s in sorted(stems)]
    p = K.repo_path(cfg["paths"]["split_assignment"])
    history, moved = [], []
    if p.exists():
        old = json.loads(p.read_text())
        before = {x["stem"]: x["split"] for x in old["images"]}
        moved = [dict(stem=x["stem"], provenance_group=x["provenance_group"], before=before.get(x["stem"]), after=x["split"])
                 for x in images if before.get(x["stem"]) != x["split"]]
        if moved:
            history = old.get("history", []) + [dict(assigned_at=old["assigned_at"], seed=old["seed"],
                                                     no_test_groups=old.get("no_test_groups", []), sha256=K.sha256(p),
                                                     strata=old["strata"], moved_by_next=moved)]
        else:
            history = old.get("history", [])
    out = dict(assigned_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), seed=a.seed, fractions=dict(zip(SPLITS, FRAC)),
               totals=dict(zip(SPLITS, totals)), no_test_groups=no_test_groups,
               method=__doc__.split("Allocation:")[1].split("Writes")[0].strip(),
               strata=table, images=images, history=history)
    if p.exists() and not moved:
        print("assignment unchanged; record not rewritten")
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=1))
    print(f"{'annotator group':16s} {'glossy pool':12s} {'test':13s} {'n':>4s} {'train':>6s} {'val':>5s} {'test':>5s}")
    for r in table:
        print(f"{r['annotator_group']:16s} {r['glossy']:12s} {r['test_policy']:13s} {r['n']:4d} {r['train']:6d} {r['val']:5d} {r['test']:5d}")
    print(f"{'total':16s} {'':12s} {'':13s} {n:4d} " + " ".join(f"{sum(r[k] for r in table):>{w}d}" for k, w in zip(SPLITS, (6, 5, 5))))
    by = {}
    for x in images:
        by.setdefault((x["provenance_group"], x["split"]), 0)
        by[(x["provenance_group"], x["split"])] += 1
    print("by provenance group:", {g: {sp: by.get((g, sp), 0) for sp in SPLITS} for g in cfg["aggregate"]["provenance_groups"]})
    print(f"moved: {len(moved)}" + "".join(f"\n  {m['stem']:22s} {m['provenance_group']:15s} {m['before']} -> {m['after']}" for m in moved))
    print(p)
    if a.apply:
        apply_to_files(cfg, {x["stem"]: x["split"] for x in images})


def apply_to_files(cfg, split_of):
    """Write each image file's `split` (only that key; the file's key order and formatting are kept)."""
    from core import schema as SC
    ann = K.repo_path(cfg["paths"]["annotations"])
    n = 0
    for stem, sp in sorted(split_of.items()):
        q = ann / f"{stem}.json"
        raw = q.read_text(encoding="utf-8")
        f = json.loads(raw)
        if json.dumps(f, indent=1, ensure_ascii=False) + "\n" != raw:
            raise SystemExit(f"{q}: not in the tool's JSON layout; refusing to rewrite it")
        if f["split"] == sp:
            continue
        f["split"] = sp
        errs = SC.validate_file(f)
        if errs:
            raise SystemExit(f"{q}: {errs[:3]}")
        tmp = q.with_name(f".{q.name}.tmp")
        tmp.write_text(json.dumps(f, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(q)
        n += 1
    print(f"image files updated: {n}")


if __name__ == "__main__":
    main()
