#!/usr/bin/env python3
"""Section 4, item 1: annotation status from the frozen snapshot (reports/section4/annotations_snapshot/, SNAPSHOT.txt).

    python3 reports/section4/annotation_status.py

Annotated counts: every pair in the snapshot files, all three splits (counting labels is not scoring).
Eligible counts (train / val only; test is never loaded by run_metrics.py without --test): pairs with none of the
metric exclusions invalid, unsure, low_snr, low_contrast (metrics/core/pair_metrics.py:judge, the `exclusions` column
of metrics_baselines/per_pair.csv, method all_R; exclusions are method-independent, they depend on the image and the
labels only). Kind-based non-headline tags (b_pair, targeted_s, d_same_illumination, d_labels_unscored) are not
counted as exclusions here.
Groups: dev = dev_v2 + heldout, glossy = glossy_dev + glossy_confirm, draw54 (metrics/config.yaml provenance_groups;
glossy merges the two glossy provenance groups). Pair type: i, m, b, s_random, s_targeted, d:<material>/<illumination>.
Output: reports/section4/annotation_status.md
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANN = HERE / "annotations_snapshot"
import sys
PER_PAIR = HERE / (sys.argv[1] if len(sys.argv) > 1 else "metrics_baselines") / "per_pair.csv"
GROUP = {"dev_v2": "dev", "heldout": "dev", "glossy_dev": "glossy", "glossy_confirm": "glossy", "draw54": "draw54"}
SPLITS, GROUPS = ("train", "val", "test"), ("dev", "glossy", "draw54")
EXCL = {"invalid", "unsure", "low_snr", "low_contrast"}


def ptype(p):
    if p["type"] == "s":
        return f"s_{p['pool']}"
    if p["type"] == "d":
        return f"d:{p['material']}/{p['illumination']}"
    return p["type"]


def main():
    files = [json.loads(f.read_text()) for f in sorted(ANN.glob("*.json")) if f.name != "annotators.json"]
    ann = Counter()
    img_any = defaultdict(set)
    by_annot = defaultdict(lambda: [set(), 0])
    assigned = Counter()
    multi = []
    for d in files:
        g, sp = GROUP[d["set"]], d["split"]
        assigned[(g, d["assigned_to"])] += 1
        who = {p["annotator"] for p in d["pairs"]}
        if len(who) > 1:
            multi.append(d["image"])
        if d["pairs"]:
            img_any[(g, sp)].add(d["image"])
        for p in d["pairs"]:
            ann[(sp, g, ptype(p))] += 1
            by_annot[(g, p["annotator"])][0].add(d["image"])
            by_annot[(g, p["annotator"])][1] += 1
    elig, seen = Counter(), Counter()
    with open(PER_PAIR) as f:
        for r in csv.DictReader(f):
            if r["method"] != "all_R":
                continue
            p = dict(type=r["type"], pool=r["pool"], material=r["material"], illumination=r["illumination"])
            key = (r["data_split"], GROUP[r["set"]], ptype(p))
            seen[key] += 1
            ex = set(filter(None, r["exclusions"].split(";")))
            if r["confidence"] == "unsure":
                ex.add("unsure")
            if not (ex & EXCL):
                elig[key] += 1
    types = [t for t in ["i", "m", "b", "s_random", "s_targeted"] if any(k[2] == t for k in ann) or t == "s_targeted"] + sorted(t for t in {k[2] for k in ann} if t.startswith("d:"))
    snap = (ANN / "SNAPSHOT.txt").read_text().strip()
    L = ["# Annotation status (reports/section4/annotation_status.py)", "", snap, "",
         "## Pairs: annotated / eligible (eligible = none of invalid, unsure, low_snr, low_contrast; test not scored)", "",
         "| split | group | " + " | ".join(types) + " | total |", "|---|---|" + "---|" * (len(types) + 1)]
    for sp in SPLITS:
        for g in GROUPS:
            cells, ta, te = [], 0, 0
            for t in types:
                a = ann[(sp, g, t)]
                e = "–" if sp == "test" else str(elig[(sp, g, t)])
                if sp != "test" and seen[(sp, g, t)] != a:
                    e += f" (scored {seen[(sp, g, t)]})"
                cells.append(f"{a} / {e}")
                ta += a
                te += elig[(sp, g, t)]
            L.append(f"| {sp} | {g} | " + " | ".join(cells) + f" | {ta} / {'–' if sp == 'test' else te} |")
    L += ["", "## Images with at least one pair (of all images in the cell)", "", "| split | " + " | ".join(GROUPS) + " |", "|---|---|---|---|"]
    tot = Counter((GROUP[d["set"]], d["split"]) for d in files)
    for sp in SPLITS:
        L.append(f"| {sp} | " + " | ".join(f"{len(img_any[(g, sp)])} / {tot[(g, sp)]}" for g in GROUPS) + " |")
    L += ["", "## Per annotator (pair.annotator)", "", "| group | annotator | images with pairs | pairs |", "|---|---|---|---|"]
    for (g, a), (ims, n) in sorted(by_annot.items()):
        L.append(f"| {g} | {a} | {len(ims)} | {n} |")
    L += ["", f"Assignment (file field assigned_to): {dict(assigned)}", "",
          f"Images with pairs from more than one annotator: {multi or 'none'}", ""]
    (HERE / "annotation_status.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
