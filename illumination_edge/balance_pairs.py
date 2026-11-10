#!/usr/bin/env python3
"""Redundancy weights and a balanced evaluation subset for annotated pairs (tool B). Deletes nothing, moves nothing.

    illumination_edge/run.sh balance_pairs.py pairs_<time>_autosized.json [--k 25] [--out-dir outputs/annotate]

Only image pixels are used (patch medians of log RGB); no ISD map, no detector output.

Groups (per image and type): two pairs are "near-duplicates" when
    midpoints within 30 px, segment orientations within 30 deg (undirected), and the side-A medians and the side-B
    medians each within 0.15 log units in every channel (median log RGB over valid px at the pair's own sizes).
Groups are formed by complete linkage: a pair joins a group only if it is a near-duplicate of EVERY member (pairs
processed in t order; the first group that accepts it). Chaining along a long uniform edge therefore cannot merge
pairs that are far apart. Each pair gets redundancy_group (an id) and weight = 1 / group size.

Evaluation subset (per image and type): up to K pairs by farthest-point sampling in a feature space where one unit is
one grouping threshold: midpoint (row, col) / 30 px, side-A and side-B median log RGB / 0.15, and the doubled-angle
orientation (cos 2theta, sin 2theta) (chord 1 = 30 deg). Preference: patch_ok pairs first (FPS among them), then the
others if fewer than K; within a tier, the farthest-point distance is multiplied by 1 + 0.1 (min(half_a, half_b) - 1),
so larger patches win near-ties. The first pick is the tier's best (patch_ok, larger patches, earliest t). Selected
pairs get eval_subset = true, all others false.

Every change of redundancy_group / weight / eval_subset is logged in the pair's edits (op "balance", tool, version,
before, after); a rerun with unchanged pairs changes nothing. Outputs in --out-dir: pairs_<time>_balanced.json and
pairs_<time>_balanced_report.md (per image and type: pairs, groups, subset size; combinations below K).
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import common as C
import pairs_common as PC

TOOL, VERSION = "balance_pairs.py", "1.0"
POS_PX, ANG_DEG, COL_LOG = 30.0, 30.0, 0.15


def pair_features(q, images):
    d = images[q["image"]]
    mA = PC.patch_median(d, q["a_row"], q["a_col"], PC.hA(q))
    mB = PC.patch_median(d, q["b_row"], q["b_col"], PC.hB(q))
    nan3 = np.full(3, np.nan)
    th = np.arctan2(q["b_row"] - q["a_row"], q["b_col"] - q["a_col"])
    return dict(mid=np.array([(q["a_row"] + q["b_row"]) / 2, (q["a_col"] + q["b_col"]) / 2]), theta=th,
                cA=mA if mA is not None else nan3, cB=mB if mB is not None else nan3)


def near_dup(f, g):
    if np.hypot(*(f["mid"] - g["mid"])) > POS_PX:
        return False
    dth = abs((f["theta"] - g["theta"] + np.pi / 2) % np.pi - np.pi / 2)        # undirected orientation difference
    if np.degrees(dth) > ANG_DEG:
        return False
    return bool(np.all(np.abs(f["cA"] - g["cA"]) <= COL_LOG) and np.all(np.abs(f["cB"] - g["cB"]) <= COL_LOG))


def group(pairs, feats):
    """Complete-linkage groups within (image, type); returns {t: group id}."""
    gid = {}
    by = defaultdict(list)
    for q in sorted(pairs, key=lambda q: q["t"]):
        by[(q["image"], q["type"])].append(q)
    for (im, ty), qs in sorted(by.items()):
        groups = []
        for q in qs:
            for g in groups:
                if all(near_dup(feats[q["t"]], feats[o["t"]]) for o in g):
                    g.append(q)
                    break
            else:
                groups.append([q])
        for k, g in enumerate(groups):
            for q in g:
                gid[q["t"]] = f"{im}/{ty}/{k:03d}"
    return gid


def embed(f):
    return np.concatenate([f["mid"] / POS_PX, np.nan_to_num(f["cA"]) / COL_LOG, np.nan_to_num(f["cB"]) / COL_LOG,
                           [np.cos(2 * f["theta"]), np.sin(2 * f["theta"])]])


def subset(qs, feats, K):
    """Farthest-point sampling, patch_ok tier first; returns the set of selected t."""
    size = lambda q: min(PC.hA(q), PC.hB(q))
    chosen = []
    for tier in ([q for q in qs if q.get("patch_ok")], [q for q in qs if not q.get("patch_ok")]):
        cand = sorted(tier, key=lambda q: (-size(q), q["t"]))
        X = {q["t"]: embed(feats[q["t"]]) for q in cand}
        while cand and len(chosen) < K:
            if not chosen:
                pick = cand[0]
            else:
                S = np.array([embed(feats[t]) for t in chosen])
                score = [np.min(np.linalg.norm(S - X[q["t"]], axis=1)) * (1 + 0.1 * (size(q) - 1)) for q in cand]
                pick = cand[int(np.argmax(score))]          # argmax takes the first of ties: cand is ordered
            chosen.append(pick["t"])
            cand.remove(pick)
    return set(chosen)


def run(args):
    src = PC.load_json(args.json)
    pairs = json.loads(json.dumps(src["pairs"]))
    images = PC.Images(args.images)
    feats = {q["t"]: pair_features(q, images) for q in pairs}
    gid = group(pairs, feats)
    gsize = Counter(gid.values())
    by = defaultdict(list)
    for q in pairs:
        by[(q["image"], q["type"])].append(q)
    sel = set()
    for key, qs in by.items():
        sel |= subset(qs, feats, args.k)
    n_changed = 0
    for q in pairs:
        before = {k: q.get(k) for k in ("redundancy_group", "weight", "eval_subset")}
        q["redundancy_group"] = gid[q["t"]]
        q["weight"] = round(1.0 / gsize[gid[q["t"]]], 6)
        q["eval_subset"] = q["t"] in sel
        after = {k: q[k] for k in before}
        if before != after:
            ch = [k for k in before if before[k] != after[k]]
            q.setdefault("edits", []).append(dict(op="balance", at=PC.now_iso(), tool=TOOL, version=VERSION,
                                                  before={k: before[k] for k in ch}, after={k: after[k] for k in ch}))
            n_changed += 1
    paths = PC.out_paths(args.out_dir, "balanced", (".json", "_report.md"))
    obj = PC.new_snapshot(src, args.json, pairs, json.loads(json.dumps(src.get("deleted", []))), TOOL, VERSION,
                          f"redundancy groups (complete linkage: {POS_PX:g} px, {ANG_DEG:g} deg, {COL_LOG} log), "
                          f"weights 1/group size, eval subset K={args.k} by farthest-point sampling")
    PC.write_new(paths[".json"], obj)
    L = ["# Redundancy weights and evaluation subset", "",
         f"- input: `{args.json}` (unchanged)", f"- output: `{paths['.json']}`",
         f"- tool {TOOL} {VERSION}; K = {args.k}; near-duplicate: midpoints <= {POS_PX:g} px, orientation <= "
         f"{ANG_DEG:g} deg, side medians <= {COL_LOG} log per channel; complete linkage",
         f"- pairs whose metadata changed in this run: {n_changed}", "",
         "| image | type | pairs | groups (= sum of weights) | largest group | patch_ok | subset | subset patch_ok |",
         "|---|---|---|---|---|---|---|---|"]
    below = []
    for (im, ty), qs in sorted(by.items()):
        g = Counter(gid[q["t"]] for q in qs)
        sub = [q for q in qs if q["eval_subset"]]
        L.append(f"| {im} | {ty} | {len(qs)} | {len(g)} | {max(g.values())} | "
                 f"{sum(1 for q in qs if q.get('patch_ok'))} | {len(sub)} | {sum(1 for q in sub if q.get('patch_ok'))} |")
        if len(sub) < args.k:
            below.append(f"{im}/{ty}: {len(sub)} (groups {len(g)})")
    for ty in sorted({q["type"] for q in pairs}):
        qs = [q for q in pairs if q["type"] == ty]
        L.append(f"| **all** | {ty} | {len(qs)} | {len({gid[q['t']] for q in qs})} | "
                 f"{max(Counter(gid[q['t']] for q in qs).values())} | {sum(1 for q in qs if q.get('patch_ok'))} | "
                 f"{sum(q['eval_subset'] for q in qs)} | {sum(1 for q in qs if q['eval_subset'] and q.get('patch_ok'))} |")
    L += ["", f"## Image/type combinations with fewer than K = {args.k} subset pairs (need more annotation)", ""]
    L += [f"- {b}" for b in below] or ["- none"]
    missing = [f"{stem}/{t}" for stem in [p.stem for p in C.list_images()] for t in ("i", "m", "b")
               if (stem, t) not in by]
    if missing:
        L += ["", "No pairs at all: " + ", ".join(missing)]
    paths["_report.md"].write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("json", type=Path)
    ap.add_argument("--k", type=int, default=25)
    ap.add_argument("--images", type=Path, default=C.IMAGE_DIR)
    ap.add_argument("--out-dir", type=Path, default=C.OUT / "annotate")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
