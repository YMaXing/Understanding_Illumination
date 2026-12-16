#!/usr/bin/env python3
"""Section 4, item 3: detector accuracy on annotated pairs (train and val only; the test split is never read).

    illumination_edge/run.sh ../reports/section4/detector_pairs.py

Scorer: the project's frozen pair scorer, rule `centre` (illumination_edge/pairs_score.py:near_segment, hash-locked in
illumination_edge/frozen/SCORER_v4.json), imported, not copied: a pair is "relaxed" (hit) if any True pixel of the
arm's mask lies within 1 px (Euclidean, pixel centres) of the continuous segment between the two patch centres.
Sky rule as pairs_score.read_pairs: pairs with any patch pixel on the geom_v1_1 sky mask (nearest-upsampled, as
common.load_geom) are dropped. Pairs marked unsure, or with an invalid patch (metrics per_pair.csv `invalid`), are
dropped as in the metric exclusions; low_snr / low_contrast (factorisation-metric exclusions) are not applied.
Masks: illumination arms use their binary `illum` mask; weight arms use w < 0.5 (the repo's edge convention,
metrics/config.yaml maps.geom_v1_1.edge_thr). Secondary rule `segmin`: min of the weight sampled (nearest pixel) every
0.25 px along the A-B centre segment is < 0.5 (weight arms only; for illumination arms the weight is their w_illum).
Rates per pair kind: i -> recall (hit rate); m and s_random -> false-relaxation rate; b -> hit rate (report only).
CI: cluster bootstrap over images (resample images with replacement, pool their pairs), 2000 resamples, seed 20261118,
percentile 2.5 / 97.5.
Outputs (reports/section4/detector_pairs/): per_pair.csv, rates.csv, rates.md
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "illumination_edge"))
import pairs_score as PS  # noqa: E402  (frozen scorer: near_segment)

ANN = HERE / "annotations_snapshot"
MAPS = HERE / "maps"
OUT = HERE / "detector_pairs"
METRICS_PER_PAIR = HERE / "metrics_baselines" / "per_pair.csv"
SPLIT = json.loads((REPO / "metrics/splits/split100.json").read_text())
SPLIT_OF = {x["stem"]: x["split"] for x in SPLIT["images"]}
GROUP_OF_SET = {"dev_v2": "dev", "heldout": "dev", "glossy_dev": "glossy", "glossy_confirm": "glossy", "draw54": "draw54"}
SPLITS = ("train", "val")
GROUPS = ("dev", "glossy", "draw54", "all")
KINDS = ("i", "m", "s_random", "b")
N_BOOT, SEED, THR = 2000, 20261118, 0.5
DEV_ONLY_ARMS = {"phase4_illum": REPO / "illumination_edge/outputs/det/p4",       # frozen/MANIFEST.json dev_name p4
                 "variantC_illum": REPO / "illumination_edge/outputs/det/ablC"}   # frozen/MANIFEST.json dev_name ablC
ARMS = ["geom_w", "step_raw_illum", "sm_illum", "default_illum", "sm_union", "default_union", "phase4_illum", "variantC_illum"]
W_ARMS = {"geom_w": "geom", "sm_illum": "sm_wi", "default_illum": "def_wi", "sm_union": "sm_wu", "default_union": "def_wu"}


def kind(p):
    return f"s_{p['pool']}" if p["type"] == "s" else p["type"]


def load_maps(stem, shape):
    g = np.load(MAPS / "geometry/stage_b/geom_v1_1" / f"{stem}.npz")
    w = g["w"].astype(np.float32)
    sky = cv2.resize(g["sky_mask"].astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    sm = np.load(MAPS / "weights/step_minus_material" / f"{stem}.npz")
    de = np.load(MAPS / "weights/default" / f"{stem}.npz")
    raw = np.load(MAPS / "candidates/step_raw" / f"{stem}.npz")["illum"].astype(bool)
    m = dict(geom=w, sky=sky, sm_wi=sm["w_illum"], sm_wu=sm["w_union"], def_wi=de["w_illum"], def_wu=de["w_union"])
    masks = dict(geom_w=w < THR, step_raw_illum=raw, sm_illum=sm["illum"].astype(bool), default_illum=de["illum"].astype(bool),
                 sm_union=sm["w_union"] < THR, default_union=de["w_union"] < THR)
    for a, d in DEV_ONLY_ARMS.items():
        p = d / f"{stem}.npz"
        masks[a] = np.load(p)["illum"].astype(bool) if p.exists() else None
    for k, v in masks.items():
        if v is not None and v.shape != tuple(shape):
            raise ValueError(f"{stem} {k}: {v.shape} vs {shape}")
    return m, masks


def on_sky(sky, p):
    H, W = sky.shape
    for e in (p["A"], p["B"]):
        r, c, h = e["y"], e["x"], e["r"]
        if sky[max(r - h, 0):min(r + h + 1, H), max(c - h, 0):min(c + h + 1, W)].any():
            return True
    return False


def segmin(w, q):
    ar, ac, br, bc = q["a_row"], q["a_col"], q["b_row"], q["b_col"]
    n = int(np.ceil(np.hypot(br - ar, bc - ac) / 0.25)) + 1
    t = np.linspace(0, 1, n)
    r = np.clip(np.rint(ar + t * (br - ar)).astype(int), 0, w.shape[0] - 1)
    c = np.clip(np.rint(ac + t * (bc - ac)).astype(int), 0, w.shape[1] - 1)
    return float(w[r, c].min())


def boot_rate(per_img, rng):
    """per_img: list of (hits, n) per image. Pooled rate and cluster-bootstrap percentile CI."""
    h = np.array([x[0] for x in per_img], float)
    n = np.array([x[1] for x in per_img], float)
    if n.sum() == 0:
        return None, None, None
    rate = h.sum() / n.sum()
    idx = rng.integers(0, len(n), size=(N_BOOT, len(n)))
    nb = n[idx].sum(1)
    ok = nb > 0
    rb = h[idx].sum(1)[ok] / nb[ok]
    return rate, float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5))


def main():
    invalid = {}
    if METRICS_PER_PAIR.exists():
        with open(METRICS_PER_PAIR) as f:
            for r in csv.DictReader(f):
                if r["method"] == "all_R":
                    invalid[(r["image"], r["id"])] = r["invalid"] in ("True", "true", "1")
    else:
        raise SystemExit(f"run run_metrics_s4.py first ({METRICS_PER_PAIR} missing: needed for the invalid-patch flag)")
    rows = []
    dropped = defaultdict(int)
    for f in sorted(ANN.glob("*.json")):
        if f.name == "annotators.json":
            continue
        d = json.loads(f.read_text())
        stem = d["image"]
        split = SPLIT_OF[stem]
        if split not in SPLITS or not d["pairs"]:
            continue
        shape = (d["height"], d["width"])
        m, masks = load_maps(stem, shape)
        for p in d["pairs"]:
            k = kind(p)
            if k not in KINDS:
                continue
            if p["confidence"] == "unsure":
                dropped["unsure"] += 1
                continue
            if invalid.get((stem, p["id"]), False):
                dropped["invalid"] += 1
                continue
            if on_sky(m["sky"], p):
                dropped["sky"] += 1
                continue
            q = dict(a_row=p["A"]["y"], a_col=p["A"]["x"], b_row=p["B"]["y"], b_col=p["B"]["x"])
            row = dict(image=stem, id=p["id"], split=split, group=GROUP_OF_SET[d["set"]], set=d["set"], kind=k,
                       ax=p["A"]["x"], ay=p["A"]["y"], bx=p["B"]["x"], by=p["B"]["y"], r_a=p["A"]["r"], r_b=p["B"]["r"])
            for a in ARMS:
                row[f"hit_{a}"] = "" if masks[a] is None else int(PS.near_segment(q, masks[a]))
            for a, key in W_ARMS.items():
                row[f"segmin_{a}"] = round(segmin(m[key], q), 4)
            rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "per_pair.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    rng = np.random.default_rng(SEED)
    res = []
    for rule, arms in (("centre", ARMS), ("segmin", list(W_ARMS))):
        for a in arms:
            for sp in SPLITS:
                for g in GROUPS:
                    for k in KINDS:
                        sel = [r for r in rows if r["split"] == sp and (g == "all" or r["group"] == g) and r["kind"] == k]
                        if rule == "centre":
                            sel = [r for r in sel if r[f"hit_{a}"] != ""]
                            hit = lambda r: r[f"hit_{a}"] == 1
                        else:
                            hit = lambda r: r[f"segmin_{a}"] < THR
                        per = defaultdict(lambda: [0, 0])
                        for r in sel:
                            per[r["image"]][0] += hit(r)
                            per[r["image"]][1] += 1
                        rate, lo, hi = boot_rate(list(per.values()), rng)
                        res.append(dict(rule=rule, arm=a, split=sp, group=g, kind=k, n_pairs=len(sel), n_images=len(per),
                                        rate=rate, ci_lo=lo, ci_hi=hi))
    with open(OUT / "rates.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(res[0]))
        wr.writeheader()
        wr.writerows(res)
    fm = lambda x: "n/a" if x is None else f"{x:.3f}"
    L = ["# Detector accuracy on pairs (train / val; reports/section4/detector_pairs.py)", "",
         f"dropped before scoring: {dict(dropped)}", ""]
    for rule in ("centre", "segmin"):
        L += [f"## rule {rule}", "", "| arm | split | group | kind | n pairs | n img | rate [95% CI] |", "|---|---|---|---|---|---|---|"]
        for r in res:
            if r["rule"] == rule and r["n_pairs"]:
                L.append(f"| {r['arm']} | {r['split']} | {r['group']} | {r['kind']} | {r['n_pairs']} | {r['n_images']} | "
                         f"{fm(r['rate'])} [{fm(r['ci_lo'])}, {fm(r['ci_hi'])}] |")
        L.append("")
    (OUT / "rates.md").write_text("\n".join(L) + "\n")
    print(OUT / "rates.md", len(rows), "pairs", dict(dropped))


if __name__ == "__main__":
    main()
