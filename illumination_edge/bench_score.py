#!/usr/bin/env python3
"""Score an edge-classification method on the synthetic shadow benchmark (original / injected pairs).

    illumination_edge/run.sh bench_score.py --det outputs/det/<method> [--bench ...] [--out outputs/scores/<method>]
    illumination_edge/run.sh bench_score.py --oracle        # self-test of the scorer on GT-derived detections

Detection format: one npz per image in --det, named <stem>.npz for each original image and <id>.npz for each
injected image (ids from manifest.csv), with (H, W) bool arrays
    illum      illumination-edge pixels (required)
    material   material-edge pixels (optional; empty if absent)
    ambiguous  ambiguous pixels (optional)

Sets (manifest column `set`): base (delta > 0, constant s), d0 (delta = 0 twins), sv (delta > 0, s varies smoothly
and steps at geometric edges; for Phase 5). --sets picks which are scored (default: all three, reported apart).

Per variant, with t = max(2, w/2) px and C = GT centreline (lit surfaces, score_valid):
  recall      PRIMARY. Fraction of C with an illum detection (injected image) within t.
  coverage    fraction of C with an illum detection within t OR within --geom-px (2) of a geometric edge
              (geom_v1_1 w < --geom-thr, 0.5): the shadow edge is either detected or explained by geometry.
  recall_t1   diagnostic: as recall, with tolerance t + 1.
  recall_chance  fraction of C within t of the ORIGINAL image's illum detections: what recall credits without any
              response to the injected shadow.
  recall_new  as recall, counting only injected-image illum detections more than --tol-orig from the original's.
  ambiguous   fraction of C with an ambiguous detection within t and no illum within t.
  confusion   fraction of C with a NEW material detection within t; "new" = more than --tol-orig px from every
              material detection in the original image, so real material edges crossing the shadow don't count.
  false alarms  injected illum detections that are > t from C, > t from the don't-care edges (gate_edge: where the
              lit gating ends the shadow; sjump_edge: s steps at geometric edges inside _sv shadows), > --tol-orig
              from every original illum detection, on score_valid pixels. Count, per 1000 C px and per Mpx.
              fa_far: the subset more than --far-px (20) from every pixel the injection changed (original vs
              injected image differ in any channel): non-local effects of the injection on the detector.
  nonlit_new  the non-lit remainder: the occluder isoline on surfaces judged not lit, where nothing was injected.
              Pixels within t of C are left out (they border the scored centreline). Fraction of the rest with a NEW
              illum detection (> --tol-orig from the original's) within t.
              Ideally ~0; it is reported separately and is not part of recall.
Pooled numbers sum pixels over variants, with 95% bootstrap CIs that resample source IMAGES (2000 resamples, seed 0;
all variants of an image move together; pooled ratio recomputed). "mean_" numbers average per-variant
rates (each variant weighs 1, so long dappled contours don't dominate). Every summary is given for all images and without --exclude-stems (default
taiwei_cui_070, whose lit mask needed a manual correction). Variants whose image has an under-noised channel
(robust noise fit below the measured floor, see make_benchmark --undernoise-flag) are flagged in per_variant.csv
and summarised as a stratum.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import common as C

STRATA = dict(delta=[0, 1e-9, 1, 2, 3, 4, 6, 10.0001], w=[1, 3, 6, 10, 15.0001], s=[0.5, 1.0, 1.5, 2.5, 3.5001])
ALPHA_DEG = float(np.degrees(np.arctan(0.06)))     # 3.43 deg: material_edges' shadow-leak allowance alpha = 0.06
SETS = ("base", "d0", "sv")


def load_det(path, shape):
    z = np.load(path)
    out = {}
    for k in ("illum", "material", "ambiguous"):
        a = z[k].astype(bool) if k in z.files else np.zeros(shape, bool)
        if a.shape != tuple(shape):
            raise ValueError(f"{path}: {k} {a.shape} vs {shape}")
        out[k] = a
    return out


def score_variant(gt, det_o, det_i, tol_orig=2.0, geom_near=None, changed=None, far_px=20.0):
    w = float(gt["w"])
    t = max(2.0, w / 2)
    sv = gt["score_valid"].astype(bool)
    Cl = gt["centerline"].astype(bool) & sv
    dontcare = gt["gate_edge"].astype(bool)
    if "sjump_edge" in gt.files:
        dontcare = dontcare | gt["sjump_edge"].astype(bool)
    n = int(Cl.sum())
    d_ill = C.dist_to(det_i["illum"])
    nonlit = gt["iso_nonlit"].astype(bool) & sv & (C.dist_to(Cl) > t)   # away from where the lit centreline ends
    hit = d_ill[Cl] <= t
    hit_t1 = d_ill[Cl] <= t + 1
    chance = C.dist_to(det_o["illum"])[Cl] <= t                     # the original's detections alone
    hit_new = C.dist_to(det_i["illum"] & (C.dist_to(det_o["illum"]) > tol_orig))[Cl] <= t
    cov = hit | geom_near[Cl] if geom_near is not None else hit
    amb = (C.dist_to(det_i["ambiguous"])[Cl] <= t) & ~hit
    mat_new = det_i["material"] & (C.dist_to(det_o["material"]) > tol_orig)
    conf = C.dist_to(mat_new)[Cl] <= t
    ill_new = det_i["illum"] & (C.dist_to(det_o["illum"]) > tol_orig)
    nl_new = C.dist_to(ill_new)[nonlit] <= t
    fa = ill_new & sv & (C.dist_to(Cl) > t) & (C.dist_to(dontcare) > t)
    nfa, nn = int(fa.sum()), int(nonlit.sum())
    nfa_far = int((fa & (C.dist_to(changed) > far_px)).sum()) if changed is not None else 0
    return dict(t=t, n_center=n, n_hit=int(hit.sum()), n_hit_t1=int(hit_t1.sum()), n_cov=int(cov.sum()),
                n_chance=int(chance.sum()), n_hit_new=int(hit_new.sum()),
                n_amb=int(amb.sum()), n_conf=int(conf.sum()), n_fa=nfa, n_fa_far=nfa_far,
                n_nonlit=nn, n_nonlit_new=int(nl_new.sum()),
                recall=hit.mean() if n else np.nan, recall_t1=hit_t1.mean() if n else np.nan,
                coverage=cov.mean() if n else np.nan, ambiguous=amb.mean() if n else np.nan,
                confusion=conf.mean() if n else np.nan, fa_per_1k_center=1000 * nfa / max(n, 1),
                fa_per_mpx=1e6 * nfa / sv.sum(), fa_far_per_mpx=1e6 * nfa_far / sv.sum(),
                nonlit_new=nl_new.mean() if nn else np.nan)


def boot_ci(rows, num, den, reps=2000, seed=0):
    """95% percentile CI of a pooled ratio sum(num)/sum(den), resampling IMAGES (all variants of a source image
    together) with replacement: variants of one image share its scene, materials and noise, so they are not
    independent. Strata with a single image get no CI."""
    stems = sorted({r["stem"] for r in rows})
    a = np.array([sum(r[num] for r in rows if r["stem"] == st) for st in stems], float)
    b = np.array([sum(r[den] for r in rows if r["stem"] == st) for st in stems], float)
    if len(a) < 2 or b.sum() == 0:
        return [float("nan"), float("nan")]
    idx = np.random.default_rng(seed).integers(0, len(a), (reps, len(a)))
    with np.errstate(invalid="ignore", divide="ignore"):
        x = a[idx].sum(1) / b[idx].sum(1)
    return [round(float(v), 4) for v in np.nanpercentile(x, [2.5, 97.5])]


def aggregate(rows):
    if not rows:
        return {}
    n = sum(r["n_center"] for r in rows)
    nn = sum(r["n_nonlit"] for r in rows)
    out = dict(n_ids=len(rows), n_center=n,
               recall=sum(r["n_hit"] for r in rows) / n, recall_t1=sum(r["n_hit_t1"] for r in rows) / n,
               recall_chance=sum(r["n_chance"] for r in rows) / n, recall_new=sum(r["n_hit_new"] for r in rows) / n,
               coverage=sum(r["n_cov"] for r in rows) / n, ambiguous=sum(r["n_amb"] for r in rows) / n,
               confusion=sum(r["n_conf"] for r in rows) / n, fa_per_1k_center=1000 * sum(r["n_fa"] for r in rows) / n,
               fa_per_mpx=float(np.mean([r["fa_per_mpx"] for r in rows])),
               fa_far_per_1k_center=1000 * sum(r["n_fa_far"] for r in rows) / n,
               fa_far_per_mpx=float(np.mean([r["fa_far_per_mpx"] for r in rows])),
               n_nonlit=nn, nonlit_new=sum(r["n_nonlit_new"] for r in rows) / nn if nn else float("nan"))
    for k in ("recall", "ambiguous", "confusion", "fa_per_1k_center"):
        out["mean_" + k] = float(np.nanmean([r[k] for r in rows]))
    for k, num in (("recall", "n_hit"), ("coverage", "n_cov"), ("recall_t1", "n_hit_t1"), ("recall_new", "n_hit_new"),
                   ("recall_chance", "n_chance"), ("confusion", "n_conf"),
                   ("ambiguous", "n_amb")):
        out[k + "_ci"] = boot_ci(rows, num, "n_center")
    out["nonlit_new_ci"] = boot_ci(rows, "n_nonlit_new", "n_nonlit")
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def strata(rows):
    groups = {}
    for typ in sorted({r["type"] for r in rows}):
        groups[f"type={typ}"] = [r for r in rows if r["type"] == typ]
    for key, edges in STRATA.items():
        for a, b in zip(edges[:-1], edges[1:]):
            if key == "delta" and a == 0:
                continue
            groups[f"{key} in [{a:g},{b:.3g})"] = [r for r in rows if a <= r[key] < b]
    groups[f"delta <= {ALPHA_DEG:.2f} (alpha)"] = [r for r in rows if r["delta"] <= ALPHA_DEG]
    groups[f"delta > {ALPHA_DEG:.2f} (alpha)"] = [r for r in rows if r["delta"] > ALPHA_DEG]
    groups["undernoised image"] = [r for r in rows if r["undernoised"]]
    groups["noise ok"] = [r for r in rows if not r["undernoised"]]
    for stem in sorted({r["stem"] for r in rows}):
        groups[f"image={stem}"] = [r for r in rows if r["stem"] == stem]
    return {name: aggregate(g) for name, g in groups.items() if g}


def summarize(rows, exclude_stems):
    out = {}
    for st in SETS:
        sel = [r for r in rows if r["set"] == st]
        if not sel:
            continue
        keep = [r for r in sel if r["stem"] not in exclude_stems]
        out[st] = dict(all=aggregate(sel), excl=aggregate(keep), strata=strata(sel))
    return out


def oracle_dets(bench, man):
    """Self-test detections: illum = GT centreline (injected), nothing in originals; material empty."""
    dets = {}
    for r in man:
        gt = np.load(bench / r["gt"])
        shape = gt["centerline"].shape
        empty = np.zeros(shape, bool)
        dets[r["stem"]] = dict(illum=empty, material=empty, ambiguous=empty)
        dets[r["id"]] = dict(illum=gt["centerline"].astype(bool), material=empty, ambiguous=empty)
    return dets


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, default=C.OUT / "benchmark")
    ap.add_argument("--det", type=Path, help="folder of detection npz files")
    ap.add_argument("--oracle", action="store_true", help="score GT-derived detections (scorer self-test)")
    ap.add_argument("--out", type=Path, help="write per_variant.csv and summary.json here")
    ap.add_argument("--sets", default="base,d0,sv", help="comma list of sets to score (default all)")
    ap.add_argument("--exclude-stems", nargs="*", default=["taiwei_cui_070"],
                    help="stems left out of the 'excl' summaries (default taiwei_cui_070)")
    ap.add_argument("--geom-thr", type=float, default=0.5, help="coverage: geom_v1_1 w below this is a geometric edge")
    ap.add_argument("--geom-px", type=float, default=2.0, help="coverage: centreline within this of a geometric edge")
    ap.add_argument("--far-px", type=float, default=20.0,
                    help="false alarms farther than this from every pixel the injection changed are reported apart")
    ap.add_argument("--tol-orig", type=float, default=2.0,
                    help="px: a detection within this of an original-image detection is not new (default 2)")
    args = ap.parse_args()
    if not (args.det or args.oracle):
        ap.error("give --det or --oracle")
    sets = set(args.sets.split(","))

    with open(args.bench / "manifest.csv") as f:
        man = [r for r in csv.DictReader(f) if r["set"] in sets]
    oracle = oracle_dets(args.bench, man) if args.oracle else None
    rows, cache, geo, orig = [], {}, {}, {}
    for r in man:
        gt = np.load(args.bench / r["gt"])
        shape = gt["centerline"].shape
        if r["stem"] not in geo:
            w, _ = C.load_geom(r["stem"], shape)
            geo[r["stem"]] = C.dist_to(w < args.geom_thr) <= args.geom_px
        if r["stem"] not in orig:
            orig = {r["stem"]: C.load_rgb(r["src"])}       # one original in memory at a time
        changed = np.any(C.load_rgb(args.bench / "images" / f"{r['id']}.tif") != orig[r["stem"]], -1)
        if oracle:
            det_o, det_i = oracle[r["stem"]], oracle[r["id"]]
        else:
            if r["stem"] not in cache:
                cache[r["stem"]] = load_det(args.det / f"{r['stem']}.npz", shape)
            det_o, det_i = cache[r["stem"]], load_det(args.det / f"{r['id']}.npz", shape)
        sc = score_variant(gt, det_o, det_i, args.tol_orig, geo[r["stem"]], changed, args.far_px)
        rows.append(dict(id=r["id"], set=r["set"], stem=r["stem"], type=r["type"], s=float(r["s"]),
                         w=float(r["w"]), delta=float(r["delta"]), undernoised=r["undernoised"], **sc))
    summary = dict(sets=summarize(rows, set(args.exclude_stems)), exclude_stems=args.exclude_stems,
                   tol_orig=args.tol_orig, det=str(args.det) if args.det else "oracle")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        with open(args.out / "per_variant.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    keys = ("recall", "recall_new", "recall_chance", "coverage", "recall_t1", "confusion", "fa_per_1k_center",
            "fa_far_per_1k_center", "nonlit_new")
    print(f"{'set':5s} {'scope':5s} " + " ".join(f"{k:>14s}" for k in keys))
    for st, d in summary["sets"].items():
        for scope in ("all", "excl"):
            print(f"{st:5s} {scope:5s} " + " ".join(f"{d[scope].get(k, float('nan')):14.4f}" for k in keys))


if __name__ == "__main__":
    main()
