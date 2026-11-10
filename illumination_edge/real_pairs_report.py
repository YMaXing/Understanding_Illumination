#!/usr/bin/env python3
"""Real-pair scoring on the FROZEN evaluation snapshot (Phase 3/4 methods), plus the real ISD-error diagnostic.

    illumination_edge/run.sh real_pairs_report.py [--methods step_raw ref_w0.5 p4] [--out outputs/scores_pairs/frozen]

The snapshot is checked against FROZEN_SNAPSHOT.md's SHA-256 before anything is read; it is exported (read-only use)
to outputs/annotate/frozen_pairs.csv (QC angle against the resize-512 ISD map) and frozen_pairs_fullres.csv (against
the full-resolution map). Scoring: pairs_score.py functions, for every combination of all pairs / --subset and
weighting none / group; i, b and m pairs; rules centre (primary) and excl. For m pairs the illumination-detection
rate is the material confusion, overall and for lightness-like m pairs (step within 15 deg of the ISD).
CIs resample images (2000, seed 0); macro = mean of per-image rates. Paired differences between methods use the
same pairs and resample images.

ISD-error diagnostic (no tuning): angle between each i pair's step (A lit - B shadow, patch medians of log RGB) and
the ISD map at the segment midpoint, for both maps; all i pairs and patch_ok only; against the benchmark's delta.
"""

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

import common as C
import pairs_score as PS

SNAP_NAME, SNAP = PS.snapshot()                    # PAIRS_SNAPSHOT=v1|v2
FROZEN, SHA = SNAP["json"], SNAP["sha"]
CONFIGS = [("all", "none"), ("all", "group"), ("subset", "none"), ("subset", "group")]


def export(isd_dir, out):
    r = subprocess.run([str(C.ROOT / "run.sh"), "annotate_pairs.py", "export", str(FROZEN), "--isd-dir", str(isd_dir),
                        "--out", str(out)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr)
    return out


def fmt(s, key="rate"):
    if not s or not s.get("n"):
        return "-"
    return f"{s[key]:.3f} {s.get('ci_images', '')}"


def paired_diff(rA, rB, key, weighted, reps=2000):
    """Difference of pooled weighted rates A - B on the same pairs, CI by resampling images."""
    ims = sorted({r["image"] for r in rA})
    w = np.array([r["weight"] if weighted else 1.0 for r in rA])
    a, b = np.array([r[key] for r in rA], float), np.array([r[key] for r in rB], float)
    im = np.array([ims.index(r["image"]) for r in rA])
    ha = np.array([np.sum((a * w)[im == k]) for k in range(len(ims))])
    hb = np.array([np.sum((b * w)[im == k]) for k in range(len(ims))])
    sw = np.array([np.sum(w[im == k]) for k in range(len(ims))])
    idx = np.random.default_rng(0).integers(0, len(ims), (reps, len(ims)))
    d = (ha[idx].sum(1) - hb[idx].sum(1)) / sw[idx].sum(1)
    wins = int(np.sum(ha / sw > hb / sw))
    return (ha.sum() - hb.sum()) / sw.sum(), PS.ci(d), f"{wins}/{len(ims)}"


def isd_diag(csv_paths, frozen):
    patch_ok = {str(q["t"]): bool(q.get("patch_ok")) for q in frozen["pairs"]}
    out = {}
    for name, path in csv_paths.items():
        with open(path) as f:
            rows = [r for r in csv.DictReader(f) if r["type"] == "i" and not PS.patch_on_sky(r)]   # sky rule
        for scope in ("all", "patch_ok"):
            R = [r for r in rows if scope == "all" or patch_ok.get(r["t"])]
            a = np.array([float(r["angle_deg"]) for r in R])
            per = {s: round(float(np.median([float(r["angle_deg"]) for r in R if r["image"] == s])), 2)
                   for s in sorted({r["image"] for r in R})}
            out[f"{name}/{scope}"] = dict(
                n=len(a), pct_25_50_75_90_95=[round(float(x), 2) for x in np.percentile(a, [25, 50, 75, 90, 95])],
                frac_gt={str(t): round(float((a > t).mean()), 3) for t in (2, 3.43, 4, 6, 10)},
                per_image_median=per)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=["step_raw", "ref_w0.5", "p4", "p4v2"])
    ap.add_argument("--out", type=Path, default=C.OUT / "scores_pairs" / f"frozen{PS.snap_suffix()}")
    args = ap.parse_args()
    sha = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
    if sha != SHA:
        raise SystemExit(f"frozen snapshot SHA-256 mismatch: {sha} != {SHA}")
    frozen = json.loads(FROZEN.read_text())
    csv512 = export(C.ISD_DIR, SNAP["csv"])
    csvfull = export(C.ISD_DIR_FULLRES, SNAP["csv_full"])
    args.out.mkdir(parents=True, exist_ok=True)
    pairs_all = PS.read_pairs(csv512)
    sky_ex = list(PS.SKY_EXCLUDED)
    exclude = {"taiwei_cui_084"}      # reporting rule (user): every pooled real-pair number also without 084
    res, rows_by = {}, {}
    for scope, wt in CONFIGS:
        pairs = [q for q in pairs_all if scope == "all" or q["eval_subset"]]
        for m in args.methods:
            rows = PS.score_pairs(pairs, C.OUT / "det" / m)
            rows_by[(m, scope, wt)] = rows
            res[(m, scope, wt)] = PS.summarize(rows, ["i", "b", "m"], exclude, wt == "group")
    (args.out / "summary.json").write_text(json.dumps(
        dict(snapshot=str(FROZEN), snapshot_sha256=sha, methods=args.methods,
             results={f"{m}|{s}|{w}": v for (m, s, w), v in res.items()}), indent=1))
    with open(args.out / "per_pair.csv", "w", newline="") as f:
        wr = None
        for m in args.methods:
            for r in rows_by[(m, "all", "none")]:
                r = dict(method=m, **r)
                wr = wr or csv.DictWriter(f, fieldnames=list(r))
                if f.tell() == 0:
                    wr.writeheader()
                wr.writerow(r)

    L = [f"# Real-pair scores on the frozen snapshot", "",
         f"- snapshot `{FROZEN.name}`, SHA-256 `{sha}` (matches FROZEN_SNAPSHOT.md)",
         f"- pairs: {len(pairs_all)} (i {sum(q['type'] == 'i' for q in pairs_all)}, b {sum(q['type'] == 'b' for q in pairs_all)}, "
         f"m {sum(q['type'] == 'm' for q in pairs_all)}); subset {sum(q['eval_subset'] for q in pairs_all)}",
         f"- sky rule: {len(sky_ex)} pairs with a patch on the sky mask excluded (" +
         ", ".join(f"{t} {sum(q['type'] == t for q in sky_ex)}" for t in ("i", "b", "m")) + "); per image: " +
         (", ".join(f"{s[-3:]} {sum(q['image'] == s for q in sky_ex)}" for s in sorted({q['image'] for q in sky_ex})) or "none"),
         "- rule centre = any detection within 1 px of the A-B centre segment (primary); excl = old patch-excluded rule",
         "- CIs resample images (10 images); macro = mean of per-image rates; detections from outputs/det/<method>/", ""]
    # 1. i+b recall
    L += ["## i + b recall (illumination pairs)", "",
          "| method | pairs | weighting | n | recall, centre [img CI] | macro [img CI] | recall, excl rule | "
          "recall without 084 [img CI] | i only | b only |", "|---|---|---|---|---|---|---|---|---|---|"]
    for scope, wt in CONFIGS:
        for m in args.methods:
            g = res[(m, scope, wt)]
            s = g["type=i+b"]["all"]["centre_illum_hit"]
            L.append(f"| {m} | {scope} | {wt} | {s['n']} | {fmt(s)} | {s['macro']:.3f} {s.get('macro_ci_images')} | "
                     f"{g['type=i+b']['all']['excl_illum_hit']['rate']:.3f} | "
                     f"{fmt(g['type=i+b']['excl']['centre_illum_hit'])} | "
                     f"{g['type=i']['all']['centre_illum_hit']['rate']:.3f} | "
                     f"{g.get('type=b', {}).get('all', {}).get('centre_illum_hit', {}).get('rate', float('nan')):.3f} |")
    # 2. m pairs
    mk = next(k for k in res[(args.methods[0], "all", "none")] if k.startswith("type=m, ISD"))
    L += ["", "## m pairs: illumination-detection rate (material confusion; lower is better)", "",
          f"Lightness-like = m pairs whose step lies within 15 deg of the ISD (QC angle, sign folded).", "",
          "| method | pairs | weighting | m: n | m: illum rate centre [img CI] | m: without 084 [img CI] | m: macro | "
          "m: excl rule | lightness-like: n | lightness-like: illum rate [img CI] | lightness-like: without 084 | "
          "lightness-like: excl rule | m: material detected |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for scope, wt in CONFIGS:
        for m in args.methods:
            g = res[(m, scope, wt)]
            a, l = g["type=m"]["all"], g.get(mk, {}).get("all", {})
            ax, lx = g["type=m"]["excl"], g.get(mk, {}).get("excl", {})
            L.append(f"| {m} | {scope} | {wt} | {a['centre_illum_hit']['n']} | {fmt(a['centre_illum_hit'])} | "
                     f"{fmt(ax['centre_illum_hit'])} | "
                     f"{a['centre_illum_hit']['macro']:.3f} | {a['excl_illum_hit']['rate']:.3f} | "
                     f"{l.get('centre_illum_hit', {}).get('n', 0)} | {fmt(l.get('centre_illum_hit'))} | "
                     f"{fmt(lx.get('centre_illum_hit'))} | "
                     f"{l.get('excl_illum_hit', {}).get('rate', float('nan')):.3f} | {a['centre_material_hit']['rate']:.3f} |")
    # 3. paired differences (main config: all pairs, no weighting) and subset/group
    L += ["", "## Paired differences (same pairs; image-bootstrap CI; images where the first method is higher)", "",
          "| comparison | pairs | weighting | images | i+b recall diff | m illum-rate diff | lightness-like m illum-rate diff |",
          "|---|---|---|---|---|---|---|"]
    for A, B in (("p4", "ref_w0.5"), ("p4", "ref_nogeom"), ("p4_geom", "ref_w0.5"), ("p4", "step_raw"),
                 ("ref_w0.5", "step_raw")):
        if A not in args.methods or B not in args.methods:
            continue
        for scope, wt in CONFIGS:
            for imgs, keep in (("all", lambda r: True), ("without 084", lambda r: r["image"] != "taiwei_cui_084")):
                cells = []
                for sel in (lambda r: r["type"] in ("i", "b"), lambda r: r["type"] == "m",
                            lambda r: r["type"] == "m" and r["isd_angle_folded"] <= 15):
                    ra = [r for r in rows_by[(A, scope, wt)] if sel(r) and keep(r)]
                    rb = [r for r in rows_by[(B, scope, wt)] if sel(r) and keep(r)]
                    d, c, wins = paired_diff(ra, rb, "centre_illum_hit", wt == "group")
                    cells.append(f"{d:+.3f} {c} ({wins})")
                L.append(f"| {A} - {B} | {scope} | {wt} | {imgs} | " + " | ".join(cells) + " |")
    # 4. per image (main config)
    L += ["", "## Per image (all pairs, no weighting, centre rule)", "",
          "| image | i+b n | " + " | ".join(f"{m} recall" for m in args.methods) + " | m n | " +
          " | ".join(f"{m} m illum" for m in args.methods) + " |", "|---|---|" + "---|" * len(args.methods) + "---|" +
          "---|" * len(args.methods)]
    for s in sorted({q["image"] for q in pairs_all}):
        g = {m: res[(m, "all", "none")] for m in args.methods}
        ib = {m: g[m]["type=i+b"]["per_image"]["centre_illum_hit"].get(s) for m in args.methods}
        mm = {m: g[m]["type=m"]["per_image"]["centre_illum_hit"].get(s) for m in args.methods}
        n_ib = next((v["n"] for v in ib.values() if v), 0)
        n_m = next((v["n"] for v in mm.values() if v), 0)
        L.append(f"| {s} | {n_ib} | " + " | ".join(f"{ib[m]['rate']:.3f}" if ib[m] else "-" for m in args.methods) +
                 f" | {n_m} | " + " | ".join(f"{mm[m]['rate']:.3f}" if mm[m] else "-" for m in args.methods) + " |")
    # 5. coverage recall: illumination detection OR geometric mask (geom_v1_1 w < 0.5) within 1 px of the segment
    geom = {s: C.load_geom(s, C.load_rgb(C.IMAGE_DIR / f"{s}.tif").shape)[0] < 0.5 for s in {q["image"] for q in pairs_all}}
    ghit = {str(q["t"]): int(PS.near_segment(q, geom[q["image"]])) for q in pairs_all}
    L += ["", "## Coverage recall on real i + b pairs: illumination detection OR geometric mask (w < 0.5) on the segment",
          "", "Geometric mask alone crosses the segment of "
          f"{np.mean([ghit[str(q['t'])] for q in pairs_all if q['type'] in ('i', 'b')]):.3f} of the i+b pairs "
          f"(i {np.mean([ghit[str(q['t'])] for q in pairs_all if q['type'] == 'i']):.3f}, "
          f"b {np.mean([ghit[str(q['t'])] for q in pairs_all if q['type'] == 'b']):.3f}) and "
          f"{np.mean([ghit[str(q['t'])] for q in pairs_all if q['type'] == 'm']):.3f} of the m pairs.", "",
          "| method | pairs | weighting | i+b recall | i+b coverage [img CI] | macro coverage |", "|---|---|---|---|---|---|"]
    for scope, wt in CONFIGS:
        for m in args.methods:
            rr = [dict(r, cov=int(r["centre_illum_hit"] or ghit[str(r["t"])])) for r in rows_by[(m, scope, wt)]
                  if r["type"] in ("i", "b")]
            s_cov = PS.stats(rr, "cov", wt == "group")
            s_rec = PS.stats(rr, "centre_illum_hit", wt == "group")
            L.append(f"| {m} | {scope} | {wt} | {s_rec['rate']:.3f} | {s_cov['rate']:.3f} {s_cov.get('ci_images')} | "
                     f"{s_cov['macro']:.3f} |")
    # 6. ISD error
    diag = isd_diag({"resize-512": csv512, "full-res": csvfull}, frozen)
    with open(C.OUT / "benchmark" / "manifest.csv") as f:
        deltas = np.array([float(r["delta"]) for r in csv.DictReader(f) if r["set"] == "base"])
    L += ["", "## Real ISD error from i pairs (diagnostic only; not used for tuning)", "",
          "Angle between each i pair's step (A lit - B shadow) and the ISD map at the segment midpoint.", "",
          "| ISD map | pairs | n | percentiles 25/50/75/90/95 (deg) | > 2 | > 3.43 (alpha) | > 4 (benchmark max) | > 6 | > 10 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, v in diag.items():
        mp, sc = k.split("/")
        L.append(f"| {mp} | {sc} | {v['n']} | {v['pct_25_50_75_90_95']} | " +
                 " | ".join(f"{v['frac_gt'][t]:.3f}" for t in ("2", "3.43", "4", "6", "10")) + " |")
    L += ["", f"Benchmark delta (base set, n = {len(deltas)}): percentiles 25/50/75/90/95 = "
          f"{[round(float(x), 2) for x in np.percentile(deltas, [25, 50, 75, 90, 95])]}; fraction > 3.43: "
          f"{(deltas > 3.43).mean():.3f}; range [{deltas.min():.2f}, {deltas.max():.2f}].", "",
          "Per-image median ISD error, i pairs (deg):", "",
          "| image | " + " | ".join(diag) + " |", "|---|" + "---|" * len(diag)]
    for s in sorted(diag["resize-512/all"]["per_image_median"]):
        L.append(f"| {s} | " + " | ".join(str(v["per_image_median"].get(s, "-")) for v in diag.values()) + " |")
    (args.out / "isd_error.json").write_text(json.dumps(diag, indent=1))
    (args.out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
