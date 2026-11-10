#!/usr/bin/env python3
"""Split confusion metrics on the real frozen pairs, rule-3 curves on them, and a blind m-pair label-review set.

    illumination_edge/run.sh split_metrics.py metrics [--workers 8]   # default points + rule-3 curves
    illumination_edge/run.sh split_metrics.py blind                   # blind m-pair review set (4 groups) + key
Outputs: outputs/scores/split/ (metrics.md / .json) and outputs/annotate/blind_review/.

Recall (unchanged): i+b pairs, centre rule (an illumination pixel within 1 px of the A-B centre segment).
Confusion, split (definitions accepted with the m-confusion analysis):
  (a) boundary confusion   m pair with an illumination pixel within 1 px of the segment whose position along the
                           segment is within 2 px of the located material boundary (max in-plane gradient; own-step
                           gradient where the in-plane step is not locatable; m_confusion.seg_profile)
  (b) off-boundary FA      m pair with an illumination pixel within 1 px of the segment more than 2 px (along the
                           segment) from that boundary
  (c) patch FA rate        share of the pixels inside all pairs' patches (i, m and b; union per image, squares of
                           half_a / half_b) that carry an illumination detection
Phase 4 output counted as illumination = illum OR ambiguous for the curves (as in rule 3); at the default points the
tables use illum only, like the real-pair report (the difference is < 1 %). Every pooled number is given for all
images and without taiwei_cui_084; CIs resample images (2000, seed 0).
Rule 3: recall read off each method's curve at boundary-confusion levels 0.05 / 0.10 / 0.15 for (a) and patch-FA levels
0.001 / 0.002 / 0.003 for (c). The m-confusion levels 0.1 / 0.2 / 0.3 do not fit these axes: at the default points (a)
is 0.07-0.24 except step_raw and (c) 0.0035-0.011, and the reference curves only extend down from their default
(stricter step threshold), so higher levels are "not reached". No operating point is chosen on real pairs.
"""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np

import common as C
import m_confusion as MC
import operating_curves as OC
import pairs_score as PS
import phase45_diag as PD

OUT = C.OUT / "scores" / f"split{PS.snap_suffix()}"
BLIND = C.OUT / "annotate" / "blind_review"
LEVELS = {"m_boundary": (0.05, 0.10, 0.15), "patch": (0.001, 0.002, 0.003)}   # inside every curve's range (see below)


def image_setup(stem):
    pairs = [q for q in PS.read_pairs(MC.FROZEN_CSV) if q["image"] == stem]
    img = C.load_rgb(C.IMAGE_DIR / f"{stem}.tif")
    p = C.log_rgb(img)
    isd = C.load_isd(stem).astype(np.float64)
    H, W = img.shape[:2]
    patch = np.zeros((H, W), bool)
    for q in pairs:
        for r, c, h in ((int(q["a_row"]), int(q["a_col"]), int(q["half_a"])), (int(q["b_row"]), int(q["b_col"]), int(q["half_b"]))):
            patch[max(r - h, 0):r + h + 1, max(c - h, 0):c + h + 1] = True
    mb = []
    for q in pairs:
        if q["type"] == "m":
            ar, ac, br, bc = (int(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
            mr, mc = int(round((ar + br) / 2)), int(round((ac + bc) / 2))
            n = isd[mr, mc] / np.linalg.norm(isd[mr, mc])
            s, u, L, sb, _ = MC.seg_profile(p, n, q)
            mb.append((q, u, sb))
    return pairs, patch, mb


def counts(det, pairs, patch, mb):
    ib = [q for q in pairs if q["type"] in ("i", "b")]
    hit_ib = sum(PS.near_segment(q, det) for q in ib)
    nb = noff = 0
    for q, u, sb in mb:
        pts = MC.seg_hits(q, det)
        if len(pts):
            sp = (pts[:, 0] - int(q["a_row"])) * u[0] + (pts[:, 1] - int(q["a_col"])) * u[1]
            nb += bool((np.abs(sp - sb) <= 2).any())
            noff += bool((np.abs(sp - sb) > 2).any())
    return dict(ib=(hit_ib, len(ib)), m_boundary=(nb, len(mb)), m_off=(noff, len(mb)),
                patch=(int((det & patch).sum()), int(patch.sum())))


def eval_image(stem, fams):
    pairs, patch, mb = image_setup(stem)
    so = OC.src_orig(stem)
    out = []
    for fam, x, P in fams:
        cnt = counts(so.det(stem, fam, x, P), pairs, patch, mb)
        for k, (h, n) in cnt.items():
            out.append(dict(set=k, fam=fam, x=x, stem=stem, hit=h, n=n))
    return out


def eval_default(job):
    stem, method = job
    pairs, patch, mb = image_setup(stem)
    det = np.load(C.OUT / "det" / method / f"{stem}.npz")["illum"].astype(bool)
    return [dict(set=k, method=method, stem=stem, hit=h, n=n) for k, (h, n) in counts(det, pairs, patch, mb).items()]


def pooled_ci(R, reps=2000):
    stems = sorted({r["stem"] for r in R})
    a = np.array([sum(r["hit"] for r in R if r["stem"] == s) for s in stems], float)
    b = np.array([sum(r["n"] for r in R if r["stem"] == s) for s in stems], float)
    idx = np.random.default_rng(0).integers(0, len(stems), (reps, len(stems)))
    with np.errstate(invalid="ignore"):
        bs = a[idx].sum(1) / b[idx].sum(1)
    return a.sum() / b.sum(), [round(float(v), 4) for v in np.nanpercentile(bs, [2.5, 97.5])]


def read_curve(rows, fam, conf_key, levels, stems_keep, reps=2000):
    xs = sorted({r["x"] for r in rows if r["fam"] == fam})
    stems = sorted(s for s in {r["stem"] for r in rows} if s in stems_keep)
    A = {k: np.zeros((len(xs), len(stems), 2)) for k in ("ib", conf_key)}
    for r in rows:
        if r["fam"] == fam and r["set"] in A and r["stem"] in stems:
            A[r["set"]][xs.index(r["x"]), stems.index(r["stem"])] = (r["hit"], r["n"])
    ib, cf = A["ib"], A[conf_key]
    idx = np.random.default_rng(0).integers(0, len(stems), (reps, len(stems)))
    out = {}
    for L in levels:
        full = PD.read_level(ib.sum(1), cf.sum(1), L)
        bs = np.array([PD.read_level(ib[:, k].sum(1), cf[:, k].sum(1), L) for k in idx])
        out[L] = dict(recall=None if np.isnan(full) else round(full, 4), boot=bs,
                      ci=PS.ci(bs[np.isfinite(bs)]) if np.isfinite(bs).any() else None, reach=round(float(np.isfinite(bs).mean()), 3))
    conf = cf.sum(1)[:, 0] / cf.sum(1)[:, 1]
    return out, [round(float(conf.min()), 4), round(float(conf.max()), 4)]


def cmd_metrics(args):
    OUT.mkdir(parents=True, exist_ok=True)
    stems = [p.stem for p in C.list_images()]
    methods = ["step_raw", "ref_w0.5", "ref_nogeom", "p4", "p4_k2", "p4_geom", "p5"]
    fb = PD.method_families()
    fams = [f for v in fb.values() for f in v]
    with ProcessPoolExecutor(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        drows = [r for res in ex.map(eval_default, [(s, m) for s in stems for m in methods]) for r in res]
        crows = [r for res in ex.map(partial(eval_image, fams=fams), stems) for r in res]
    scopes = {"all": set(stems), "without 084": set(stems) - {"taiwei_cui_084"}}
    L = ["# Split confusion metrics on the real frozen pairs", "",
         "(a) boundary confusion: m pairs with an illumination crossing within 2 px of the located material boundary; "
         "(b) off-boundary FA: m pairs with a crossing farther than 2 px from it; (c) patch FA: share of the pixels inside "
         "all pairs' patches (i, m, b) carrying an illumination detection. Recall: i+b, centre rule. Image CIs.", "",
         "## At each method's default point (illum detections)", "",
         "| method | images | i+b recall | (a) boundary confusion | (b) off-boundary FA | (c) patch FA rate |", "|---|---|---|---|---|---|"]
    res = {}
    for m in methods:
        for sc, keep in scopes.items():
            cells = []
            for k in ("ib", "m_boundary", "m_off", "patch"):
                v, ci = pooled_ci([r for r in drows if r["method"] == m and r["set"] == k and r["stem"] in keep])
                res[f"{m}|{sc}|{k}"] = dict(rate=round(v, 4), ci=ci)
                cells.append(f"{v:.4f} {ci}" if k == "patch" else f"{v:.3f} {ci}")
            L.append(f"| {m} | {sc} | " + " | ".join(cells) + " |")
    for conf_key, title in (("m_boundary", "(a) boundary confusion"), ("patch", "(c) patch FA rate")):
        for sc, keep in scopes.items():
            lv = LEVELS[conf_key]
            L += ["", f"## Rule 3 with {title} as the confusion axis, {sc}", "",
                  f"| method (swept threshold) | {title} range of the curve | " + " | ".join(f"recall @ {x} [CI] (reach)" for x in lv) + " |",
                  "|---|---|" + "---|" * len(lv)]
            boots = {}
            for name, fams_m in fb.items():
                rd, rng_ = read_curve(crows, fams_m[0][0], conf_key, lv, keep)
                boots[name] = rd
                res[f"rule3|{conf_key}|{sc}|{name}"] = {str(k): {kk: vv for kk, vv in v.items() if kk != "boot"} for k, v in rd.items()}
                L.append(f"| {name} | {rng_} | " + " | ".join(
                    "not reached" if rd[x]["recall"] is None else f"{rd[x]['recall']:.3f} {rd[x]['ci']} ({rd[x]['reach']:.2f})"
                    for x in lv) + " |")
            L += ["", "| paired difference | " + " | ".join(f"@ {x}" for x in lv) + " |", "|---|" + "---|" * len(lv)]
            for a, b in (("p4 (E)", "ref without geom (r)"), ("p4 + geom (E)", "ref_w0.5 (r)"), ("p4 k=2 (E)", "p4 (E)"),
                         ("p5 illum (e_c)", "p4 (E)"), ("p5 illum+amb (e_c)", "p4 (E)"),
                         ("p5 illum+amb (e_c)", "ref without geom (r)")):
                cells = []
                for x in lv:
                    d = boots[a][x]["boot"] - boots[b][x]["boot"]
                    ok = np.isfinite(d)
                    fa, fb_ = boots[a][x]["recall"], boots[b][x]["recall"]
                    cells.append("not reached" if fa is None or fb_ is None else f"{fa - fb_:+.3f} {PS.ci(d[ok])} ({ok.mean():.2f})")
                L.append(f"| {a} - {b} | " + " | ".join(cells) + " |")
    (OUT / "metrics.json").write_text(json.dumps(res, indent=1))
    (OUT / "metrics.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- blind review set
GROUPS = ("both", "p4_only", "step_material_only", "neither")


def cmd_blind(args):
    """About 100 m pairs of the frozen snapshot in four equal groups by who calls them illumination (p4 /
    step - material = ref_nogeom, centre rule), shuffled. review_blind.csv holds only t and image (load it in
    annotate_pairs.html review mode); the key (group, calls) is written separately to review_blind_key.csv."""
    BLIND.mkdir(parents=True, exist_ok=True)
    for old in list(BLIND.glob("blind_*")):
        old.unlink()                                   # the earlier per-method set is superseded
    calls = {}
    for m in ("p4", "ref_nogeom"):
        with open(C.OUT / "scores" / "m_confusion" / f"{m}_pairs.csv") as f:
            for r in csv.DictReader(f):
                calls.setdefault(r["t"], dict(image=r["image"]))[m] = r["called"] == "True"
    grp = lambda c: GROUPS[0] if c["p4"] and c["ref_nogeom"] else GROUPS[1] if c["p4"] else \
        GROUPS[2] if c["ref_nogeom"] else GROUPS[3]
    rng = np.random.default_rng(2)
    sel = []
    for g in GROUPS:
        ts = sorted(t for t, c in calls.items() if grp(c) == g)
        sel += [(ts[i], g) for i in rng.permutation(len(ts))[:args.per_group]]
    sel = [sel[i] for i in rng.permutation(len(sel))]
    with open(BLIND / "review_blind.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["t", "image"])
        wr.writerows([(t, calls[t]["image"]) for t, _ in sel])
    with open(BLIND / "review_blind_key.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["order", "t", "image", "group", "p4_called", "step_material_called"])
        wr.writerows([(k, t, calls[t]["image"], g, calls[t]["p4"], calls[t]["ref_nogeom"]) for k, (t, g) in enumerate(sel, 1)])
    from collections import Counter
    print(f"blind set: {len(sel)} m pairs, groups {dict(Counter(g for _, g in sel))}, available "
          f"{dict(Counter(grp(c) for c in calls.values()))} -> {BLIND}/review_blind.csv (+ review_blind_key.csv)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["metrics", "blind", "all"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--per-group", type=int, default=25)
    args = ap.parse_args()
    if args.cmd in ("metrics", "all"):
        cmd_metrics(args)
    if args.cmd in ("blind", "all"):
        cmd_blind(args)


if __name__ == "__main__":
    main()
