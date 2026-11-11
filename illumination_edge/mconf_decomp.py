#!/usr/bin/env python3
"""Descriptive decomposition of step - material's m-confusion, held-out and dev v2 (no decision role).

    illumination_edge/run.sh mconf_decomp.py [--workers 10]      # -> outputs/heldout/mconf_decomp/report.md (+ pairs.csv)

Per m pair (centre rule: "confused" = a step - material illumination pixel within 1 px of the A-B segment):
  (1) where     at the boundary = the nearest detection on the segment is within 2 px (along the segment) of the
                located material boundary (m_confusion.seg_profile: max in-plane gradient, own-step fallback);
                elsewhere = confused but no detection within 2 px of it. The same rule as the scorer's (a) boundary
                confusion and m_confusion.py's at_boundary.
  (2) geometry  covered = geom_v1_1 w < 0.5 at some pixel of the boundary zone (pixels within 1 px of the segment
                whose position along it is within 2 px of the boundary): w_union = min(geom w, w_illum) relaxes there
                anyway, so the illumination detection adds no new relaxation at the boundary.
  (3) cause     the dev categories of m_confusion.py / m_confusion_examples.py: (1) boundary, chromatic; (2a) inside a
                patch, (2b) offset response, (2c) shading band, (2d) texture fragment; (3) dark/noisy; (4)
                lightness-like (same precedence and thresholds).
  harmful false relaxation, zone rule = confused at the boundary and not covered by geometry (above);
  harmful false relaxation, strict pixel rule = confused at the boundary and at least one step - material
                illumination pixel within 1 px of the segment and within 2 px (along it) of the boundary has geom
                w >= 0.5. The strict set contains the zone-rule set.
Shares are over all m pairs, unweighted and |s(4)|-weighted (importance.pair_s, as the primary metric). Dev = v2 pairs
(sky rule on), the frozen-identical dev detections outputs/det/diag_mat and the dev geom_v1_1; held-out = the frozen
snapshot, outputs/heldout/det/step_minus_material and outputs/heldout/geom. Dev is reported with and without 084.
"""

import argparse
import csv
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C

OUT = C.OUT / "heldout" / "mconf_decomp"
HO = C.OUT / "heldout"
CATS = ["1", "2a", "2b", "2c", "2d", "3", "4"]
NAMES = {"1": "(1) boundary, chromatic", "2a": "(2a) inside a patch", "2b": "(2b) offset response",
         "2c": "(2c) shading band", "2d": "(2d) texture fragment", "3": "(3) dark/noisy", "4": "(4) lightness-like"}


def m_record(q, img, p, noise, isd, il, lab, gw, Ls):
    """All decomposition fields of one m pair (shared with failure_review.py)."""
    import importance as IM
    import m_confusion as MC
    from m_confusion_examples import subtype
    H, W = il.shape
    ar, ac, br, bc = (int(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
    mr, mc = int(round((ar + br) / 2)), int(round((ac + bc) / 2))
    s, u, L, s_b, src = MC.seg_profile(p, isd[mr, mc], q)
    # boundary zone: segment band pixels within 2 px (along the segment) of the boundary
    band = MC.seg_hits(q, np.ones((H, W), bool))
    pos = (band[:, 0] - ar) * u[0] + (band[:, 1] - ac) * u[1]
    zone = band[np.abs(pos - s_b) <= 2]
    covered = bool(len(zone) and (gw[zone[:, 0], zone[:, 1]] < 0.5).any())
    pts = MC.seg_hits(q, il)
    IA, sA = MC.side_stats(img, noise, ar, ac, int(q["half_a"]))
    IB, sB = MC.side_stats(img, noise, br, bc, int(q["half_b"]))
    sig_dark = sA if IA < IB else sB
    rec = dict(image=q["image"], t=q["t"], w=abs(IM.pair_s(Ls, q, 4.0)[0]), called=len(pts) > 0,
               geom_cover=covered, boundary_from=src, at_boundary=False, cat="", s_boundary=float(s_b),
               sigma_dark=float(sig_dark), n_boundary_px=0, n_boundary_px_uncovered=0)
    if len(pts):
        sp = (pts[:, 0] - ar) * u[0] + (pts[:, 1] - ac) * u[1]
        ds = sp - s_b
        near = float(ds[np.argmin(np.abs(ds))])
        ha, hb = int(q["half_a"]), int(q["half_b"])
        inside = ((np.abs(pts[:, 0] - ar) <= ha) & (np.abs(pts[:, 1] - ac) <= ha)) | \
                 ((np.abs(pts[:, 0] - br) <= hb) & (np.abs(pts[:, 1] - bc) <= hb))
        at_b = abs(near) <= 2
        c = 2 if not at_b else 3 if sig_dark >= MC.NOISY else 4 if q["isd_angle_folded"] <= 15 else 1
        r = dict(in_patch_only=str(bool(inside.all())), ds=near)
        bp = pts[np.abs(ds) <= 2]                      # detection pixels on the segment within 2 px of the boundary
        rec.update(at_boundary=at_b, ds=round(near, 2), cat=subtype(r, q, il, lab) if c == 2 else str(c),
                   n_boundary_px=int(len(bp)), n_boundary_px_uncovered=int((gw[bp[:, 0], bp[:, 1]] >= 0.5).sum()) if len(bp) else 0)
    rec["harmful"] = bool(rec["called"] and rec["at_boundary"] and not covered)
    # strict pixel rule: harmful if any detection pixel within 2 px of the boundary on the segment has geom w >= 0.5
    rec["harmful_strict"] = bool(rec["called"] and rec["at_boundary"] and rec["n_boundary_px_uncovered"] > 0)
    return rec


def load_image_set(img_path, isd_path, det_path, geom_dir, stem):
    import importance as IM
    img = C.load_rgb(img_path)
    H, W = img.shape[:2]
    isd = C.unit(cv2.imread(str(isd_path), cv2.IMREAD_UNCHANGED).astype(np.float64))
    il = np.load(det_path)["illum"].astype(bool)
    lab, _ = ndi.label(il, structure=np.ones((3, 3)))
    gw = np.load(Path(geom_dir) / f"{stem}.npz")["w"].astype(np.float32)
    assert gw.shape == (H, W), (stem, gw.shape, (H, W))
    return dict(img=img, p=C.log_rgb(img), noise=C.estimate_noise_robust(img), isd=isd, il=il, lab=lab, gw=gw,
                Ls=IM.smooth(IM.lum(img), 4.0))


def _one(job):
    cv2.setNumThreads(1)
    setname, stem, img_path, isd_path, det_path, geom_dir, pairs = job
    D = load_image_set(img_path, isd_path, det_path, geom_dir, stem)
    return [dict(set=setname, **m_record(q, D["img"], D["p"], D["noise"], D["isd"], D["il"], D["lab"], D["gw"], D["Ls"]))
            for q in pairs if q["type"] == "m"]


def jobs_heldout():
    import pairs_score as PS
    F = json.loads((HO / "frozen.json").read_text())
    M = {i["stem"]: i for i in json.loads((HO / "manifest.json").read_text())["images"]}
    P = PS.read_pairs(F["csv"], exclude_sky=False)        # the scorer's sky rule dropped 0 held-out pairs
    return [("heldout", s, M[s]["path"], HO / "isd" / f"{s}_isd.tiff", HO / "det" / "step_minus_material" / f"{s}.npz",
             HO / "geom" / "stage_b" / "geom_v1_1", [q for q in P if q["image"] == s]) for s in F["included"]]


def jobs_dev():
    os.environ["PAIRS_SNAPSHOT"] = "v2"
    import pairs_score as PS
    P = PS.read_pairs(PS.snapshot()[1]["csv"])          # sky rule on, as in the dev scoring
    return [("dev", s, C.IMAGE_DIR / f"{s}.tif", C.ISD_DIR / f"{s}_isd.tiff", C.OUT / "det" / "diag_mat" / f"{s}.npz",
             C.GEOM_DIR, [q for q in P if q["image"] == s]) for s in [p.stem for p in C.list_images()]]


def table(R, label):
    n, wt = len(R), sum(r["w"] for r in R)
    sh = lambda sel: (sum(1 for r in R if sel(r)) / max(n, 1), sum(r["w"] for r in R if sel(r)) / max(wt, 1e-12))
    f = lambda x: f"{x[0]:.3f} / {x[1]:.3f}"
    L = [f"### {label}: {n} m pairs on {len({r['image'] for r in R})} images", "",
         "Shares of all m pairs, unweighted / |s(4)|-weighted.", "",
         "| | share |", "|---|---|",
         f"| confused (any detection within 1 px of the segment) | {f(sh(lambda r: r['called']))} |",
         f"| (1) at the boundary (<= 2 px) | {f(sh(lambda r: r['called'] and r['at_boundary']))} |",
         f"| (1) elsewhere on the segment only | {f(sh(lambda r: r['called'] and not r['at_boundary']))} |",
         f"| (2) at the boundary, covered by geom w < 0.5 | {f(sh(lambda r: r['called'] and r['at_boundary'] and r['geom_cover']))} |",
         f"| **harmful false relaxation**, zone rule (at the boundary; no geom w < 0.5 in the boundary zone) | **{f(sh(lambda r: r['harmful']))}** |",
         f"| **harmful false relaxation**, strict pixel rule (at the boundary; some boundary detection pixel has geom w >= 0.5) | **{f(sh(lambda r: r['harmful_strict']))}** |",
         f"| (context) boundary covered by geom w < 0.5, all m pairs | {f(sh(lambda r: r['geom_cover']))} |", "",
         "| (3) cause (confused pairs) | all confused | harmful, zone rule | harmful, strict rule |", "|---|---|---|---|"]
    for c in CATS:
        L.append(f"| {NAMES[c]} | {f(sh(lambda r, c=c: r['called'] and r['cat'] == c))} | {f(sh(lambda r, c=c: r['harmful'] and r['cat'] == c))} | "
                 f"{f(sh(lambda r, c=c: r['harmful_strict'] and r['cat'] == c))} |")
    L.append("")
    return L, dict(n=n, confused=sh(lambda r: r["called"]), at_boundary=sh(lambda r: r["called"] and r["at_boundary"]),
                   elsewhere=sh(lambda r: r["called"] and not r["at_boundary"]),
                   covered=sh(lambda r: r["called"] and r["at_boundary"] and r["geom_cover"]), harmful=sh(lambda r: r["harmful"]),
                   harmful_strict=sh(lambda r: r["harmful_strict"]),
                   cats={c: sh(lambda r, c=c: r["called"] and r["cat"] == c) for c in CATS})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    cv2.setNumThreads(1)                 # before any cv2 call in this process (the dev sky rule) and the fork
    J = jobs_heldout() + jobs_dev()
    with ProcessPoolExecutor(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        R = [r for res in ex.map(_one, J) for r in res]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "pairs.csv", "w", newline="") as f:
        keys = list(dict.fromkeys(k for r in R for k in r))
        w = csv.DictWriter(f, keys)
        w.writeheader(); w.writerows(R)
    L = ["# step - material m-confusion decomposition (descriptive only; no decision role)", "",
         "Definitions: mconf_decomp.py docstring. Held-out is spent (scored once); this does not change the decision.", ""]
    data = {}
    for lab, sel in (("Held-out (15 images, unbiased labels)", lambda r: r["set"] == "heldout"),
                     ("Dev v2 (10 images; development set)", lambda r: r["set"] == "dev"),
                     ("Dev v2 without taiwei_cui_084", lambda r: r["set"] == "dev" and r["image"] != "taiwei_cui_084")):
        T, d = table([r for r in R if sel(r)], lab)
        L += T; data[lab] = d
    L += ["### Harmful false relaxation per held-out image (unweighted / weighted share of that image's m pairs)", "",
          "| image | m pairs | confused | harmful, zone rule | harmful, strict rule |", "|---|---|---|---|---|"]
    for st in dict.fromkeys(r["image"] for r in R if r["set"] == "heldout"):
        X = [r for r in R if r["set"] == "heldout" and r["image"] == st]
        wt = sum(r["w"] for r in X)
        g = lambda k: f"{sum(r[k] for r in X) / len(X):.2f} / {sum(r['w'] for r in X if r[k]) / max(wt, 1e-12):.2f}"
        L.append(f"| {st} | {len(X)} | {g('called')} | {g('harmful')} | {g('harmful_strict')} |")
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    (OUT / "summary.json").write_text(json.dumps(data, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
