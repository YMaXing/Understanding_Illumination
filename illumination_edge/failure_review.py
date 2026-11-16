#!/usr/bin/env python3
"""Failure review tool for step - material (read-only; built from the frozen detections and scores).

    illumination_edge/run.sh failure_review.py build --set heldout      # primary
    illumination_edge/run.sh failure_review.py build --set dev          # dev v2, same layout
    illumination_edge/run.sh failure_review.py selftest [--set heldout|dev|both]

Output: outputs/failure_review/<set>/failure_review_<set>.html (+ <set>_data/ layer images, records.json, and
selftest.txt). Open the HTML in a browser; it never edits pairs.

This is NOT the blind annotator. It shows the detector's output, so it must never be used to label a set that may
still serve as a test set. It writes no labels: the only browser storage it uses is its own key
(failure_review_v1:notes:<set>), for optional free-text review notes, which are exported to a separate file. It never
reads or writes the annotators' keys (pair_annot_v1, pair_annot_v1_review).

Failures (step - material, centre rule: an illumination pixel within 1 px of the A-B segment):
  recall     every i/b pair not hit. Cause: "step detector did not fire" (raw step also misses) or "removed by
             material subtraction" (raw step hits). Sub-cause of the second, exclusive in this order (major_diag.py):
             b pair | additive (best neutral S >= 20 counts lowers the angle to the ISD by >= 1 deg to <= 3.4 deg) |
             ISD error > 3.4 deg (angle at S = 0) | other.
  precision  every m pair counted as confused. Fields from mconf_decomp.m_record: at the boundary (nearest detection
             within 2 px of the located boundary) vs elsewhere only (2a inside a patch, 2b offset response, 2c
             shading band, 2d texture fragment); geom coverage under the zone rule and the strict pixel rule;
             harmful flags; class (dark/noisy: darker side's log noise sigma >= 0.04; lightness-like: eq. 3 step
             within 15 deg of the ISD, folded; else chromatic), with dpar / dperp.
Per pair: |s| at sigma* 2 / 4 / 8 (importance.pair_s); the located step position (i/b: max |grad L_4|; m: the
m_confusion boundary); for i/b misses the eq. 3 step (dp = A - B of log-RGB patch medians, export QC angle to the
map ISD), best neutral S and the angles before / after, patch_ok / flags, the distance from the segment to the nearest
raw-step and material-edge pixels, and geom coverage (geom_v1_1 w < 0.5 within 2 px of the located step on the
segment band). Every failure gets a one-sentence explanation from a fixed template of these fields.

Self-test: the tool's counts (Python records and the page's own list filters, headless Chrome) must equal the frozen
scorer's (held-out: report.json; dev: pairs_score on the dev detections) for recall misses and m confusions, and the
decomposition's (mconf_decomp pairs.csv) for the m categories, at-boundary and both harmful rules; on dev also the
recall causes of major_diag failures.csv.
"""

import argparse
import csv
import html
import json
import os
import re
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C

OUT = C.OUT / "failure_review"
HO = C.OUT / "heldout"
CHROME = "/mnt/c/Program Files/Google/Chrome/Application/chrome.exe"
SIGMAS = (2.0, 4.0, 8.0)
MCAT = {"1": "at boundary: chromatic", "3": "at boundary: dark/noisy", "4": "at boundary: lightness-like",
        "2a": "elsewhere: inside a patch", "2b": "elsewhere: offset response", "2c": "elsewhere: shading band",
        "2d": "elsewhere: texture fragment"}
RCAUSE = ["step detector did not fire", "removed: b pair", "removed: additive (S)", "removed: ISD error > 3.4",
          "removed: other"]


# ---------------------------------------------------------------- sets
def set_config(name):
    import pairs_score as PS
    if name == "heldout":
        F = json.loads((HO / "frozen.json").read_text())
        M = {i["stem"]: i for i in json.loads((HO / "manifest.json").read_text())["images"]}
        P = PS.read_pairs(F["csv"], exclude_sky=False)          # the scorer's sky rule dropped 0 held-out pairs
        stems = list(F["included"])
        img = {s: M[s]["path"] for s in stems}
        isd = {s: HO / "isd" / f"{s}_isd.tiff" for s in stems}
        det, raw, geom = HO / "det" / "step_minus_material", HO / "det" / "step_raw", HO / "geom" / "stage_b" / "geom_v1_1"
        sky_n = 0
        title = "held-out (15 random images; spent, scored once)"
    elif name == "glossy":
        # glossy dev subset (12 images; development data): frozen labels (glossy_dev/frozen), the frozen detector's
        # Study-2 run (outputs/glossy_dev/det), geom_v1_1 generated 2026-11-15; sky rule applied by the evaluation
        GF = C.ROOT / "glossy_dev" / "frozen"
        F = json.loads((GF / "frozen.json").read_text())
        P = PS.read_pairs(C.ROOT / F["csv"], exclude_sky=False)
        GO = C.OUT / "glossy_dev"
        stems = ["acharya_mrudula_072", "baskar_akilan_005", "adke_neel_037", "taiwei_cui_105", "baskar_akilan_030", "gade_surabhi_013",
                 "acharya_mrudula_113", "taiwei_cui_100", "visaria_keval_025", "baskar_akilan_013", "taiwei_cui_097", "visaria_keval_036"]
        img = {s: C.CODEBASE / "image_data" / "glossy" / f"{s}.tif" for s in stems}
        isd = {s: GO / "isd" / f"{s}_isd.tiff" for s in stems}
        det, raw, geom = GO / "det" / "step_minus_material", GO / "det" / "step_raw", GO / "geom" / "stage_b" / "geom_v1_1"
        sky_n = 0
        title = "glossy dev subset (12 images; development data)"
    elif name == "glossy_confirm":
        # glossy confirmation set (9 independent category-A images; GLOSSY_PROTOCOL.md section 0): frozen labels
        # (glossy_confirm/frozen, blind), the frozen detector's Study-2 run (outputs/glossy_dev/det), geom_v1_1 generated
        # after the freeze (outputs/glossy_confirm_run/geom); sky rule applied by the scorer
        GF = C.ROOT / "glossy_confirm" / "frozen"
        F = json.loads((GF / "frozen.json").read_text())
        P = PS.read_pairs(C.ROOT / F["csv"], exclude_sky=False)
        GO = C.OUT / "glossy_dev"
        stems = ["acharya_mrudula_048", "acharya_mrudula_076", "adke_neel_006", "adke_neel_007", "amir_adnan_044", "taiwei_cui_089",
                 "visaria_keval_042", "visaria_keval_069", "visaria_keval_094"]
        img = {s: C.CODEBASE / "image_data" / "glossy" / f"{s}.tif" for s in stems}
        isd = {s: GO / "isd" / f"{s}_isd.tiff" for s in stems}
        det, raw, geom = GO / "det" / "step_minus_material", GO / "det" / "step_raw", C.OUT / "glossy_confirm_run" / "geom" / "stage_b" / "geom_v1_1"
        sky_n = 0
        title = "glossy confirmation set (9 images; blind, frozen 2026-11-15)"
    else:
        os.environ["PAIRS_SNAPSHOT"] = "v2"
        P = PS.read_pairs(PS.snapshot()[1]["csv"])              # sky rule on, as in the dev scoring
        sky_n = len(PS.SKY_EXCLUDED)
        stems = [p.stem for p in C.list_images()]
        img = {s: C.IMAGE_DIR / f"{s}.tif" for s in stems}
        isd = {s: C.ISD_DIR / f"{s}_isd.tiff" for s in stems}
        det, raw, geom = C.OUT / "det" / "diag_mat", C.OUT / "det" / "step_raw", C.GEOM_DIR
        title = "dev v2 (10 images; development set, not unbiased)"
    pairs = [q for q in P if q["image"] in stems]
    return dict(name=name, title=title, stems=stems, img=img, isd=isd, det=det, raw=raw, geom=geom, pairs=pairs, sky_n=sky_n)


# ---------------------------------------------------------------- per-image records
def seg_points(q, step=0.5):
    ar, ac, br, bc = (float(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
    L = float(np.hypot(br - ar, bc - ac))
    t = np.arange(0, L + 1e-9, step)
    u = np.array([br - ar, bc - ac]) / max(L, 1e-9)
    return ar + t * u[0], ac + t * u[1], u


def dist_from_segment(q, edt):
    rr, cc, _ = seg_points(q)
    return float(ndi.map_coordinates(edt, [rr, cc], order=1, mode="nearest").min())


def zone_cover(q, gw, s_pos):
    """geom w < 0.5 on the segment band (1 px) within 2 px along it of position s_pos: (any, fraction)."""
    import m_confusion as MC
    H, W = gw.shape
    ar, ac, br, bc = (int(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
    L = float(np.hypot(br - ar, bc - ac))
    u = np.array([br - ar, bc - ac]) / max(L, 1e-9)
    band = MC.seg_hits(q, np.ones((H, W), bool))
    pos = (band[:, 0] - ar) * u[0] + (band[:, 1] - ac) * u[1]
    z = band[np.abs(pos - s_pos) <= 2]
    if not len(z):
        return False, 0.0
    c = gw[z[:, 0], z[:, 1]] < 0.5
    return bool(c.any()), float(c.mean())


def f1(x):
    return None if x is None else round(float(x), 1)


def explain_ib(r):
    g = ("geometry covers the edge (geom w < 0.5), so w_union still relaxes it" if r["geom_cover"] else
         "geometry does not cover it, so the smoothness loss is not relaxed at this illumination edge")
    if r["cause"] == "step detector did not fire":
        return (f"The step detector did not fire on this edge (nearest raw step pixel {r['d_raw']:.1f} px from the segment); "
                f"{g}.")
    sub = r["sub"]
    if sub == "b pair":
        why = "it is a b pair, so its step contains a material change and a material edge is detected on it"
    elif sub == "additive (S)":
        why = (f"a neutral additive term S = {r['S']:.0f} counts aligns the step with the ISD ({r['angle0']:.1f} -> "
               f"{r['angle_S']:.1f} deg), so the off-ISD step that triggered the material edge comes from an additive term")
    elif sub == "ISD error > 3.4":
        why = (f"the step is {r['angle0']:.1f} deg from the map ISD (> 3.4) and no additive S explains it, so an ISD error "
               "makes the shadow look like a material change")
    else:
        why = (f"the step is {r['angle0']:.1f} deg from the ISD (within 3.4)" if r["angle0"] is not None else
               "the patch medians are unavailable") + ", so the material edge here is not explained by the step's colour (other)"
    return (f"The raw step fired but material subtraction removed every detection near the segment (nearest material edge "
            f"{r['d_mat']:.1f} px); {why}; {g}.")


def explain_m(r):
    if not r["at_boundary"]:
        sub = {"2a": "every crossing pixel lies inside the A or B patch, so the detection sits on a patch, not between them",
               "2b": f"the nearest detection is {abs(r['ds']):.1f} px from the boundary (offset response)",
               "2c": "a long illumination contour runs along the boundary nearby and crosses the segment (shading band)",
               "2d": "a small detection fragment crosses the segment away from the boundary (texture fragment)"}[r["cat"]]
        return f"Detection lies elsewhere on the segment: {sub}; it does not relax the material boundary itself, so it is not harmful."
    cls = {"lightness-like": f"the step is {r['angle_deg_folded']:.0f} deg from the ISD (lightness-like), so the chromaticity test treats it like a shadow",
           "dark/noisy": f"the darker side is noisy (log sigma {r['sigma_dark']:.3f} >= 0.04), so the chromaticity test cannot separate it from a shadow",
           "chromatic": (f"the step is {r['angle_deg_folded']:.0f} deg from the ISD (chromatic)" if np.isfinite(r["angle_deg_folded"]) else
                         "the export has no ISD angle for this pair, so the rule classes it as chromatic")
                        + ", yet no material edge was detected within 2 px to remove it"}[r["cls"]]
    if r["harmful"]:
        g = "geometry doesn't cover it, so this is a harmful false relaxation"
    elif r["harmful_strict"]:
        g = (f"geometry covers part of the boundary zone but {r['n_boundary_px_uncovered']} of {r['n_boundary_px']} boundary "
             "detection pixels have geom w >= 0.5, so it is harmful under the strict pixel rule only")
    else:
        g = "geometry already relaxes every boundary detection pixel (geom w < 0.5), so it adds no new relaxation"
    return f"Detection lies on the boundary ({r['ds']:+.1f} px); {cls}; {g}."


def _image(job):
    cv2.setNumThreads(1)
    import importance as IM
    import major_diag as MD
    import mconf_decomp as MCD
    import pairs_score as PS
    import candidates as CA
    import m_confusion as MC
    cfg, stem, out_dir = job
    D = MCD.load_image_set(cfg["img"][stem], cfg["isd"][stem], cfg["det"] / f"{stem}.npz", cfg["geom"], stem)
    img, il, gw = D["img"], D["il"], D["gw"]
    H, W = il.shape
    raw = np.load(cfg["raw"] / f"{stem}.npz")["illum"].astype(bool)
    mat = np.load(cfg["det"] / f"{stem}.npz")["material"].astype(bool)
    sky = CA.load_geom(cfg["geom"], stem, (H, W))[1]
    edt_raw = ndi.distance_transform_edt(~raw) if raw.any() else np.full((H, W), np.inf)
    edt_mat = ndi.distance_transform_edt(~mat) if mat.any() else np.full((H, W), np.inf)
    Lsig = {sg: IM.smooth(IM.lum(img), sg) for sg in SIGMAS}
    pairs = [q for q in cfg["pairs"] if q["image"] == stem]
    recs = []
    for q in pairs:
        s_ = {sg: IM.pair_s(Lsig[sg], q, sg) for sg in SIGMAS}
        major = q.get("major")
        r = dict(t=str(q["t"]), image=stem, type=q["type"],
                 M=None if major is None else str(major).strip() in ("1", "True", "true"),
                 a=[int(q["a_row"]), int(q["a_col"])], b=[int(q["b_row"]), int(q["b_col"])],
                 half=[int(q["half_a"]), int(q["half_b"])],
                 w2=abs(s_[2.0][0]), w4=abs(s_[4.0][0]), w8=abs(s_[8.0][0]),
                 dp=[float(q[k]) for k in ("dp_R", "dp_G", "dp_B")], angle_deg=float(q["angle_deg"]),
                 angle_deg_folded=float(q["isd_angle_folded"]), dpar=float(q["dpar"]), dperp=float(q["dperp"]),
                 patch_ok=q.get("patch_ok", ""), patch_flags=q.get("patch_flags", ""),
                 hit=bool(PS.near_segment(q, il)), failure="")
        if q["type"] in ("i", "b"):
            r["step_pos"] = s_[4.0][1]                         # located step: max |grad L_4| on the segment
            r["hit_raw"] = bool(PS.near_segment(q, raw))
            r["d_raw"] = round(dist_from_segment(q, edt_raw), 2)
            r["d_mat"] = round(dist_from_segment(q, edt_mat), 2)
            r["geom_cover"], r["geom_frac"] = zone_cover(q, gw, r["step_pos"])
            A = MD.patch(img, *r["a"], r["half"][0])
            B = MD.patch(img, *r["b"], r["half"][1])
            if A is not None and B is not None:
                S, a0, aS, _ = MD.best_S(A, B, MD.mid_n(D["isd"], q))
                r.update(S=round(S, 1), angle0=round(a0, 2), angle_S=round(aS, 2),
                         S_used=bool(S >= MD.S_MIN_USED and a0 - aS >= MD.ANG_GAIN_USED))     # as major_diag.s_fit_rows
            else:
                r.update(S=None, angle0=None, angle_S=None, S_used=None)
            if not r["hit"]:
                r["failure"] = "recall"
                if not r["hit_raw"]:
                    r["cause"], r["sub"] = "step detector did not fire", ""
                else:
                    r["cause"] = "removed by material subtraction"
                    r["sub"] = ("b pair" if q["type"] == "b" else
                                "additive (S)" if r["S_used"] and r["angle_S"] <= MD.ISD_TOL else
                                "ISD error > 3.4" if r["angle0"] is not None and r["angle0"] > MD.ISD_TOL else "other")
                r["cause_key"] = r["cause"] if not r["sub"] else "removed: " + r["sub"]
                r["explain"] = explain_ib(r)
        else:
            m = MCD.m_record(q, img, D["p"], D["noise"], D["isd"], il, D["lab"], gw, D["Ls"])
            assert m["called"] == r["hit"], (stem, q["t"])
            r.update({k: m[k] for k in ("at_boundary", "cat", "geom_cover", "harmful", "harmful_strict", "n_boundary_px",
                                        "n_boundary_px_uncovered", "sigma_dark", "boundary_from")})
            r["step_pos"] = m["s_boundary"]
            r["ds"] = m.get("ds")
            r["w4_decomp"] = m["w"]
            if r["hit"]:
                r["failure"] = "precision"
                r["cls"] = ("dark/noisy" if m["sigma_dark"] >= MC.NOISY else
                            "lightness-like" if q["isd_angle_folded"] <= 15 else "chromatic")
                r["cause_key"] = MCAT[m["cat"]]
                r["explain"] = explain_m(r)
        recs.append(r)
    # layers
    d = out_dir
    cv2.imwrite(str(d / f"{stem}_base.jpg"), C.tone(img)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(d / f"{stem}_x4.jpg"), C.tone(img, gain=4.0)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])

    def layer(mask, rgb, a):
        x = np.zeros((H, W, 4), np.uint8)
        x[mask] = (rgb[2], rgb[1], rgb[0], a)
        return x
    for nm, mask, rgb, a in (("smm", il, (255, 140, 0), 255), ("raw", raw, (255, 235, 0), 255), ("mat", mat, (0, 220, 255), 255),
                             ("geom", gw < 0.5, (60, 110, 255), 90), ("sky", sky if sky is not None else np.zeros((H, W), bool), (200, 80, 255), 110),
                             ("sat", (img >= 65000).any(-1), (255, 0, 0), 160)):
        cv2.imwrite(str(d / f"{stem}_{nm}.png"), layer(mask, rgb, a))
    return dict(stem=stem, H=H, W=W, recs=recs)


# ---------------------------------------------------------------- expected counts (independent sources)
def expected(cfg):
    """Scorer counts (recall misses, m confusions [, at boundary]) and decomposition counts, per image."""
    E = {"scorer": {}, "decomp": {}, "major_diag": None}
    stems = cfg["stems"]
    if cfg["name"] == "heldout":
        R = json.loads((HO / "report.json").read_text())["rows"]
        H = [r for r in R if r["kind"] == "pairhit" and r["method"] == "step_minus_material"]
        for s in stems:
            X = [r for r in H if r["stem"] == s]
            E["scorer"][s] = dict(recall_miss=sum(1 for r in X if r["type"] in ("i", "b") and not r["hit"]),
                                  m_confused=sum(1 for r in X if r["type"] == "m" and r["hit"]),
                                  m_at_boundary=sum(1 for r in X if r["type"] == "m" and r["bnd"]),
                                  n_ib=sum(1 for r in X if r["type"] in ("i", "b")), n_m=sum(1 for r in X if r["type"] == "m"))
    else:
        import pairs_score as PS
        rows = PS.score_pairs(cfg["pairs"], cfg["det"])
        for s in stems:
            X = [r for r in rows if r["image"] == s]
            E["scorer"][s] = dict(recall_miss=sum(1 for r in X if r["type"] in ("i", "b") and not r["centre_illum_hit"]),
                                  m_confused=sum(1 for r in X if r["type"] == "m" and r["centre_illum_hit"]),
                                  n_ib=sum(1 for r in X if r["type"] in ("i", "b")), n_m=sum(1 for r in X if r["type"] == "m"))
        F = list(csv.DictReader(open(C.OUT / "major" / "diag" / "failures.csv")))
        E["major_diag"] = dict(Counter(r["cat"] if r["cat"] == "step missed" else "removed: " + r["sub"] for r in F))
    D = [r for r in csv.DictReader(open(HO / "mconf_decomp" / "pairs.csv")) if r["set"] == cfg["name"]]
    for s in stems:
        X = [r for r in D if r["image"] == s]
        tr = lambda r, k: r[k] == "True"
        E["decomp"][s] = dict(m_confused=sum(tr(r, "called") for r in X), m_at_boundary=sum(tr(r, "called") and tr(r, "at_boundary") for r in X),
                              harmful=sum(tr(r, "harmful") for r in X), harmful_strict=sum(tr(r, "harmful_strict") for r in X),
                              cats={c: sum(tr(r, "called") and r["cat"] == c for r in X) for c in MCAT})
    return E


def tool_counts(recs, stems):
    out = {}
    for s in stems:
        X = [r for r in recs if r["image"] == s]
        m = [r for r in X if r["failure"] == "precision"]
        out[s] = dict(recall_miss=sum(r["failure"] == "recall" for r in X), m_confused=len(m),
                      m_at_boundary=sum(r["at_boundary"] for r in m), harmful=sum(r["harmful"] for r in m),
                      harmful_strict=sum(r["harmful_strict"] for r in m),
                      cats={c: sum(r["cat"] == c for r in m) for c in MCAT},
                      n_ib=sum(r["type"] in ("i", "b") for r in X), n_m=sum(r["type"] == "m" for r in X),
                      causes={c: sum(r.get("cause_key") == c for r in X if r["failure"] == "recall") for c in RCAUSE})
    return out


def py_check(T, E, stems):
    """Exact equality of the tool's counts with the scorer's and the decomposition's. Returns (lines, ok)."""
    L, ok = [], True
    for s in stems:
        t, sc, dc = T[s], E["scorer"][s], E["decomp"][s]
        checks = [("recall misses vs scorer", t["recall_miss"], sc["recall_miss"]),
                  ("m confusions vs scorer", t["m_confused"], sc["m_confused"]),
                  ("i/b pairs vs scorer", t["n_ib"], sc["n_ib"]), ("m pairs vs scorer", t["n_m"], sc["n_m"]),
                  ("m confusions vs decomposition", t["m_confused"], dc["m_confused"]),
                  ("m at boundary vs decomposition", t["m_at_boundary"], dc["m_at_boundary"]),
                  ("harmful (zone) vs decomposition", t["harmful"], dc["harmful"]),
                  ("harmful (strict) vs decomposition", t["harmful_strict"], dc["harmful_strict"])]
        if "m_at_boundary" in sc:
            checks.append(("m at boundary vs scorer (a)", t["m_at_boundary"], sc["m_at_boundary"]))
        checks += [(f"category {c} vs decomposition", t["cats"][c], dc["cats"][c]) for c in MCAT]
        for nm, a, b in checks:
            if a != b:
                ok = False
                L.append(f"FAIL {s}: {nm}: tool {a} vs {b}")
    if E["major_diag"] is not None:
        tc = Counter()
        for s in stems:
            tc.update({k: v for k, v in T[s]["causes"].items() if v})
        md = {("step detector did not fire" if k == "step missed" else k): v for k, v in E["major_diag"].items()}
        if dict(tc) != md:
            ok = False
            L.append(f"FAIL recall causes vs major_diag failures.csv: tool {dict(tc)} vs {md}")
        else:
            L.append(f"ok recall causes equal major_diag failures.csv: {dict(tc)}")
    tot = lambda k: sum(T[s][k] for s in stems)
    L.insert(0, f"{'PASS' if ok else 'FAIL'}: {len(stems)} images; recall misses {tot('recall_miss')}, m confusions "
                f"{tot('m_confused')} (at boundary {tot('m_at_boundary')}), harmful zone {tot('harmful')} / strict "
                f"{tot('harmful_strict')}; every per-image count equals the scorer and the decomposition" if ok else "")
    return L, ok


# ---------------------------------------------------------------- build
def merge_walkthrough(name, recs, notes=None):
    """Walkthrough descriptors and taxonomy classes (outputs/walkthrough/desc_<set>.json) and imported review-note tags."""
    import walkthrough as WT
    p = WT.OUT / f"desc_{name}.json"
    if not p.exists():
        return None
    D = {r["t"]: r for r in json.loads(p.read_text())["recs"]}
    N = WT.read_notes(notes) if notes else {}
    for r in recs:
        d = D[r["t"]]
        assert d["image"] == r["image"] and d["type"] == r["type"] and bool(d["hit"]) == bool(r["hit"]), r["t"]
        r["wt"] = WT.wt_fields(d)
        if r.get("explain") and r["wt"]["sentence"]:
            r["explain"] += " " + r["wt"]["sentence"]
        if r["t"] in N:
            r["tags"], r["user_note"] = N[r["t"]]["tags"], N[r["t"]]["note"]
    classes = Counter(D[r["t"]]["class"] for r in recs if r["failure"])
    return dict(classes=dict(classes), n_notes=len(N), notes_file=str(notes) if notes else None)


def build(name, workers, notes=None):
    cfg = set_config(name)
    out = OUT / name
    dd = out / f"{name}_data"
    dd.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    jobs = [(cfg, s, dd) for s in cfg["stems"]]
    with ProcessPoolExecutor(workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        res = list(ex.map(_image, jobs))
    recs = [r for x in res for r in x["recs"]]
    E = expected(cfg)
    T = tool_counts(recs, cfg["stems"])
    L, ok = py_check(T, E, cfg["stems"])
    WTX = merge_walkthrough(name, recs, notes)
    if WTX is not None:
        E["classes"] = WTX["classes"]
        L.append(f"walkthrough classes merged for {sum(WTX['classes'].values())} failures; notes imported: {WTX['n_notes']}")
    (dd / "records.json").write_text(json.dumps(recs, indent=0, default=float))
    data = dict(set=name, title=cfg["title"], sky_excluded=cfg["sky_n"], key=f"failure_review_v1:notes:{name}",
                images=[dict(stem=x["stem"], H=x["H"], W=x["W"]) for x in res], data_dir=f"{name}_data",
                pairs=recs, expected=E, mcat=MCAT, rcause=RCAUSE, py_check=L)
    page = HTML.replace("__DATA__", json.dumps(data, default=float).replace("</", "<\\/")).replace("__TITLE__", f"Failure review: {name}")
    (out / f"failure_review_{name}.html").write_text(page)
    print("\n".join(L))
    print(out / f"failure_review_{name}.html")
    if not ok:
        raise SystemExit(1)


# ---------------------------------------------------------------- headless self-test
def chrome(url, extra):
    return subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-first-run",
                           "--user-data-dir=C:\\Temp\\failure_review_chrome_test", *extra, url],
                          capture_output=True, text=True, timeout=600)


def selftest(name):
    page = OUT / name / f"failure_review_{name}.html"
    win = subprocess.run(["wslpath", "-w", str(page)], capture_output=True, text=True).stdout.strip()
    url = "file:///" + win.replace("\\", "/").replace(" ", "%20")
    dom = chrome(url + "#selftest", ["--window-size=1600,1000", "--virtual-time-budget=60000", "--dump-dom"]).stdout
    m = re.search(r'<pre id="selftest"[^>]*>(.*?)</pre>', dom, re.S)
    txt = html.unescape(m.group(1)) if m else "no self-test output"
    shot = subprocess.run(["wslpath", "-w", str(OUT / name / "screenshot.png")], capture_output=True, text=True).stdout.strip()
    chrome(url + "#shot", ["--window-size=1600,1000", "--virtual-time-budget=20000", f"--screenshot={shot}"])
    (OUT / name / "selftest.txt").write_text(txt + "\n")
    print(f"[{name}]\n{txt}")
    return "SELFTEST PASS" in txt


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root { --bg:#16181c; --panel:#202329; --line:#363a42; --fg:#e8e8e8; --dim:#9aa0a8; --acc:#ffb020; --bad:#ff4d4d; --mag:#ff4dff; --ok:#46e846; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:13px/1.35 system-ui, sans-serif; height:100vh; display:flex; flex-direction:column; }
header { padding:6px 10px; border-bottom:1px solid var(--line); display:flex; gap:12px; align-items:center; flex-wrap:wrap; }
header h1 { font-size:14px; margin:0; }
.ro { background:#5a1f1f; color:#ffd7d7; padding:2px 8px; border-radius:3px; font-size:12px; }
#counts { padding:4px 10px; border-bottom:1px solid var(--line); max-height:28vh; overflow:auto; font-size:12px; }
#counts table { border-collapse:collapse; } #counts td, #counts th { border:1px solid var(--line); padding:1px 5px; text-align:right; }
#counts th { background:var(--panel); font-weight:600; } #counts td:first-child { text-align:left; }
#counts tr.cur td { background:#2d3340; }
main { flex:1; display:flex; min-height:0; }
#side { width:300px; border-right:1px solid var(--line); display:flex; flex-direction:column; min-height:0; }
#side .ctl { padding:6px; display:grid; gap:4px; border-bottom:1px solid var(--line); }
#list { overflow:auto; flex:1; }
.item { padding:3px 6px; border-bottom:1px solid #2a2d33; cursor:pointer; }
.item.sel { background:#3a3320; } .item .w { float:right; color:var(--dim); }
.tag { display:inline-block; padding:0 4px; border-radius:2px; font-size:11px; margin-right:3px; }
.t-recall { background:#5a1f1f; } .t-precision { background:#4a1f4a; } .t-harm { background:#7a2a00; }
#viewwrap { flex:1; position:relative; min-width:0; }
canvas { position:absolute; inset:0; width:100%; height:100%; cursor:crosshair; }
#info { width:380px; border-left:1px solid var(--line); overflow:auto; padding:8px; }
#info table { border-collapse:collapse; width:100%; } #info td { padding:1px 3px; vertical-align:top; border-bottom:1px solid #2a2d33; }
#info td:first-child { color:var(--dim); width:42%; }
.expl { background:var(--panel); padding:6px; border-left:3px solid var(--acc); margin:6px 0; }
textarea { width:100%; height:70px; background:#111; color:var(--fg); border:1px solid var(--line); }
select, button { background:var(--panel); color:var(--fg); border:1px solid var(--line); padding:2px 4px; }
.keys { color:var(--dim); font-size:11px; } .k { color:var(--acc); font-family:monospace; }
label { white-space:nowrap; }
#toast { position:fixed; bottom:10px; left:50%; transform:translateX(-50%); background:#000c; padding:4px 10px; border-radius:3px; display:none; }
pre#selftest { position:fixed; right:0; bottom:0; max-height:40vh; overflow:auto; background:#000e; margin:0; padding:6px; font-size:11px; display:none; }
</style></head><body>
<header><h1 id="ttl"></h1><span class="ro">READ-ONLY review of detector failures &mdash; not the blind annotator; no labels are edited</span>
<label><input type="checkbox" id="L_smm" checked> 1 step&minus;material</label>
<label><input type="checkbox" id="L_raw"> 2 raw step</label>
<label><input type="checkbox" id="L_mat"> 3 material edges</label>
<label><input type="checkbox" id="L_geom"> 4 geom w&lt;0.5</label>
<label><input type="checkbox" id="L_sky"> 5 sky</label>
<label><input type="checkbox" id="L_seg" checked> 6 segment / patches / step</label>
<label><input type="checkbox" id="L_oth"> o other pairs</label>
<label><input type="checkbox" id="L_sat"> 7 saturation</label>
<label><input type="checkbox" id="L_x4"> e &times;4</label>
<span class="keys">pairs: <b style="color:#ff4d4d">i/b missed</b>, <b style="color:#ff4dff">m confused</b> (white halo = harmful, strict rule), grey = other; white tick = located step. Layers: <b style="color:#ff8c00">step&minus;material</b>,
<b style="color:#ffeb00">raw step</b>, <b style="color:#00dcff">material edges</b>, <b style="color:#6e8cff">geom w&lt;0.5</b>,
<b style="color:#c850ff">sky</b>, <b style="color:#ff3030">saturated (&ge; 65000)</b></span>
</header>
<div id="counts"></div>
<main>
<div id="side"><div class="ctl">
<select id="img"></select>
<select id="ftype"><option value="all">all failures</option><option value="recall">recall: i/b missed</option>
<option value="precision">precision: m confused</option><option value="harm">m harmful (zone rule)</option>
<option value="harms">m harmful (strict rule)</option></select>
<select id="fcause"><option value="">any cause</option></select>
<select id="fclass"><option value="">any walkthrough class</option></select>
<div class="keys"><span class="k">n</span>/<span class="k">p</span> next / previous listed failure (continues into the next image) &nbsp;
<span class="k">N</span>/<span class="k">P</span> image &nbsp; <span class="k">f</span> fit &nbsp; wheel zoom, right / middle / shift-drag pan, click a pair</div>
</div><div id="list"></div></div>
<div id="viewwrap"><canvas id="cv"></canvas></div>
<div id="info"><div class="keys">Select a failure in the list or click a pair.</div></div>
</main>
<div id="toast"></div><pre id="selftest"></pre>
<script>const DATA = __DATA__;</script>
<script>
"use strict";
const cv = document.getElementById("cv"), ctx = cv.getContext("2d");
const KEY = DATA.key;                                  // own storage key only; never pair_annot_v1*
const S = {i: 0, sel: null, view: null, imgs: {}, drag: null, test: location.hash === "#selftest", shot: location.hash === "#shot"};
const LAYERS = ["smm", "raw", "mat", "geom", "sky", "sat", "seg", "oth", "x4"];
const L = Object.fromEntries(LAYERS.map(k => [k, document.getElementById("L_" + k)]));
const byImg = {}; for (const q of DATA.pairs) (byImg[q.image] = byImg[q.image] || []).push(q);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const fx = (x, d = 3) => x === null || x === undefined || Number.isNaN(x) ? "n/a" : (+x).toFixed(d);
let NOTES = {};
function loadNotes() { try { NOTES = JSON.parse(localStorage.getItem(KEY) || "{}") || {}; } catch (e) { NOTES = {}; } }
function saveNotes() { try { localStorage.setItem(KEY, JSON.stringify(NOTES)); } catch (e) {} }
function toast(m) { const t = document.getElementById("toast"); t.textContent = m; t.style.display = "block"; S.lastToast = m;
  clearTimeout(toast.h); toast.h = setTimeout(() => t.style.display = "none", 1800); }

// ---- filtering (also used by the self-test)
function isFail(q) { return q.failure === "recall" || q.failure === "precision"; }
function passes(q, ftype, fcause) {
  if (!isFail(q)) return false;
  if (ftype === "recall" && q.failure !== "recall") return false;
  if (ftype === "precision" && q.failure !== "precision") return false;
  if (ftype === "harm" && !(q.failure === "precision" && q.harmful)) return false;
  if (ftype === "harms" && !(q.failure === "precision" && q.harmful_strict)) return false;
  if (fcause && q.cause_key !== fcause) return false;
  const fcl = document.getElementById("fclass") ? document.getElementById("fclass").value : "";
  if (fcl && !(q.wt && q.wt.class === fcl)) return false;
  return true;
}
function listFor(stem, ftype, fcause) { return (byImg[stem] || []).filter(q => passes(q, ftype, fcause)).sort((a, b) => b.w4 - a.w4 || (a.t < b.t ? -1 : 1)); }
const cur = () => DATA.images[S.i];
const F = () => [document.getElementById("ftype").value, document.getElementById("fcause").value];

// ---- counts table
function countRow(stem) {
  const X = byImg[stem] || [], r = X.filter(q => q.failure === "recall"), m = X.filter(q => q.failure === "precision");
  const c = k => r.filter(q => q.cause_key === k).length, mc = k => m.filter(q => q.cat === k).length;
  return [X.filter(q => q.type !== "m").length, r.length, ...DATA.rcause.map(c), X.filter(q => q.type === "m").length, m.length,
          ...Object.keys(DATA.mcat).map(mc), m.filter(q => q.harmful).length, m.filter(q => q.harmful_strict).length];
}
function renderCounts() {
  const hdr = ["image", "i/b", "missed", "not fired", "rm: b", "rm: additive", "rm: ISD", "rm: other", "m", "confused",
               ...Object.keys(DATA.mcat).map(k => DATA.mcat[k].replace("at boundary: ", "bnd: ").replace("elsewhere: ", "else: ")), "harmful zone", "harmful strict"];
  let h = "<table><tr>" + hdr.map(x => `<th>${esc(x)}</th>`).join("") + "</tr>";
  const tot = new Array(hdr.length - 1).fill(0);
  DATA.images.forEach((im, k) => { const r = countRow(im.stem); r.forEach((v, j) => tot[j] += v);
    h += `<tr class="${k === S.i ? "cur" : ""}"><td>${esc(im.stem)}</td>${r.map(v => `<td>${v}</td>`).join("")}</tr>`; });
  h += `<tr><td><b>all</b></td>${tot.map(v => `<td><b>${v}</b></td>`).join("")}</tr></table>`;
  if (DATA.sky_excluded) h += `<div class="keys">${DATA.sky_excluded} pairs excluded by the sky rule (not scored, not shown).</div>`;
  document.getElementById("counts").innerHTML = h;
}

// ---- list + info
function renderList() {
  const [ft, fc] = F(), L_ = listFor(cur().stem, ft, fc);
  document.getElementById("list").innerHTML = L_.length ? L_.map(q => `<div class="item${S.sel === q.t ? " sel" : ""}" data-t="${q.t}">` +
    `<span class="w">|s| ${fx(q.w4)}</span><span class="tag t-${q.failure}">${q.failure === "recall" ? q.type + " miss" : "m conf"}</span>` +
    (q.harmful ? '<span class="tag t-harm">harmful</span>' : q.harmful_strict ? '<span class="tag t-harm">harmful*</span>' : "") +
    `<br><span class="keys">${esc(q.cause_key)}${q.wt ? " &middot; <b>" + esc(q.wt.class) + "</b>" : ""}${q.tags && q.tags.length ? " &middot; your tags: " + esc(q.tags.join(" ")) : ""}</span></div>`).join("") : '<div class="item keys">no failures under this filter</div>';
  for (const el of document.querySelectorAll(".item[data-t]")) el.onclick = () => select(el.dataset.t, true);
}
function row(k, v) { return `<tr><td>${esc(k)}</td><td>${v}</td></tr>`; }
function renderInfo() {
  const q = DATA.pairs.find(x => x.t === S.sel), el = document.getElementById("info");
  if (!q) { el.innerHTML = '<div class="keys">Select a failure in the list or click a pair.</div>'; return; }
  let h = `<b>${esc(q.image)}</b> t=${esc(q.t)} &nbsp; <span class="tag t-${q.failure || "none"}">${q.failure ? q.failure + " failure" : "not a failure"}</span>`;
  if (q.explain) h += `<div class="expl">${esc(q.explain)}</div>`;
  h += "<table>" + row("type", q.type) + row("M tag", q.M === null ? "n/a (no tags on this set)" : q.M ? "yes" : "no") +
       row("|s| at sigma* 2 / 4 / 8", `${fx(q.w2)} / ${fx(q.w4)} / ${fx(q.w8)}`) + row("hit (centre rule)", q.hit ? "yes" : "no");
  if (q.type !== "m") {
    h += row("eq. 3 step dp = A - B (log RGB)", q.dp.map(v => fx(v, 3)).join(", ")) +
         row("angle to ISD (export QC)", `${fx(q.angle_deg, 1)} deg (folded ${fx(q.angle_deg_folded, 1)})`) +
         row("dpar / dperp", `${fx(q.dpar)} / ${fx(q.dperp)}`) +
         row("best neutral S", q.S === null ? "n/a (patch unavailable)" : `${fx(q.S, 1)} counts: angle ${fx(q.angle0, 2)} -> ${fx(q.angle_S, 2)} deg; S used ${q.S_used ? "yes" : "no"}`) +
         row("patch_ok / flags", `${esc(q.patch_ok)} / ${esc(q.patch_flags || "-")}`) +
         row("nearest raw step / material edge", `${fx(q.d_raw, 1)} / ${fx(q.d_mat, 1)} px`) +
         row("raw step hits the segment", q.hit_raw ? "yes" : "no") +
         row("geom w < 0.5 at the step (±2 px)", `${q.geom_cover ? "yes" : "no"} (${fx(100 * q.geom_frac, 0)}% of the zone)`);
    if (q.failure) h += row("cause", esc(q.cause)) + (q.sub ? row("sub-cause", esc(q.sub)) : "");
  } else {
    h += row("in-plane / along-ISD step", `dperp ${fx(q.dperp)} / dpar ${fx(q.dpar)}`) +
         row("angle to ISD (folded)", `${fx(q.angle_deg_folded, 1)} deg`) + row("darker side log sigma", fx(q.sigma_dark, 4));
    if (q.failure) h += row("where", q.at_boundary ? `at the boundary (${fx(q.ds, 1)} px)` : `elsewhere only (nearest ${fx(q.ds, 1)} px): ${esc(DATA.mcat[q.cat])}`) +
         row("class", esc(q.cls)) + row("category", esc(DATA.mcat[q.cat])) +
         row("geom cover, zone rule", q.geom_cover ? "yes" : "no") +
         row("boundary detection px with geom w >= 0.5", `${q.n_boundary_px_uncovered} of ${q.n_boundary_px}`) +
         row("harmful: zone / strict rule", `${q.harmful ? "YES" : "no"} / ${q.harmful_strict ? "YES" : "no"}`);
  }
  h += "</table>";
  if (q.wt) {
    const w = q.wt, b = v => v === null || v === undefined ? "n/a" : v === true ? "yes" : v === false ? "no" : esc(v);
    h += "<p class=\"keys\">Walkthrough descriptors (walkthrough/QUEUE.md)</p><table>" +
      row("class (stated order) / proposed order", `<b>${b(w.class)}</b> / ${b(w.class_proposed)}`) + row("flags", b((w.flags || []).join(", ") || "-")) +
      (q.tags ? row("your tags (imported notes)", b(q.tags.join(" ") || "-")) : "") +
      (q.type !== "m" ? row("miss split", b(w.miss_split)) : "") +
      row("|s(8)|/|s(2)|; band width (erf fit)", `${fx(w.ratio82, 2)}; ${fx(w.band_w_fit, 1)} px`) +
      row("polarity; paired edge (seam width)", `${b(w.polarity)}; ${b(w.paired_edge)} (${fx(w.seam_width, 1)} px)`) +
      row("dark dip depth / width; seam", `${fx(w.dip_depth, 2)} / ${fx(w.dip_width, 1)} px; ${b(w.dark_dip)}`) +
      row("chroma gap; D_pair; class (pair / fine D)", `${fx(w.chroma_gap, 3)}; ${fx(w.D_pair, 1)}; ${b(w.det_class)} / ${b(w.det_class_fine)}`) +
      row("fine D / coarse D / coarse support", `${fx(w.fine_D, 1)} / ${fx(w.coarse_D, 1)} / ${b(w.support)}`) +
      row("D_mu / D_tex (chroma gap / texture term): fine; coarse", `${fx(w.fine_Dmu, 1)} / ${fx(w.fine_Dtex, 1)}; ${fx(w.coarse_Dmu, 1)} / ${fx(w.coarse_Dtex, 1)}`) +
      row("material-to-step offset", `${fx(w.mat_offset, 1)} px`) +
      row("geom w < 0.5 at the edge; channels", `${b(w.geom_zone)}; ${b((w.geom_channels || []).join(", ") || "none")}`) +
      row("w_illum min at the edge; weight-based harm", `${fx(w.w_illum_min, 2)}; ${b(w.harm_weight)}`) +
      row("saturation A / B / zone (max)", `${fx(w.sat_A, 2)} / ${fx(w.sat_B, 2)} / ${fx(w.sat_zone, 2)} (${b(w.max_zone)})`) +
      row("material-test valid fraction fine / coarse", `${fx(w.valid_fine, 2)} / ${fx(w.valid_coarse, 2)}`) +
      row("depth percentile; far (>= 90)", `${fx(w.depth_pct, 0)}; ${b(w.far90)}`) +
      row("raw-step clutter; cluttered", `${fx(w.clutter, 3)}; ${b(w.cluttered)}`) +
      row("step test max; Canny fired near the edge", `${fx(w.test_max, 2)} (ln 1.4 = 0.34); ${b(w.canny_any)}`) + "</table>";
    if (q.user_note) h += `<p class="keys">Your imported note: ${esc(q.user_note)}</p>`;
  }
  if (q.failure) h += `<p class="keys">Review note (stored only under this tool's key; export below):</p><textarea id="note">${esc((NOTES[q.t] || {}).note || "")}</textarea>`;
  h += `<p><button id="exp">export notes (${Object.keys(NOTES).length})</button></p>`;
  el.innerHTML = h;
  const ta = document.getElementById("note");
  if (ta) ta.oninput = () => { const v = ta.value.trim(); if (v) NOTES[q.t] = {note: ta.value, image: q.image, type: q.type, failure: q.failure,
                                cause: q.cause_key, at: new Date().toISOString()}; else delete NOTES[q.t]; saveNotes(); };
  document.getElementById("exp").onclick = exportNotes;
}
function notesCSV() {
  const rows = [["set", "image", "t", "type", "failure", "cause", "note", "at"]];
  for (const [t, n] of Object.entries(NOTES)) rows.push([DATA.set, n.image, t, n.type, n.failure, n.cause, n.note, n.at]);
  return rows.map(r => r.map(x => `"${String(x ?? "").replace(/"/g, '""')}"`).join(",")).join("\n") + "\n";
}
function exportNotes() {
  const blob = new Blob([notesCSV()], {type: "text/csv"}), a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = `failure_review_notes_${DATA.set}_${new Date().toISOString().replace(/[:.]/g, "-")}.csv`;
  document.body.appendChild(a); a.click(); setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
  toast(`exported ${Object.keys(NOTES).length} notes`); return blob;
}

// ---- view
function getImg(stem, nm) {
  const k = stem + "_" + nm;
  if (!S.imgs[k]) { const im = new Image(); im.onload = draw; im.src = `${DATA.data_dir}/${stem}_${nm}.${nm === "base" || nm === "x4" ? "jpg" : "png"}`; S.imgs[k] = im; }
  return S.imgs[k];
}
function fit() { const im = cur(), r = cv.getBoundingClientRect(), z = Math.min(r.width / im.W, r.height / im.H);
  S.view = {z, x: (r.width - im.W * z) / 2, y: (r.height - im.H * z) / 2}; }
function resize() { const r = cv.getBoundingClientRect(); cv.width = r.width * devicePixelRatio; cv.height = r.height * devicePixelRatio; if (!S.view) fit(); draw(); }
const toScr = (r, c) => [S.view.x + (c + 0.5) * S.view.z, S.view.y + (r + 0.5) * S.view.z];
function pairColor(q) { return q.failure === "recall" ? "#ff4d4d" : q.failure === "precision" ? "#ff4dff" : "#9aa0a8"; }
function drawPair(q, faded) {
  const [ax, ay] = toScr(...q.a), [bx, by] = toScr(...q.b), sel = q.t === S.sel, z = S.view.z;
  ctx.globalAlpha = faded ? 0.35 : 1;
  if (!faded && q.harmful_strict) { ctx.strokeStyle = "#ffffff"; ctx.lineWidth = sel ? 7 : 6;      // harmful: white halo
    ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke(); }
  ctx.strokeStyle = pairColor(q); ctx.lineWidth = sel ? 3 : faded ? 1 : 2;
  ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
  if (L.seg.checked || sel) {
    for (const [[x, y], h] of [[[ax, ay], q.half[0]], [[bx, by], q.half[1]]]) ctx.strokeRect(x - (h + 0.5) * z, y - (h + 0.5) * z, (2 * h + 1) * z, (2 * h + 1) * z);
    const Lseg = Math.hypot(q.b[0] - q.a[0], q.b[1] - q.a[1]) || 1, u = [(q.b[0] - q.a[0]) / Lseg, (q.b[1] - q.a[1]) / Lseg];
    const [sx, sy] = toScr(q.a[0] + q.step_pos * u[0], q.a[1] + q.step_pos * u[1]), n = [-u[1], u[0]], k = Math.max(6, 3 * z);
    ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(sx - n[1] * k, sy - n[0] * k); ctx.lineTo(sx + n[1] * k, sy + n[0] * k); ctx.stroke();
  }
  ctx.globalAlpha = 1;
}
function draw() {
  if (!S.view) return;
  const im = cur(), dpr = devicePixelRatio;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.fillStyle = "#16181c"; ctx.fillRect(0, 0, cv.width, cv.height);
  ctx.imageSmoothingEnabled = S.view.z < 2;
  const base = getImg(im.stem, L.x4.checked ? "x4" : "base");
  if (base.complete && base.naturalWidth) ctx.drawImage(base, S.view.x, S.view.y, im.W * S.view.z, im.H * S.view.z);
  for (const nm of ["geom", "sky", "sat", "mat", "raw", "smm"]) if (L[nm].checked) { const o = getImg(im.stem, nm);
    if (o.complete && o.naturalWidth) ctx.drawImage(o, S.view.x, S.view.y, im.W * S.view.z, im.H * S.view.z); }
  const [ft, fc] = F(), shown = new Set(listFor(im.stem, ft, fc).map(q => q.t));
  for (const q of byImg[im.stem] || []) if (!shown.has(q.t) && L.oth.checked) drawPair(q, true);
  for (const q of byImg[im.stem] || []) if (shown.has(q.t) || q.t === S.sel) drawPair(q, false);
  S.drawn = (S.drawn || 0) + 1;
}
function zoomTo(q) { const r = cv.getBoundingClientRect(), z = Math.max(S.view.z, Math.min(8, Math.min(r.width, r.height) / 160));
  const cr = (q.a[0] + q.b[0]) / 2, cc = (q.a[1] + q.b[1]) / 2; S.view = {z, x: r.width / 2 - (cc + 0.5) * z, y: r.height / 2 - (cr + 0.5) * z}; }
function setImage(k) { S.i = (k + DATA.images.length) % DATA.images.length; document.getElementById("img").value = S.i; S.sel = null; fit(); renderAll(); }
function select(t, zoom) { const q = DATA.pairs.find(x => x.t === t); if (!q) return;
  const k = DATA.images.findIndex(x => x.stem === q.image); if (k !== S.i) { S.i = k; document.getElementById("img").value = k; fit(); }
  S.sel = t; if (zoom) zoomTo(q); renderAll(); }
function step(dir) {
  const [ft, fc] = F();
  let k = S.i, Lc = listFor(cur().stem, ft, fc), j = Lc.findIndex(q => q.t === S.sel);
  j = j < 0 ? (dir > 0 ? 0 : Lc.length - 1) : j + dir;
  for (let n = 0; n <= DATA.images.length && (j < 0 || j >= Lc.length); n++) {
    k = (k + dir + DATA.images.length) % DATA.images.length; Lc = listFor(DATA.images[k].stem, ft, fc); j = dir > 0 ? 0 : Lc.length - 1;
  }
  if (j >= 0 && j < Lc.length) select(Lc[j].t, true); else toast("no failures under this filter");
}
function renderAll() { renderCounts(); renderList(); renderInfo(); draw(); }
function fillCauses() {
  const ft = document.getElementById("ftype").value, sel = document.getElementById("fcause"), keep = sel.value;
  const ks = ft === "recall" ? DATA.rcause : ft === "all" ? [...DATA.rcause, ...Object.values(DATA.mcat)] : Object.values(DATA.mcat);
  sel.innerHTML = '<option value="">any cause</option>' + ks.map(k => `<option${k === keep ? " selected" : ""}>${esc(k)}</option>`).join("");
  if (!ks.includes(keep)) sel.value = "";
}
document.getElementById("ttl").textContent = "Failure review: step \u2212 material, " + DATA.title;
document.getElementById("img").innerHTML = DATA.images.map((im, k) => `<option value="${k}">${esc(im.stem)}</option>`).join("");
document.getElementById("img").onchange = e => setImage(+e.target.value);
document.getElementById("ftype").onchange = () => { fillCauses(); renderAll(); };
document.getElementById("fcause").onchange = renderAll;
(() => { const cl = [...new Set(DATA.pairs.filter(q => q.wt && q.wt.class).map(q => q.wt.class))].sort();
  document.getElementById("fclass").innerHTML = '<option value="">any walkthrough class</option>' + cl.map(c => `<option>${esc(c)}</option>`).join("");
  document.getElementById("fclass").onchange = renderAll; })();
for (const k of LAYERS) L[k].onchange = draw;
addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA" || e.target.tagName === "SELECT") return;
  const k = e.key, tog = {"1": "smm", "2": "raw", "3": "mat", "4": "geom", "5": "sky", "7": "sat", "6": "seg", o: "oth", e: "x4"};
  if (tog[k]) { L[tog[k]].checked = !L[tog[k]].checked; draw(); }
  else if (k === "n") step(1); else if (k === "p") step(-1);
  else if (k === "N") setImage(S.i + 1); else if (k === "P") setImage(S.i - 1);
  else if (k === "f") { fit(); draw(); }
});
cv.addEventListener("wheel", e => { e.preventDefault(); const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
  const f = e.deltaY < 0 ? 1.25 : 0.8, z = Math.max(0.05, Math.min(40, S.view.z * f)), g = z / S.view.z;
  S.view = {z, x: mx - (mx - S.view.x) * g, y: my - (my - S.view.y) * g}; draw(); }, {passive: false});
cv.addEventListener("mousedown", e => { if (e.button === 1 || e.button === 2 || e.shiftKey) { S.drag = [e.clientX, e.clientY, S.view.x, S.view.y]; e.preventDefault(); } });
addEventListener("mousemove", e => { if (S.drag) { S.view.x = S.drag[2] + e.clientX - S.drag[0]; S.view.y = S.drag[3] + e.clientY - S.drag[1]; draw(); } });
addEventListener("mouseup", () => S.drag = null);
cv.addEventListener("contextmenu", e => e.preventDefault());
cv.addEventListener("click", e => { if (e.shiftKey) return; const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
  let best = null, bd = 10;
  for (const q of byImg[cur().stem] || []) { const [ax, ay] = toScr(...q.a), [bx, by] = toScr(...q.b), dx = bx - ax, dy = by - ay, L2 = dx * dx + dy * dy || 1;
    const u = Math.max(0, Math.min(1, ((mx - ax) * dx + (my - ay) * dy) / L2)), d = Math.hypot(mx - ax - u * dx, my - ay - u * dy);
    if (d < bd && (isFail(q) || L.oth.checked)) { bd = d; best = q; } }
  if (best) select(best.t, false); });
addEventListener("resize", resize);
loadNotes(); fillCauses(); renderCounts(); renderList(); renderInfo(); resize();
if (S.shot) { const q = listFor(cur().stem, "all", "")[0]; if (q) select(q.t, true); L.oth.checked = true; draw(); }

// ---- self-test: the page's own list filters must reproduce the scorer's and the decomposition's counts exactly
if (S.test) setTimeout(() => {
  const out = [], ok = (name, cond, info) => out.push(`${cond ? "ok  " : "FAIL"} ${name}${cond ? "" : "  " + JSON.stringify(info)}`);
  const E = DATA.expected, mk = Object.keys(DATA.mcat);
  const keysBefore = (() => { try { return Object.keys(localStorage); } catch (e) { return []; } })();
  let tot = {miss: 0, conf: 0};
  for (const im of DATA.images) {
    const s = im.stem, sc = E.scorer[s], dc = E.decomp[s];
    const miss = listFor(s, "recall", "").length, conf = listFor(s, "precision", "").length;
    const harm = listFor(s, "harm", "").length, harms = listFor(s, "harms", "").length;
    const bnd = listFor(s, "precision", "").filter(q => q.at_boundary).length;
    tot.miss += miss; tot.conf += conf;
    ok(`${s}: recall misses = scorer (${sc.recall_miss})`, miss === sc.recall_miss, miss);
    ok(`${s}: m confusions = scorer (${sc.m_confused}) = decomposition (${dc.m_confused})`, conf === sc.m_confused && conf === dc.m_confused, conf);
    if (sc.m_at_boundary !== undefined) ok(`${s}: at boundary = scorer (a) (${sc.m_at_boundary})`, bnd === sc.m_at_boundary, bnd);
    ok(`${s}: at boundary = decomposition (${dc.m_at_boundary})`, bnd === dc.m_at_boundary, bnd);
    ok(`${s}: harmful zone = decomposition (${dc.harmful})`, harm === dc.harmful, harm);
    ok(`${s}: harmful strict = decomposition (${dc.harmful_strict})`, harms === dc.harmful_strict, harms);
    for (const c of mk) { const n = listFor(s, "precision", DATA.mcat[c]).length;
      ok(`${s}: ${DATA.mcat[c]} = decomposition (${dc.cats[c]})`, n === dc.cats[c], n); }
    ok(`${s}: list sorted by |s(4)| descending`, listFor(s, "all", "").every((q, j, a) => j === 0 || a[j - 1].w4 >= q.w4), null);
  }
  if (E.major_diag) {
    const tc = {}; for (const q of DATA.pairs) if (q.failure === "recall") tc[q.cause_key] = (tc[q.cause_key] || 0) + 1;
    const md = {}; for (const [k, v] of Object.entries(E.major_diag)) md[k === "step missed" ? "step detector did not fire" : k] = v;
    ok("recall causes = major_diag failures.csv", JSON.stringify(Object.entries(tc).sort()) === JSON.stringify(Object.entries(md).sort()), [tc, md]);
  }
  if (E.classes) {
    const tc = {}; for (const q of DATA.pairs) if (isFail(q) && q.wt) tc[q.wt.class] = (tc[q.wt.class] || 0) + 1;
    ok("walkthrough classes merged for every failure = desc file counts", JSON.stringify(Object.entries(tc).sort()) === JSON.stringify(Object.entries(E.classes).sort()), [tc, E.classes]);
    const fcl = document.getElementById("fclass");
    for (const c of Object.keys(E.classes)) { fcl.value = c;
      const n = DATA.images.reduce((a, im) => a + listFor(im.stem, "all", "").length, 0);
      ok(`class filter ${c} lists ${E.classes[c]}`, n === E.classes[c], n); }
    fcl.value = "";
  }
  ok("every failure has an explanation", DATA.pairs.filter(isFail).every(q => q.explain && q.explain.length > 20), null);
  // navigation: n steps through the filtered list in |s| order, across images
  setImage(0); document.getElementById("ftype").value = "all"; fillCauses(); renderAll();
  const order = DATA.images.flatMap(im => listFor(im.stem, "all", "").map(q => q.t)), seen = [];
  for (let j = 0; j < Math.min(order.length, 40); j++) { step(1); seen.push(S.sel); }
  ok("n follows the filtered list in order (40 steps, across images)", JSON.stringify(seen) === JSON.stringify(order.slice(0, seen.length)), [seen.slice(0, 5), order.slice(0, 5)]);
  step(-1); ok("p goes back one", S.sel === order[seen.length - 2], S.sel);
  // filters
  document.getElementById("ftype").value = "recall"; fillCauses(); renderAll();
  ok("recall filter lists only i/b misses", [...document.querySelectorAll(".item[data-t]")].every(el => DATA.pairs.find(q => q.t === el.dataset.t).failure === "recall"), null);
  // layers toggle and draw without error
  let drawErr = null; try { for (const k of LAYERS) { L[k].checked = !L[k].checked; draw(); L[k].checked = !L[k].checked; } draw(); } catch (e) { drawErr = String(e); }
  ok("every layer toggles and draws", drawErr === null, drawErr);
  // notes: stored under this tool's key only, exported to a CSV; the annotators' keys are never touched
  const q0 = DATA.pairs.find(isFail); select(q0.t, true);
  const ta = document.getElementById("note"); ta.value = "self-test note"; ta.oninput();
  const csvTxt = notesCSV();
  ok("note saved under the tool's own key", (() => { try { return JSON.parse(localStorage.getItem(KEY))[q0.t].note === "self-test note"; } catch (e) { return false; } })(), null);
  ok("notes export has the note", csvTxt.includes("self-test note") && csvTxt.includes(q0.t), csvTxt.slice(0, 120));
  const keysAfter = (() => { try { return Object.keys(localStorage); } catch (e) { return []; } })();
  ok("no storage key other than failure_review_v1:* written", keysAfter.filter(k => !keysBefore.includes(k)).every(k => k.startsWith("failure_review_v1:")), keysAfter);
  ok("annotator keys untouched", !keysAfter.includes("pair_annot_v1") || keysBefore.includes("pair_annot_v1"), keysAfter);
  ta.value = ""; ta.oninput(); try { localStorage.removeItem(KEY); } catch (e) {}
  ok("no pair-editing controls on the page", !document.querySelector("[data-edit], #commit, #save"), null);
  const nf = out.filter(x => x.startsWith("FAIL")).length;
  const pre = document.getElementById("selftest"); pre.style.display = "block";
  pre.textContent = `${nf ? "SELFTEST FAIL" : "SELFTEST PASS"} ${out.length - nf}/${out.length} (set ${DATA.set}; recall misses ${tot.miss}, m confusions ${tot.conf})\n` +
                    out.filter(x => x.startsWith("FAIL")).join("\n") + "\n--- build-time Python check ---\n" + DATA.py_check.join("\n");
}, 1500);
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--set", choices=("heldout", "dev", "both"), default="both")
    b.add_argument("--workers", type=int, default=8)
    b.add_argument("--notes", help="exported failure_review notes CSV: show its tags beside the computed classes")
    t = sub.add_parser("selftest")
    t.add_argument("--set", choices=("heldout", "dev", "both"), default="both")
    args = ap.parse_args()
    sets = ("heldout", "dev") if args.set == "both" else (args.set,)
    if args.cmd == "build":
        for s in sets:
            build(s, args.workers, args.notes)
    else:
        res = [selftest(s) for s in sets]
        if not all(res):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
