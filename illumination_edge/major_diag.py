#!/usr/bin/env python3
"""Diagnostics for "major" illumination boundaries with step - material (dev set, real v2 pairs; nothing tuned).

    PAIRS_SNAPSHOT=v2 illumination_edge/run.sh major_diag.py all       # = wall s_fit ambient black failures
    PAIRS_SNAPSHOT=v2 illumination_edge/run.sh major_diag.py wall      # 1. the 084 lower-right wall shadow edge
Output: outputs/major/diag/ (diag.md, pairs_S.csv, failures.csv, wall_084.png).

1. wall: the 084 wall shadow edge (x 800-960, y 309 -> 243): the edge is located per column-step along that line
   (max |gradient| of smoothed log brightness within +-8 px across it); coverage of the located edge by raw step
   edges, step - material and material edges (within 2 px), and which v2 pairs cross it.
2a. s_fit: per i pair, patch medians A (lit) and B (shadow) in linear counts (valid pixels), map ISD n at the segment
   midpoint; the neutral additive S in [0, 0.95 min_c B_c) minimizing angle(log(A - S) - log(B - S), +n) (grid of
   400 + golden refinement); angle before (S = 0) / after. By image and by spatial cluster of the pair midpoints
   (single linkage, 40 px; a surface proxy: there are no surface labels). "S used" = S >= 20 counts and the angle
   drops by >= 1 deg.
2b. ambient: the same pairs with both patches moved 5 / 10 / 20 px farther from the edge (along the segment, same
   half-sizes; skipped if the moved patch leaves the image or holds bad pixels): angle to n, angle to the original
   step, |step| ratio, best S.
2c. black: TIFF tags, per-channel minima / low percentiles, and the repo's notes on black-level handling.
3. failures: step - material (dev ref_nogeom = the frozen candidate) on v2.
   Recall losses (i / b pairs missed, centre rule): "step missed" (raw step also misses) or "subtracted" (raw step
   hits, step - material does not). Subtracted, exclusive in this order [flag: b pairs first, because a b pair's
   step contains a material change and its ISD angle is not a shadow error; and "additive" before "ISD error" so
   that an angle error explained by S is not counted as an ISD error]:
     b pair | additive (S used and the corrected angle <= 3.4 deg) | ISD error (angle > 3.4 deg) | other;
   plus the cross-tab of (angle > 3.4) x (S used).
   m-pair false alarms (any illum pixel within 1 px of the segment): the m_confusion categories (2) elsewhere,
   (3) dark/noisy, (4) lightness, (1) boundary; by the length of the longest 8-connected detection component that
   crosses the segment; by geometric-mask cover (geom_v1_1 w < 0.5 within 2 px of the located boundary).
Every pooled number: all images and without taiwei_cui_084.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C
import pairs_score as PS

OUT = C.OUT / "major" / "diag"
ISD_TOL = 3.4
S_MIN_USED, ANG_GAIN_USED = 20.0, 1.0
WALL = ((800, 309), (960, 243))                      # (x, y) endpoints of the 084 wall shadow edge


def pairs():
    if PS.snapshot()[0] != "v2":
        raise SystemExit("run with PAIRS_SNAPSHOT=v2")
    return PS.read_pairs(PS.snapshot()[1]["csv"])


def det(method, stem):
    z = np.load(C.OUT / "det" / method / f"{stem}.npz")
    return {k: z[k].astype(bool) for k in z.files if z[k].dtype == bool or k in ("illum", "material")}


def patch(img, r, c, h):
    H, W = img.shape[:2]
    if r - h < 0 or c - h < 0 or r + h >= H or c + h >= W:
        return None
    x = img[r - h:r + h + 1, c - h:c + h + 1].reshape(-1, 3).astype(np.float64)
    ok = np.all((x > 0) & (x < C.SAT), 1)
    return np.median(x[ok], 0) if ok.sum() >= max(1, ok.size // 2) else None


def angle(v, n):
    v = v / max(np.linalg.norm(v), 1e-12)
    return float(np.degrees(np.arccos(np.clip(v @ n, -1, 1))))


def best_S(A, B, n):
    """Neutral additive S in [0, 0.95 min(B)) minimizing angle(log(A-S) - log(B-S), +n). B = darker side."""
    hi = 0.95 * min(A.min(), B.min())
    f = lambda S: angle(np.log(A - S) - np.log(B - S), n)
    grid = np.linspace(0, hi, 400, endpoint=False)
    vals = np.array([f(S) for S in grid])
    k = int(np.argmin(vals))
    a, b = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    g = (np.sqrt(5) - 1) / 2
    for _ in range(40):
        x1, x2 = b - g * (b - a), a + g * (b - a)
        if f(x1) < f(x2):
            b = x2
        else:
            a = x1
    S = (a + b) / 2
    if f(S) > vals[k]:
        S = grid[k]
    return float(S), f(0.0), f(S), float(hi)


class Img:
    def __init__(self):
        self.c = {}

    def __call__(self, stem):
        if stem not in self.c:
            img = C.load_rgb(C.IMAGE_DIR / f"{stem}.tif")
            self.c[stem] = dict(img=img, isd=C.load_isd(stem).astype(np.float64), noise=C.estimate_noise_robust(img))
        return self.c[stem]


def mid_n(isd, q):
    mr = int(round((int(q["a_row"]) + int(q["b_row"])) / 2))
    mc = int(round((int(q["a_col"]) + int(q["b_col"])) / 2))
    n = isd[mr, mc]
    return n / np.linalg.norm(n)


def s_fit_rows(P, I):
    rows = []
    for q in P:
        if q["type"] not in ("i", "b"):
            continue
        d = I(q["image"])
        A = patch(d["img"], int(q["a_row"]), int(q["a_col"]), int(q["half_a"]))
        B = patch(d["img"], int(q["b_row"]), int(q["b_col"]), int(q["half_b"]))
        if A is None or B is None:
            continue
        n = mid_n(d["isd"], q)
        S, a0, a1, hi = best_S(A, B, n)
        rows.append(dict(image=q["image"], t=q["t"], type=q["type"], row=(int(q["a_row"]) + int(q["b_row"])) / 2,
                         col=(int(q["a_col"]) + int(q["b_col"])) / 2, A=A.round(1).tolist(), B=B.round(1).tolist(),
                         B_min=float(B.min()), S=round(S, 1), S_hi=round(hi, 1), angle0=round(a0, 2), angle_S=round(a1, 2),
                         S_used=bool(S >= S_MIN_USED and a0 - a1 >= ANG_GAIN_USED), q=q))
    return rows


def clusters(rows, link=40.0):
    """Single-linkage clusters of pair midpoints per image (surface proxy)."""
    out = {}
    for st in sorted({r["image"] for r in rows}):
        R = [r for r in rows if r["image"] == st]
        X = np.array([[r["row"], r["col"]] for r in R])
        lab = -np.ones(len(R), int)
        k = 0
        for i in range(len(R)):
            if lab[i] >= 0:
                continue
            stack, lab[i] = [i], k
            while stack:
                j = stack.pop()
                d = np.hypot(*(X - X[j]).T)
                for m in np.flatnonzero((d <= link) & (lab < 0)):
                    lab[m] = k
                    stack.append(m)
            k += 1
        for r, l in zip(R, lab):
            r["cluster"] = f"{st[-3:]}/{l}"
        out[st] = lab
    return out


def med(x):
    return float(np.median(x)) if len(x) else float("nan")


# ---------------------------------------------------------------- 1. wall
def cmd_wall(args, L):
    st = "taiwei_cui_084"
    img = C.load_rgb(C.IMAGE_DIR / f"{st}.tif")
    lum = cv2.GaussianBlur(C.log_rgb(img).mean(-1).astype(np.float32), (0, 0), 1.5)
    gy, gx = np.gradient(lum)
    (x0, y0), (x1, y1) = WALL
    t = np.array([x1 - x0, y1 - y0], float)
    t /= np.linalg.norm(t)
    nrm = np.array([-t[1], t[0]])
    sr = det("step_raw", st)["illum"]
    sm = det("ref_nogeom", st)
    pts = []
    for k in range(int(np.hypot(x1 - x0, y1 - y0)) + 1):
        bx, by = x0 + k * t[0], y0 + k * t[1]
        offs = np.arange(-8, 8.5, 0.5)
        xs, ys = bx + offs * nrm[0], by + offs * nrm[1]
        g = np.abs(ndi.map_coordinates(gx, [ys, xs], order=1) * nrm[0] + ndi.map_coordinates(gy, [ys, xs], order=1) * nrm[1])
        j = int(np.argmax(g))
        pts.append((int(round(ys[j])), int(round(xs[j]))))
    pts = np.array(pts)
    dsr, dsm, dmt = C.dist_to(sr), C.dist_to(sm["illum"]), C.dist_to(sm["material"])
    cov = lambda d: float((d[pts[:, 0], pts[:, 1]] <= 2).mean())
    rec = dict(n_points=len(pts), step_raw=cov(dsr), step_minus_material=cov(dsm), material=cov(dmt),
               step_but_removed=float(((dsr[pts[:, 0], pts[:, 1]] <= 2) & (dsm[pts[:, 0], pts[:, 1]] > 2)).mean()),
               removed_and_material=float(((dsr[pts[:, 0], pts[:, 1]] <= 2) & (dsm[pts[:, 0], pts[:, 1]] > 2) &
                                           (dmt[pts[:, 0], pts[:, 1]] <= 2)).mean()))
    P = [q for q in pairs() if q["image"] == st]
    line = np.zeros(img.shape[:2], bool)
    line[pts[:, 0], pts[:, 1]] = True
    line = cv2.dilate(line.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    cross = [q for q in P if PS.near_segment(q, line, 1.0)]
    rec["pairs_crossing"] = [dict(t=q["t"], type=q["type"], step_raw=PS.near_segment(q, sr), step_minus_material=PS.near_segment(q, sm["illum"]))
                             for q in cross]
    # crop figure
    r0, r1 = max(pts[:, 0].min() - 60, 0), min(pts[:, 0].max() + 60, img.shape[0])
    c0, c1 = max(pts[:, 1].min() - 40, 0), min(pts[:, 1].max() + 40, img.shape[1])
    base = C.tone(img, gain=3.0)[r0:r1, c0:c1, ::-1]
    panels = []
    for name, m, col in (("raw step", sr, (0, 230, 255)), ("step - material", sm["illum"], (0, 230, 255)), ("material edges", sm["material"], (255, 0, 255))):
        p_ = (base * 0.6).astype(np.uint8)
        p_[m[r0:r1, c0:c1]] = col
        p_ = cv2.resize(p_, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        cv2.putText(p_, name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(p_)
    p_ = cv2.resize(base.copy(), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    for (r, c) in pts:
        cv2.circle(p_, (int((c - c0) * 3 + 1), int((r - r0) * 3 + 1)), 1, (0, 255, 0), -1)
    cv2.putText(p_, "located edge (x3 exposure)", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(OUT / "wall_084.png"), np.vstack([np.hstack([p_, panels[0]]), np.hstack(panels[1:])]))
    L += ["## 1. taiwei_cui_084 wall shadow edge", "",
          f"Edge located at {len(pts)} points between (x, y) = {WALL[0]} and {WALL[1]}. Coverage within 2 px:", "",
          "| raw step | step - material | material edges | raw step but removed | removed and a material edge within 2 px |",
          "|---|---|---|---|---|",
          f"| {rec['step_raw']:.2f} | {rec['step_minus_material']:.2f} | {rec['material']:.2f} | {rec['step_but_removed']:.2f} | "
          f"{rec['removed_and_material']:.2f} |", "",
          f"v2 pairs crossing the located edge: {len(cross)} - " +
          ", ".join(f"{x['type']} t={x['t']}: raw {'hit' if x['step_raw'] else 'miss'} / step-mat {'hit' if x['step_minus_material'] else 'miss'}"
                    for x in rec["pairs_crossing"]), "", "Figure: `outputs/major/diag/wall_084.png`.", ""]
    return rec


# ---------------------------------------------------------------- 2. pairs: S fit, ambient
def cmd_pairs(args, L, I):
    P = pairs()
    rows = s_fit_rows(P, I)
    clusters([r for r in rows if r["type"] == "i"])
    R = [r for r in rows if r["type"] == "i"]
    L += ["## 2a. Best neutral additive S per i pair", "",
          f"S in [0, 0.95 x the darker patch's smallest channel); 'S used' = S >= {S_MIN_USED:g} counts and the angle drops by "
          f">= {ANG_GAIN_USED:g} deg. One free parameter per pair always lowers the angle a little (noise fit); compare "
          "the matte images.", "",
          "| image | i pairs | angle to ISD, S = 0 (median) | with best S (median) | S used | median S where used | median dark min channel |",
          "|---|---|---|---|---|---|---|"]
    for st in sorted({r["image"] for r in R}) + ["all", "w/o 084"]:
        Q = R if st == "all" else [r for r in R if r["image"] != "taiwei_cui_084"] if st == "w/o 084" else [r for r in R if r["image"] == st]
        U = [r for r in Q if r["S_used"]]
        L.append(f"| {st} | {len(Q)} | {med([r['angle0'] for r in Q]):.2f} | {med([r['angle_S'] for r in Q]):.2f} | "
                 f"{len(U)} ({len(U) / max(len(Q), 1):.0%}) | {med([r['S'] for r in U]):.0f} | {med([r['B_min'] for r in Q]):.0f} |")
    L += ["", "Spatial clusters (surface proxy; >= 4 i pairs):", "",
          "| cluster | centre (x, y) | n | angle S=0 | angle best S | S used | median S (all) | median S (used) |",
          "|---|---|---|---|---|---|---|---|"]
    by = defaultdict(list)
    for r in R:
        by[r["cluster"]].append(r)
    for k, Q in sorted(by.items(), key=lambda kv: (kv[0].split("/")[0], -len(kv[1]))):
        if len(Q) < 4:
            continue
        U = [r for r in Q if r["S_used"]]
        L.append(f"| {k} | ({med([r['col'] for r in Q]):.0f}, {med([r['row'] for r in Q]):.0f}) | {len(Q)} | {med([r['angle0'] for r in Q]):.1f} | "
                 f"{med([r['angle_S'] for r in Q]):.1f} | {len(U)} | {med([r['S'] for r in Q]):.0f} | {med([r['S'] for r in U]):.0f} |")
    # 2b ambient
    L += ["", "## 2b. Ambient variation: patches moved farther from the edge", "",
          "| image | offset px | pairs kept | angle to ISD (median) | change of step direction vs offset 0 (median deg) | |step| ratio (median) | best S (median) | S used |",
          "|---|---|---|---|---|---|---|---|"]
    amb = []
    for r in R:
        q, d = r["q"], I(r["image"])
        ar, ac, br, bc = (int(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
        u = np.array([br - ar, bc - ac], float)
        u /= max(np.linalg.norm(u), 1e-9)
        n = mid_n(d["isd"], q)
        A0, B0 = np.array(r["A"]), np.array(r["B"])
        st0 = np.log(A0) - np.log(B0)
        for off in (0, 5, 10, 20):
            A = patch(d["img"], int(round(ar - off * u[0])), int(round(ac - off * u[1])), int(q["half_a"]))
            B = patch(d["img"], int(round(br + off * u[0])), int(round(bc + off * u[1])), int(q["half_b"]))
            if A is None or B is None or (A <= 0).any() or (B <= 0).any():
                continue
            stp = np.log(A) - np.log(B)
            S, a0, a1, _ = best_S(A, B, n)
            amb.append(dict(image=r["image"], t=r["t"], off=off, angle=a0, dchange=angle(stp, st0 / np.linalg.norm(st0)),
                            ratio=np.linalg.norm(stp) / max(np.linalg.norm(st0), 1e-9), S=S,
                            used=bool(S >= S_MIN_USED and a0 - a1 >= ANG_GAIN_USED)))
    for st in sorted({a["image"] for a in amb}) + ["all", "w/o 084"]:
        for off in (0, 5, 10, 20):
            Q = [a for a in amb if a["off"] == off and (st == "all" or (st == "w/o 084" and a["image"] != "taiwei_cui_084") or a["image"] == st)]
            if not Q:
                continue
            L.append(f"| {st} | {off} | {len(Q)} | {med([a['angle'] for a in Q]):.2f} | {med([a['dchange'] for a in Q]):.2f} | "
                     f"{med([a['ratio'] for a in Q]):.3f} | {med([a['S'] for a in Q]):.0f} | {sum(a['used'] for a in Q)} |")
    with open(OUT / "pairs_S.csv", "w", newline="") as f:
        keys = ["image", "t", "type", "row", "col", "cluster", "A", "B", "B_min", "S", "S_hi", "angle0", "angle_S", "S_used"]
        wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({**r, "A": json.dumps(r["A"]), "B": json.dumps(r["B"])})
    with open(OUT / "ambient.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(amb[0]))
        wr.writeheader()
        wr.writerows(amb)
    return rows


# ---------------------------------------------------------------- 2c. black level
def cmd_black(args, L):
    import tifffile
    L += ["## 2c. Black level in the raw-to-TIFF pipeline", ""]
    L += ["| image | TIFF tags (non-structural) | min R / G / B | 0.01th percentile R / G / B | exact zeros (any channel) |", "|---|---|---|---|---|"]
    skip = {"ImageWidth", "ImageLength", "BitsPerSample", "Compression", "PhotometricInterpretation", "StripOffsets",
            "SamplesPerPixel", "RowsPerStrip", "StripByteCounts", "PlanarConfiguration", "Predictor", "SampleFormat",
            "TileWidth", "TileLength", "TileOffsets", "TileByteCounts"}
    for p in C.list_images():
        with tifffile.TiffFile(p) as t:
            tags = {tg.name: tg.value for tg in t.pages[0].tags.values() if tg.name not in skip}
        img = C.load_rgb(p)
        x = img.reshape(-1, 3)
        L.append(f"| {p.stem} | {', '.join(f'{k}={str(v)[:30]}' for k, v in tags.items()) or 'none'} | "
                 f"{' / '.join(str(int(v)) for v in x.min(0))} | {' / '.join(str(int(v)) for v in np.percentile(x, 0.01, axis=0))} | "
                 f"{float((x == 0).any(1).mean()):.1e} |")
    L += ["", "Repository evidence:",
          "- No code in this repository converts raw files to TIFF: there is no rawpy / dcraw / LibRaw / DNG reader. The "
          "TIFFs in image_data/ arrive already demosaicked, linear, 16-bit RGB.",
          "- `geometry/baseline/illum_baseline/audit.py` (the M1 data audit) found no BlackLevel / WhiteLevel / DNG tags. "
          "It inferred black level 0 from the minima: 6/10 files reach <= 66 counts (0.1% of full scale), "
          "per-file minima range 0..286, and corr(per-file min, median luminance) = 0.67, so higher minima come from "
          "brighter scenes, not a pedestal. All geometry configs set `black_level: 0  # data are already "
          "black-subtracted` (`geometry/baseline/baseline_output/audit/audit_report.md`).",
          "- No dataset notes in image_data/ describe the conversion; whether the converter subtracted the black level, "
          "and with which value, is not recorded anywhere here. A pedestal would be the same for every pixel of an "
          "image; the fitted S varies by surface within one image (0 on the 084 stairs, ~280 on the wall, ~430 near the "
          "rails) and exceeds 084's darkest R, so it cannot be an un-subtracted black level.", ""]


# ---------------------------------------------------------------- 3. failures
def cmd_failures(args, L, I, srows):
    import m_confusion as MC
    P = pairs()
    S_by_t = {r["t"]: r for r in srows}
    out = []
    stems = sorted({q["image"] for q in P})
    for st in stems:
        sr = det("step_raw", st)["illum"]
        sm = det("ref_nogeom", st)
        for q in P:
            if q["image"] != st or q["type"] not in ("i", "b"):
                continue
            hit = PS.near_segment(q, sm["illum"])
            if hit:
                continue
            raw = PS.near_segment(q, sr)
            r = S_by_t.get(q["t"])
            if not raw:
                cat = "step missed"
                sub = ""
            else:
                cat = "subtracted"
                if q["type"] == "b":
                    sub = "b pair"
                elif r is not None and r["S_used"] and r["angle_S"] <= ISD_TOL:
                    sub = "additive (S)"
                elif r is not None and r["angle0"] > ISD_TOL:
                    sub = "ISD error > 3.4"
                else:
                    sub = "other"
            mat_at = bool(len(MC.seg_hits(q, cv2.dilate(sm["material"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)))
            out.append(dict(image=st, t=q["t"], type=q["type"], cat=cat, sub=sub, material_within_2px=mat_at,
                            angle0=None if r is None else r["angle0"], S=None if r is None else r["S"],
                            S_used=None if r is None else r["S_used"]))
    nib = Counter(q["image"] for q in P if q["type"] in ("i", "b"))
    L += ["## 3. Failure analysis of step - material (real v2)", "", "### Recall losses (i / b pairs missed)", "",
          "| images | i+b pairs | missed | step missed | subtracted | - b pair | - additive (S) | - ISD error > 3.4 | - other | subtracted with a material edge within 2 px of the segment |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for sc, keep in (("all", set(stems)), ("w/o 084", set(stems) - {"taiwei_cui_084"})):
        O = [o for o in out if o["image"] in keep]
        sub = Counter(o["sub"] for o in O if o["cat"] == "subtracted")
        nsub = sum(sub.values())
        L.append(f"| {sc} | {sum(nib[s] for s in keep)} | {len(O)} | {sum(o['cat'] == 'step missed' for o in O)} | {nsub} | "
                 f"{sub['b pair']} | {sub['additive (S)']} | {sub['ISD error > 3.4']} | {sub['other']} | "
                 f"{sum(o['material_within_2px'] for o in O if o['cat'] == 'subtracted')} |")
    L += ["", "Per image (missed: step missed / subtracted [b, additive, ISD, other]):", ""]
    for st in stems:
        O = [o for o in out if o["image"] == st]
        sub = Counter(o["sub"] for o in O if o["cat"] == "subtracted")
        L.append(f"- {st}: {nib[st]} i+b, missed {len(O)}: step missed {sum(o['cat'] == 'step missed' for o in O)}, subtracted "
                 f"{sum(sub.values())} [{sub['b pair']}, {sub['additive (S)']}, {sub['ISD error > 3.4']}, {sub['other']}]")
    Sx = [o for o in out if o["cat"] == "subtracted" and o["type"] == "i" and o["angle0"] is not None]
    L += ["", "Cross-tab, subtracted i pairs: (angle at S=0 > 3.4) x (S used):", "",
          "| | S used | S not used |", "|---|---|---|",
          f"| angle > 3.4 | {sum(o['angle0'] > ISD_TOL and o['S_used'] for o in Sx)} | {sum(o['angle0'] > ISD_TOL and not o['S_used'] for o in Sx)} |",
          f"| angle <= 3.4 | {sum(o['angle0'] <= ISD_TOL and o['S_used'] for o in Sx)} | {sum(o['angle0'] <= ISD_TOL and not o['S_used'] for o in Sx)} |"]
    # m-pair false alarms
    recs, _ = MC.analyze("ref_nogeom", P, OUT)
    called = [r for r in recs if r["called"]]
    geom = {}
    for r in called:
        st = r["image"]
        if st not in geom:
            img = I(st)["img"]
            geom[st] = (C.dist_to(C.load_geom(st, img.shape[:2])[0] < 0.5), )
        q = next(x for x in P if x["t"] == r["t"])
        il = det("ref_nogeom", st)["illum"]
        lab, _ = ndi.label(il, structure=np.ones((3, 3)))
        pts = MC.seg_hits(q, il)
        sizes = np.bincount(lab.ravel())
        r["len"] = int(max(sizes[lab[p[0], p[1]]] for p in pts))
        ar, ac, br, bc = (int(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
        u = np.array([br - ar, bc - ac], float) / max(np.hypot(br - ar, bc - ac), 1e-9)
        bp = (int(round(ar + r["s_boundary"] * u[0])), int(round(ac + r["s_boundary"] * u[1])))
        r["geom"] = bool(geom[st][0][bp] <= 2)
    nm = Counter(q["image"] for q in P if q["type"] == "m")
    CATN = {1: "(1) boundary", 2: "(2) elsewhere", 3: "(3) dark/noisy", 4: "(4) lightness"}
    LB = [(1, 8), (8, 16), (16, 32), (32, 64), (64, 10 ** 9)]
    L += ["", "### False alarms on m pairs (any illum pixel within 1 px of the segment)", "",
          "| images | m pairs | called | (1) boundary | (2) elsewhere | (3) dark/noisy | (4) lightness | longest crossing component px: 1-7 / 8-15 / 16-31 / 32-63 / >= 64 | geometric mask covers the boundary |",
          "|---|---|---|---|---|---|---|---|---|"]
    for sc, keep in (("all", set(stems)), ("w/o 084", set(stems) - {"taiwei_cui_084"})):
        R_ = [r for r in called if r["image"] in keep]
        cc = Counter(r["cat"] for r in R_)
        lens = " / ".join(str(sum(a <= r["len"] < b for r in R_)) for a, b in LB)
        L.append(f"| {sc} | {sum(nm[s] for s in keep)} | {len(R_)} | {cc[1]} | {cc[2]} | {cc[3]} | {cc[4]} | {lens} | "
                 f"{sum(r['geom'] for r in R_)} ({sum(r['geom'] for r in R_) / max(len(R_), 1):.0%}) |")
    L += ["", "Category x length (all images):", "", "| category | 1-7 | 8-15 | 16-31 | 32-63 | >= 64 | geometric cover |", "|---|---|---|---|---|---|---|"]
    for c in (1, 2, 3, 4):
        R_ = [r for r in called if r["cat"] == c]
        L.append(f"| {CATN[c]} | " + " | ".join(str(sum(a <= r["len"] < b for r in R_)) for a, b in LB) + f" | {sum(r['geom'] for r in R_)} |")
    with open(OUT / "failures.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    with open(OUT / "m_false_alarms.csv", "w", newline="") as f:
        keys = ["image", "t", "cat", "len", "geom", "ds", "s_boundary", "isd_angle_folded", "sigma_dark"]
        wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(called)
    L.append("")
    return out, called


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["all", "wall"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    L = ["# Major-boundary diagnostics (dev, real v2; step - material = the frozen candidate)", ""]
    I = Img()
    wall = cmd_wall(args, L)
    res = dict(wall=wall)
    if args.cmd == "all":
        srows = cmd_pairs(args, L, I)
        cmd_black(args, L)
        cmd_failures(args, L, I, srows)
    (OUT / "diag.md").write_text("\n".join(L) + "\n")
    (OUT / "diag.json").write_text(json.dumps(res, indent=1, default=str))
    print("\n".join(L))


if __name__ == "__main__":
    main()
