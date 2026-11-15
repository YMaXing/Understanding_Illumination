#!/usr/bin/env python3
"""Frozen H35-SB (frozen/sm_h35sb, frozen/h29_h35sb) on the 25 development images: dev v2 (10) + the 15 held-out
(spent) images. Descriptive only, no tuning (owner, 2026-11-15).

    illumination_edge/run.sh dev25_h35sb.py compute [--workers 6]   # -> outputs/dev25_h35sb/ (data.json, masks/)
    illumination_edge/run.sh dev25_h35sb.py report                  # -> walkthrough/study2/dev25_h35sb.md + crop pages

Arms come from the frozen runner's own code (glossy_h35sb.run_image; `check_frozen` first): sm, sm_h35sb, h29,
h29_h35sb (soft map 2 / 1). The sm arm is checked against the frozen detector's illum / material on every image.
For comparison on the images holding R-ADD misses, frozen H35 (all constraints, walkthrough_h35 via glossy_eval.h35_full)
on the same two bases, soft 2 / 1.

Cells (armb2.cells_of, the protocol's weight form): wrel (i/b: an edge-zone pixel with w_illum < 0.5), wrel_long (m:
the same with the nearest detection on a contour >= 16 px), plus the centre rule (m_confusion.seg_hits: a detection
within 1 px of the A-B segment). |s(4)|-weighted, pooled per image; D(lambda) = Δ weight recall - lambda Δ conf_long
with a 95 % image bootstrap (2000 draws, seed 0, stems sorted), as walkthrough_gate.

Item 1, taiwei_cui_084. R-ADD = the walkthrough's recall misses of the frozen detector classed R-ADD (desc_dev.json):
47 on 084 and 1 on taiwei_cui_075 (the "48" of step3/H35.md). Recovered = centre hit / weight-relaxed under the arm.
Wall vs rails: [flag] heuristic split by the lit patch's colour (mean B / mean R of patch A >= 1.2 = "blue wall").
First failing H35-SB condition of a remaining miss: the raw-step pixels within 1 px of its segment are subtracted by
the arm's material pixels within 2 px of them; each such pixel gets the first condition it fails, in pipeline order:
  not a candidate (> 2 px from the raw step) | S = 0 on its surface | D(S) >= 2 with S at the surface bound (the grid's
  top value: the bound binds) | D(S) >= 2 with S below the bound | direction cosine < 0.5
and the pair's first failing condition is the most frequent among its blocking pixels (all counts listed).
"No raw step pixel near the segment" = nothing for H35-SB to restore. The per-pixel replica is asserted equal to the
frozen release (glossy_h35sb.release_sb) and the resulting material to the arm's.
Item 2: all 25 images, each H35-SB arm vs its base; with and without 084; per-image table; every newly confused m
pair (wrel_long False under the base, True under the arm) with crops.
"""

import argparse
import json
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C
import walkthrough as W

HERE = Path(__file__).resolve().parent
OUT = C.OUT / "dev25_h35sb"
DOC = HERE / "walkthrough" / "study2"
SETS = ("dev", "heldout")
I084 = "taiwei_cui_084"
CATS = ["not a candidate (> 2 px from the raw step)", "S = 0 on its surface", "D(S) >= 2, S at the surface bound",
        "D(S) >= 2, S below the bound", "direction cosine < 0.5"]
LAMS = (0.25, 0.5)
ARM_OF = {"sm_h35sb": "sm", "h29_h35sb": "h29"}
LABEL = {"sm": "SM", "sm_h35sb": "SM + H35-SB", "h29": "H29", "h29_h35sb": "H29 + H35-SB", "sm_h35": "SM + H35 (frozen H35)", "h29_h35": "H29 + H35 (frozen H35)"}


def desc_of(setname):
    return [r for r in json.loads((W.OUT / f"desc_{setname}.json").read_text())["recs"]]


def sb_categories(img, isd, raw, mat, regions):
    """Per-pixel first failing H35-SB condition (code into CATS, -1 = released) as an image; asserts the replica."""
    import glossy_h35sb as GH
    import major_edges as MJ
    import walkthrough_h35 as WH
    cand = mat & (C.dist_to(raw) <= GH.PARAMS["candidates_px"])
    rr, cc, rec = MJ.me_stats(img, isd, cand)
    P = WH.prep(rec)
    surf, _ = WH.surfaces(P, regions, rr, cc)
    code = np.full(len(rr), -1, np.int64)
    for s_ in np.unique(surf):
        idx = np.flatnonzero(surf == s_)
        smax = np.percentile(P["pmax"][idx].min(1), GH.PARAMS["bound_pct"])
        Sk = np.maximum(smax, 0) * np.arange(WH.NS) / WH.NS
        Sv = np.broadcast_to(np.repeat(Sk[:, None], 3, 1)[None], (len(idx), WH.NS, 3))
        D = WH.D_of(P, idx, Sv)
        k = int(np.argmin(np.minimum(D, WH.CLIP).mean(0)))
        S, Dk = Sk[k], D[:, k]
        if not S > 0:
            code[idx] = 1
            continue
        cos = WH._cos_rows(P, idx, np.broadcast_to(np.full(3, S), (len(idx), 3)))
        c = np.full(len(idx), -1)
        c[cos < WH.COS] = 4
        c[Dk >= WH.TAU] = 2 if k == WH.NS - 1 else 3
        code[idx] = c
    rel = code == -1
    assert np.array_equal(rel, GH.release_sb(P, surf))
    m1 = WH.released_material(mat, rr, cc, rel)
    img_code = np.full(mat.shape, -2, np.int8)          # -2 = not material
    img_code[mat] = 0                                    # material, not a candidate
    img_code[rr, cc] = code
    return img_code, m1


def _one(job):
    cv2.setNumThreads(1)
    import armb2 as AB
    import glossy_eval as GE
    import glossy_h35sb as GH
    import m_confusion as MC
    import make_benchmark as MB
    setname, stem = job
    cfg = W.set_config(setname)
    img = C.load_rgb(cfg["img"][stem])
    isd = cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED)
    raw = np.load(Path(cfg["raw"]) / f"{stem}.npz")["illum"].astype(bool)
    det = np.load(Path(cfg["det"]) / f"{stem}.npz")
    gw = np.load(Path(cfg["geom"]) / f"{stem}.npz")["w"].astype(np.float32)
    res = GH.run_image(img, isd, raw, gw)
    base_ok = [bool(np.array_equal(res["sm"][0], det["illum"].astype(bool))), bool(np.array_equal(res["sm"][1], det["material"].astype(bool)))]
    recs = [r for r in desc_of(setname) if r["image"] == stem]
    desc = {str(r["t"]): r for r in recs}
    pairs = {str(q["t"]): q for q in cfg["pairs"] if str(q["t"]) in desc}
    radd = [str(r["t"]) for r in recs if r.get("failure") == "recall" and r.get("class") == "R-ADD"]
    masks = {v: res[v][0] for v in res}
    mats = {v: res[v][1] for v in res}
    regions = MB.geom_regions(gw)
    codes = {}
    if radd:
        for bn in ("sm", "h29"):
            m35 = GE.h35_full(img, isd, raw, res[bn][1], regions)[0]
            masks[f"{bn}_h35"], mats[f"{bn}_h35"] = raw & ~(C.dist_to(m35) <= 2), m35
            cimg, m1 = sb_categories(img, isd, raw, res[bn][1], regions)
            assert np.array_equal(m1, res[f"{bn}_h35sb"][1])
            codes[f"{bn}_h35sb"] = cimg
    cells = {}
    for v, il in masks.items():
        c = AB.cells_of(il, desc, pairs, gw)[0]
        for t in c:
            c[t]["hit"] = bool(len(MC.seg_hits(pairs[t], il)))
        cells[v] = c
    # first failing condition of R-ADD misses that remain
    diag = {}
    for v, cimg in codes.items():
        m1 = res[v][1]
        for t in radd:
            if cells[v][t]["hit"]:
                diag.setdefault(v, {})[t] = dict(first="recovered", counts={})
                continue
            R = MC.seg_hits(pairs[t], raw)
            if not len(R):
                diag.setdefault(v, {})[t] = dict(first="no raw step pixel near the segment", counts={})
                continue
            near = np.zeros(raw.shape, bool)
            near[R[:, 0], R[:, 1]] = True
            blk = m1 & (C.dist_to(near) <= 2)
            cnt = Counter(CATS[int(x)] if x >= 0 else "released?" for x in cimg[blk])
            first = min(cnt, key=lambda k: (-cnt[k], CATS.index(k) if k in CATS else 9)) if cnt else "no blocking material (check)"
            diag.setdefault(v, {})[t] = dict(first=first, counts=dict(cnt))
    blue = {}
    I = img.astype(np.float64)
    for t in radd:
        q = pairs[t]
        h = int(float(q.get("half_a") or q["half"]))
        r_, c_ = int(round(float(q["a_row"]))), int(round(float(q["a_col"])))
        p = I[max(r_ - h, 0):r_ + h + 1, max(c_ - h, 0):c_ + h + 1].reshape(-1, 3)
        blue[t] = float(np.median(p[:, 2]) / max(np.median(p[:, 0]), 1e-6))
    nrel = {v: int((res[ARM_OF[v]][1] & ~res[v][1]).sum()) for v in ARM_OF}
    (OUT / "masks").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "masks" / f"{stem}.npz", raw=raw, **{f"il_{v}": m for v, m in masks.items()}, **{f"mat_{v}": m for v, m in mats.items()},
                        **{f"code_{v}": c for v, c in codes.items()})
    return dict(set=setname, stem=stem, base_ok=base_ok, cells=cells, diag=diag, blue=blue, radd=radd, nrel=nrel)


def cmd_compute(a):
    import glossy_h35sb as GH
    GH.check_frozen()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(s, st) for s in SETS for st in W.set_config(s)["stems"]]
    out = []
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for r in ex.map(_one, jobs):
            print(r["set"], r["stem"], "base = frozen detector:", r["base_ok"], "released px:", r["nrel"], flush=True)
            out.append(r)
    (OUT / "data.json").write_text(json.dumps(dict(images=out), default=float))
    print("base checks all ok:", all(all(r["base_ok"]) for r in out))


# ---------------------------------------------------------------- report
def crop_pair(tone, q, layers, path, half=36, scale=4):
    H, Wd = tone.shape[:2]
    ar, ac, br, bc = (float(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
    mr, mc = (ar + br) / 2, (ac + bc) / 2
    r0 = int(np.clip(round(mr) - half, 0, max(H - 2 * half, 0)))
    c0 = int(np.clip(round(mc) - half, 0, max(Wd - 2 * half, 0)))
    r1, c1 = min(r0 + 2 * half, H), min(c0 + 2 * half, Wd)
    plain = tone[r0:r1, c0:c1].copy()
    ov = (plain.astype(np.float32) * 0.55).astype(np.uint8)
    for m, col in layers:
        ov[m[r0:r1, c0:c1]] = col
    tiles = []
    for im in (plain, ov):
        big = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        for e, col in (("a", (125, 255, 125)), ("b", (255, 154, 61))):
            h = float(q.get(f"half_{e}") or q["half"])
            rr, cc = float(q[f"{e}_row"]) - r0, float(q[f"{e}_col"]) - c0
            cv2.rectangle(big, (int((cc - h) * scale), int((rr - h) * scale)), (int((cc + h + 1) * scale), int((rr + h + 1) * scale)), col, 1)
        tiles.append(big)
    cv2.imwrite(str(path), np.concatenate([tiles[0], np.full((tiles[0].shape[0], 6, 3), 255, np.uint8), tiles[1]], 1)[..., ::-1])


def boot_stats(per, stems):
    """per[stem] = [w*rel_a, w*rel_r, w_ib, w*cl_a, w*cl_r, w_m] -> point and 95 % CI of Δrec, Δconf, D(λ)."""
    A = np.array([per[s] for s in stems])
    idx = np.random.default_rng(0).integers(0, len(stems), (2000, len(stems)))
    def st(X):
        dr = (X[..., 0] - X[..., 1]) / np.maximum(X[..., 2], 1e-12)
        dc = (X[..., 3] - X[..., 4]) / np.maximum(X[..., 5], 1e-12)
        return dr, dc
    dr, dc = st(A.sum(0))
    br, bc = st(A[idx].sum(1))
    o = dict(dr=float(dr), dc=float(dc), dr_ci=np.percentile(br, [2.5, 97.5]), dc_ci=np.percentile(bc, [2.5, 97.5]))
    for lam in LAMS:
        o[lam] = (float(dr - lam * dc), *np.percentile(br - lam * bc, [2.5, 97.5]))
    return o


def cmd_report(a):
    X = json.loads((OUT / "data.json").read_text())["images"]
    by = {r["stem"]: r for r in X}
    D = {}
    for s in SETS:
        for r in desc_of(s):
            D[str(r["t"])] = r
    PQ = {}
    for s in SETS:
        for q in W.set_config(s)["pairs"]:
            PQ[str(q["t"])] = q
    page = OUT / "lists"
    (page / "crops").mkdir(parents=True, exist_ok=True)
    tone = lambda stem: C.tone(C.load_rgb(W.set_config(by[stem]["set"])["img"][stem]))
    L = ["# Frozen H35-SB on the 25 development images (dev v2 + the 15 held-out; descriptive, no tuning)", "",
         "Definitions: `dev25_h35sb.py` docstring. Arms from the frozen runner's code (`frozen/sm_h35sb`, `frozen/h29_h35sb`; manifests "
         "checked); soft map 2 / 1; weight form, |s(4)|-weighted. Base check (sm arm = frozen detector illum and material): "
         + ("ok on all 25." if all(all(r["base_ok"]) for r in X) else "FAILED: " + ", ".join(r["stem"] for r in X if not all(r["base_ok"]))), ""]
    # ---------------- item 1
    r84 = by[I084]
    c84 = r84["cells"]
    RA = r84["radd"]
    wall = [t for t in RA if r84["blue"][t] >= 1.2]
    rail = [t for t in RA if t not in wall]
    ib84 = [t for t in c84["sm"] if D[t]["type"] != "m"]
    m84 = [t for t in c84["sm"] if D[t]["type"] == "m"]
    wsum = lambda ts, v, f: sum(D[t]["w4"] for t in ts if c84[v][t][f]) / max(sum(D[t]["w4"] for t in ts), 1e-12)
    L += ["## 1. taiwei_cui_084", "",
          f"R-ADD misses of the frozen detector: **{len(RA)} on 084** (the step-3 \"48\" also holds 1 on taiwei_cui_075, shown below). "
          f"Split by the lit patch's colour ([flag] heuristic, B / R ≥ 1.2): blue wall {len(wall)}, other (rails etc.) {len(rail)}.", "",
          "| arm | R-ADD recovered, centre / weight-relaxed (all 47) | blue wall | rails / other | 084 weight recall (i+b) | 084 weight conf_long | m pairs newly confused vs base (weight, long) | released material px |",
          "|---|---|---|---|---|---|---|---|"]
    Z84 = np.load(OUT / "masks" / f"{I084}.npz")
    for v in ("sm", "sm_h35", "sm_h35sb", "h29", "h29_h35", "h29_h35sb"):
        f = lambda ts: f"{sum(c84[v][t]['hit'] for t in ts)} / {sum(c84[v][t]['wrel'] for t in ts)}"
        base = v.split("_")[0]
        newc = [t for t in m84 if c84[v][t]["wrel_long"] and not c84[base][t]["wrel_long"]] if v != base else []
        nrel = "–" if v == base else int((Z84[f"mat_{base}"] & ~Z84[f"mat_{v}"]).sum())
        L.append(f"| {LABEL[v]} | {f(RA)} | {f(wall)} | {f(rail)} | {wsum(ib84, v, 'wrel'):.3f} | {wsum(m84, v, 'wrel_long'):.3f} | "
                 f"{'–' if v == base else len(newc)} | {nrel} |")
    L += ["| *frozen H35 on candidate 1 (H29 + soft 1 / 1; step3/H35.md, quoted)* | *22 / 28 (dev, all on 084)* | | | | | *0* | |",
          "| *loosen-only α, k 1 (SM; Study 1e, quoted)* | *19 (centre, dev)* | | | *Δ +0.165 on 084* | | | |", ""]
    r75 = by["taiwei_cui_075"]
    for t in r75["radd"]:
        L.append(f"taiwei_cui_075 R-ADD t={t}: " + "; ".join(f"{LABEL[v]} {'hit' if r75['cells'][v][t]['hit'] else 'miss'} / "
                                                          f"{'relaxed' if r75['cells'][v][t]['wrel'] else 'not relaxed'}" for v in ("sm", "sm_h35", "sm_h35sb", "h29", "h29_h35", "h29_h35sb")) + ".")
    for s in ("heldout",):
        hr = [(r["stem"], t) for r in X if r["set"] == s for t in r["radd"]]
        if hr:
            L.append(f"Held-out R-ADD ({len(hr)}): " + "; ".join(f"{st[-3:]} t={t}: SM + H35-SB {'hit' if by[st]['cells']['sm_h35sb'][t]['hit'] else 'miss'}"
                                                              f" / {'relaxed' if by[st]['cells']['sm_h35sb'][t]['wrel'] else 'not'}; H29 + H35-SB "
                                                              f"{'hit' if by[st]['cells']['h29_h35sb'][t]['hit'] else 'miss'} / {'relaxed' if by[st]['cells']['h29_h35sb'][t]['wrel'] else 'not'}"
                                                              for st, t in hr) + ".")
    L += ["", "### Remaining 084 R-ADD misses (centre rule): first failing H35-SB condition", "",
          "| arm | remaining | " + " | ".join(CATS[1:]) + " | no raw step pixel near the segment | other |", "|---|---|" + "---|" * (len(CATS) + 1)]
    for v in ("sm_h35sb", "h29_h35sb"):
        fs = Counter(r84["diag"][v][t]["first"] for t in RA if r84["diag"][v][t]["first"] != "recovered")
        oth = sum(n for k, n in fs.items() if k not in CATS[1:] and k != "no raw step pixel near the segment")
        L.append(f"| {LABEL[v]} | {sum(fs.values())} | " + " | ".join(str(fs.get(k, 0)) for k in CATS[1:]) + f" | {fs.get('no raw step pixel near the segment', 0)} | {oth} |")
    # crops for 084
    Z = np.load(OUT / "masks" / f"{I084}.npz")
    T84 = tone(I084)
    html = ["<html><meta charset='utf-8'><style>body{font:13px system-ui}.it{display:inline-block;margin:6px;vertical-align:top;width:590px}</style>",
            "<h2>taiwei_cui_084 R-ADD pairs under SM + H35-SB</h2><p>Left: tonemapped. Right: red = SM material kept, green = released by H35-SB, "
            "cyan = SM + H35-SB step mask (released pixels drawn over it), yellow = blocking material of a remaining miss. Boxes: A green, B orange.</p>"]
    sm_mat, sb_mat, sb_il = Z["mat_sm"], Z["mat_sm_h35sb"], Z["il_sm_h35sb"]
    for grp, ts in (("blue wall", wall), ("rails / other", rail)):
        html.append(f"<h3>{grp} ({len(ts)})</h3>")
        for t in sorted(ts, key=lambda t: (not c84["sm_h35sb"][t]["hit"], t)):
            q = PQ[t]
            dg = r84["diag"]["sm_h35sb"][t]
            R = np.zeros(sm_mat.shape, bool)
            if dg["first"] != "recovered":
                import m_confusion as MC
                Rp = MC.seg_hits(q, Z["raw"])
                if len(Rp):
                    R[Rp[:, 0], Rp[:, 1]] = True
            blk = sb_mat & (C.dist_to(R) <= 2) if R.any() else np.zeros_like(R)
            layers = [(sm_mat & sb_mat, (220, 40, 40)), (sb_il, (0, 230, 255)), (sm_mat & ~sb_mat, (40, 230, 40)), (blk, (255, 230, 0))]
            crop_pair(T84, q, layers, page / "crops" / f"084_{t}.jpg")
            cc = c84["sm_h35sb"][t]
            txt = (f"t={t} {D[t]['type']} |s4| {D[t]['w4']:.2f} B/R {r84['blue'][t]:.2f}: centre {'HIT' if cc['hit'] else 'miss'}, weight {'relaxed' if cc['wrel'] else 'not relaxed'}"
                   + ("" if dg["first"] == "recovered" else f"; first failing: <b>{dg['first']}</b> {dg['counts']}"))
            html.append(f"<div class='it'><img src='crops/084_{t}.jpg' width='580'><div>{txt}</div></div>")
    (page / "084.html").write_text("\n".join(html))
    L += ["", "Crops (all 47, wall and rails, released pixels, blockers of remaining misses with their first failing condition): "
          "`outputs/dev25_h35sb/lists/084.html`."]
    # ---------------- item 2
    stems_all = sorted(r["stem"] for r in X)
    L += ["", "## 2. All 25 images: each H35-SB arm vs its base", "",
          "D(λ) = Δ weight recall − λ Δ weight conf_long (contours ≥ 16 px); 95 % image bootstrap (2000, seed 0); ✓ = lower bound > 0.", "",
          "| comparison | images | Δ weight recall [CI] | Δ conf_long [CI] | D(0.25) [CI] | D(0.5) [CI] |", "|---|---|---|---|---|---|"]
    def per_of(v, b, stems):
        out = {}
        for s in stems:
            c = by[s]["cells"]
            x = np.zeros(6)
            for t in c[b]:
                w = D[t]["w4"]
                if D[t]["type"] == "m":
                    x[3:] += [w * c[v][t]["wrel_long"], w * c[b][t]["wrel_long"], w]
                else:
                    x[:3] += [w * c[v][t]["wrel"], w * c[b][t]["wrel"], w]
            out[s] = x
        return out
    fm = lambda t3: f"{t3[0]:+.4f} [{t3[1]:+.4f}, {t3[2]:+.4f}]{' ✓' if t3[1] > 0 else ''}"
    for v, b in ARM_OF.items():
        for lab_, stems in (("all 25", stems_all), ("without 084", [s for s in stems_all if s != I084]), ("dev v2 (10)", sorted(r["stem"] for r in X if r["set"] == "dev")),
                            ("held-out (15)", sorted(r["stem"] for r in X if r["set"] == "heldout"))):
            o = boot_stats(per_of(v, b, stems), stems)
            L.append(f"| {LABEL[v]} vs {LABEL[b]} | {lab_} | {o['dr']:+.4f} [{o['dr_ci'][0]:+.4f}, {o['dr_ci'][1]:+.4f}] | "
                     f"{o['dc']:+.4f} [{o['dc_ci'][0]:+.4f}, {o['dc_ci'][1]:+.4f}] | {fm(o[0.25])} | {fm(o[0.5])} |")
    L += ["", "### Per image", "",
          "| image | set | released px SM / H29 | SM + H35-SB vs SM: Δ recall / Δ conf_long / i+b pairs gained / m newly confused | H29 + H35-SB vs H29: same |", "|---|---|---|---|---|"]
    newconf = []
    for s in sorted(stems_all, key=lambda s: (by[s]["set"], s)):
        r = by[s]
        cells = []
        for v, b in ARM_OF.items():
            x = per_of(v, b, [s])[s]
            c = r["cells"]
            gained = sum(c[v][t]["wrel"] and not c[b][t]["wrel"] for t in c[b] if D[t]["type"] != "m")
            lost = sum(c[b][t]["wrel"] and not c[v][t]["wrel"] for t in c[b] if D[t]["type"] != "m")
            nc = [t for t in c[b] if D[t]["type"] == "m" and c[v][t]["wrel_long"] and not c[b][t]["wrel_long"]]
            newconf += [(s, v, t) for t in nc]
            dr = (x[0] - x[1]) / max(x[2], 1e-12)
            dc = (x[3] - x[4]) / max(x[5], 1e-12)
            cells.append(f"{dr:+.3f} / {dc:+.3f} / {gained}{f' (lost {lost})' if lost else ''} / {len(nc)}")
        L.append(f"| {s} | {r['set']} | {r['nrel']['sm_h35sb']} / {r['nrel']['h29_h35sb']} | " + " | ".join(cells) + " |")
    L += ["", f"### Newly confused m pairs (weight form, long; {len(newconf)} pair-arm cases)", ""]
    html = ["<html><meta charset='utf-8'><style>body{font:13px system-ui}.it{display:inline-block;margin:6px;vertical-align:top;width:590px}</style>",
            "<h2>Newly confused m pairs (H35-SB arm vs its base)</h2><p>Left: tonemapped. Right: red = base material kept, green = released by H35-SB, "
            "magenta = base step mask, cyan = the arm's step mask. Boxes: A green, B orange.</p>"]
    if newconf:
        L += ["| image | arm | t | angle class | \\|s(4)\\| |", "|---|---|---|---|---|"]
    for s, v, t in newconf:
        b = ARM_OF[v]
        Zs = np.load(OUT / "masks" / f"{s}.npz")
        layers = [(Zs[f"mat_{b}"] & Zs[f"mat_{v}"], (220, 40, 40)), (Zs[f"il_{b}"], (255, 0, 255)), (Zs[f"il_{v}"] & ~Zs[f"il_{b}"], (0, 230, 255)),
                  (Zs[f"mat_{b}"] & ~Zs[f"mat_{v}"], (40, 230, 40))]
        crop_pair(tone(s), PQ[t], layers, page / "crops" / f"nc_{v}_{t}.jpg")
        html.append(f"<div class='it'><img src='crops/nc_{v}_{t}.jpg' width='580'><div>{s} {LABEL[v]} t={t} {D[t].get('angle_class')} |s4| {D[t]['w4']:.2f}</div></div>")
        L.append(f"| {s} | {LABEL[v]} | {t} | {D[t].get('angle_class')} | {D[t]['w4']:.2f} |")
    (page / "newly_confused.html").write_text("\n".join(html))
    L += ["", "Crops: `outputs/dev25_h35sb/lists/newly_confused.html`."]
    rd = DOC / "dev25_h35sb.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "dev25_h35sb.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compute")
    c.add_argument("--workers", type=int, default=6)
    sub.add_parser("report")
    a = ap.parse_args()
    {"compute": cmd_compute, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
