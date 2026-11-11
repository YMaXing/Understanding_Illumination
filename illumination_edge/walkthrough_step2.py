#!/usr/bin/env python3
"""Step 2 of the failure walkthrough: one dev image at a time (descriptive only).

    illumination_edge/run.sh walkthrough_step2.py taiwei_cui_070
Writes walkthrough/<stem>.md (generated sections, then walkthrough/<stem>.reading.md, the hand-written reading) and the
crops in walkthrough/<stem>/. Classes and flags come from outputs/walkthrough/desc_dev.json (adopted rules); the owner's
pending label verdicts (walkthrough/case_notes.json) are reported both ways.
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

import walkthrough as W
import walkthrough_step1 as W1


def f(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def key_desc(r):
    """One line of the descriptors that matter for the failure's kind."""
    if r["type"] != "m":
        return (f"split: {r['miss_split']}; d_raw {f(r['d_raw'], 1)}, d_mat {f(r['d_mat'], 1)} px; |s8|/|s2| {f(r['ratio82'])}, "
                f"w {f(r['band_w_fit'], 1)} px, {r['polarity']}; eq.3 step {f(r['S_full'])}; best S {f(r.get('S'), 0)} "
                f"(angle {f(r.get('angle0'), 1)} -> {f(r.get('angle_S'), 1)} deg); test max {f(r['test_max'])}; raw edge {r.get('raw_edge')}; "
                f"geom {', '.join(r['geom_channels']) or 'none'}")
    where = "at boundary" if r["at_boundary"] else f"{f(r.get('ds'), 1)} px off ({r['cat']})"
    return (f"{where}; D_pair {f(r['D_pair'], 1)} (gap {f(r['chroma_gap'], 3)}), angle {f(r['angle_folded'], 1)} deg, sigma_dark "
            f"{f(r['sigma_dark'], 3)}; fine/coarse D {f(r['fine_D'], 1)}/{f(r['coarse_D'], 1)}, support {r['support']}; mat offset "
            f"{f(r['mat_offset'], 1)}; suppression stage {r.get('supp_stage')} (fine piece {r.get('supp_fine_len')} px); D_mu/D_tex fine {f(r.get('fine_Dmu'), 1)}/{f(r.get('fine_Dtex'), 1)}, coarse {f(r.get('coarse_Dmu'), 1)}/{f(r.get('coarse_Dtex'), 1)}; "
            f"dip {f(r['dip_depth'])}/{f(r['dip_width'], 1)} px; valid {f(r['valid_fine'])}/{f(r['valid_coarse'])}; "
            f"depth pct {f(r['depth_pct'], 0)}; geom {', '.join(r['geom_channels']) or 'none'}; harm zone/strict/weight "
            f"{r['harmful']}/{r['harmful_strict']}/{r['harm_weight']}")


def counts(R, kind, order):
    F = [r for r in R if r["failure"] == kind]
    wt = sum(r["w4"] for r in F)
    if kind == "precision":
        L = ["| class | primary: count (share / \\|s(4)\\|-weighted) | harm now (zone / strict / weight) | harm if Laplacian restricted (zone / strict / weight) | latent: Laplacian-only (LAP-FP?) / depth or fold | carries the flag |",
             "|---|---|---|---|---|---|"]
    else:
        L = ["| class | primary: count (share / \\|s(4)\\|-weighted) | covered by geometry: Laplacian-only (LAP-FP?) / depth or fold | uncovered if Laplacian restricted | carries the flag |",
             "|---|---|---|---|---|"]

    def cells(X):
        lap = sum(("P-LATENT-LAP" in r["flags"]) or ("R-LATENT-LAP" in r["flags"]) for r in X)
        fp = sum("LAP-FP?" in r["flags"] for r in X)
        geo = sum(("P-LATENT-GEO" in r["flags"]) or ("R-LATENT-GEO" in r["flags"]) for r in X)
        if kind == "precision":
            return (f"{sum(r['harmful'] for r in X)} / {sum(r['harmful_strict'] for r in X)} / {sum(r['harm_weight'] for r in X)}",
                    f"{sum(r['harm_nolap'] for r in X)} / {sum(r['harm_nolap_strict'] for r in X)} / {sum(r['harm_weight_nolap'] for r in X)}",
                    f"{lap} ({fp}) / {geo}")
        return (f"{lap} ({fp}) / {geo}", str(sum(not r["geom_zone_nolap"] for r in X)))
    for c in order + [W.UNCL]:
        X = [r for r in F if r["class"] == c]
        nf = sum(c in r["flags"] for r in F) if c != W.UNCL else "-"
        L.append(f"| {c} | {len(X)} ({len(X) / max(len(F), 1):.2f} / {sum(r['w4'] for r in X) / max(wt, 1e-12):.2f}) | " + " | ".join(cells(X)) + f" | {nf} |")
    L.append(f"| **all** | {len(F)} | " + " | ".join(cells(F)) + " | |")
    if kind == "precision":
        L.append(f"| flag P-LABEL? (soft) | | | | | {sum('P-LABEL?' in r['flags'] for r in F)} |")
    return L, F


def fold_line(R):
    """Sensitivity: the precision line with the P-FOLD-SHADING? pairs (all m pairs meeting the flag's rule) and the
    P-PARALLEL confusions excluded; both are cases where the relaxation is physically justified (2026-11-11)."""
    fs = lambda r: r["type"] == "m" and W.fold_shading(r)
    pa = lambda r: r["type"] == "m" and "P-PARALLEL" in (r.get("flags") or [])
    keep = [r for r in R if not (fs(r) or pa(r))]
    nf, npa = sum(1 for r in R if fs(r)), sum(1 for r in R if pa(r))
    return (f"**Excluding the {nf} P-FOLD-SHADING? and {npa} P-PARALLEL m pairs (relaxation physically justified; sensitivity):** "
            + precision_line(keep).split(":**", 1)[1].strip())


def weight_only_line(R):
    """H33 input: weight-only harm (weight-harmful, not zone-harmful) and the distance from each boundary to the nearest
    relaxed (step - material) detection pixel."""
    X = [r for r in R if r["type"] == "m" and r["harm_weight"] and not r["harmful"]]
    if not X:
        return "**Weight-only harm (H33 input):** none."
    d = [r["dist_bnd_to_det"] for r in X if r.get("dist_bnd_to_det") is not None]
    return (f"**Weight-only harm (H33 input):** {len(X)} m pairs; distance from the located boundary point to the nearest relaxed "
            f"(step - material) pixel (px): " + ", ".join(f"t={r['t'][-4:]} {f(r.get('dist_bnd_to_det'), 1)}{' (no centre-rule detection)' if not r['called'] else ''}" for r in X) +
            (f"; median {np.median(d):.1f}." if d else "."))


def sat_line(R):
    """Saturation-limited failures: R-SAT (recall) + P-SAT (precision), count and |s(4)|-weighted share of each kind."""
    out = []
    for kind, c in (("recall", "R-SAT"), ("precision", "P-SAT")):
        F = [r for r in R if r["failure"] == kind]
        X = [r for r in F if r["class"] == c]
        out.append(f"{c} {len(X)} of {len(F)} {kind} failures (|s(4)|-weighted {sum(r['w4'] for r in X) / max(sum(r['w4'] for r in F), 1e-12):.2f})")
    return "**Saturation-limited:** " + "; ".join(out) + "."


SUPP_STAGES = ["kept: material edge at the boundary", "fine NMS: no peak above lo", "no coarse candidate", "coarse hysteresis",
               "coarse min length", "fine min length"]


def supp_line(R):
    """Material-edge suppression stage for m confusions with material evidence at the boundary (fine D >= lo)."""
    X = [r for r in R if r["failure"] == "precision" and r["fine_D"] >= W.LO]
    c = Counter(r.get("supp_stage") for r in X)
    grp = [r for r in R if (r.get("case_note") or {}).get("supp_group")]
    g = (' Group "material evidence at the boundary, edge lost or displaced" (owner, 2026-11-11): ' + str(len(grp))
         + (" (" + ", ".join(r["t"] + ": " + str(r.get("supp_stage")) for r in grp) + ")" if grp else "") + ".")
    return (f"**Material-edge suppression stage** (m confusions with fine D >= lo at the boundary, {len(X)}): " +
            ", ".join(f"{k} {c.get(k, 0)}" for k in SUPP_STAGES) + "." + g)


def h32_line(R):
    """Share of harmful confusions carrying the thin-band or paired-edge flag (those H32's scale-aware relaxation would
    address), per harm rule, unweighted and |s(4)|-weighted."""
    m = [r for r in R if r["type"] == "m" and r["failure"] == "precision"]
    th = lambda r: W.thin_of(r) or r["paired_edge"]
    out = []
    for nm, k in (("zone", "harmful"), ("strict", "harmful_strict"), ("weight", "harm_weight")):
        X = [r for r in m if r[k]]
        wt = sum(r["w4"] for r in X)
        out.append(f"{nm} {sum(th(r) for r in X)}/{len(X)} ({sum(th(r) for r in X) / max(len(X), 1):.2f} / "
                   f"{sum(r['w4'] for r in X if th(r)) / max(wt, 1e-12):.2f})")
    return "**Harmful confusions that H32 would address (thin band or paired edge), count (share / |s(4)|-weighted):** " + "; ".join(out) + "."


def precision_line(R):
    """Standalone precision (no geometric cover) beside harm now and harm if Laplacian were restricted (|s(4)|-weighted)."""
    m = [r for r in R if r["type"] == "m"]
    wt = sum(r["w4"] for r in m)
    w = lambda f_: sum(r["w4"] for r in m if f_(r)) / max(wt, 1e-12)
    n = lambda f_: sum(1 for r in m if f_(r))
    g = lambda f_: f"{n(f_)} ({w(f_):.3f})"
    return (f"**Precision, {len(m)} m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion "
            f"{g(lambda r: r['called'])}, at the boundary {g(lambda r: r["called"] and r["at_boundary"])}, weight-based "
            f"{g(lambda r: r['w_illum_lt05'])}. Harm now: zone {g(lambda r: r['harmful'])}, strict {g(lambda r: r['harmful_strict'])}, "
            f"weight {g(lambda r: r['harm_weight'])}. If Laplacian relaxation were restricted: zone {g(lambda r: r['harm_nolap'])}, strict "
            f"{g(lambda r: r['harm_nolap_strict'])}, weight {g(lambda r: r['harm_weight_nolap'])}.")


def run(stem):
    D = json.loads((W.OUT / "desc_dev.json").read_text())["recs"]
    notes = json.loads(W.CASE_NOTES.read_text())
    P = W1.pairs_dev()
    R = [r for r in D if r["image"] == stem]
    out = W.DOC / stem
    out.mkdir(parents=True, exist_ok=True)
    for p in out.glob("*.png"):
        if not p.name.startswith("XPROF_"):          # keep the hand-requested cross-profiles
            p.unlink()
    ib, m = [r for r in R if r["type"] != "m"], [r for r in R if r["type"] == "m"]
    L = [f"# Walkthrough: {stem} (dev v2; descriptive only)", "",
         f"{len(ib)} i/b pairs, {len(m)} m pairs. Classes: adopted rules (`TAXONOMY.md`); primary class plus all flags. "
         "Crops: image (tonemapped), step - material orange, raw step yellow, material edges cyan, geom w < 0.5 blue tint, "
         "saturation red, segment white, A green / B magenta patches, located edge white tick. Weights |s(4)|.", ""]
    views = [("as labelled", R)]
    if any(r["t"] in notes and notes[r["t"]].get("label_verdict") for r in R):
        views.append(("with the owner's pending label verdicts applied", W1.relabel_view(R, notes)))
    for vname, RV in views:
        L += [f"## Counts ({vname})", "", "### Recall (i/b not hit)", ""]
        T, FR = counts(RV, "recall", W.R_ORDER)
        L += T + ["", "### Precision (m confused)", ""]
        T, FP = counts(RV, "precision", W.P_ORDER)
        L += T + [""]
        ibv = [r for r in RV if r["type"] != "m"]
        mv = [r for r in RV if r["type"] == "m"]
        M = W.metrics(RV)
        L += [f"Image totals: i+b recall {f(M['recall'][0], 3)} / {f(M['recall'][1], 3)} (unweighted / weighted, {len(ibv)} pairs); "
              f"any-m confusion {f(M['conf'][0], 3)} / {f(M['conf'][1], 3)} ({len(mv)} pairs); harm zone {f(M['harm'][1], 3)}, strict "
              f"{f(M['harm_s'][1], 3)}, weight-based {f(M['harm_w'][1], 3)} (weighted).", ""]
        L += [precision_line(RV), "", h32_line(RV), "", fold_line(RV), "", weight_only_line(RV), "", sat_line(RV), "", supp_line(RV), ""]
        if vname != "as labelled":
            ch = [r for r in RV if r.get("relabelled_from")]
            L += ["Relabelled pairs: " + "; ".join(f"t={r['t']} {r['relabelled_from']} -> {r['type']} ({notes[r['t']].get('reason', '')}): "
                                                  f"{'recall hit' if r['type'] != 'm' and not r['failure'] else r['failure'] or 'no failure'}" for r in ch), ""]
    # top 3 per class
    L += ["## Top failures per class (by |s(4)|; up to 3 each)", ""]
    for kind, order in (("recall", W.R_ORDER), ("precision", W.P_ORDER)):
        F = [r for r in R if r["failure"] == kind]
        for c in order:
            X = sorted([r for r in F if r["class"] == c], key=lambda r: -r["w4"])[:3]
            if not X:
                continue
            L += [f"### {c} ({sum(r['class'] == c for r in F)} in this image)", ""]
            for r in X:
                png = out / f"{c}_{r['t']}.png"
                W.crop("dev", P[r["t"]], r, png)
                L += [f"- t={r['t']} ({r['type']}), |s4| {r['w4']:.2f}, flags {', '.join(r['flags'])}", f"  - {key_desc(r)}",
                      f"  - {W.class_sentence(r)}", f"  - ![{r['t']}]({stem}/{png.name})"]
            L.append("")
    U = sorted([r for r in R if r["failure"] and r["class"] == W.UNCL], key=lambda r: -r["w4"])
    L += [f"## Unclassified / needs review ({len(U)})", ""]
    for r in U:
        png = out / f"UNCL_{r['t']}.png"
        W.crop("dev", P[r["t"]], r, png)
        L += [f"- t={r['t']} ({r['type']}, {r['failure']}), |s4| {r['w4']:.2f}, flags {', '.join(r['flags']) or 'none'}", f"  - {key_desc(r)}",
              f"  - ![{r['t']}]({stem}/{png.name})"]
    lab = [r for r in R if "P-LABEL?" in r.get("flags", [])]
    L += ["", f"## LABEL? candidates ({len(lab)}; soft flag)", ""]
    for r in lab:
        n = notes.get(r["t"], {})
        why = (f"owner verdict {n['label_verdict']}: {n.get('reason', '')}" if n.get("label_verdict") else
               f"rule: |dpar| {abs(r['dpar']) / r['s_img']:.2f} x the image's i-pair median, dark side {r['I_dark'] / r['shadow_ref']:.2f} x "
               f"shadow ref, bright side {r['I_bright'] / r['lit_ref']:.2f} x lit ref, chroma {r['det_class']}")
        L.append(f"- t={r['t']} ({r['class']}): {why}")
    # pooled (per image and over the set): the same precision line for all dev images walked so far and for all dev / held-out
    done = [p.stem for p in sorted(W.DOC.glob("taiwei_cui_*.md")) if not p.stem.endswith(".reading")] + [stem]
    done = sorted(set(d for d in done if not d.endswith(".reading")))
    Hd = json.loads((W.OUT / "desc_heldout.json").read_text())["recs"]
    L += ["## Pooled", "", f"- dev images walked so far ({', '.join(x[-3:] for x in done)}): " + precision_line([r for r in D if r["image"] in done]),
          f"- all 10 dev images: " + precision_line(D), f"- dev without 084: " + precision_line([r for r in D if r["image"] != "taiwei_cui_084"]),
          f"- held-out (15): " + precision_line(Hd), ""]
    rd = W.DOC / f"{stem}.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (W.DOC / f"{stem}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stem")
    run(ap.parse_args().stem)


if __name__ == "__main__":
    main()


def cross_profile(stem, t, path, ext=12.0):
    """Log luma, along-ISD component and in-plane chroma (relative to patch A) along the extended segment, with the
    material-edge, step - material and raw-step crossings: what is the parallel line (rim, bevel, halo, shadow edge)?"""
    import cv2
    import common as C
    cfg = W.set_config("dev")
    P = W1.pairs_dev()
    q = P[t]
    img = C.load_rgb(cfg["img"][stem])
    H, Wd = img.shape[:2]
    isd = C.unit(cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED).astype(np.float64))
    lp = C.log_rgb(img)
    tt, rr, cc = W.line_samples(q, ext, step=0.25)
    prof = np.stack([W.samp(lp[..., k], rr, cc) for k in range(3)], 1)
    a, b, L, u = W.geo(q)
    mr, mc = int(round((a[0] + b[0]) / 2)), int(round((a[1] + b[1]) / 2))
    n = isd[mr, mc] / np.linalg.norm(isd[mr, mc])
    ref = prof[np.abs(tt) <= max(int(q["half_a"]), 1)].mean(0)
    d = prof - ref
    par = d @ n
    perp = np.linalg.norm(d - par[:, None] * n[None], axis=1)
    luma = prof.mean(1)
    marks = []
    for nm, col, m in (("mat", (220, 160, 0), np.load(cfg["det"] / f"{stem}.npz")["material"]),
                       ("s-m", (0, 120, 255), np.load(cfg["det"] / f"{stem}.npz")["illum"]),
                       ("raw", (0, 170, 220), np.load(cfg["raw"] / f"{stem}.npz")["illum"])):
        r_, c_, t_, _ = W.band_pixels(q, (H, Wd), tol=1.0, ext=ext)
        ts = np.sort(t_[m.astype(bool)[r_, c_]])
        for g in (np.split(ts, np.flatnonzero(np.diff(ts) > 2) + 1) if len(ts) else []):
            marks.append((float(np.mean(g)), nm, col))
    D = {r["t"]: r for r in json.loads((W.OUT / "desc_dev.json").read_text())["recs"]}
    vl = marks + [(0.0, "A", (0, 150, 0)), (L, "B", (150, 0, 150)), (D[t]["edge_pos"], "bnd", (0, 0, 0))]
    W.plot([("mean log RGB", tt, luma, (40, 40, 40))], W.DOC / "_a.png", f"{stem} t={t}: mean log RGB along the segment", "t (px)", vlines=vl)
    W.plot([("along ISD (n . d)", tt, par, (0, 0, 200)), ("in-plane chroma |d_perp|", tt, perp, (0, 150, 0))], W.DOC / "_b.png",
           "change relative to patch A: along the ISD (shadow-like) and in-plane (material)", "t (px)", vlines=vl)
    im = np.vstack([cv2.imread(str(W.DOC / f"_{k}.png")) for k in "ab"])
    cv2.imwrite(str(path), im)
    for k in "ab":
        (W.DOC / f"_{k}.png").unlink()
    return marks, dict(t=tt, luma=luma, par=par, perp=perp, edge=D[t]["edge_pos"])


def orient_table():
    """QUEUE item 8, extended (2026-11-11): orientation-aware subtraction with parallel windows 4 / 6 / 8 px."""
    L = ["# Queue item 8, extended: orientation-aware subtraction windows (descriptive)", "",
         "Variant: step - material (radius 2) minus every raw-step pixel within k px of a material-edge pixel whose normal is "
         "< 20 deg from its own (k = 4 / 6 / 8). Recall cost = change in i+b recall vs the frozen radius 2. Unweighted / |s(4)|-weighted.", "",
         *W.MHDR]
    for name in ("dev", "heldout"):
        R = json.loads((W.OUT / f"desc_{name}.json").read_text())["recs"]
        for lab, X in W.scopes(name, R):
            base = W.metrics(X, "r2")
            L.append(W.mrow(f"{lab}: radius 2 (frozen)", base))
            for k, nm in (("orient", "4"), ("orient6", "6"), ("orient8", "8")):
                M = W.metrics(X, k)
                L.append(W.mrow(f"{lab}: + parallel within {nm} px (recall cost {M['recall'][0] - base['recall'][0]:+.3f} / "
                                f"{M['recall'][1] - base['recall'][1]:+.3f})", M))
    (W.DOC / "item8_orientation.md").write_text("\n".join(L) + "\n")
    return L


def channel_profile(stem, t, path, ext=8.0):
    """Per-channel log R, G, B along the segment across the boundary, each channel's edge position (max |gradient|
    within +-4 px of the located boundary): a real colour band vs a chromatic-aberration fringe (channels shifted)."""
    import cv2
    import common as C
    cfg = W.set_config("dev")
    q = W1.pairs_dev()[t]
    img = C.load_rgb(cfg["img"][stem])
    lp = C.log_rgb(img)
    tt, rr, cc = W.line_samples(q, ext, step=0.25)
    prof = [W.samp(lp[..., k], rr, cc) for k in range(3)]
    D = {r["t"]: r for r in json.loads((W.OUT / "desc_dev.json").read_text())["recs"]}
    te = D[t]["edge_pos"]
    nb = np.abs(tt - te) <= 4
    pos = [float(tt[nb][np.argmax(np.abs(np.gradient(p, 0.25))[nb])]) for p in prof]
    a, b, L, u = W.geo(q)
    vl = [(0.0, "A", (0, 150, 0)), (L, "B", (150, 0, 150)), (te, "bnd", (0, 0, 0))] + [(x, c, col) for x, c, col in zip(pos, "RGB", ((0, 0, 220), (0, 160, 0), (220, 0, 0)))]
    W.plot([("log R", tt, prof[0], (0, 0, 220)), ("log G", tt, prof[1], (0, 160, 0)), ("log B", tt, prof[2], (220, 0, 0))], W.DOC / "_a.png",
           f"{stem} t={t}: per-channel log profile (channel edge positions R/G/B marked)", "t (px)", vlines=vl)
    rel = [p - p[np.abs(tt) <= 1].mean() for p in prof]
    W.plot([("R - G", tt, rel[0] - rel[1], (0, 0, 220)), ("B - G", tt, rel[2] - rel[1], (220, 0, 0))], W.DOC / "_b.png",
           "channel differences relative to A (a CA fringe is a narrow +/- excursion at the edge)", "t (px)", vlines=vl)
    im = np.vstack([cv2.imread(str(W.DOC / f"_{k}.png")) for k in "ab"])
    cv2.imwrite(str(path), im)
    for k in "ab":
        (W.DOC / f"_{k}.png").unlink()
    return pos, tt, prof
