#!/usr/bin/env python3
"""Summary of the per-image walkthrough over all 10 dev images (descriptive only; before Step 3).

    illumination_edge/run.sh walkthrough_summary.py
Writes walkthrough/summary_all10.md (generated tables, then walkthrough/summary_all10.reading.md if present).
Pooled columns: dev (10), dev without 084, held-out (15). All from outputs/walkthrough/desc_<set>.json (adopted rules).
"""

import json
from collections import Counter

import numpy as np

import walkthrough as W
import walkthrough_step2 as W2

DEV = ["taiwei_cui_070", "taiwei_cui_075", "taiwei_cui_076", "taiwei_cui_079", "taiwei_cui_080", "taiwei_cui_082",
       "taiwei_cui_083", "taiwei_cui_084", "taiwei_cui_088", "taiwei_cui_090"]


def cell(F, c):
    X = [r for r in F if r["class"] == c]
    wt = sum(r["w4"] for r in F)
    return f"{len(X)} ({sum(r['w4'] for r in X) / max(wt, 1e-12):.2f})" if X else "0"


def class_table(groups, kind, order):
    hdr = list(groups)
    L = [f"| class | " + " | ".join(hdr) + " |", "|---|" + "---|" * len(hdr)]
    Fs = {g: [r for r in R if r["failure"] == kind] for g, R in groups.items()}
    for c in order + [W.UNCL]:
        if not any(r["class"] == c for F in Fs.values() for r in F):
            continue
        L.append(f"| {c} | " + " | ".join(cell(Fs[g], c) for g in hdr) + " |")
    L.append("| **all** | " + " | ".join(str(len(Fs[g])) for g in hdr) + " |")
    return L


def harm_row(label, R):
    m = [r for r in R if r["type"] == "m"]
    wt = sum(r["w4"] for r in m)
    w = lambda f: sum(r["w4"] for r in m if f(r)) / max(wt, 1e-12)
    return (f"| {label} | {len(m)} | {w(lambda r: r['harmful']):.3f} / {w(lambda r: r['harmful_strict']):.3f} / {w(lambda r: r['harm_weight']):.3f} | "
            f"{w(lambda r: r['harm_nolap']):.3f} / {w(lambda r: r['harm_nolap_strict']):.3f} / {w(lambda r: r['harm_weight_nolap']):.3f} | "
            f"{w(lambda r: r['called']):.3f} / {w(lambda r: r['called'] and r['at_boundary']):.3f} |")


def excl(R):
    return [r for r in R if not (r["type"] == "m" and (W.fold_shading(r) or "P-PARALLEL" in (r.get("flags") or [])))]


def main():
    D = json.loads((W.OUT / "desc_dev.json").read_text())["recs"]
    H = json.loads((W.OUT / "desc_heldout.json").read_text())["recs"]
    by = {s: [r for r in D if r["image"] == s] for s in DEV}
    pooled = {"dev (10)": D, "dev w/o 084": [r for r in D if r["image"] != "taiwei_cui_084"], "held-out (15)": H}
    groups = {s[-3:]: by[s] for s in DEV}
    groups.update(pooled)
    L = ["# Walkthrough summary: all 10 dev images (descriptive; before Step 3)", "",
         "Classes under the adopted rules (`TAXONOMY.md`, `QUEUE.md`); held-out is spent and shown for reference only. "
         "Cells: count (|s(4)|-weighted share of that column's failures). Per-image detail: `taiwei_cui_<stem>.md`.", "",
         "## 1. Recall failures (i/b not hit) by primary class", ""]
    L += class_table(groups, "recall", W.R_ORDER)
    L += ["", "## 2. Precision failures (m confused) by primary class", ""]
    L += class_table(groups, "precision", W.P_ORDER)
    L += ["", "## 3. Harm (|s(4)|-weighted share of all m pairs)", "",
          "Columns: harm now (zone / strict / weight), harm if Laplacian relaxation were restricted (same rules), standalone "
          "(no geometric cover: any-m confusion / at the boundary). The second block excludes the P-FOLD-SHADING? and "
          "P-PARALLEL pairs (relaxation physically justified).", "",
          "| scope | m pairs | harm now | if Laplacian restricted | standalone |", "|---|---|---|---|---|"]
    for g, R in groups.items():
        L.append(harm_row(g, R))
    L += ["", "| scope (exclusions applied) | m pairs | harm now | if Laplacian restricted | standalone |", "|---|---|---|---|---|"]
    for g, R in groups.items():
        L.append(harm_row(g, excl(R)))
    L += ["", "## 4. H32-addressable share, saturation-limited, suppression stage", ""]
    for g, R in groups.items():
        L += [f"- **{g}:** " + W2.h32_line(R).split(":**", 1)[1].strip(), f"  - " + W2.sat_line(R).split(":**", 1)[1].strip(),
              f"  - suppression: " + W2.supp_line(R).split("):", 1)[1].strip()]
    L += ["", "## 5. Provisional and soft flags: counts on each side of the threshold", ""]
    for name, R in (("dev", D), ("held-out", H)):
        P = [r for r in R if r["failure"] == "precision"]
        cb = [r for r in P if r["class"] == "P-COLOURBLIND"]
        seams = [r for r in P if "P-SEAM" in r["flags"]]
        near = lambda r: r["at_boundary"] or (r["cat"] != "2a" and r.get("ds") is not None and abs(r["ds"]) <= 4)
        sc = [r for r in P if near(r) and r["fine_D"] < W.HI and r["valid_fine"] >= 0.5]
        fs = [r for r in R if r["type"] == "m" and r["D_pair"] < W.HI and "fold" in r["geom_channels"] and r.get("normal_change_deg") is not None]
        par = [r for r in P if r["cat"] != "2a" and r.get("ds") is not None and r.get("mat_at_edge") and r.get("par_angle_deg") is not None]
        lab = sum("P-LABEL?" in r["flags"] for r in P)
        L += [f"### {name}", "",
              "| flag | threshold | below / at-or-below | above | near the threshold |", "|---|---|---|---|---|",
              f"| P-COLOURBLIND-WEAK | pair D 2 (lo) | P-COLOURBLIND with D < 2: {sum(r['D_pair'] < 2 for r in cb)} | weak (2 ≤ D < 4): {sum('P-COLOURBLIND-WEAK' in r['flags'] for r in cb)} | D 1–2: {sum(1 <= r['D_pair'] < 2 for r in cb)} |",
              f"| P-SEAM-TEX? | flank roughness 0.1 log | ≤ 0.1: {sum(r['dip_rough'] <= 0.1 for r in seams)} | > 0.1: {sum(r['dip_rough'] > 0.1 for r in seams)} | 0.08–0.12: {sum(0.08 < r['dip_rough'] <= 0.12 for r in seams)} |",
              f"| P-SCALE? | pair D 4 (hi), near, fine D < hi | D < 2: {sum(r['D_pair'] < 2 for r in sc)}; 2–4: {sum(2 <= r['D_pair'] < 4 for r in sc)} | ≥ 4: {sum(r['D_pair'] >= 4 for r in sc)} | 4–6: {sum(4 <= r['D_pair'] < 6 for r in sc)} |",
              f"| P-FOLD-SHADING? | normal change 30° (fold cover, pair D < hi; all m pairs) | ≤ 30°: {sum(r['normal_change_deg'] <= 30 for r in fs)} | > 30°: {sum(r['normal_change_deg'] > 30 for r in fs)} | 20–40°: {sum(20 < r['normal_change_deg'] <= 40 for r in fs)} |",
              f"| P-PARALLEL (physical test) | shadow-like parallel step within 12 px: in-plane D < 2 (classification) | parallel geometry 2–12 px, < 20°: {sum(2 < abs(r['ds']) <= 12 and r['par_angle_deg'] < 20 for r in par)}; P-PARALLEL flag (D < 2): {sum('P-PARALLEL' in r['flags'] for r in P)} | bound at D < 4: {sum(2 < abs(r['ds']) <= 12 and r['par_angle_deg'] < 20 and r.get('det_step_D') is not None and r['det_step_D'] < 4 and abs(r['det_step_par']) >= 0.3365 and r['valid_fine'] >= 0.5 and r['valid_coarse'] >= 0.5 for r in par)} | D 2–4: {sum(2 < abs(r['ds']) <= 12 and r['par_angle_deg'] < 20 and r.get('det_step_D') is not None and 2 <= r['det_step_D'] < 4 for r in par)} |",
              f"| P-LABEL? | ×/÷1.5 reference band | flagged: {lab} | | ±25% band: see step1/addendum.md |", ""]
    U = [r for r in D if r["failure"] and r["class"] == W.UNCL]
    L += ["## 6. Remaining unclassified (dev)", "", f"{len(U)} dev failures; held-out {sum(1 for r in H if r['failure'] and r['class'] == W.UNCL)}.", "",
          "| image | t | type | \\|s4\\| | key descriptors | harm (zone / strict / weight) |", "|---|---|---|---|---|---|"]
    for r in sorted(U, key=lambda r: (r["image"], -r["w4"])):
        harm = f"{r.get('harmful')} / {r.get('harmful_strict')} / {r.get('harm_weight')}" if r["type"] == "m" else "-"
        L.append(f"| {r['image'][-3:]} | {r['t']} | {r['type']} | {r['w4']:.2f} | {W2.key_desc(r)[:230]} | {harm} |")
    rd = W.DOC / "summary_all10.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (W.DOC / "summary_all10.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:80]))


if __name__ == "__main__":
    main()
