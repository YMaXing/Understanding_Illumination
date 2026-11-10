#!/usr/bin/env python3
"""Unblind the m-pair label review: per-group outcome rates on the reviewed snapshot vs the frozen one.

    illumination_edge/run.sh unblind_review.py [--reviewed illumination_edge/pairs_2026-11-09T05-33-47.json]

Outcome of each listed pair = its FINAL state relative to the frozen snapshot (the verdict log is cross-checked):
  delete        the pair is in the reviewed snapshot's deleted list
  relabel_b / relabel_i   final type b / i (it was m)
  fix           type still m, geometry changed (a/b row/col or half sizes)
  keep          unchanged
Error = any outcome other than keep; label error = delete or relabel. Rates per group (both / p4_only /
step_material_only / neither) with Wilson 95 % intervals; group differences: chi-square test of independence and
Fisher's exact test called-groups-vs-neither. Changes to pairs NOT in the review list are listed separately.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact

import common as C
import pairs_score as PS

FROZEN = C.OUT / "annotate" / "pairs_2026-11-09T00-25-43_balanced.json"
BLIND = C.OUT / "annotate" / "blind_review"
GEOM = ("a_row", "a_col", "b_row", "b_col", "half", "half_a", "half_b")
GROUPS = ("both", "p4_only", "step_material_only", "neither")
OUTCOMES = ("keep", "fix", "relabel_b", "relabel_i", "delete")


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(float(c - h), 3), round(float(c + h), 3)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reviewed", type=Path, default=C.ROOT / "pairs_2026-11-09T05-33-47.json")
    args = ap.parse_args()
    F, R = json.loads(FROZEN.read_text()), json.loads(args.reviewed.read_text())
    FP = {str(q["t"]): q for q in F["pairs"]}
    RP, RD = {str(q["t"]): q for q in R["pairs"]}, {str(q["t"]): q for q in R["deleted"]}
    key = list(csv.DictReader(open(BLIND / "review_blind_key.csv")))
    rows = []
    for k in key:
        t, a = k["t"], FP[k["t"]]
        if t in RD:
            out, b = "delete", RD[t]
        else:
            b = RP[t]
            out = f"relabel_{b['type']}" if b["type"] != "m" else \
                "fix" if any(a.get(f) != b.get(f) for f in GEOM) else "keep"
        verd = [v["verdict"] + (":" + v["to"] if v["verdict"] == "relabel" else "") for v in b.get("review_verdicts") or []]
        disp = max(np.hypot(b[f"{e}_row"] - a[f"{e}_row"], b[f"{e}_col"] - a[f"{e}_col"]) for e in "ab")
        dh = max(abs(int(b.get(f"half_{e}", b["half"])) - int(a.get(f"half_{e}", a["half"]))) for e in "ab")
        aq = dict(a, half_a=a.get("half_a", a["half"]), half_b=a.get("half_b", a["half"]))
        rows.append(dict(t=t, image=k["image"], group=k["group"], outcome=out, on_sky=PS.patch_on_sky(aq), max_move_px=round(float(disp), 2), max_half_change=dh,
                         verdicts=" > ".join(verd),
                         last_verdict=verd[-1] if verd else "", p4_called=k["p4_called"],
                         step_material_called=k["step_material_called"]))
    with open(BLIND / "unblinded" / "outcomes.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    L = ["# Blind m-pair review, unblinded", "", f"- reviewed snapshot: `{args.reviewed.name}`; frozen: `{FROZEN.name}`",
         f"- listed pairs: {len(rows)}; with at least one verdict: {sum(bool(r['verdicts']) for r in rows)}", "",
         "| pairs | group | n | keep | fix | relabel to b | relabel to i | delete | any error [95% CI] | label error (delete or relabel) [95% CI] |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    table = []
    for scope, keep_r, g in [(sc, kr, g) for sc, kr in (("all listed", lambda r: True),
                                                       ("sky rule applied", lambda r: not r["on_sky"]))
                             for g in GROUPS + ("all",)]:
        S = [r for r in rows if (g == "all" or r["group"] == g) and keep_r(r)]
        c = Counter(r["outcome"] for r in S)
        err, lab = len(S) - c["keep"], c["delete"] + c["relabel_b"] + c["relabel_i"]
        if g != "all" and scope == "all listed":
            table.append([c[o] for o in OUTCOMES])
        L.append(f"| {scope} | {g} | {len(S)} | " + " | ".join(f"{c[o]} ({c[o] / len(S):.2f})" for o in OUTCOMES) +
                 f" | {err / len(S):.2f} {wilson(err, len(S))} | {lab / len(S):.2f} {wilson(lab, len(S))} |")
    T = np.array(table)
    err_tab = np.array([[t[0], sum(t[1:])] for t in T])
    lab_tab = np.array([[t[0] + t[1], t[2] + t[3] + t[4]] for t in T])
    p_any = chi2_contingency(err_tab)[1]
    p_lab = chi2_contingency(lab_tab)[1]
    called = err_tab[:3].sum(0)
    _, p_f_any = fisher_exact([called, err_tab[3]])
    _, p_f_lab = fisher_exact([lab_tab[:3].sum(0), lab_tab[3]])
    fx = [r for r in rows if r["outcome"] == "fix"]
    mv = np.array([r["max_move_px"] for r in fx])
    L += ["", f"Fixes ({len(fx)}): largest endpoint move per pair median {np.median(mv):.1f} px, p75 {np.percentile(mv, 75):.1f}, "
          f"max {mv.max():.1f}; moved <= 2 px: {(mv <= 2).sum()}, 2-5 px: {((mv > 2) & (mv <= 5)).sum()}, > 5 px: {(mv > 5).sum()}; "
          f"half-size changed: {sum(r['max_half_change'] > 0 for r in fx)}. Per group, fixes moving > 2 px: " +
          ", ".join(f"{g} {sum(1 for r in fx if r['group'] == g and r['max_move_px'] > 2)}" for g in GROUPS)]
    L += ["", f"Pairs with a patch on the sky mask in the list: {sum(r['on_sky'] for r in rows)} "
          f"(outcomes: {dict(Counter(r['outcome'] for r in rows if r['on_sky']))})."]
    L += ["", f"Group differences (all listed): chi-square (4 groups) any error p = {p_any:.3f}, label error p = {p_lab:.3f}; Fisher exact "
          f"called groups (both + p4 only + step-material only) vs neither: any error p = {p_f_any:.3f}, label error p = {p_f_lab:.3f}.",
          "", "Verdict log vs final state (pairs where they disagree or no verdict was given):", ""]
    vmap = {"keep": "keep", "fixed": "fix", "delete": "delete", "relabel:b": "relabel_b", "relabel:i": "relabel_i", "relabel:m": "keep"}
    for r in rows:
        if not r["verdicts"] or vmap.get(r["last_verdict"]) != r["outcome"]:
            L.append(f"- t {r['t']} ({r['image'][-3:]}, {r['group']}): final {r['outcome']}; verdicts: {r['verdicts'] or 'none'}")
    (BLIND / "unblinded" / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
