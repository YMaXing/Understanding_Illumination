#!/usr/bin/env python3
"""Render outputs/dperp/p1b_results.json (Phase 1 addendum) as markdown (aggregates only)."""
import json
import dpcommon as P
from p1 import NAMES

NAMES = dict(NAMES, D06_seg="D(0.06), segment max", S_A_seg="S_A_seg = max d⊥ along the segment")
R = json.loads((P.OUT / "p1b_results.json").read_text())
ci = lambda x, s=False: (f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]" if s else f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]")
ORDER = ["D06", "D06_seg", "D06_x", "S_A", "S_A_seg", "theta", "D03", "D0", "z"]


def auc_table(sc):
    L = ["| statistic | AUC | ΔAUC vs D(0.06) zone max | ΔAUC vs D(0.06) segment max | pAUC | ΔpAUC vs zone max | ΔpAUC vs segment max |",
         "|---|---|---|---|---|---|---|"]
    for k in ORDER:
        e = sc["auc"][k]
        g = lambda key: ci(e[key], True) if key in e else "—"
        L.append(f"| {NAMES[k]} | {ci(e['auc'])} | {g('d_auc_vs_D06')} | {g('d_auc_vs_D06_seg')} | {ci(e['pauc'])} | {g('d_pauc_vs_D06')} | {g('d_pauc_vs_D06_seg')} |")
    return L


def pw_table(sc):
    ks = ["D06", "S_A", "S_A_seg", "theta", "D06_seg"]
    L = ["| i/b flag rate | " + " | ".join(f"{NAMES[k]}: m catch" + ("" if k == "D06" else " (Δ vs D(0.06))") for k in ks) + " |",
         "|---|" + "---|" * len(ks)]
    for f, d in sc["pointwise"].items():
        cells = []
        for k in ks:
            e = d[k]
            s = f"{e['catch'][0]:.3f} [{e['catch'][1]:.3f}, {e['catch'][2]:.3f}] (t {e['tstar']:.4g}, FPR {e['fpr_at']:.3f})"
            if k != "D06":
                s += f"; Δ {ci(e['d_vs_D06'], True)}"
            cells.append(s)
        L.append(f"| {float(f):.0%} | " + " | ".join(cells) + " |")
    return L


out = []
for nm, d in R.items():
    for form, key in (("|s(4)|-weighted", "w"), ("unweighted", "u")):
        sc = d[key]
        out += [f"#### {nm}, {form} — {sc['n_pos']} m vs {sc['n_neg']} i/b on {sc['n_images']} images", ""]
        out += auc_table(sc) + ["", "Pointwise m catch at matched i/b flag rates (95% image-bootstrap CIs; threshold re-solved per replicate):", ""]
        out += pw_table(sc) + [""]
roc = R["pooled"]["w"]["roc"]
out += ["#### ROC crossings (pooled, |s(4)|-weighted; FPR grid 0.005; point-estimate curves)", ""]
for k in ("S_A", "S_A_seg", "theta"):
    e = roc[f"{k}_minus_D06"]
    def rng(xs):
        if not xs:
            return "none"
        iv, s = [], xs[0]
        for a_, b_ in zip(xs, xs[1:] + [None]):
            if b_ is None or b_ - a_ > 0.0051:
                iv.append(f"{s:.3f}–{a_:.3f}" if a_ > s else f"{s:.3f}")
                s = b_
        return ", ".join(iv) + f" ({len(xs)} of 201 grid points)"
    out.append(f"- **{NAMES[k]} − D(0.06):** crossings at FPR {', '.join(f'{x:.3f}' for x in e['crossings_fpr']) or 'none'}; "
               f"difference range {e['min_diff']:+.3f} to {e['max_diff']:+.3f}; pointwise band entirely above 0 at FPR {rng(e['fpr_where_band_above_0'])}; "
               f"entirely below 0 at FPR {rng(e['fpr_where_band_below_0'])}.")
print("\n".join(out))
