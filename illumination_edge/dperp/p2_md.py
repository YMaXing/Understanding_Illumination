#!/usr/bin/env python3
"""Render outputs/dperp/p2_<arm>.json (Phase 2 arms vs the working default) as markdown (aggregates only).

    illumination_edge/run.sh dperp/p2_md.py a0 a003
"""
import json
import sys

import dpcommon as P

ci = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]"


def arm_md(arm, label):
    R = json.loads((P.OUT / f"p2_{arm}.json").read_text())
    L = [f"#### {label}", "", "| scope | form | recall default → arm | conf_long default → arm | Δrecall | Δconfusion | D(0.25) | D(0.5) | break-even λ | outcome |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for sc, nm in (("pooled", "pooled 46"), ("pooled_no037", "without adke_neel_037 (sensitivity)"), ("glossy", "glossy 21"), ("non_glossy", "non-glossy 25")):
        for form in ("pass/fail", "continuous"):
            e = R[sc][form]
            be = f"{e['break_even_lambda']:.2f}" if e["break_even_lambda"] is not None else "—"
            L.append(f"| {nm} | {form} | {e['recall_default']:.4f} → {e['recall_arm']:.4f} | {e['conf_default']:.4f} → {e['conf_arm']:.4f} | "
                     f"{ci(e['d_recall'])} | {ci(e['d_conf'])} | {ci(e['D(0.25)'])} | {ci(e['D(0.5)'])} | {be} | {e['outcome']} |")
    L += ["", "Δconfusion by m stratum (|s(4)|-weighted):", "", "| m stratum | scope | form | n | conf default → arm | Δconfusion |", "|---|---|---|---|---|---|"]
    for k, e in R["conf_by_m_stratum"].items():
        nm, st, form = k.split("|")
        L.append(f"| {st} | {'all 46' if nm == 'all' else 'without 037'} | {form} | {e['n']} | {e['conf_default']:.4f} → {e['conf_arm']:.4f} | {ci(e['d_conf'])} |")
    T = R["recall_by_dpar_tertile"]
    L += ["", f"Recall by |d∥| tertile of i/b pairs (cuts {T['cuts'][0]:.3f}, {T['cuts'][1]:.3f}):", "",
          "| tertile | scope | form | n | recall default → arm | Δrecall |", "|---|---|---|---|---|---|"]
    for k, e in T["rows"].items():
        nm, t, form = k.split("|")
        L.append(f"| {t} | {'all 46' if nm == 'all' else 'without 037'} | {form} | {e['n']} | {e['recall_default']:.4f} → {e['recall_arm']:.4f} | {ci(e['d_recall'])} |")
    per = R["per_image"]
    L += ["", "Per image (point estimates, pass/fail form; continuous in the JSON):", "",
          "| set | image | Δrecall | Δconfusion | D(0.25) |", "|---|---|---|---|---|"]
    for k, e in per.items():
        s, im = k.split("|")
        p = e["pass/fail"]
        L.append(f"| {s} | {im} | {p['d_recall']:+.3f} | {p['d_conf']:+.3f} | {p['D025']:+.3f} |")
    neg = sum(e["pass/fail"]["D025"] < 0 for e in per.values())
    L += ["", f"Images with negative pass/fail D(0.25): {neg} of {len(per)}.", ""]
    return L


LABELS = {"a0": "PRIMARY (pre-specified): α = 0 in both passes, existing thresholds, vs the working default",
          "a003": "SECONDARY (pre-specified): α = 0.03 in both passes, existing thresholds, vs the working default"}
print("\n".join(l for a in sys.argv[1:] for l in arm_md(a, LABELS.get(a, a))))
