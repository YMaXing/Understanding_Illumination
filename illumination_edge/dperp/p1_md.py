#!/usr/bin/env python3
"""Render outputs/dperp/p1_results.json as the Phase 1 markdown section (aggregates only).

    illumination_edge/run.sh dperp/p1_md.py > outputs/dperp/p1_section.md
"""

import json

import dpcommon as P
from p1 import NAMES, STATS, ZU

R = json.loads((P.OUT / "p1_results.json").read_text())


def ci(x, d=3, sign=False):
    f = f"{{:+.{d}f}}" if sign else f"{{:.{d}f}}"
    return f"{f.format(x[0])} [{f.format(x[1])}, {f.format(x[2])}]"


def main_table(sc, stats, title):
    L = [f"**{title}** — {sc['n_pos']} m vs {sc['n_neg']} negatives on {sc['n_images']} images. "
         f"D(0.06) > 2 flags {sc['f0']:.3f} of the negatives and catches {ci(sc['catch_D06_at_2'])} of m.", "",
         "| statistic | AUC | ΔAUC vs D(0.06) | ΔAUC vs z | pAUC (FPR ≤ 0.2) | ΔpAUC vs D(0.06) | t* | m catch at t* | Δcatch vs D(0.06) > 2 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for k in stats:
        e = sc["stats"][k]
        L.append(f"| {NAMES[k]} | {ci(e['auc'])} | {ci(e['d_auc_vs_D06'], sign=True) if 'd_auc_vs_D06' in e else '—'} | "
                 f"{ci(e['d_auc_vs_z'], sign=True) if 'd_auc_vs_z' in e else '—'} | {ci(e['pauc'])} | "
                 f"{ci(e['d_pauc_vs_D06'], sign=True) if 'd_pauc_vs_D06' in e else '—'} | {e['tstar']:.4g} (FPR {e['fpr_at_tstar']:.3f}) | "
                 f"{ci(e['catch'])} | {ci(e['catch_minus_D06_at_2'], sign=True)} |")
    return L


def short_table(rows, stats):
    L = ["| scope | form | n m / neg | " + " | ".join(NAMES[k] for k in stats) + " |", "|---|---|---|" + "---|" * len(stats)]
    for nm, form, sc in rows:
        cells = []
        for k in stats:
            e = sc["stats"][k]
            cells.append(f"{e['auc'][0]:.3f} / {e['pauc'][0]:.3f} / {e['catch'][0]:.3f}")
        L.append(f"| {nm} | {form} | {sc['n_pos']} / {sc['n_neg']} | " + " | ".join(cells) + " |")
    return L


def main():
    c = R["common_set"]
    out = ["", "## Phase 1: pair-level discriminability", "",
           f"Common pair set: {c['pairs_used']} of {c['pairs_total']} pairs (dropped, by statistic: {c['dropped_by_statistic'] or 'none'}). "
           "Positives = m pairs (material), negatives = i ∪ b pairs (relaxation). All CIs are 95% image-bootstrap intervals (2000 draws, seed 0); "
           "t* is re-solved in every replicate. Weighted = |s(4)| weights.", ""]
    out += main_table(R["pooled_w"], STATS + ZU, "Pooled, |s(4)|-weighted (primary)") + [""]
    out += main_table(R["pooled_u"], STATS + ZU, "Pooled, unweighted") + [""]
    out += main_table(R["pooled_w_no037"], STATS + ZU, "Pooled, |s(4)|-weighted, without adke_neel_037 (sensitivity only)") + [""]
    out += main_table(R["pooled_u_no037"], STATS + ZU, "Pooled, unweighted, without adke_neel_037 (sensitivity only)") + [""]
    out += ["**Strata (descriptive).** Each cell = AUC / pAUC / m catch at t* (point estimates; CIs in `outputs/dperp/p1_results.json`). "
            "**Within the lightness-like and chromatic strata, contrasts of θ, S_A and S_C are partly circular** (the strata are "
            "defined by the export's ISD angle).", ""]
    rows = []
    for nm, d in R["strata"].items():
        rows += [(nm, "weighted", d["w"]), (nm, "unweighted", d["u"])]
    out += short_table(rows, STATS) + [""]
    rr = R["recall_risk_tertiles"]
    out += [f"**Recall risk: i/b pairs by |d∥| tertile** (cuts {rr['cuts'][0]:.3f}, {rr['cuts'][1]:.3f}; S_A threshold = pooled weighted t* "
            f"{rr['tstar_S_A']:.4f}). Shares are |s(4)|-weighted shares of i/b pairs flagged as material.", "",
            "| tertile | |d∥| range | n | S_A p50 / p90 | D(0.06) > 2 | D(0.03) > 2 | D(0) > 2 | S_A > t* |", "|---|---|---|---|---|---|---|---|"]
    for t in rr["rows"]:
        hi = f"{t['dpar_range'][1]:.3f}" if t["dpar_range"][1] is not None else "∞"
        out.append(f"| {t['tertile']} | {t['dpar_range'][0]:.3f}–{hi} | {t['n']} | {t['S_A_p50_p90'][0]:.3f} / {t['S_A_p50_p90'][1]:.3f} | "
                   f"{t['share_w_D06_gt2']:.3f} | {t['share_w_D03_gt2']:.3f} | {t['share_w_D0_gt2']:.3f} | {t['share_w_SA_gt_tstar']:.3f} |")
    f = R["floor"]
    out += ["", f"**d⊥ floor on flat segments** ({f['segments']} random segments on {f['images']} images, no raw-step pixel within 6 px): "
            f"d⊥ p50 / p90 / p99 = {f['dperp_p50_p90_p99'][0]:.4f} / {f['dperp_p50_p90_p99'][1]:.4f} / {f['dperp_p50_p90_p99'][2]:.4f} "
            f"(without adke_neel_037: {' / '.join(f'{x:.4f}' for x in f['no037_dperp_p50_p90_p99'])}); |d∥| p50 / p90 = "
            f"{f['abs_dpar_p50_p90'][0]:.4f} / {f['abs_dpar_p50_p90'][1]:.4f}; per-image median d⊥ {f['per_image_median_dperp_min_max'][0]:.4f}–"
            f"{f['per_image_median_dperp_min_max'][1]:.4f}; share of flat segments above the S_A t*: {f['share_above_tstar_S_A']:.3f}.", ""]
    a = R["adke_neel_037"]
    out += [f"**adke_neel_037.** Median ISD {', '.join(f'{x:.3f}' for x in a['isd_median'])} vs the other 45 images' pooled median "
            f"{', '.join(f'{x:.3f}' for x in a['pooled_isd_median_other45'])}: {a['angle_to_pooled_deg']:.1f}° apart (other images: median "
            f"{a['other_images_angle_to_pooled_deg_median_max'][0]:.1f}°, max {a['other_images_angle_to_pooled_deg_median_max'][1]:.1f}°). "
            f"Angle to neutral {a['angle_to_neutral_deg']:.1f}° (other images {a['other_images_angle_to_neutral_deg_range'][0]:.1f}–"
            f"{a['other_images_angle_to_neutral_deg_range'][1]:.1f}°). Pairs i / b / m = {a['n_i']} / {a['n_b']} / {a['n_m']}. "
            f"Working-default recall (|s(4)|-weighted): weight form {a['default_recall_weight_form_w']:.3f}, centre form "
            f"{a['default_recall_centre_w']:.3f}, continuous {a['default_relax_ib_continuous_w']:.3f}.", "",
            f"m pairs whose s(4) edge te lies > 2 px from the located material boundary (edge_pos): {R['m_te_vs_edgepos_gt2px']:.3f}.", ""]
    print("\n".join(out))


if __name__ == "__main__":
    main()
