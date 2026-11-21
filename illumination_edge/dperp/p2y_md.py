#!/usr/bin/env python3
"""Render the Phase 2 follow-up (p2y_vm.json, p2y_catch.json, p2y_lam.json) as markdown (aggregates only).

    illumination_edge/run.sh dperp/p2y_md.py > outputs/dperp/p2y_section.md
"""
import json

import dpcommon as P

C = json.loads((P.OUT / "p2y_catch.json").read_text())
LM = json.loads((P.OUT / "p2y_lam.json").read_text())
VM = json.loads((P.OUT / "p2y_vm.json").read_text())
G = json.loads((P.OUT / "p2_grids.json").read_text())
RATES = ["1%", "2%", "5%", "10%", "15%", "20%", "30%", "43%"]
TH = C["_thresholds"]


def lab(arm):
    if arm == "sa_rep_vm":
        return "S_A REPLACE, max-volume t = 0.002 (post hoc sensitivity, not adoption-eligible)"
    fam, j = arm.rsplit("_", 1)
    name = {"sa_or": "S_A OR", "sa_rep": "S_A REPLACE", "th_rep": "θ REPLACE", "th_or": "θ OR", "dre": "re-tuned D(0.06)"}[fam]
    return f"{name} {RATES[int(j)]}"


def c(x, d=4, s=False):
    if x[1] is None:
        return f"{x[0]:+.{d}f}" if s else f"{x[0]:.{d}f}"
    f = f"{{:+.{d}f}}" if s else f"{{:.{d}f}}"
    return f"{f.format(x[0])} [{f.format(x[1])}, {f.format(x[2])}]"


def catch_md(form):
    arms = [a for a in C if not a.startswith("_")]
    L = [f"**{form}: material side (m pairs).** Caught = relaxed under the default, not under the arm; lost = the reverse. "
         "Shares are of the stratum's |s(4)| weight; Δconfusion = lost − caught.", "",
         "| arm | t | lightness-like: caught n / share | lost n / share | Δconf | chromatic: caught n / share | lost n / share | Δconf |",
         "|---|---|---|---|---|---|---|---|"]
    for a in arms:
        e = C[a][form]
        Lm, Cm = e["m_lightness"], e["m_chromatic"]
        L.append(f"| {lab(a)} | {TH[a]:.4g} | {Lm['n_caught']} / {c(Lm['caught_share'])} | {Lm['n_lost']} / {c(Lm['lost_share'])} | {c(Lm['d_conf'], s=True)} | "
                 f"{Cm['n_caught']} / {c(Cm['caught_share'])} | {Cm['n_lost']} / {c(Cm['lost_share'])} | {c(Cm['d_conf'], s=True)} |")
    L += ["", f"**{form}: price (i/b pairs).** Un-relaxed = relaxed under the default, not under the arm; newly relaxed = the reverse; "
          "Δrecall = newly relaxed − un-relaxed (shares of the scope's |s(4)| weight).", "",
          "| arm | all i/b: un-relaxed n / share | newly relaxed n / share | Δrecall | T1 Δrecall | T2 Δrecall | T3 Δrecall | glossy Δrecall | non-glossy Δrecall |",
          "|---|---|---|---|---|---|---|---|---|"]
    for a in arms:
        e = C[a][form]
        ib = e["ib_all"]
        L.append(f"| {lab(a)} | {ib['n_unrelaxed']} / {c(ib['unrelaxed_share'])} | {ib['n_newly_relaxed']} / {c(ib['newly_relaxed_share'])} | "
                 f"{c(ib['d_recall'], s=True)} | {c(e['ib_T1']['d_recall'], s=True)} | {c(e['ib_T2']['d_recall'], s=True)} | {c(e['ib_T3']['d_recall'], s=True)} | "
                 f"{c(e['ib_glossy']['d_recall'], s=True)} | {c(e['ib_non_glossy']['d_recall'], s=True)} |")
    L += ["", f"**{form}: exchange rate per stratum** = Δconfusion_stratum / Δrecall (both as shares; percentile CI of the ratio — "
          "unbounded when Δrecall's CI spans 0).", "", "| arm | lightness-like | chromatic |", "|---|---|---|"]
    for a in arms:
        e = C[a][form]
        L.append(f"| {lab(a)} | {c(e['exchange_lightness'], 2, True)} | {c(e['exchange_chromatic'], 2, True)} |")
    return L + [""]


def lam_md():
    idx = {l: i for i, l in enumerate(LM["lams"])}
    pts = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
    L = [f"Total |s(4)| weights over the 46: **W_ib = {LM['W_ib']:.1f}** ({LM['n_ib']} i/b pairs), **W_m = {LM['W_m']:.1f}** ({LM['n_m']} m pairs). "
         f"Δrecall and Δconfusion are shares of these totals, so a per-boundary cost ratio κ (one unit of |s(4)|-weighted m confusion "
         f"costs κ units of i/b relaxation) corresponds to λ = κ · W_m / W_ib = κ × {LM['W_m'] / LM['W_ib']:.4f}. "
         "λ = 0.25 stays the recorded primary; no arm is re-decided here.", "",
         "Break-even λ = Δrecall / Δconfusion. Direction: if both deltas are negative (the arm buys confusion reduction with recall), "
         "D(λ) > 0 for λ above it; if both are positive (the arm buys recall with confusion), D(λ) > 0 for λ below it. "
         "'same-sign' = share of bootstrap replicates in which the two deltas share a sign (the ratio's CI is only meaningful when it is near 1).", ""]
    for form in ("pass/fail", "continuous"):
        L += [f"**{form}**", "", "| arm | Δrecall | Δconfusion | break-even λ | D > 0 when | same-sign | " +
              " | ".join(f"D({p:g})" for p in pts) + " |", "|---|---|---|---|---|---|" + "---|" * len(pts)]
        for a, e in LM["arms"].items():
            x = e[form]
            dr, dc = x["d_recall"][0], x["d_conf"][0]
            dirn = "λ > BE" if dr < 0 and dc < 0 else "λ < BE" if dr > 0 and dc > 0 else "always" if dr >= 0 and dc <= 0 and (dr > 0 or dc < 0) else "never" if dr <= 0 and dc >= 0 and (dr < 0 or dc > 0) else "—"
            be = c(x["break_even"], 2) if x["break_even"][0] == x["break_even"][0] else "—"
            nm = {"a0": "incumbent allowance ablation α = 0", "a003": "incumbent allowance ablation α = 0.03"}.get(a) or lab(a)
            Ds = " | ".join(f"{x['D'][idx[p]]:+.4f} [{x['D_lo'][idx[p]]:+.4f}, {x['D_hi'][idx[p]]:+.4f}]" for p in pts)
            L.append(f"| {nm} | {c(x['d_recall'], s=True)} | {c(x['d_conf'], s=True)} | {be} | {dirn} | {x['same_sign_share']:.2f} | {Ds} |")
        L.append("")
    return L


def main():
    L = ["#### Volume-matched REPLACE point", "",
         f"- S_A REPLACE base material over the 46 at the smallest grid value t = {VM['grid_min_t']}: **{VM['volume_at_grid_min']:,} px**, "
         f"against H29's {VM['h29_px']:,} (at the 43% grid point t = 0.089: {VM['volume_at_t_0089']:,}). **H29's volume is not reachable** with "
         "the specified channel (fine S_A > t confirmed by coarse S_A > t).",
         "- The cap is the coarse confirmation: without it, fine S_A ridge pixels > t in pieces ≥ 10 px total "
         + ", ".join(f"{v:,} at {k}" for k, v in VM["ungated_fine_ridge_minlen_px"].items()) + ". H29 escapes the same gate through its D ≥ 8 skip.",
         f"- In its place the **maximum-volume point** t = {VM['t_vm']} (base {VM['realised_base_px']:,} px, illumination {VM['realised_illum_px']:,} px) is "
         "reported below: post hoc sensitivity, not adoption-eligible.", "",
         "#### Catch-and-price vs the working default (S_A OR and REPLACE at every grid point, plus the max-volume point)", "",
         "OR check: newly lost m pairs should be ≈ 0 (OR only adds material; H35-SB runs on the union, so small non-monotone effects are possible).", ""]
    L += catch_md("pass/fail") + catch_md("continuous")
    L += ["#### λ-free reporting (every Phase 2 arm)", ""] + lam_md()
    L += ["![D(λ) vs λ](../outputs/dperp/fig/d_lambda.png)", "",
          "*Figure: pass/fail D(λ) vs λ ∈ [0, 2] for every Phase 2 arm, one panel per arm (rows = families), pointwise 95% image-bootstrap "
          "bands; dashed line λ = 0.25 (`outputs/dperp/fig/d_lambda.png`; untracked, regenerate with `dperp/plots.py dlam`).*", ""]
    print("\n".join(L))


if __name__ == "__main__":
    main()
