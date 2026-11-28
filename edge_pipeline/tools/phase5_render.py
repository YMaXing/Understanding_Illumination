#!/usr/bin/env python3
"""Render outputs/sizing/sizing.json (tools/phase5_sizing.py) as outputs/sizing/partH.md and outputs/sizing/phase5.md.
Presentation only: nothing is computed here except formatting. Both pages are labelled "diagnostic, sizing only".

    edge_pipeline/run.sh tools/phase5_render.py
"""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import sources as SRC  # noqa: E402

OUT = SRC.OUT / "sizing"
SETS = ("the 42", "the 38")


def f(d, k="w", sign=False):
    if not isinstance(d, dict) or k not in d:
        return "—"
    x = d[k]
    v, c = x["value"], x.get("ci95")
    fmt = "{:+.4f}" if sign else "{:.4f}"
    if v != v:
        return "n/a"
    if not c or c[0] != c[0]:
        return fmt.format(v)
    return f"{fmt.format(v)} [{fmt.format(c[0])}, {fmt.format(c[1])}]"


def fwu(d, sign=False):
    return f"{f(d, 'w', sign)} / {d['u']['value']:{'+' if sign else ''}.4f}" if isinstance(d, dict) and "u" in d else f(d, "w", sign)


def header(title, sha):
    return [f"# {title}", "", "**Diagnostic, sizing only.** No adoption decision; no threshold tuned on labels. Train + val only; the 42 and",
            "the 38 separately. Weighted by |s(4)| (95% image-bootstrap CI), unweighted after the slash. Source: "
            f"`outputs/sizing/sizing.json` (SHA-256 `{sha}`). Definitions: `edge_pipeline/docs/METRICS.md` (Phase 5).", ""]


def partH(S, sha):
    L = header("partH: sizing diagnostic (Phase 5)", sha)
    for nm in SETS:
        P = S[nm]["partH"]
        a = P["a_b_subtracted"]
        L += [f"## {nm}", "", "### (a) b pairs subtracted by step − material (relaxed under raw step, not under T(R_i))", "",
              "| b pairs | share subtracted |", "|---|---|"]
        for k, lab in (("all", "all b"), ("raw_relaxed", "b relaxed by raw step"), ("geometry_relaxes", "geometry relaxes (some zone px T_g < 0.5)"),
                       ("geometry_does_not", "geometry does not (T_g ≥ 0.5 over the zone)"), ("class_lightness", "lightness-like"),
                       ("class_chromatic", "chromatic"), ("class_nan", "unclassified")):
            L.append(f"| {lab} (n {a[k]['u']['n']}) | {fwu(a[k])} |")
        b = P["b_i_m_geometry_only"]
        L += ["", "### (b) relaxed only through geometry (combined w)", "", "| pairs | share relaxed (wrel) | share counted long (wrel_long) |", "|---|---|---|"]
        for k, lab in (("all", "m, all"), ("class_lightness", "m, lightness-like"), ("class_chromatic", "m, chromatic"), ("class_nan", "m, unclassified")):
            L.append(f"| {lab} | {fwu(b['wrel'][k])} | {fwu(b['wrel_long'][k])} |")
        L.append(f"| i | {fwu(P['b_ii_i_geometry_only'])} | |")
        L.append(f"| b | {fwu(P['b_ii_b_geometry_only'])} | |")
        g = P["b_iii_gated"]
        base = S[nm]["baseline"]
        L += ["", "(iii) Gated sizing simulation (geometry kept only on T_g < 0.5 components holding a post-subtraction relaxed node; "
              "a proxy for build step 6, not its design):", "",
              "| form | w (baseline) | w_gate | paired Δ |", "|---|---|---|---|",
              f"| recall p/f | {fwu(base['recall_pf'])} | {fwu(g['recall_pf'])} | {fwu(g['d_recall_pf'], True)} |",
              f"| confusion_long p/f | {fwu(base['conf_long_pf'])} | {fwu(g['conf_long_pf'])} | {fwu(g['d_conf_long_pf'], True)} |",
              f"| recall continuous | {fwu(base['recall_cont'])} | {fwu(g['recall_cont'])} | |",
              f"| confusion_long continuous | {fwu(base['conf_long_cont'])} | {fwu(g['conf_long_cont'])} | |", ""]
        c = P["c_glossy"]
        L += ["### (c) glossy", ""]
        if isinstance(c, str):
            L.append(c)
        else:
            L += [f"- The {c['glossy_images']} glossy images hold {c['glossy_pair_weight_share']:.3f} of the 42's pair weight; their share of the "
                  f"confusion_long numerator is {c['conf_long_share_glossy_ti']:.3f} on T(R_i) and {c['conf_long_share_glossy_comb']:.3f} on combined w; "
                  f"of the recall failures {c['recall_failure_share_glossy_ti']:.3f} on T(R_i) and {c['recall_failure_share_glossy_comb']:.3f} on combined w.",
                  f"- Bare metal or glass on a side (glossy strata ∪ precision-review metal_glass = yes): {c['metal_glass']['marked_total']} marked, "
                  f"{c['metal_glass']['matched_v11_pairs']} matched to v1.1 pairs ({c['metal_glass']['by_source']}; by type {c['metal_glass']['by_type']}). "
                  f"Their share of the combined confusion_long numerator {c['metal_glass']['conf_long_share']:.3f}, of recall failures "
                  f"{c['metal_glass']['recall_failure_share']:.3f}; their m confusion_long rate {c['metal_glass']['m_conf_long_rate']:.3f}."]
        L.append("")
    L.append("The continuation override is not re-tested here (merged prompt).")
    return "\n".join(L) + "\n"


def phase5(S, sha):
    L = header("Phase 5: sizing (decides the order of build steps 5–8)", sha)
    L += [f"Baseline reproduction (combined, = Phase 4b): {S['baseline_check']}. θ check vs dperp/pairs.csv on the 42: {S['theta_check_42']}.", ""]
    for nm in SETS:
        X = S[nm]
        L += [f"## {nm}", "", "### Source decomposition (illumination only / geometry only / both)", "",
              "| quantity | total | illumination only | geometry only | both |", "|---|---|---|---|---|"]
        for k, lab in (("recall", "recall p/f"), ("conf_long", "confusion_long p/f (merged band)"), ("conf_long_contour_diag", "confusion_long p/f (contour diagnostic)")):
            d = X["source_decomposition"][k]
            L.append(f"| {lab} | {fwu(d['total'])} | {fwu(d['illum'])} | {fwu(d['geom'])} | {fwu(d['both'])} |")
        L += ["", "### Gate sizing: pairs geometry alone relaxes, by the evidence a gate has", "",
              "| pairs (share of the type) | total | evidence: relaxed node | raw step only | none | b-adjudicated | local (3 px): relaxed / raw / none |",
              "|---|---|---|---|---|---|---|"]
        for k, lab in (("m_wrel", "m, relaxed"), ("m_wrel_long", "m, counted long"), ("i_wrel", "i, relaxed"), ("b_wrel", "b, relaxed")):
            d = X["gate_sizing"][k]
            e, lo = d["ev_comp"], d["ev_local"]
            L.append(f"| {lab} | {fwu(d['total'])} | {fwu(e['relaxed_node'])} | {fwu(e['raw_step'])} | {fwu(e['none'])} | {fwu(e['b_adjudicated'])} | "
                     f"{lo['relaxed_node']['w']['value']:.4f} / {lo['raw_step']['w']['value']:.4f} / {lo['none']['w']['value']:.4f} |")
        L += ["", "Channel attribution of those pairs (network resolution; diagnostic; weighted share of the type):", "",
              "| pairs | occlusion | fold | Laplacian | mixed | none at net res |", "|---|---|---|---|---|---|"]
        for k, lab in (("m_wrel", "m, relaxed"), ("i_wrel", "i, relaxed"), ("b_wrel", "b, relaxed")):
            c = X["gate_sizing"][k]["channel"]
            L.append(f"| {lab} | " + " | ".join(f"{c[x]['w']['value']:.4f}" for x in ("occlusion", "fold", "laplacian", "mixed", "none_at_net")) + " |")
        U = X["unresolved"]
        L += ["", "### Unresolved nodes by the annotated pair type crossing them (within 1 px of the A–B segment)", "",
              "| scope | unresolved nodes | share of step nodes | crossed by i | by b | by m | by any | by none |", "|---|---|---|---|---|---|---|---|"]
        for k, lab in (("all", "all"), ("without_037", "without adke_neel_037"), ("adke_neel_037", "adke_neel_037")):
            u = U.get(k)
            if not u:
                continue
            L.append(f"| {lab} | {u['n']} | {u['n'] / max(u['step_nodes'], 1):.3f} | {u['crossed_i']} | {u['crossed_b']} | {u['crossed_m']} | {u['crossed_any']} | {u['crossed_none']} |")
        L.append("")
        L.append("Pairs whose edge zone (dilated 3 px) holds an unresolved node: " + "; ".join(f"{t} {fwu(U['pairs_crossing'][t])}" for t in ("i", "b", "m")) + ".")
        L += ["", "### Attribution (valid forms only; paired Δ)", "", "| form | basis | Δrecall p/f | Δconfusion_long p/f | D(0.25) | D(0.5) |", "|---|---|---|---|---|---|"]
        for basis, lab in (("w", "final w"), ("ti", "T(R_i)")):
            for k, v in X["attribution"][basis].items():
                L.append(f"| {k} | {lab} | {fwu(v['recall'], True)} | {fwu(v['conf_long'], True)} | {v['D_0.25']['w']['value']:+.4f} | {v['D_0.5']['w']['value']:+.4f} |")
        I = X["i_split_causes"]
        L += ["", "### i-split causes (regions v1)", "", "| | i-split rate | (a) keep_split on the i edge | (b) nearby material edge | (c) appearance veto | (d) no merge path |",
              "|---|---|---|---|---|---|", f"| {nm} | {fwu(I['total'])} | {fwu(I['a'])} | {fwu(I['b'])} | {fwu(I['c'])} | {fwu(I['d'])} |"]
        R = X["region"]
        Ls = X["lightness_share"]
        L += ["", f"Regions v1 here: false merge {fwu(R['false_merge'])}; m {fwu(R['false_merge_m'])}; b {fwu(R['false_merge_b'])}; i split {fwu(R['i_split'])}.",
              "", "### Lightness-like share (Study 1 class)", "",
              f"- of m false merges: {fwu(Ls['fm_m'])}; of b false merges: {fwu(Ls['fm_b'])}; of the combined confusion_long numerator (m): {fwu(Ls['conf_long_m'])}.",
              f"- classes: {Ls['classes']}."]
        T = X["theta"]
        L += ["", "### θ sizing (θ-based p_mat resolver; no operating point)", "",
              f"Target set T (lightness-like m and b, falsely merged or relaxed): {T['n_T']} pairs. i-pair θ quantiles (rad): "
              + ", ".join(f"q{q} {v:.4f}" for q, v in T["i_quantiles_rad"].items()) + ".", "",
              "| quantity | weighted | unweighted |", "|---|---|---|"]
        for k, v in T["reach"].items():
            L.append(f"| reach: share of T with θ > i {k} | {f(v)} | {v['u']['value']:.4f} |")
        for k, lab in (("auc_T_vs_i", "AUC T vs i"), ("auc_lightness_m_vs_i", "AUC lightness-like m vs i"), ("auc_chromatic_m_vs_i", "AUC chromatic m vs i")):
            v = T[k]
            L.append(f"| {lab} | {f(v)} | {f(v, 'u')} |")
        L.append("")
    # ranking table
    L += ["## Candidate ceilings (the ranking inputs)", "",
          "Weighted, 95% CI; the 42 / the 38. Recall = the i + b weight the candidate can turn from not relaxed to relaxed; confusion = the m weight "
          "it can remove from confusion_long (risk: m weight it could add); region = false merges / i splits it can address. Ceilings, not "
          "predicted gains.", ""]
    rows = []
    def both(get):
        return " / ".join(get(S[nm]["candidates"]) for nm in SETS)
    C42 = S["the 42"]["candidates"]
    rows.append(("Step 5: b-edge policy",
                 both(lambda c: f(c["step5_b_edge_policy"]["weight"]["final_w"]["recall"])),
                 both(lambda c: f(c["step5_b_edge_policy"]["weight"]["illum_term"]["recall"])), "—",
                 both(lambda c: f(c["step5_b_edge_policy"]["region"]["false_merge"])), "—"))
    rows.append(("Step 6: gate + depth-edge region option",
                 "cost " + both(lambda c: f(c["step6_gate_depth_option"]["weight"]["final_w"]["recall_cost"])), "n/a (geometry term only)",
                 both(lambda c: f(c["step6_gate_depth_option"]["weight"]["final_w"]["conf_long"])) + "; simulation Δconf "
                 + both(lambda c: f(c["step6_gate_depth_option"]["weight"]["simulation"]["d_conf_long_pf"], sign=True)) + ", Δrecall "
                 + both(lambda c: f(c["step6_gate_depth_option"]["weight"]["simulation"]["d_recall_pf"], sign=True)),
                 both(lambda c: f(c["step6_gate_depth_option"]["region"]["false_merge"])),
                 "cost " + both(lambda c: f(c["step6_gate_depth_option"]["region"]["i_split_cost"]))))
    rows.append(("Step 7: continuation override (upper bound: unresolved nodes)",
                 both(lambda c: f(c["step7_continuation_override"]["weight"]["final_w"]["recall"])),
                 both(lambda c: f(c["step7_continuation_override"]["weight"]["illum_term"]["recall"])),
                 "risk " + both(lambda c: f(c["step7_continuation_override"]["weight"]["final_w"]["conf_risk"])), "—", "—"))
    rows.append(("Step 8: linking, pass-2, global anchor", "as step 7 (overlap)", "as step 7", "as step 7",
                 "lightness-like m " + both(lambda c: f(c["step8_linking_pass2_anchor"]["region"]["false_merge_lightness_m"])),
                 both(lambda c: f(c["step8_linking_pass2_anchor"]["region"]["i_split"]))))
    for q in ("q0.95", "bound_all_T"):
        rows.append((f"θ-based p_mat resolver ({'θ > i q0.95' if q == 'q0.95' else 'bound: all lightness-like'})",
                     ("cost " + both(lambda c: f(c["theta_p_mat_resolver"][q]["recall_cost"]["final_w"]))) if q == "q0.95" else "—", "—",
                     both(lambda c: f(c["theta_p_mat_resolver"][q]["weight"]["final_w"]["conf_long"])) + " (T(R_i): "
                     + both(lambda c: f(c["theta_p_mat_resolver"][q]["weight"]["illum_term"]["conf_long"])) + ")",
                     both(lambda c: f(c["theta_p_mat_resolver"][q]["region"]["false_merge"])), "—"))
    rows.append(("working_default − piece_drop (measured: −LOO)",
                 "LOO " + both(lambda c: f(c["working_default_minus_piece_drop"]["weight"]["final_w"]["recall"], sign=True)),
                 "LOO " + both(lambda c: f(c["working_default_minus_piece_drop"]["weight"]["illum_term"]["recall"], sign=True)),
                 "LOO " + both(lambda c: f(c["working_default_minus_piece_drop"]["weight"]["final_w"]["conf_long"], sign=True)),
                 "Δ " + both(lambda c: f(c["working_default_minus_piece_drop"]["region"]["d_false_merge"], sign=True)),
                 "Δ " + both(lambda c: f(c["working_default_minus_piece_drop"]["region"]["d_i_split"], sign=True))))
    L += ["| candidate | recall ceiling, final w | recall ceiling, T(R_i) | confusion_long ceiling (final w) | false merges addressable | i splits addressable |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        L.append("| " + " | ".join(r) + " |")
    L += ["", "Step 7's T(R_i) confusion risk and the θ table at q 0.90 / 0.99 are in sizing.json."]
    return "\n".join(L) + "\n"


def main():
    txt = (OUT / "sizing.json").read_text()
    sha = hashlib.sha256(txt.encode()).hexdigest()
    S = json.loads(txt)["summary"]
    (OUT / "partH.md").write_text(partH(S, sha))
    (OUT / "phase5.md").write_text(phase5(S, sha))
    print("rendered partH.md and phase5.md")


if __name__ == "__main__":
    main()
