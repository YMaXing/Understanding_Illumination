#!/usr/bin/env python3
"""Render edge_pipeline/outputs/phase2/gate.md from gate.json (no recomputation).

    edge_pipeline/run.sh tools/phase2_report.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

D = SRC.OUT / "phase2"


def main():
    g = json.loads((D / "gate.json").read_text())
    S = g["summary"]
    n = S["images"]
    f = lambda x, k=3: "-" if x is None else f"{x:.{k}f}"
    L = ["# Phase 2 gate: export_fields and adapters (the 42)", "",
         f"Source: `gate.json` (SHA-256 `{file_sha256(D / 'gate.json')}`), written by `tools/phase2_gate.py` (sampling declared "
         "in its docstring and committed before the run). Network-test rows refused on read: "
         f"{', '.join(g['refused_test_stems'])}.", "",
         "| check | result |", "|---|---|",
         f"| A export_fields: illum and material equal run_image bit for bit (per-image gate, npz SHA-256) | {S['A_export_gate_pass']} / {n} |",
         f"| B material: float16(float32) equals the float16 mirror at every pixel, 6 fields | {'pass' if S['pass']['B'] else 'FAIL'} |",
         f"| C control: abs(pair_s) recomputed from L_4 equals w4 | max diff {S['C_step_s4']['control_max_abs_pair_s_minus_w4']} |",
         f"| C step: per-pixel s(4) at the descriptor's te point equals w4 | **mismatch** (0 / {S['C_step_s4']['all']['n']} exact; below) |",
         f"| C step: per-pixel sigma-4 log-RGB delta at te equals the pairs.csv delta | **mismatch** (below); te equals pairs.csv te (max diff {S['C_step_dlogrgb4']['max_te_vs_pairs_csv']}) |",
         f"| D H35-SB: released OR dropped_short equals H29 & ~final | {S['D_h35']['released_or_dropped_equals']} / {n} |",
         f"| D H35-SB: released (rule) alone equals H29 & ~final | **{S['D_h35']['released_alone_equals']} / {n}** |",
         f"| E geometry: adapter w equals the stored full-resolution w exactly; attribution diagnostic-only | {S['E_geom']['w_equal']} / {n}; {S['E_geom']['attribution_diagnostic']} |",
         f"| F graph: node set equals raw OR H29 | {S['F_graph']['nodes_equal_union']} / {n} |",
         f"| F graph: p_illum / p_mat indicator maps equal raw / H29; p_refl = 0 | {S['F_graph']['p_illum_indicator']} / {S['F_graph']['p_mat_indicator']} / {S['F_graph']['p_refl_zero']} of {n} |",
         f"| F graph: step contour length >= 16 equals major_edges.long_only | {S['F_graph']['step_long_equals_long_only']} / {n} |",
         f"| F graph: content hash identical in two independent runs | {S['F_graph']['hash_identical_two_runs']} / {n} |", "",
         "## B. Material fields vs the float16 mirror (all 42 images)", "",
         "| field | max abs diff | pixels rounding differently | pixels |", "|---|---|---|---|"]
    for k, v in S["B_material"].items():
        L.append(f"| {k} | {v['max_abs_diff']:.6g} | {v['n_round_mismatch']} | {v['n_px']} |")
    L += ["", "The max abs diffs are float16 quantisation at large D: the spacing is 0.125 on [128, 256), so the half-spacing is 0.0625.", "",
          "## C. Step: per-pixel s(4) sampled at the descriptor's te point vs w4", "",
          "Split by |cos| between the A-B segment and the L_4 gradient at the point: the per-pixel s(4) differences along "
          "the gradient normal, the pair's along the segment.", "",
          "| pairs | n | median rel diff | p90 rel diff | max abs diff | share rel < 1% | share rel < 10% | |s(4)|-weighted share rel < 10% |",
          "|---|---|---|---|---|---|---|---|"]
    for nm, k in (("all", "all"), ("cos >= 0.95", "cos_ge_0_95"), ("cos < 0.95", "cos_lt_0_95")):
        b = S["C_step_s4"][k]
        L.append(f"| {nm} | {b['n']} | {f(b['median_rel'], 4)} | {f(b['p90_rel'])} | {f(b['max_abs'])} | {f(b['share_rel_lt_1pct'])} | "
                 f"{f(b['share_rel_lt_10pct'])} | {f(b['weighted_share_rel_lt_10pct'])} |")
    L += ["", "Sigma-4 log-RGB delta at the same point vs sign(s4) * (dR, dG, dB) from pairs.csv:", "",
          "| pairs | n | median max-component abs diff | max | share max component < 0.01 | median cos(angle) |", "|---|---|---|---|---|---|"]
    for nm, k in (("all", "all"), ("cos >= 0.95", "cos_ge_0_95"), ("cos < 0.95", "cos_lt_0_95")):
        b = S["C_step_dlogrgb4"][k]
        L.append(f"| {nm} | {b['n']} | {f(b['median_abs_component'], 4)} | {f(b['max_abs_component'])} | "
                 f"{f(b['share_max_component_lt_0_01'])} | {f(b['median_cos_angle'], 6)} |")
    d = S["D_h35"]
    L += ["", "## D. H35-SB removed material", "",
          f"H29 pixels removed by H35-SB (H29 & ~final): {d['n_gone']}. Released by the rule: {d['n_released']}. "
          f"Removed by the < 10 px piece drop after release (dropped_short): {d['n_dropped_short']} "
          f"({100 * d['n_dropped_short'] / max(d['n_gone'], 1):.1f}%). The two sets are disjoint in {d['disjoint']} / {n} images. "
          f"Their union equals H29 & ~final in {d['released_or_dropped_equals']} / {n} images; the rule set alone does in "
          f"{d['released_alone_equals']} / {n}.",
          "", "## F. Graph totals", "",
          f"Nodes {S['F_graph']['n_nodes']}: step {S['F_graph']['n_step']}, H29 material {S['F_graph']['n_mat']}, both {S['F_graph']['n_both']}."]
    (D / "gate.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
