#!/usr/bin/env python3
"""Phase 4 attribution tables re-rendered with the void cells marked (Phase 4 review ruling 2). Nothing is recomputed:
the numbers are read from outputs/phase4/harness.json.

    edge_pipeline/run.sh tools/phase4_rerender.py

A form is void when it uses an arm that cannot exist (harness.arm_valid: a kept change lacks a prerequisite declared in
Resolver.change_requires; H35-SB: piece_drop requires release). Void cells are shown as "void" with the value struck out
in brackets for traceability. Writes outputs/phase4/attribution_rerendered.md.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import harness as HA  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

H = SRC.OUT / "phase4" / "harness.json"
OUT = SRC.OUT / "phase4" / "attribution_rerendered.md"
R, P = ("h35sb", "release"), ("h35sb", "piece_drop")
ARMS = {"all": {R, P}, "off": set(), "release": {R}, "piece_drop": {P}}
ROWS = {  # row name in harness.json: (label, arms used)
    "H35-SB leave-one-out (= alone)": ("H35-SB, leave-one-out (= alone; one resolver)", ("all", "off")),
    "release leave-one-out": ("release, leave-one-out (all − piece_drop only)", ("all", "piece_drop")),
    "release alone": ("release, alone (= H35-SB minus piece_drop; release only − off)", ("release", "off")),
    "piece_drop leave-one-out": ("piece_drop, leave-one-out (all − release only)", ("all", "release")),
    "piece_drop alone": ("piece_drop, alone (piece_drop only − off)", ("piece_drop", "off")),
    "interaction (both tags)": ("interaction (all − release only − piece_drop only + off)", ("all", "release", "piece_drop", "off")),
}


def fdci(d):
    return f"{d['value']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"


def main():
    S = json.loads(H.read_text())["summary"]
    valid_arm = {a: HA.arm_valid(k) for a, k in ARMS.items()}
    L = ["# Phase 4 attribution, re-rendered with void cells marked (no recomputation)", "",
         f"Source: `outputs/phase4/harness.json` (SHA-256 `{file_sha256(H)}`). Ruling 2 (2026-11-27): piece_drop requires "
         "release, so the arm \"piece_drop only\" cannot exist; every form using it is void. Arms: "
         + ", ".join(f"{a} {'valid' if v else 'impossible'}" for a, v in valid_arm.items()) + ".", ""]
    for basis, title in (("attribution_w", "final w (primary)"), ("attribution_ti", "T(R_i) (diagnostic; never for adoption)")):
        A = S[basis]
        L += [f"## Attribution on {title}", "", "Paired Δ, value [95% CI], |s(4)|-weighted, pass/fail; void cells keep the "
              "computed value in brackets for traceability only.", "",
              "| form | status | Δrecall | Δconf_long | D(0.25) | D(0.5) | cells changed: recall gain / loss; conf up / down |",
              "|---|---|---|---|---|---|---|"]
        for key, (label, used) in ROWS.items():
            ok = all(valid_arm[a] for a in used)
            s, ch = A[key]["stats"], A[key]["changed"]
            cells = [fdci(s["recall_pf"]["w"]), fdci(s["conf_long_pf"]["w"]), fdci(s["D_pf_0.25"]["w"]), fdci(s["D_pf_0.5"]["w"])]
            chs = "—" if ch is None else f"{ch['recall_pf']['gain']} / {ch['recall_pf']['loss']}; {ch['conf_long_pf']['up']} / {ch['conf_long_pf']['down']}"
            if not ok:
                cells = [f"void ({c})" for c in cells]
                chs = f"void ({chs})"
            L.append(f"| {label} | {'valid' if ok else 'VOID'} | " + " | ".join(cells) + f" | {chs} |")
        L.append("")
    OUT.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
