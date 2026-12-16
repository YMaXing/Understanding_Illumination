#!/usr/bin/env python3
"""Pipeline study, cue reporting (DECISIONS 4744a0e, 902d667): per arm against arm d on the 60 train images, the
registered decision line (ΔS < 0 with the paired CI excluding 0, and not blocked against configuration 3), plus the
registered extras: α tercile scopes, the gated 17 for gated arms, and cue-against-control pairs. grade env:

    training/grade.sh tools/cue_report.py --stage cue60_gh --ref-d d_long --arms g_long h_long \
        [--gated g_long d_lvl_g_long] [--controls g_long=d_lvl_g_long h_long=d_lvl_h_long] [--run-dir RUN=DIR ...]

Reads eval/<stage>/rows.json and results.json (pipeline_eval); recomputes per-image vectors from rows with
pipeline_eval.paired (same resampling). Writes eval/<stage>/cue_report.{json,md}.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_eval as PE  # noqa: E402

IE = PP.REPO / "illumination_edge"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--ref-d", default="d_long")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--gated", nargs="*", default=[])
    ap.add_argument("--controls", nargs="*", default=[])
    ap.add_argument("--gated-stems", default=str(PP.root("scratch") / "gated17.txt"))
    a = ap.parse_args()
    ev = PE.SHARED / "eval" / a.stage
    rows = json.loads((ev / "rows.json").read_text())
    res = json.loads((ev / "results.json").read_text())
    stems = sorted(rows[a.ref_d])
    alpha = {s: v["alpha_map"] for s, v in json.loads((IE / "outputs" / "shadow_isd" / "shadow_isd.json").read_text()).items()}
    order = sorted(stems, key=lambda s: (alpha[s], s))
    k = len(order) // 3
    terc = {"alpha_tercile_1_low": order[:k], "alpha_tercile_2": order[k:2 * k], "alpha_tercile_3_high": order[2 * k:]}
    scopes = {"train60": stems, **terc}
    gated = sorted(Path(a.gated_stems).read_text().split())
    out = dict(stage=a.stage, ref_d=a.ref_d, tercile_alpha_edges=[alpha[order[k - 1]], alpha[order[2 * k - 1]]], arms={}, controls={})
    for r in a.arms:
        blk = {sc: PE.paired(rows, r, a.ref_d, im) for sc, im in scopes.items()}
        if r in a.gated:
            blk["gated17"] = PE.paired(rows, r, a.ref_d, gated)
        tr = res["scopes"]["train"]["runs"][r]
        ds = blk["train60"]["split"]
        out["arms"][r] = dict(vs_d=blk, blocked_by=tr.get("blocked_by", []), guard_flags=tr.get("guard_flags", []),
                              passes=bool(ds["value"] < 0 and ds["ci"][1] < 0 and not tr.get("blocked_by")))
    for pair in a.controls:
        x, y = pair.split("=")
        blk = {sc: PE.paired(rows, x, y, im) for sc, im in scopes.items()}
        if x in a.gated:
            blk["gated17"] = PE.paired(rows, x, y, gated)
        out["controls"][f"{x} - {y}"] = blk
    (ev / "cue_report.json").write_text(json.dumps(out, indent=1))
    f = lambda d: f"{d['value']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"
    L = [f"# Cue report ({a.stage}; against {a.ref_d}; DECISIONS 4744a0e, 902d667)", "",
         f"α tercile edges (alpha_map, train 60): {out['tercile_alpha_edges']}", "",
         "| arm | scope | ΔS vs d | ΔER_i | ΔER_m | Δlong-range | Δ mean E i |", "|---|---|---|---|---|---|---|"]
    for r, v in out["arms"].items():
        for sc, d in v["vs_d"].items():
            L.append(f"| {r} | {sc} | {f(d['split'])} | {f(d['ER_i'])} | {f(d['ER_m'])} | {f(d['long_range'])} | {f(d['meanE_i'])} |")
    L += ["", "| arm | decision (ΔS < 0, CI excluding 0, not blocked vs configuration 3) | blocked by | zero-margin flags |", "|---|---|---|---|"]
    for r, v in out["arms"].items():
        L.append(f"| {r} | {'passes' if v['passes'] else 'fails'} | {v['blocked_by']} | {v['guard_flags']} |")
    if out["controls"]:
        L += ["", "## Cue against control (information)", "", "| pair | scope | ΔS | ΔER_i | ΔER_m |", "|---|---|---|---|---|"]
        for p, v in out["controls"].items():
            for sc, d in v.items():
                L.append(f"| {p} | {sc} | {f(d['split'])} | {f(d['ER_i'])} | {f(d['ER_m'])} |")
    (ev / "cue_report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
