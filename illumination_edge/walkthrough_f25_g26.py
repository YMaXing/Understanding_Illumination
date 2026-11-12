#!/usr/bin/env python3
"""F25 (coincident-edge accounting) and G26 (relabelling-policy proposal): dev v2 only (held-out protected).

    illumination_edge/run.sh walkthrough_f25_g26.py      # -> walkthrough/step3/F25.md, walkthrough/step3/G26.md

F25: for every b pair (a material boundary with an illumination edge on it), the share whose raw step detection is
removed by material subtraction, and of those the share covered by geometry (geom_v1_1 w < 0.5 in the edge zone;
also with the Laplacian restricted, min(depth, fold)). Counts and |s(4)|-weighted shares, for frozen step - material,
candidate 1 and C1 + H35 (cells from walkthrough_gate.py / walkthrough_h35.py), centre rule and weight form.
G26: the proposal is in walkthrough/step3/G26.reading.md; this script adds the evidence: the dev pairs it would
touch, and the sensitivity of candidate 1 vs frozen D(lambda) (both forms) to each option. Nothing is relabelled.
"""

import argparse
import copy
import json

import numpy as np

import walkthrough as W
import walkthrough_gate as G
import walkthrough_h35 as H

OUT = W.DOC / "step3"


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    D = json.loads((W.OUT / "desc_dev.json").read_text())["recs"]
    gates = json.loads((W.OUT / "gates_dev.json").read_text())["cells"]
    cells = {k: gates[k] for k in (G.FZ, G.C1)}
    hp = W.OUT / "h35_dev.json"
    if hp.exists():
        cells["C1 + H35"] = json.loads(hp.read_text())["cells"]["H35 (all constraints)"]
    cb = {k: {e["t"]: e for e in v} for k, v in cells.items()}
    # ---------------- F25
    L = ["# F25: coincident-edge (b pair) accounting (dev v2; held-out deferred)", "",
         "b pair: a material boundary with an illumination edge on it. Raw hit = a raw step pixel within 1 px of the A-B "
         "segment (`hit_raw`). Removed = raw hit and no hit after subtraction. Covered = geom_v1_1 w < 0.5 in the edge zone. "
         "Weight form: relaxed = w_illum < 0.5 in the edge zone. Shares are |s(4)|-weighted, counts in brackets.", ""]
    for lab_, X in (("dev (10)", D), ("dev without 084", [r for r in D if r["image"] != "taiwei_cui_084"])):
        B = [r for r in X if r["type"] == "b"]
        ws = lambda Y: sum(r["w4"] for r in Y)
        sh = lambda Y, Z: f"{ws(Y) / max(ws(Z), 1e-12):.2f} ({len(Y)} / {len(Z)})"
        raw = [r for r in B if r["hit_raw"]]
        L += [f"## {lab_}: {len(B)} b pairs, raw step hits {sh(raw, B)}", "",
              "| detector | removed by subtraction (of raw hits) | removed and geometry-covered (of removed) | removed, covered if Laplacian restricted | b recall: centre / weight-relaxed | b pairs neither hit nor relaxed nor covered |",
              "|---|---|---|---|---|---|"]
        for k in cells:
            rem = [r for r in raw if not cb[k][r["t"]]["hit"]]
            cov = [r for r in rem if r["geom_zone"]]
            covn = [r for r in rem if r["geom_zone_nolap"]]
            open_ = [r for r in B if not cb[k][r["t"]]["hit"] and not cb[k][r["t"]]["wrelax"] and not r["geom_zone"]]
            L.append(f"| {k} | {sh(rem, raw)} | {sh(cov, rem) if rem else '-'} | {sh(covn, rem) if rem else '-'} | "
                     f"{ws([r for r in B if cb[k][r['t']]['hit']]) / max(ws(B), 1e-12):.2f} / {ws([r for r in B if cb[k][r['t']]['wrelax']]) / max(ws(B), 1e-12):.2f} | "
                     f"{len(open_)}: " + ", ".join(f"{r['image'][-3:]} {r['t']}" for r in open_) + " |")
        L.append("")
    rd = OUT / "F25.reading.md"
    if rd.exists():
        L += [rd.read_text().rstrip()]
    (OUT / "F25.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    # ---------------- G26 evidence
    notes = json.loads((W.DOC / "case_notes.json").read_text())
    verdicts = {t: v["label_verdict"] for t, v in notes.items() if v.get("label_verdict")}
    lab_flag = [r for r in D if "P-LABEL?" in (r.get("flags") or [])]
    sat_cls = [r for r in D if r["class"] in ("P-SAT", "R-SAT")]
    sat_touch = [r for r in D if r.get("sat_touch")]
    L = ["# G26: relabelling and saturated-pair policy (proposal; dev v2 only; nothing applied)", "",
         "## Pairs the options would touch (dev)", "",
         "| group | pairs |", "|---|---|",
         f"| owner label verdicts (case_notes.json) | {len(verdicts)}: " + ", ".join(f"{t} → {v}" for t, v in verdicts.items()) + " |",
         f"| P-LABEL? soft flag (rule; not a verdict) | {len(lab_flag)}: " + ", ".join(f"{r['image'][-3:]} {r['t']} ({r['type']}, {r['class']})" for r in lab_flag) + " |",
         f"| saturated, by primary class (P-SAT / R-SAT) | {len(sat_cls)}: " + ", ".join(f"{r['image'][-3:]} {r['t']} ({r['type']}, {r['class']})" for r in sat_cls) + " |",
         f"| saturated, any patch touches saturation (sat_touch) | {len(sat_touch)} ({sum(r['type'] == 'm' for r in sat_touch)} m, {sum(r['type'] != 'm' for r in sat_touch)} i/b) |", "",
         "## Sensitivity of candidate 1 vs frozen D(λ) to each option (dev (10))", ""]

    def variant(name, relabel=None, drop=()):
        X, cbv = [], {k: dict(v) for k, v in cb.items() if k in (G.FZ, G.C1)}
        for r in D:
            if r["t"] in drop:
                continue
            if relabel and r["t"] in relabel:
                r = copy.deepcopy(r)
                r["type"] = relabel[r["t"]]
                for k in cbv:
                    e = dict(cbv[k][r["t"]])
                    e["wrelax"] = e.get("wconf", e.get("wrelax"))
                    cbv[k][r["t"]] = e
            X.append(r)
        rows, _, _ = H.dlambda_rows(X, cbv, [G.FZ, G.C1], lambda k: G.FZ if k == G.C1 else None)
        return [rows[-1].replace(f"| {G.C1} vs frozen", f"| {name}")]

    opts = [("as is (v2)", None, ()), ("owner verdicts applied (F10 m → b)", verdicts, ()),
            ("saturated excluded (P-SAT / R-SAT)", None, {r["t"] for r in sat_cls}),
            ("saturated excluded (sat_touch)", None, {r["t"] for r in sat_touch}),
            ("owner verdicts + saturated excluded (class)", verdicts, {r["t"] for r in sat_cls})]
    L += ["| option | weight: Δrecall / Δconf_long | weight D(0.25) | weight D(0.5) | centre: Δrecall / Δconf_long | centre D(0.25) | centre D(0.5) |",
          "|---|---|---|---|---|---|---|"]
    for nm, rl, dr in opts:
        L += variant(nm, rl, dr)
    rd = OUT / "G26.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (OUT / "G26.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
