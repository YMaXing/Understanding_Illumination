"""Object masks, lit-side follow-up: report (owner 2026-12-15; information only; val only; any numpy env):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

Reads OUT/objmask/outline_lit/a4/part1.csv (mt_a4.py on OUT/objmask/outline_lit/solves) beside the stored, t 0.5 shift 0
and outline (mat, pin0.25, pin0.5) rows. Per variant lit2 / lit6 (illumination-edge term off on lit-side outline segments of
the rigid SAM 3 instances, +-2 / +-6 px; objmask_lit_jobs.py) and object: L share, R offset, input-vs-R contrast
(dI, dR, dR/dI against the ring), the gap per solve, and the owner's unchanged success criterion (L share <= 0.5 x stored on
the dark grey car, the bin and the silver car; <= 0.2 on the blue car). Writes OUT/objmask/outline_lit/report.md / .json.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402
import objmask_outline_report as OR  # noqa: E402

O = MT.OUT / "objmask" / "outline_lit"
VARS = ["lit2", "lit6"]


def main():
    new = OR.rows(O / "a4" / "part1.csv")
    prev = OR.rows(MT.OUT / "objmask" / "outline" / "a4" / "part1.csv")
    cell = OR.rows(MT.OUT / "objmask" / "a4" / "part1.csv")
    objs = sorted({(s, o) for (s, o, a) in new})
    cols = ["stored", "t0.5_s+0", "mat", "pin0.5"] + VARS
    res = dict(objects={}, criterion={}, gaps={})
    for s, o in objs:
        res["objects"][f"{s}/{o}"] = {"stored": new.get((s, o, "cfg3")), "t0.5_s+0": cell.get((s, o, "t0.5_s+0")),
                                      "mat": prev.get((s, o, "mat")), "pin0.5": prev.get((s, o, "pin0.5")),
                                      **{v: new.get((s, o, v)) for v in VARS}}
    for v in VARS:
        ok = {}
        for k, (kind, thr) in OR.CRIT.items():
            st, ce = res["objects"][k]["stored"]["L_share"], res["objects"][k][v]["L_share"]
            ok[k] = dict(stored=st, cell=ce, met=bool(ce is not None and (ce <= 0.5 * st if kind == "half" else ce <= thr)))
        res["criterion"][v] = dict(objects=ok, PASS=all(x["met"] for x in ok.values()))
        for s in OR.STEMS:
            j = json.loads((O / "solves" / v / s / f"{s}_optimum.json").read_text())
            res["gaps"][f"{v}/{s}"] = dict(it=j.get("it"), gap=j.get("gap_rel"))
    (O / "report.json").write_text(json.dumps(res, indent=1, default=float))
    f2 = lambda x: "-" if x is None else f"{x:.2f}"  # noqa: E731
    L = ["# Illumination-edge term off on lit-side outline segments (rigid SAM 3 instances; t 0.5 shift 0 split; 008 and 037)", "",
         "Criterion (unchanged): L share <= 0.5 x stored on the dark grey car, the bin and the silver car; <= 0.2 on the blue car.", "",
         "| variant | 008 car | 008 bin | 037 silver | 037 blue | result |", "|---|---|---|---|---|---|"]
    for v in VARS:
        c = res["criterion"][v]
        L.append(f"| {v} | " + " | ".join(f"{f2(x['cell'])}{' ok' if x['met'] else ''}" for x in c["objects"].values()) + f" | {'PASS' if c['PASS'] else 'FAIL'} |")
    L += ["", "## A4 Part 2 (L share; R offset vs ring)", "", "| object | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for k, d in res["objects"].items():
        L.append(f"| {k} | " + " | ".join("-" if d[c] is None or d[c]["L_share"] is None else f"{d[c]['L_share']:.2f}; {d[c]['R_offset']:+.2f}" for c in cols) + " |")
    L += ["", "## Input vs R contrast against the ring (dI; dR; dR/dI)", "", "| object | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for k, d in res["objects"].items():
        L.append(f"| {k} | " + " | ".join("-" if d[c] is None or d[c]["dI"] is None else f"{d[c]['dI']:+.2f}; {d[c]['dR']:+.2f}; {f2(d[c]['dR_over_dI'])}" for c in cols) + " |")
    L += ["", "Gaps: " + ", ".join(f"{k} {v['gap']:.4f} ({v['it']})" for k, v in res["gaps"].items())]
    (O / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
