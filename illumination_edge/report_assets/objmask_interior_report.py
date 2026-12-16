"""Object masks, interior follow-up: report (owner 2026-12-15; information only; val only; any numpy env):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

Reads OUT/objmask/interior/a4/part1.csv (mt_a4.py on OUT/objmask/interior/solves), the earlier rows (stored, t 0.5 shift
0, lit6) and OUT/objmask/interior_grad/grad.json (objmask_interior_grad.py amir: profiles to -40 px, all four objects).
Per object on gade_surabhi_008 and amir_adnan_037:
- A4 Part 2 (L share; R offset vs ring) and input-vs-R contrast against the ring (dI; dR; dR/dI);
- spread of log R inside the SAM 3 mask (mean channel, 90th - 10th percentile, valid pixels) for the stored solve, the
  interior solve and log I (= log R + log L of the stored solve);
- the owner's unchanged success criterion: L share <= 0.5 x stored on the dark grey car, the bin and the silver car,
  <= 0.2 on the blue car.
Writes OUT/objmask/interior/report.md and report.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402
import objmask_outline_report as OR  # noqa: E402
import objmask_profiles as PR  # noqa: E402

OM = MT.OUT / "objmask"
O = OM / "interior"


def spread(a, m):
    v = a[m]
    return float(np.percentile(v, 90) - np.percentile(v, 10))


def main():
    new = OR.rows(O / "a4" / "part1.csv")
    lit = OR.rows(OM / "outline_lit" / "a4" / "part1.csv")
    cell = OR.rows(OM / "a4" / "part1.csv")
    grad = json.loads((OM / "interior_grad" / "grad.json").read_text())
    cols = ["stored", "t0.5_s+0", "lit6", "interior"]
    res = dict(objects={}, criterion={}, spread={}, gaps={})
    for s, o in PR.OBJS:
        res["objects"][f"{s}/{o}"] = {"stored": new.get((s, o, "cfg3")), "t0.5_s+0": cell.get((s, o, "t0.5_s+0")),
                                      "lit6": lit.get((s, o, "lit6")), "interior": new.get((s, o, "interior"))}
        m, valid, C, k = PR.object_setup(s, o)
        st = np.load(MT.stored_run("cfg3", s) / f"{s}_optimum.npz")
        it = np.load(O / "solves" / "interior" / s / f"{s}_optimum.npz")
        mm = m & valid
        res["spread"][f"{s}/{o}"] = dict(logI=spread((st["log_R"].astype(np.float64) + st["log_L"]).mean(-1), mm),
                                         logR_stored=spread(st["log_R"].astype(np.float64).mean(-1), mm),
                                         logR_interior=spread(it["log_R"].astype(np.float64).mean(-1), mm),
                                         logL_stored=spread(st["log_L"].astype(np.float64).mean(-1), mm),
                                         logL_interior=spread(it["log_L"].astype(np.float64).mean(-1), mm))
    ok = {}
    for kk, (kind, thr) in OR.CRIT.items():
        st_, ce = res["objects"][kk]["stored"]["L_share"], res["objects"][kk]["interior"]["L_share"]
        ok[kk] = dict(stored=st_, cell=ce, met=bool(ce is not None and (ce <= 0.5 * st_ if kind == "half" else ce <= thr)))
    res["criterion"] = dict(objects=ok, PASS=all(x["met"] for x in ok.values()))
    for s in OR.STEMS:
        j = json.loads((O / "solves" / "interior" / s / f"{s}_optimum.json").read_text())
        res["gaps"][s] = dict(it=j.get("it"), gap=j.get("gap_rel"))
    (O / "report.json").write_text(json.dumps(res, indent=1, default=float))
    f2 = lambda x: "-" if x is None else f"{x:.2f}"  # noqa: E731
    L = ["# Interior: lit-side +-6 px plus the illumination-edge term off inside every rigid SAM 3 mask (008 and 037; information only)", "",
         "Criterion (unchanged): L share <= 0.5 x stored on the dark grey car, the bin and the silver car; <= 0.2 on the blue car.", "",
         "| object | stored L share | interior L share | met |", "|---|---|---|---|"]
    for kk, x in ok.items():
        L.append(f"| {kk} | {f2(x['stored'])} | {f2(x['cell'])} | {'yes' if x['met'] else 'no'} |")
    L += ["", f"**Result: {'PASS' if res['criterion']['PASS'] else 'FAIL'}**", "",
          "## A4 Part 2 (L share; R offset vs ring)", "", "| object | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for kk, d in res["objects"].items():
        L.append(f"| {kk} | " + " | ".join("-" if d[c] is None or d[c]["L_share"] is None else f"{d[c]['L_share']:.2f}; {d[c]['R_offset']:+.2f}" for c in cols) + " |")
    L += ["", "## Input vs R contrast against the ring (dI; dR; dR/dI)", "", "| object | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for kk, d in res["objects"].items():
        L.append(f"| {kk} | " + " | ".join("-" if d[c] is None or d[c]["dI"] is None else f"{d[c]['dI']:+.2f}; {d[c]['dR']:+.2f}; {f2(d[c]['dR_over_dI'])}" for c in cols) + " |")
    L += ["", "## Spread inside the mask (p90 - p10, mean channel)", "", "| object | log I | log R stored | log R interior | log L stored | log L interior |", "|---|---|---|---|---|---|"]
    for kk, x in res["spread"].items():
        L.append(f"| {kk} | {x['logI']:.2f} | {x['logR_stored']:.2f} | {x['logR_interior']:.2f} | {x['logL_stored']:.2f} | {x['logL_interior']:.2f} |")
    L += ["", "## log L along the outline normal, -40 to +12 px (every 4 px; lit / shadow)", ""]
    ds = [d for d in range(-40, 13, 4) if d != 0]
    L += ["| object | variant | seg | " + " | ".join(map(str, ds)) + " |", "|---|---|---|" + "---|" * len(ds)]
    for kk, e in grad.items():
        for v, x in e["variants"].items():
            for seg in ("lit", "shadow"):
                P = x["profile40"][seg]
                L.append(f"| {kk} | {v} | {seg} | " + " | ".join("-" if P.get(str(d)) is None else f"{P[str(d)]:.2f}" for d in ds) + " |")
    L += ["", "Gaps: " + ", ".join(f"{s} {v['gap']:.4f} ({v['it']})" for s, v in res["gaps"].items())]
    (O / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
