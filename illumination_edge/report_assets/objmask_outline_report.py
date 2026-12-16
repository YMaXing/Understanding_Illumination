"""Object masks, outline follow-up 2: report (owner 2026-12-15; information only; val only; any numpy env):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

Reads OUT/objmask/outline/a4/part1.csv (mt_a4.py on OUT/objmask/outline/solves), the stored configuration 3 rows and the
t 0.5, shift 0 cell rows (OUT/objmask/a4/part1.csv), and the solves' optimum files. Per variant (mat, pin0.25, pin0.5,
pin1.0) and A4 object on gade_surabhi_008 and amir_adnan_037:
- A4 Part 2: L's share of the inside - ring darkening (grey medians) and the object's log R offset against the ring;
- input-vs-R contrast against the ring: dI = I_in - I_ring, dR = R_in - R_ring (grey medians) and dR / dI;
- the final relative gap per solve. mat and pin1.0 have identical inputs (configuration 3 has no geometric relaxation, so
  switching the illumination term off gives w = 1 in the band; checked in objmask_outline_jobs.py's plan). Owner: the
  duplicate is skipped except one pair kept as a check (gade_surabhi_008): amir_adnan_037's pin1.0 is its mat solve. The
  report gives the largest |difference| of log R of the 008 pair (a repeat-solve check).
Success criterion (owner, fixed before these solves): L share <= 0.5 x stored on the dark grey car, the bin and the
silver car, and <= 0.2 on the blue car.
Writes OUT/objmask/outline/report.md and report.json.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

O = MT.OUT / "objmask" / "outline"
VARS = ["mat", "pin0.25", "pin0.5", "pin1.0"]
STEMS = ("gade_surabhi_008", "amir_adnan_037")
CRIT = {"gade_surabhi_008/dark_grey_car": ("half", None), "gade_surabhi_008/dark_bin": ("half", None),
        "amir_adnan_037/silver_car": ("half", None), "amir_adnan_037/blue_car": ("abs", 0.2)}


def rows(path):
    out = {}
    for r in csv.DictReader(open(path)):
        if r["stem"] not in STEMS:
            continue
        f = lambda k: float(r[k]) if r[k] not in ("", "nan") else None  # noqa: E731
        dI, dR = (f("I_in_grey") - f("I_ring_grey")) if f("I_ring_grey") is not None else None, \
                 (f("R_in_grey") - f("R_ring_grey")) if f("R_ring_grey") is not None else None
        out[(r["stem"], r["object"], r["arm"])] = dict(L_share=f("L_share_grey"), R_offset=dR, dI=dI, dR=dR,
                                                       dR_over_dI=(dR / dI) if dI not in (None, 0) and dR is not None else None)
    return out


def main():
    new = rows(O / "a4" / "part1.csv")
    old = rows(MT.OUT / "objmask" / "a4" / "part1.csv")
    objs = sorted({(s, o) for (s, o, a) in new})
    res = dict(objects={}, criterion={}, gaps={}, repeat={})
    for s, o in objs:
        k = f"{s}/{o}"
        res["objects"][k] = {"stored": new.get((s, o, "cfg3")), "t0.5_s+0": old.get((s, o, "t0.5_s+0")),
                             **{v: new.get((s, o, v), new.get((s, o, "mat")) if v == "pin1.0" else None) for v in VARS}}
    for v in VARS:
        ok = {}
        for k, (kind, thr) in CRIT.items():
            st, ce = res["objects"][k]["stored"]["L_share"], res["objects"][k][v]["L_share"]
            ok[k] = dict(stored=st, cell=ce, met=bool(ce is not None and (ce <= 0.5 * st if kind == "half" else ce <= thr)))
        res["criterion"][v] = dict(objects=ok, PASS=all(x["met"] for x in ok.values()))
        for s in STEMS:
            d = O / "solves" / v / s
            same = not (d / f"{s}_optimum.json").exists() and v == "pin1.0"
            j = json.loads(((O / "solves" / "mat" / s) if same else d).joinpath(f"{s}_optimum.json").read_text())
            res["gaps"][f"{v}/{s}"] = dict(it=j.get("it"), gap=j.get("gap_rel"), converged=j.get("converged"), from_mat=same)
    for s in STEMS:
        if not (O / "solves" / "pin1.0" / s / f"{s}_optimum.npz").exists():
            continue
        a = np.load(O / "solves" / "mat" / s / f"{s}_optimum.npz")["log_R"]
        b = np.load(O / "solves" / "pin1.0" / s / f"{s}_optimum.npz")["log_R"]
        res["repeat"][s] = float(np.abs(a.astype(np.float64) - b).max())
    conv = {x["stem"]: x for x in json.loads((MT.OUT / "work" / "stored_convergence.json").read_text())["cfg3"]}
    (O / "report.json").write_text(json.dumps(res, indent=1, default=float))
    f2 = lambda x: "-" if x is None else f"{x:.2f}"  # noqa: E731
    cols = ["stored", "t0.5_s+0"] + VARS
    L = ["# Rigid-object mask outlines as material edges (configuration 3, t 0.5 shift 0 split; 008 and 037; information only)", "",
         "Criterion (fixed before these solves): L share <= 0.5 x stored on the dark grey car, the bin and the silver car; <= 0.2 on the blue car.", "",
         "| variant | 008 car (<= %.2f) | 008 bin (<= %.2f) | 037 silver (<= %.2f) | 037 blue (<= 0.20) | result |" % tuple(
             0.5 * res["objects"][k]["stored"]["L_share"] for k in list(CRIT)[:3]), "|---|---|---|---|---|---|"]
    for v in VARS:
        c = res["criterion"][v]
        L.append(f"| {v} | " + " | ".join(f"{f2(x['cell'])}{' ok' if x['met'] else ''}" for x in c["objects"].values()) + f" | {'PASS' if c['PASS'] else 'FAIL'} |")
    L += ["", "## A4 Part 2 (L share; R offset vs ring)", "", "| object | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for k, d in res["objects"].items():
        L.append(f"| {k} | " + " | ".join("-" if d[c] is None or d[c]["L_share"] is None else f"{d[c]['L_share']:.2f}; {d[c]['R_offset']:+.2f}" for c in cols) + " |")
    L += ["", "## Input vs R contrast against the ring (dI; dR; dR/dI)", "", "| object | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for k, d in res["objects"].items():
        L.append(f"| {k} | " + " | ".join("-" if d[c] is None or d[c]["dI"] is None else f"{d[c]['dI']:+.2f}; {d[c]['dR']:+.2f}; {f2(d[c]['dR_over_dI'])}" for c in cols) + " |")
    L += ["", "## Final relative gap (iterations)", "", "| image | stored | " + " | ".join(VARS) + " |", "|---|---|" + "---|" * len(VARS)]
    for s in STEMS:
        L.append(f"| {s} | {conv[s]['gap']:.4f} ({conv[s]['it']}) | " + " | ".join(
            f"{res['gaps'][f'{v}/{s}']['gap']:.4f} ({res['gaps'][f'{v}/{s}']['it']}){' = mat' if res['gaps'][f'{v}/{s}']['from_mat'] else ''}" for v in VARS) + " |")
    L += ["", "Repeat-solve check (mat and pin1.0 have identical inputs): max |difference of log R| " +
          ", ".join(f"{s} {v:.1e}" for s, v in res["repeat"].items())]
    (O / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
