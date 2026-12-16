"""Object masks, combo follow-up: report (owner 2026-12-15; information only; val only; any numpy env):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

Needs: the solves under OUT/objmask/combo/solves/ (matoff via mt_solve.py; q050 and the parity run q095 via
objmask_qmap_solve.py), OUT/objmask/combo/a4/part1.csv (mt_a4.py on them), OUT/objmask/interior_grad/grad.json
(objmask_interior_grad.py amir; profiles to -40 px for all four objects), OUT/work/grades_objmask_combo.json
(objmask_combo_grade.py).
Per arm (matoff: lit6 + material term off inside rigid-object masks, lam rescaled; q050: lit6 + q 0.5 inside them) and
object: L share; R offset; dI, dR, dR/dI against the ring; log R spread inside the SAM 3 mask (p90 - p10, mean channel)
against the stored solve and log I; pass counts (shadow i, material m, distant d_R) on both images; gaps; the owner's
unchanged criterion (L share <= 0.5 x stored on the dark grey car, the bin and the silver car; <= 0.2 on the blue car).
Parity of the per-pixel-q driver: q095 (q = 0.95 everywhere) against the lit6 solve (max |delta log R|, P/N).
Writes OUT/objmask/combo/report.md and report.json.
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
O = OM / "combo"
ARMS = ["matoff", "q050"]
TYPES = ("i", "m", "d_R")


def spread(a, m):
    v = a[m]
    return float(np.percentile(v, 90) - np.percentile(v, 10))


def main():
    new = OR.rows(O / "a4" / "part1.csv")
    lit = OR.rows(OM / "outline_lit" / "a4" / "part1.csv")
    cell = OR.rows(OM / "a4" / "part1.csv")
    grades = json.loads((MT.OUT / "work" / "grades_objmask_combo.json").read_text())["grades"]
    grad = json.loads((OM / "interior_grad" / "grad.json").read_text())
    cols = ["stored", "t0.5_s+0", "lit6"] + ARMS
    res = dict(objects={}, spread={}, criterion={}, passes={}, gaps={}, parity={})
    for s, o in PR.OBJS:
        k = f"{s}/{o}"
        res["objects"][k] = {"stored": new.get((s, o, "cfg3")), "t0.5_s+0": cell.get((s, o, "t0.5_s+0")), "lit6": lit.get((s, o, "lit6")),
                             **{a: new.get((s, o, a)) for a in ARMS}}
        m, valid, C, _ = PR.object_setup(s, o)
        mm = m & valid
        st = np.load(MT.stored_run("cfg3", s) / f"{s}_optimum.npz")
        sp = dict(logI=spread((st["log_R"].astype(np.float64) + st["log_L"]).mean(-1), mm), logR_stored=spread(st["log_R"].astype(np.float64).mean(-1), mm))
        for a in ARMS:
            z = np.load(O / "solves" / a / s / f"{s}_optimum.npz")
            sp[f"logR_{a}"] = spread(z["log_R"].astype(np.float64).mean(-1), mm)
        res["spread"][k] = sp
    for a in ARMS:
        ok = {}
        for k, (kind, thr) in OR.CRIT.items():
            st_, ce = res["objects"][k]["stored"]["L_share"], res["objects"][k][a]["L_share"]
            ok[k] = dict(stored=st_, cell=ce, met=bool(ce is not None and (ce <= 0.5 * st_ if kind == "half" else ce <= thr)))
        res["criterion"][a] = dict(objects=ok, PASS=all(x["met"] for x in ok.values()))
    for s in OR.STEMS:
        res["passes"][s] = {}
        for nm, g in grades[s].items():
            res["passes"][s][nm] = {t: [sum(p["passed"] for p in g["pairs"].values() if p["kind"] == t and p["eligible"]),
                                        sum(1 for p in g["pairs"].values() if p["kind"] == t and p["eligible"])] for t in TYPES}
        for a in ARMS + ["q095"]:
            j = json.loads((O / "solves" / a / s / f"{s}_optimum.json").read_text())
            res["gaps"][f"{a}/{s}"] = dict(it=j.get("it"), gap=j.get("gap_rel"), P_over_N=j.get("P_over_N"))
        a = np.load(O / "solves" / "q095" / s / f"{s}_optimum.npz")["log_R"].astype(np.float64)
        b = np.load(OM / "outline_lit" / "solves" / "lit6" / s / f"{s}_optimum.npz")["log_R"].astype(np.float64)
        jl = json.loads((OM / "outline_lit" / "solves" / "lit6" / s / f"{s}_optimum.json").read_text())
        res["parity"][s] = dict(max_abs_dlogR=float(np.abs(a - b).max()), p999_abs_dlogR=float(np.quantile(np.abs(a - b), 0.999)),
                                PN_q095=res["gaps"][f"q095/{s}"]["P_over_N"], PN_lit6=jl.get("P_over_N"))
    (O / "report.json").write_text(json.dumps(res, indent=1, default=float))
    f2 = lambda x: "-" if x is None else f"{x:.2f}"  # noqa: E731
    L = ["# Combo arms on the lit-side +-6 px variant: material term off / q 0.5 inside rigid-object masks (008 and 037; information only)", "",
         "Criterion (unchanged): L share <= 0.5 x stored on the dark grey car, the bin and the silver car; <= 0.2 on the blue car.", "",
         "| arm | 008 car | 008 bin | 037 silver | 037 blue | result |", "|---|---|---|---|---|---|"]
    for a in ARMS:
        c = res["criterion"][a]
        L.append(f"| {a} | " + " | ".join(f"{f2(x['cell'])}{' ok' if x['met'] else ''}" for x in c["objects"].values()) + f" | {'PASS' if c['PASS'] else 'FAIL'} |")
    L += ["", "Parity of the per-pixel-q driver (q = 0.95 everywhere vs the scalar-q lit6 solve): " +
          ", ".join(f"{s} max |d log R| {v['max_abs_dlogR']:.1e} (p99.9 {v['p999_abs_dlogR']:.1e}), P/N {v['PN_q095']:.6f} vs {v['PN_lit6']:.6f}" for s, v in res["parity"].items()),
          "", "## A4 Part 2 (L share; R offset vs ring)", "", "| object | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for k, d in res["objects"].items():
        L.append(f"| {k} | " + " | ".join("-" if d[c] is None or d[c]["L_share"] is None else f"{d[c]['L_share']:.2f}; {d[c]['R_offset']:+.2f}" for c in cols) + " |")
    L += ["", "## Input vs R contrast against the ring (dI; dR; dR/dI)", "", "| object | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for k, d in res["objects"].items():
        L.append(f"| {k} | " + " | ".join("-" if d[c] is None or d[c]["dI"] is None else f"{d[c]['dI']:+.2f}; {d[c]['dR']:+.2f}; {f2(d[c]['dR_over_dI'])}" for c in cols) + " |")
    L += ["", "## log R spread inside the mask (p90 - p10, mean channel)", "", "| object | log I | log R stored | " + " | ".join(f"log R {a}" for a in ARMS) + " |", "|---|---|---|" + "---|" * len(ARMS)]
    for k, x in res["spread"].items():
        L.append(f"| {k} | {x['logI']:.2f} | {x['logR_stored']:.2f} | " + " | ".join(f"{x[f'logR_{a}']:.2f}" for a in ARMS) + " |")
    L += ["", "## Pass counts (eligible passes / eligible; i, m, d_R)", ""]
    names = ["stored_cfg3", "t0.5_s+0", "lit6"] + ARMS
    L += ["| image | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for s, v in res["passes"].items():
        L.append(f"| {s} | " + " | ".join(" / ".join(f"{v[n][t][0]}" for t in TYPES) + f" (of {'/'.join(str(v[n][t][1]) for t in TYPES)})" if n in v else "-" for n in names) + " |")
    tot = {n: sum(sum(res["passes"][s][n][t][0] for t in TYPES) for s in res["passes"] if n in res["passes"][s]) for n in names}
    L.append("| both, all three | " + " | ".join(str(tot[n]) for n in names) + " |")
    L += ["", "## log L along the outline normal, -40 to +12 px (every 4 px; lit / shadow)", ""]
    ds = [d for d in range(-40, 13, 4) if d != 0]
    L += ["| object | variant | seg | " + " | ".join(map(str, ds)) + " |", "|---|---|---|" + "---|" * len(ds)]
    for k, e in grad.items():
        for v, x in e["variants"].items():
            for seg in ("lit", "shadow"):
                P = x["profile40"][seg]
                L.append(f"| {k} | {v} | {seg} | " + " | ".join("-" if P.get(str(d)) is None else f"{P[str(d)]:.2f}" for d in ds) + " |")
    L += ["", "Gaps: " + ", ".join(f"{k} {v['gap']:.4f} ({v['it']})" for k, v in res["gaps"].items())]
    (O / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
