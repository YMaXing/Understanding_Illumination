"""Object masks, lambda_in sweep: grading and report (owner 2026-12-15; registered in METRICS.md, Diagnostics, "Scaled material
weight inside rigid-object masks, lambda_in"; information only; val only).

    1. cd <Project>/codebase-pipeline/training && env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 \
           uv run --offline --frozen --project ../metrics python <abs path of this file> grade
    2. env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file> report      (after mt_a4.py on OUT/objmask/lam/solves)

grade: mt_grade.py's loop (stored solve gated against the review CSV; tau 0.30; one grader per image; mt_grade.py not edited)
on the stored solve and every solve under OUT/objmask/lam/solves/<arm>/<stem>/. Writes OUT/work/grades_objmask_lam.json.
report: per lambda_in, passes (shadow i, material m, distant d_R) per image and pooled over the 19 (images without rigid
instances take arm a's source: split alone or stored), beside stored, split alone and arm a (lambda_in = 0); shadow pairs
lost with both patch centres inside the rigid-object mask (pass in the split alone, fail in the arm); the A4 L share of the
four objects; the gap per solve; the parity check (lambda_in = 1 on 008 against the lit-side +-6 px solve).
Writes OUT/objmask/lam/report.md and report.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

OM = MT.OUT / "objmask"
O = OM / "lam"
TYPES = ("i", "m", "d_R")
LAMS = ["lam0.1", "lam0.25", "lam0.5"]
RIGID = {"car", "truck", "van", "trash can", "fire hydrant", "bench"}


def grade():
    import mt_grade as MG
    plan = json.loads((O / "work" / "plan.json").read_text())

    def solves(part):
        out = []
        for s in plan:
            MT.split_guard(s)
            out.append(("stored_cfg3", s, MT.stored_run("cfg3", s), "cfg3"))
            for f in sorted((O / "solves").glob(f"*/{s}/{s}_optimum.json")):
                out.append((f.parent.parent.name, s, f.parent, None))
        return out
    MG.solves = solves
    sys.argv = [sys.argv[0], "objmask_lam"]
    MG.main()


def passes(g):
    return {t: [sum(p["passed"] for p in g["pairs"].values() if p["kind"] == t and p["eligible"]),
                sum(1 for p in g["pairs"].values() if p["kind"] == t and p["eligible"])] for t in TYPES}


def rigid_mask(stem):
    import objmask_jobs as OJ
    z = np.load(OM / "masks" / "sam3" / f"{stem}.npz")
    inst = OJ.instance_map(z["masks"], z["scores"], 0.5, 0, {2} if stem == "acharya_mrudula_094" else set())
    return np.isin(inst, [int(k) for k in np.unique(inst) if k >= 0 and str(z["labels"][k]) in RIGID])


def lost_inside(stem, split_pairs, arm_pairs, mask):
    geo = {p["pair_id"]: p for p in MT.pairs(stem)}
    n = 0
    for t, p in split_pairs.items():
        if p["kind"] != "i" or not p["eligible"] or not p["passed"]:
            continue
        q = arm_pairs.get(t)
        if q is None or not q["eligible"] or q["passed"]:
            continue
        g = geo[t]
        if mask[int(float(g["A_y"])), int(float(g["A_x"]))] and mask[int(float(g["B_y"])), int(float(g["B_x"]))]:
            n += 1
    return n


def report():
    import objmask_outline_report as OR
    full = json.loads((OM / "combo_full" / "report.json").read_text())["images"]
    g_all = json.loads((MT.OUT / "work" / "grades_objmask.json").read_text())["grades"]
    g_lam = json.loads((MT.OUT / "work" / "grades_objmask_lam.json").read_text())["grades"]
    g_full = json.loads((MT.OUT / "work" / "grades_objmask_combo_full.json").read_text())["grades"]
    g_combo = json.loads((MT.OUT / "work" / "grades_objmask_combo.json").read_text())["grades"]
    res = dict(images={}, pooled={}, lost_inside={}, a4={}, gaps={}, parity={})
    cols = ["stored", "split", "arm_a"] + LAMS
    for s, x in full.items():
        e = dict(stored=x["stored"], split=x["split"], arm_a=x["matoff"])
        if s in g_lam:
            for a in LAMS:
                e[a] = passes(g_lam[s][a])
            m = rigid_mask(s)
            sp = g_all[s]["t0.5_s+0"]["pairs"]
            arm_a_pairs = (g_full.get(s) or {}).get("matoff", {}).get("pairs") or g_combo[s]["matoff"]["pairs"]
            res["lost_inside"][s] = dict(arm_a=lost_inside(s, sp, arm_a_pairs, m), **{a: lost_inside(s, sp, g_lam[s][a]["pairs"], m) for a in LAMS})
            for a in LAMS:
                j = json.loads((O / "solves" / a / s / f"{s}_optimum.json").read_text())
                res["gaps"][f"{a}/{s}"] = dict(gap=j["gap_rel"], it=j["it"], P_over_N=j["P_over_N"])
        else:
            for a in LAMS:
                e[a] = x["matoff"]                         # no rigid instance: inputs equal arm a's source
        res["images"][s] = e
    for c in cols:
        res["pooled"][c] = {t: sum(res["images"][s][c][t][0] for s in res["images"]) for t in TYPES}
        res["pooled"][c]["all"] = sum(res["pooled"][c][t] for t in TYPES)
    # A4 L shares
    new = OR.rows(O / "a4" / "part1.csv")
    combo = OR.rows(OM / "combo" / "a4" / "part1.csv")
    cell = OR.rows(OM / "a4" / "part1.csv")
    for k in OR.CRIT:
        s, o = k.split("/")
        res["a4"][k] = dict(stored=new.get((s, o, "cfg3"), {}).get("L_share"), split=cell.get((s, o, "t0.5_s+0"), {}).get("L_share"),
                            arm_a=combo.get((s, o, "matoff"), {}).get("L_share"), **{a: new.get((s, o, a), {}).get("L_share") for a in LAMS})
    # parity
    s = "gade_surabhi_008"
    a = np.load(O / "solves" / "parity_lam1" / s / f"{s}_optimum.npz")["log_R"].astype(np.float64)
    b = np.load(OM / "outline_lit" / "solves" / "lit6" / s / f"{s}_optimum.npz")["log_R"].astype(np.float64)
    ja = json.loads((O / "solves" / "parity_lam1" / s / f"{s}_optimum.json").read_text())
    jb = json.loads((OM / "outline_lit" / "solves" / "lit6" / s / f"{s}_optimum.json").read_text())
    res["parity"] = dict(max_abs_dlogR=float(np.abs(a - b).max()), PN=ja["P_over_N"], PN_lit6=jb["P_over_N"])
    (O / "report.json").write_text(json.dumps(res, indent=1, default=float))
    f = lambda q: "/".join(str(q[t][0]) for t in TYPES)  # noqa: E731
    lab = {"stored": "stored", "split": "split alone", "arm_a": "arm a (λ_in 0)", "lam0.1": "λ_in 0.1", "lam0.25": "λ_in 0.25", "lam0.5": "λ_in 0.5"}
    L = ["# λ_in sweep: material weight inside rigid-object masks scaled by λ_in (19 decision-scope val images; information only)", "",
         f"Parity (λ_in = 1 on gade_surabhi_008 vs the lit-side ±6 px solve): max |Δ log R| {res['parity']['max_abs_dlogR']:.1e}, P/N {res['parity']['PN']:.6f} vs {res['parity']['PN_lit6']:.6f}", "",
         "| | shadow i | material m | distant d_R | all three | shadow pairs lost, both ends inside a mask |", "|---|---|---|---|---|---|"]
    for c in cols:
        p = res["pooled"][c]
        li = "-" if c in ("stored", "split") else str(sum(v[c] for v in res["lost_inside"].values()))
        L.append(f"| {lab[c]} | {p['i']} | {p['m']} | {p['d_R']} | {p['all']} | {li} |")
    L += ["", "A4 L share (criterion objects):", "", "| object | " + " | ".join(lab[c] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for k, v in res["a4"].items():
        L.append(f"| {k} | " + " | ".join("-" if v[c] is None else f"{v[c]:.2f}" for c in cols) + " |")
    L += ["", "Per image (shadow / material / distant passes; images with rigid instances; the others equal arm a's source in every column but stored):", "",
          "| image | " + " | ".join(lab[c] for c in cols) + " | lost inside (arm a / 0.1 / 0.25 / 0.5) |", "|---|" + "---|" * (len(cols) + 1)]
    for s, e in res["images"].items():
        li = res["lost_inside"].get(s)
        L.append(f"| {s} | " + " | ".join(f(e[c]) for c in cols) + " | " + ("-" if li is None else " / ".join(str(li[c]) for c in ["arm_a"] + LAMS)) + " |")
    L += ["", "Gaps: " + ", ".join(f"{k} {v['gap']:.4f}" for k, v in res["gaps"].items())]
    (O / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"grade": grade, "report": report}[sys.argv[1]]()
