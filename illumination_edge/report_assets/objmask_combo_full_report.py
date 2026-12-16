"""Object masks, combo arm a at full scale: grading and report (owner's go, 2026-12-15; information only; val only).

    1. cd <Project>/codebase-pipeline/training && env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 \
           uv run --offline --frozen --project ../metrics python <abs path of this file> grade
    2. env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file> report

grade: mt_grade.py's loop (stored solve gated against the review CSV; tau 0.30; one grader per image) on the stored solve
and the arm-a solve of each image that got a job (OUT/objmask/combo_full/solves/matoff/). Writes
OUT/work/grades_objmask_combo_full.json. mt_grade.py is not edited.
report: per image, arm a's passes (shadow i, material m, distant d_R) from its source (job solve; the 008 / 037 combo solves
in grades_objmask_combo.json; the split alone or stored solve in grades_objmask.json), beside the stored solve and the
split alone; pooled over the 19; the gap per solve. Writes OUT/objmask/combo_full/report.md and report.json.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

OM = MT.OUT / "objmask"
O = OM / "combo_full"
TYPES = ("i", "m", "d_R")


def grade():
    import mt_grade as MG
    plan = json.loads((O / "work" / "plan.json").read_text())
    stems = [s for s, v in plan.items() if v["source"] == "job"]

    def solves(part):
        out = []
        for s in stems:
            MT.split_guard(s)
            out.append(("stored_cfg3", s, MT.stored_run("cfg3", s), "cfg3"))
            out.append(("matoff", s, O / "solves" / "matoff" / s, None))
        return out
    MG.solves = solves
    sys.argv = [sys.argv[0], "objmask_combo_full"]
    MG.main()


def passes(g):
    return {t: [sum(p["passed"] for p in g["pairs"].values() if p["kind"] == t and p["eligible"]),
                sum(1 for p in g["pairs"].values() if p["kind"] == t and p["eligible"])] for t in TYPES}


def report():
    plan = json.loads((O / "work" / "plan.json").read_text())
    g_all = json.loads((MT.OUT / "work" / "grades_objmask.json").read_text())["grades"]
    g_combo = json.loads((MT.OUT / "work" / "grades_objmask_combo.json").read_text())["grades"]
    g_full = json.loads((MT.OUT / "work" / "grades_objmask_combo_full.json").read_text())["grades"]
    conv = {x["stem"]: x for x in json.loads((MT.OUT / "work" / "stored_convergence.json").read_text())["cfg3"]}
    rows, res = [], dict(images={}, pooled={})
    for s, v in plan.items():
        st = passes(g_all[s]["stored_cfg3"])
        sp = passes(g_all[s]["t0.5_s+0"]) if "t0.5_s+0" in g_all[s] else st
        if v["source"] == "job":
            a = passes(g_full[s]["matoff"])
            j = json.loads((O / "solves" / "matoff" / s / f"{s}_optimum.json").read_text())
            gap = (j.get("gap_rel"), j.get("it"))
        elif v["source"].endswith("combo/solves/matoff"):
            a = passes(g_combo[s]["matoff"])
            j = json.loads((OM / "combo" / "solves" / "matoff" / s / f"{s}_optimum.json").read_text())
            gap = (j.get("gap_rel"), j.get("it"))
        elif v["source"] == "stored":
            a = st
            gap = (conv[s]["gap"], conv[s]["it"])
        else:
            a = sp
            j = json.loads((OM / "solves" / "t0.5_s+0" / s / f"{s}_optimum.json").read_text())
            gap = (j.get("gap_rel"), j.get("it"))
        res["images"][s] = dict(source=v["source"], stored=st, split=sp, matoff=a, gap=gap, gap_stored=conv[s]["gap"], lam=v.get("lam"),
                                eligible_removed=v.get("eligible_removed"))
    for nm in ("stored", "split", "matoff"):
        res["pooled"][nm] = {t: sum(res["images"][s][nm][t][0] for s in res["images"]) for t in TYPES}
        res["pooled"][nm]["all"] = sum(res["pooled"][nm][t] for t in TYPES)
    (O / "report.json").write_text(json.dumps(res, indent=1, default=float))
    L = ["# Combo arm a at full scale: lit-side +-6 px variant + material term off inside rigid-object masks (19 decision-scope val images; information only)", "",
         "| | shadow i | material m | distant d_R | all three |", "|---|---|---|---|---|"]
    for nm, lab in (("stored", "stored configuration 3"), ("split", "split alone (t 0.5, shift 0)"), ("matoff", "arm a")):
        p = res["pooled"][nm]
        L.append(f"| {lab} | {p['i']} | {p['m']} | {p['d_R']} | {p['all']} |")
    L += ["", "| image | source of arm a | stored i/m/d_R | split i/m/d_R | arm a i/m/d_R | arm a gap (it) | stored gap | lam (eligible removed) |", "|---|---|---|---|---|---|---|---|"]
    for s, x in res["images"].items():
        f = lambda q: "/".join(str(q[t][0]) for t in TYPES)  # noqa: E731
        lam = "-" if x["lam"] is None else f"{x['lam']:.3f} ({x['eligible_removed']})"
        L.append(f"| {s} | {x['source'].replace('OUT/objmask/', '')} | {f(x['stored'])} | {f(x['split'])} | {f(x['matoff'])} | "
                 f"{x['gap'][0]:.4f} ({x['gap'][1]}) | {x['gap_stored']:.4f} | {lam} |")
    (O / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"grade": grade, "report": report}[sys.argv[1]]()
