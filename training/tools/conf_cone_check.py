#!/usr/bin/env python3
"""Pipeline study: check of d's confidence suppression inside the cone (DECISIONS e2c20ec; train only, analysis only).

    illumination_edge/run.sh ../training/tools/conf_cone_check.py

The category comes from eval/strength/results.json (item 2 pairs, source "confidence suppression (inside the cone)").
Grades from eval/stage1_rerank60. Writes <Project>/pipeline_study/eval/conf_cone/.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
CB = HERE.parents[2]
P = PP.root("pipeline_study")
EV = P / "eval"
OUT = EV / "conf_cone"
W = CB / "edge_pipeline" / "outputs" / "pipeline_study" / "weights"
B, SEED = 2000, 0
CAT = "confidence suppression (inside the cone)"
KINDS = ("i", "m")
RUNS = {"d": "d_soft_conf.g_none.r_frozen", "cfg3": "a_cfg3.snapshot20k", "c": "c_disc_conf.g_none.r_frozen"}
EXP = {"cfg3": "a_cfg3", "c": "c_disc_conf"}


def ci(x):
    return np.percentile(x, [2.5, 97.5]).tolist()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R = json.loads((EV / "stage1_rerank60" / "rows.json").read_text())
    rows = {a: {s: {r["id"]: r for r in L if r["kind"] in KINDS and r["el0.30"]} for s, L in R[run].items()} for a, run in RUNS.items()}
    exp = json.loads((W / "export_pairs.json").read_text())
    rel = {a: {(s, r["id"]): r["value"] for s, A in exp.items() for r in A[k]} for a, k in EXP.items()}
    st = json.loads((EV / "strength" / "results.json").read_text())
    cat = {(p["image"], p["id"]) for p in st["item2"]["pairs"] if p["source"] == CAT}
    stems = sorted(rows["d"])
    n = len(stems)
    # per image: [kind][arm] failures within the category, category count, all eligible count
    F = {k: {a: np.zeros(n) for a in RUNS} for k in KINDS}
    Nc = {k: np.zeros(n) for k in KINDS}
    Nall = {k: np.zeros(n) for k in KINDS}
    sat = {k: {a: 0 for a in EXP} for k in KINDS}
    for j, s in enumerate(stems):
        for pid, x in rows["d"][s].items():
            k = x["kind"]
            Nall[k][j] += 1
            if (s, pid) not in cat:
                continue
            Nc[k][j] += 1
            for a in RUNS:
                F[k][a][j] += rows[a][s][pid]["fail0.30"]
            for a in EXP:
                sat[k][a] += rel[a][(s, pid)] >= 0.9
    res = dict(category=CAT, runs=RUNS, per_type={}, net={})
    for k in KINDS:
        nc = int(Nc[k].sum())
        res["per_type"][k] = dict(n=nc, n_all_eligible=int(Nall[k].sum()),
                                  fail={a: float(F[k][a].sum() / nc) if nc else None for a in RUNS},
                                  standin_relaxes_ge_0_9={a: sat[k][a] for a in EXP})
    idx = np.random.default_rng(SEED).integers(0, n, (B, n))
    for X in EXP:
        dER = {k: 100 * (F[k][X].sum() - F[k]["d"].sum()) / Nall[k].sum() for k in KINDS}
        bER = {k: 100 * (F[k][X][idx].sum(1) - F[k]["d"][idx].sum(1)) / Nall[k][idx].sum(1) for k in KINDS}
        net, bnet = -(dER["i"] + dER["m"]) / 2, -(bER["i"] + bER["m"]) / 2
        res["net"][X] = dict(net_S_points=dict(value=float(net), ci=ci(bnet)),
                             shadow_gain=dict(value=float(-dER["i"]), ci=ci(-bER["i"])),
                             material_cost=dict(value=float(dER["m"]), ci=ci(bER["m"])))
        res["net"][X]["passes"] = bool(net > 0 and res["net"][X]["net_S_points"]["ci"][0] > -0.5)
    res["passes"] = all(v["passes"] for v in res["net"].values())
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    f = lambda d: f"{d['value']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"
    L = ["# d's confidence suppression inside the cone (train 60; DECISIONS e2c20ec)", "",
         "| type | n | fail d | fail cfg3 | fail c | cfg3 relaxes ≥ 0.9 | c relaxes ≥ 0.9 |", "|---|---|---|---|---|---|---|"]
    for k in KINDS:
        r = res["per_type"][k]
        L.append(f"| {k} | {r['n']} (of {r['n_all_eligible']}) | {100 * r['fail']['d']:.1f} % | {100 * r['fail']['cfg3']:.1f} % | "
                 f"{100 * r['fail']['c']:.1f} % | {r['standin_relaxes_ge_0_9']['cfg3']} | {r['standin_relaxes_ge_0_9']['c']} |")
    L += ["", "| stand-in | shadow gain −ΔER_i | material cost ΔER_m | net = −ΔS (S points) | passes |", "|---|---|---|---|---|"]
    for X, r in res["net"].items():
        L.append(f"| {X} | {f(r['shadow_gain'])} | {f(r['material_cost'])} | {f(r['net_S_points'])} | {r['passes']} |")
    L += ["", f"Rule (both stand-ins: net > 0, lower CI > −0.5): {'passes' if res['passes'] else 'fails'}"]
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
