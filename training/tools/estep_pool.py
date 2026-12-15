#!/usr/bin/env python3
"""Pipeline study, e_step evaluation (DECISIONS 888b9a8), step 3: on the 12 screening images, from pipeline_eval's rows
(eval/estep_train) and the pair relaxations (eval/estep/pair_relax.json), with pipeline_eval's own scope_block / paired:

  per arm      S, ER_i, ER_m, leak, long-range at tau* (configuration 3 = a_cfg3.snapshot20k, e = e_sobel_cont)
  paired       each setting - e and each setting - configuration 3: dS, dER_i, dER_m, dleak, dlong-range, d mean E i
  shadow       eligible i pairs at tau*: share relaxed only [0.5, 0.9) and >= 0.9, each group's failure rate
  material     eligible m pairs at tau* newly relaxed (>= 0.5 under the setting, < 0.5 under e; and the same at 0.9):
               count, share, failing at tau* under the setting and under e
  criterion    (owner) dS (setting - e) CI entirely below 0 and dER_i (setting - e) below 0 -> propose val-20 solves
grade env:  training/grade.sh tools/estep_pool.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_eval as PE  # noqa: E402

EV = PE.SHARED / "eval"
OUT = EV / "estep"
CFG3, E = "a_cfg3.snapshot20k", "e_sobel_cont"
SETTINGS = ["e_step_r03_k08", "e_step_r03_k16", "e_step_r05_k08", "e_step_r05_k16"]
RUNS = [CFG3, E] + SETTINGS
TS = "0.30"


def main():
    rows = json.loads((EV / "estep_train" / "rows.json").read_text())
    stems = json.loads(PE.SETS.read_text())["sets"]["screen12"]
    if sorted(rows[E]) != sorted(stems) or any(sorted(rows[r]) != sorted(stems) for r in RUNS):
        raise SystemExit("rows do not cover exactly the 12 screening images")
    rel = json.loads((OUT / "pair_relax.json").read_text())
    exp = json.loads((PE.CM.CODEBASE / "edge_pipeline" / "outputs" / "pipeline_study" / "weights" / "export_pairs.json").read_text())
    val_of = {CFG3: lambda s: {r["id"]: r["value"] for r in exp[s]["a_cfg3"]},
              **{x: (lambda s, x=x: {r["id"]: r["value"] for r in rel[s][x]}) for x in RUNS[1:]}}
    res = dict(images=stems, block=PE.scope_block(rows, list(RUNS), stems, CFG3, None, "weights"), compare={}, shadow={}, material={})
    for x in SETTINGS:
        for y in (E, CFG3):
            res["compare"][f"{x} - {y}"] = PE.paired(rows, x, y, stems)
    # eligibility at tau* must not depend on the run (same pairs counted for every arm)
    el = {r: {(s, x["id"]) for s in stems for x in rows[r][s] if x[f"el{TS}"]} for r in RUNS}
    res["eligibility_same_across_runs"] = all(el[r] == el[E] for r in RUNS)
    for arm in RUNS:
        n = n_part = f_part = n_full = f_full = 0
        for s in stems:
            v = val_of[arm](s)
            for x in rows[arm][s]:
                if x["kind"] != "i" or not x[f"el{TS}"]:
                    continue
                n += 1
                r = v[x["id"]]
                if 0.5 <= r < 0.9:
                    n_part += 1
                    f_part += x[f"fail{TS}"]
                elif r >= 0.9:
                    n_full += 1
                    f_full += x[f"fail{TS}"]
        res["shadow"][arm] = dict(n_i=n, n_partial=n_part, share_partial=n_part / n, fail_partial=f_part / max(n_part, 1),
                                  n_ge_0_9=n_full, share_ge_0_9=n_full / n, fail_ge_0_9=f_full / max(n_full, 1))
    fail_of = lambda arm, s: {x["id"]: x[f"fail{TS}"] for x in rows[arm][s]}
    for arm in SETTINGS:
        out = {}
        for thr in (0.5, 0.9):
            n_m = k = f_set = f_e = 0
            for s in stems:
                va, ve, fa, fe = val_of[arm](s), val_of[E](s), fail_of(arm, s), fail_of(E, s)
                for x in rows[arm][s]:
                    if x["kind"] != "m" or not x[f"el{TS}"]:
                        continue
                    n_m += 1
                    if va[x["id"]] >= thr and ve[x["id"]] < thr:
                        k += 1
                        f_set += fa[x["id"]]
                        f_e += fe[x["id"]]
            out[f"ge_{thr}"] = dict(n_m=n_m, newly=k, share=k / n_m, fail_under_setting=f_set, fail_under_e=f_e)
        res["material"][arm] = out
    crit = {}
    for x in SETTINGS:
        d = res["compare"][f"{x} - {E}"]
        crit[x] = dict(dS_ci_below_0=bool(d["split"]["ci"][1] < 0), dER_i_below_0=bool(d["ER_i"]["value"] < 0))
        crit[x]["met"] = crit[x]["dS_ci_below_0"] and crit[x]["dER_i_below_0"]
    res["criterion"] = crit
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    f = lambda d, sc=1.0: f"{d['value'] * sc:+.2f} [{d['ci'][0] * sc:+.2f}, {d['ci'][1] * sc:+.2f}]"
    B = res["block"]["runs"]
    L = ["# e_step on the 12 screening images (train; registration 888b9a8)", "",
         "| run | S | ER_i | ER_m | Leak | Long-range | blocked (vs cfg3) |", "|---|---|---|---|---|---|---|"]
    for r in RUNS:
        b = B[r]
        L.append(f"| {r} | {b['S']['value']:.2f} | {100 * b['ER_i@0.30']['value']:.2f} | {100 * b['ER_m@0.30']['value']:.2f} | "
                 f"{100 * b['ER_s_random@0.30']['value']:.2f} | {100 * b['ER_d_R@0.30']['value']:.2f} | {b.get('blocked_by', '')} |")
    L += ["", "| pair | ΔS | ΔER_i | ΔER_m | Δleak | Δlong-range | Δ mean E i |", "|---|---|---|---|---|---|---|"]
    for k, d in res["compare"].items():
        L.append(f"| {k} | {f(d['split'])} | {f(d['ER_i'])} | {f(d['ER_m'])} | {f(d['leak'])} | {f(d['long_range'])} | {f(d['meanE_i'])} |")
    L += ["", "| arm | eligible i | relaxed only 0.5–0.9 | its fail rate | relaxed ≥ 0.9 | its fail rate |", "|---|---|---|---|---|---|"]
    for arm, v in res["shadow"].items():
        L.append(f"| {arm} | {v['n_i']} | {100 * v['share_partial']:.1f} % ({v['n_partial']}) | {100 * v['fail_partial']:.1f} % | "
                 f"{100 * v['share_ge_0_9']:.1f} % ({v['n_ge_0_9']}) | {100 * v['fail_ge_0_9']:.1f} % |")
    L += ["", "| setting | eligible m | newly ≥ 0.5 (vs e) | failing (setting / e) | newly ≥ 0.9 | failing (setting / e) |", "|---|---|---|---|---|---|"]
    for arm, v in res["material"].items():
        a, b = v["ge_0.5"], v["ge_0.9"]
        L.append(f"| {arm} | {a['n_m']} | {a['newly']} ({100 * a['share']:.1f} %) | {a['fail_under_setting']} / {a['fail_under_e']} | "
                 f"{b['newly']} ({100 * b['share']:.1f} %) | {b['fail_under_setting']} / {b['fail_under_e']} |")
    L += ["", f"eligibility at tau* the same for every run: {res['eligibility_same_across_runs']}",
          "criterion (dS vs e CI < 0 and dER_i vs e < 0): " + ", ".join(f"{k} {'met' if v['met'] else 'not met'}" for k, v in crit.items())]
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
