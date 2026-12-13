#!/usr/bin/env python3
"""Pipeline study, Stage 2 ranking (DECISIONS 517cd6f, b58df71, 3d95598). Reads pipeline_eval.py's results.json for a
Stage 2 evaluation and the solve records; applies the registered rules:

  * stability: a second-derivative term x weight is tested only if all 12 images have both saves (stop at gap <= G and
    the 2x continuation); it is stable if |S(2x) - S(stop at G)| <= 0.5 points; ranked on its 2x solution;
  * first-derivative solves reuse Stage 1 and count by definition (except those blocked at Stage 1: e);
  * guards: the tolerance rule against configuration 3 (margin 0.5 points; stage kind weights) on the 2x solutions;
  * the Laplacian is reported, never carried;
  * stage rule over the ranked, unblocked, non-Laplacian combinations: top two by train S, plus a third within 0.5.
Also the shadow residual table: shadow-pair mean E and ER_i per term x weight against configuration 3 and against the
same weight's first-derivative solve, with paired CIs (points).

    python3 training/tools/pipeline_stage2.py <eval dir> <weights ...>     (plain python; reads JSON only)
"""

import json
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parents[3] / "pipeline_study" / "runs"
TERMS = ("hessian", "mix", "laplacian")
STAGE1_BLOCKED = {"e_sobel_cont.g_none.r_frozen"}
MARGIN, STAB = 0.5, 0.5


def gaps(run, stems):
    out = {}
    for s in stems:
        f = RUNS / run / s / f"{s}_optimum.json"
        if not f.exists():
            out[s] = None
            continue
        d = json.loads(f.read_text())
        out[s] = dict(gap=d.get("gap_rel"), it=d.get("it"), converged=d.get("converged"), cap=d.get("cap"),
                      stopG=d.get("stopG"))
    return out


def main():
    ev, weights = Path(sys.argv[1]), sys.argv[2:]
    res = json.loads((ev / "results.json").read_text())
    tr = res["scopes"]["train"]["runs"]
    stems = res["scopes"]["train"]["images"]
    fmt = lambda x: "–" if x is None else f"{x['value']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]"
    combos, L = {}, []
    for w in weights:
        fd = w
        combos[fd] = dict(weight=w, term="first-derivative", run=fd, S=tr[fd]["S"]["value"], stable=True, complete=True,
                          blocked=tr[fd].get("blocked_by", []) + (["stage1_guard"] if w in STAGE1_BLOCKED else []))
        for t in TERMS:
            r2, rg = f"{w}.l_{t}", f"{w}.l_{t}.stopG"
            g2, gg = gaps(r2, stems), gaps(rg, stems)
            complete = all(g2[s] is not None and gg[s] is not None for s in stems)
            dS = tr[r2]["S"]["value"] - tr[rg]["S"]["value"] if complete and r2 in tr and rg in tr else None
            combos[r2] = dict(weight=w, term=t, run=r2, S=tr[r2]["S"]["value"] if r2 in tr else None, S_stopG=tr[rg]["S"]["value"] if rg in tr else None,
                              dS_2x_minus_G=dS, complete=complete, stable=bool(complete and dS is not None and abs(dS) <= STAB),
                              blocked=tr[r2].get("blocked_by", []) if r2 in tr else ["missing"], gaps_2x=g2, gaps_G=gg)
    rankable = {k: c for k, c in combos.items() if c["stable"] and not c["blocked"]}
    order = sorted(rankable, key=lambda k: rankable[k]["S"])
    carry_pool = [k for k in order if combos[k]["term"] != "laplacian"]
    carry = carry_pool[:2]
    if len(carry_pool) > 2 and combos[carry_pool[2]]["S"] - combos[carry_pool[1]]["S"] <= 0.5:
        carry.append(carry_pool[2])
    # shadow residual
    shadow = {}
    for k, c in combos.items():
        if c["term"] == "first-derivative":
            continue
        cmp_ = res.get("compare", {}).get(f"{k} - {c['weight']}", {}).get("train", {})
        v = tr.get(k, {}).get("vs_ref", {})
        shadow[k] = dict(meanE_i=tr.get(k, {}).get("meanE_i", {}).get("value"),
                         vs_cfg3=dict(meanE_i=(dict(value=100 * v["meanE_i"]["value"], ci=[100 * x for x in v["meanE_i"]["ci"]]) if v else None),
                                      ER_i=(dict(value=100 * v["ER_i@0.30"]["value"], ci=[100 * x for x in v["ER_i@0.30"]["ci"]]) if v else None)),
                         vs_first_derivative=dict(meanE_i=cmp_.get("meanE_i"), ER_i=cmp_.get("ER_i")))
    out = dict(combos=combos, ranked_order=order, carry_pool=carry_pool, carry=carry, shadow=shadow,
               rules=dict(stability_points=STAB, margin_points=MARGIN, laplacian="never carried", stage1_blocked=sorted(STAGE1_BLOCKED)))
    (ev / "stage2_rank.json").write_text(json.dumps(out, indent=1, default=float))
    L += ["# Stage 2 ranking (registered rules: 517cd6f, b58df71, 3d95598)", "",
          "| combination | S (2×) | S (stop at G) | S(2×) − S(G) | all 12 have both saves | stable ≤ 0.5 | blocked by | max gap 2× | max gap at G |",
          "|---|---|---|---|---|---|---|---|---|"]
    mg = lambda g: "–" if not g else (f"{max(x['gap'] for x in g.values() if x and x['gap'] is not None):.2e}" if any(x and x["gap"] is not None for x in g.values()) else "–")
    for k, c in combos.items():
        L.append(f"| {k} | {c['S']:.2f} | {'–' if c.get('S_stopG') is None else format(c['S_stopG'], '.2f')} | "
                 f"{'–' if c.get('dS_2x_minus_G') is None else format(c['dS_2x_minus_G'], '+.2f')} | {c['complete']} | {c['stable']} | "
                 f"{', '.join(c['blocked']) or 'none'} | {mg(c.get('gaps_2x'))} | {mg(c.get('gaps_G'))} |")
    L += ["", f"Ranked (stable, unblocked) by train S: {order}", f"Carry pool (Laplacian excluded): {carry_pool}",
          f"**Stage rule carry (top two, third within 0.5): {carry}**", "",
          "## Shadow residual: shadow-pair mean E (100 × log units) and ER_i (points), 2× solutions", "",
          "| combination | mean E i | Δ mean E i vs configuration 3 | ΔER_i vs configuration 3 | Δ mean E i vs first-derivative | ΔER_i vs first-derivative |",
          "|---|---|---|---|---|---|"]
    for k, s in shadow.items():
        L.append(f"| {k} | {'–' if s['meanE_i'] is None else format(s['meanE_i'], '.4f')} | {fmt(s['vs_cfg3']['meanE_i'])} | {fmt(s['vs_cfg3']['ER_i'])} | "
                 f"{fmt(s['vs_first_derivative']['meanE_i'])} | {fmt(s['vs_first_derivative']['ER_i'])} |")
    (ev / "stage2_rank.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
