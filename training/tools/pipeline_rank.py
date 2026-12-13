#!/usr/bin/env python3
"""Pipeline study, Stage 3 and Stage 4 ranking (METRICS.md "Addendum: Stage 3 (geometry), Stage 4 (regions) and the
loss-term re-rank on 60"; DECISIONS 5b42734). Reads pipeline_eval.py's results.json and the solve records.

    python3 training/tools/pipeline_rank.py stage3 <eval dir>
    python3 training/tools/pipeline_rank.py stage4 <eval dir> <carried run> [<carried run> ...]

Rules: first-derivative solves count by definition; mix runs (<run>.l_mix with <run>.l_mix.stopG) are ranked on the 2x
solution only if every image has both saves and |S(2x) - S(G)| <= 0.5 points; guards = the tolerance rule against
configuration 3 (continuous errors; Stage 3 also leak). Stage rule: top two by train S, a third within 0.5.
Stage 4, per carried combination with its frozen-region solve as reference: a region arm qualifies if long-range improves
(paired CI entirely below 0), the lower CI bound of dS vs the reference <= 0.5, the continuous guards pass, and (mix)
it is stable; the lowest long-range qualifier wins, else frozen stays; then the stage rule over the winners.
"""

import json
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parents[3] / "pipeline_study" / "runs"
PRESCREEN = Path(__file__).resolve().parents[2] / "edge_pipeline" / "outputs" / "pipeline_study" / "geom_prescreen" / "results.json"
CONT = ("meanE_i", "meanE_m", "meanE_s_random", "meanE_d_R", "leakfrac_i", "leakfrac_m")
GEOMS = ("none", "depth", "depthfold", "full")
f2 = lambda x: "–" if x is None else f"{x['value']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]"


def has_both(run, stems):
    return all((RUNS / run / s / f"{s}_optimum.json").exists() and (RUNS / f"{run}.stopG" / s / f"{s}_optimum.json").exists() for s in stems)


def max_gap(run, stems):
    g = [json.loads((RUNS / run / s / f"{s}_optimum.json").read_text()).get("gap_rel") for s in stems
         if (RUNS / run / s / f"{s}_optimum.json").exists()]
    g = [x for x in g if x is not None]
    return max(g) if g else None


def status(res, run, stems, guard):
    tr = res["scopes"]["train"]["runs"]
    c = dict(run=run, S=tr[run]["S"]["value"], term="mix" if run.endswith(".l_mix") else "first-derivative",
             blocked=[g for g in tr[run].get("blocked_by", []) if g in guard], max_gap=max_gap(run, stems))
    if c["term"] == "mix":
        both = has_both(run, stems)
        g = f"{run}.stopG"
        c.update(S_stopG=tr[g]["S"]["value"] if g in tr else None, complete=both, max_gap_G=max_gap(g, stems))
        c["dS_2x_minus_G"] = c["S"] - c["S_stopG"] if both and c["S_stopG"] is not None else None
        c["stable"] = bool(both and c["dS_2x_minus_G"] is not None and abs(c["dS_2x_minus_G"]) <= 0.5)
    else:
        c.update(stable=True, complete=True)
    return c


def stage_rule(cands):
    order = sorted(cands, key=lambda k: cands[k]["S"])
    carry = order[:2]
    if len(order) > 2 and cands[order[2]]["S"] - cands[order[1]]["S"] <= 0.5:
        carry.append(order[2])
    return order, carry


def headline_rows(res, runs, scopes=("train", "the42", "the38", "train_without_075")):
    L = ["| scope | run | S | ΔS vs cfg3 | ΔER_i | ΔER_m | Δleak | Δlong-range | mean E i | Δ mean E i |", "|---|---|---|---|---|---|---|---|---|---|"]
    for sc in scopes:
        R = res["scopes"].get(sc, {}).get("runs", {})
        for r in runs:
            if r not in R:
                continue
            v, d = R[r], R[r].get("vs_ref")
            g = lambda k, s=100.0: None if not d else dict(value=s * d[k]["value"], ci=[s * x for x in d[k]["ci"]])
            L.append(f"| {sc} | {r} | {v['S']['value']:.2f} | {f2(g('S', 1.0))} | {f2(g('ER_i@0.30'))} | {f2(g('ER_m@0.30'))} | "
                     f"{f2(g('ER_s_random@0.30'))} | {f2(g('ER_d_R@0.30'))} | {v['meanE_i']['value']:.4f} | {f2(g('meanE_i'))} |")
    return L


def stage3(ev):
    res = json.loads((ev / "results.json").read_text())
    stems = res["scopes"]["train"]["images"]
    pre = json.loads(PRESCREEN.read_text())["scopes"]["train"]["arms"]["d_soft_conf"]
    runs, combos = [], {}
    for g in GEOMS:
        for term in ("", ".l_mix"):
            r = f"d_soft_conf.g_{g}.r_frozen{term}"
            runs.append(r)
            combos[r] = status(res, r, stems, CONT + ("leak",))
            combos[r]["geometry"] = g
            if g != "none":
                x = pre["geoms"][g]
                combos[r]["prescreen"] = dict(new_i_0p50=x["newly"]["0.50"]["i"]["share"], new_m_0p50=x["newly"]["0.50"]["m"]["share"],
                                              d_auc=x["d_auc"]["value"], d_mfr=x["d_mfr"]["value"])
    cand = {k: c for k, c in combos.items() if c["stable"] and not c["blocked"]}
    order, carry = stage_rule(cand)
    out = dict(combos=combos, ranked=order, carry=carry)
    (ev / "stage3_rank.json").write_text(json.dumps(out, indent=1, default=float))
    L = ["# Stage 3 ranking (geometry; DECISIONS 5b42734)", "",
         "| combination | S | S(2×) − S(G) | stable | blocked by | pre-screen: new i / m at ρ 0.5 (%) | pre-screen ΔAUC | pre-screen Δ matched m FR |",
         "|---|---|---|---|---|---|---|---|"]
    for k, c in combos.items():
        p = c.get("prescreen")
        L.append(f"| {k} | {c['S']:.2f} | {'–' if c.get('dS_2x_minus_G') is None else format(c['dS_2x_minus_G'], '+.2f')} | {c['stable']} | "
                 f"{', '.join(c['blocked']) or 'none'} | {'–' if not p else f'{100*p['new_i_0p50']:.1f} / {100*p['new_m_0p50']:.1f}'} | "
                 f"{'–' if not p else format(p['d_auc'], '+.3f')} | {'–' if not p else format(p['d_mfr'], '+.3f')} |")
    L += ["", f"Ranked (stable, unblocked) by train S: {order}", f"**Stage 3 carry: {carry}**", "", "## Headline errors, split, shadow residual (against configuration 3)", ""]
    L += headline_rows(res, runs)
    L += ["", "## Against the same term at geometry none (paired, train)", "", "| comparison | ΔS | ΔER_i | ΔER_m | Δ mean E i | Δlong-range |", "|---|---|---|---|---|---|"]
    for nm, by in res.get("compare", {}).items():
        d = by.get("train")
        if d:
            L.append(f"| {nm} | {f2(d['split'])} | {f2(d['ER_i'])} | {f2(d['ER_m'])} | {f2(d['meanE_i'])} | {f2(d['long_range'])} |")
    (ev / "stage3_rank.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def stage4(ev, carried):
    res = json.loads((ev / "results.json").read_text())
    stems = res["scopes"]["train"]["images"]
    cmp_ = res.get("compare", {})
    winners, detail, runs = {}, {}, []
    for c in carried:
        ref = c
        arms = [c.replace(".r_frozen", f".r_{r}") for r in ("cand", "candlink")]
        runs += [ref] + arms
        rows = {}
        for a in arms:
            s = status(res, a, stems, CONT)
            d = cmp_.get(f"{a} - {ref}", {}).get("train", {})
            lr, sp = d.get("long_range"), d.get("split")
            s.update(vs_reference=dict(long_range=lr, split=sp),
                     long_range_improves=bool(lr and lr["ci"][1] is not None and lr["ci"][1] < 0),
                     split_tolerance_ok=bool(sp and sp["ci"][0] is not None and sp["ci"][0] <= 0.5),
                     long_range=100 * res["scopes"]["train"]["runs"][a]["ER_d_R@0.30"]["value"])
            s["qualifies"] = s["long_range_improves"] and s["split_tolerance_ok"] and not s["blocked"] and s["stable"]
            rows[a] = s
        q = sorted([a for a, s in rows.items() if s["qualifies"]], key=lambda a: rows[a]["long_range"])
        winners[c] = q[0] if q else ref
        detail[c] = dict(reference=status(res, ref, stems, CONT), arms=rows, qualifying=q, winner=winners[c])
    cand = {w: status(res, w, stems, CONT) for w in winners.values()}
    order, carry = stage_rule(cand)
    out = dict(per_combination=detail, winners=winners, ranked=order, carry=carry)
    (ev / "stage4_rank.json").write_text(json.dumps(out, indent=1, default=float))
    L = ["# Stage 4 ranking (regions; long-range co-primary; DECISIONS 5b42734)", "",
         "| carried combination | region arm | S | Δlong-range vs reference | ΔS vs reference | LR improves | split tolerance | blocked | stable | qualifies |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for c, dd in detail.items():
        L.append(f"| {c} | frozen (reference) | {dd['reference']['S']:.2f} | – | – | – | – | {', '.join(dd['reference']['blocked']) or 'none'} | {dd['reference']['stable']} | – |")
        for a, s in dd["arms"].items():
            L.append(f"| {c} | {a.split('.r_')[1].split('.')[0]} | {s['S']:.2f} | {f2(s['vs_reference']['long_range'])} | {f2(s['vs_reference']['split'])} | "
                     f"{s['long_range_improves']} | {s['split_tolerance_ok']} | {', '.join(s['blocked']) or 'none'} | {s['stable']} | {s['qualifies']} |")
        L.append(f"| {c} | **winner: {dd['winner']}** | | | | | | | | |")
    L += ["", f"Ranked winners by train S: {order}", f"**Stage 4 carry: {carry}**", "", "## Headline errors, split, shadow residual (against configuration 3)", ""]
    L += headline_rows(res, runs)
    L += ["", "## Long-range error on the 42: glossy vs non-glossy (points)", "", "| run | glossy | non-glossy |", "|---|---|---|"]
    for r in runs:
        g = res["scopes"].get("the42_glossy", {}).get("runs", {}).get(r)
        n = res["scopes"].get("the42_non_glossy", {}).get("runs", {}).get(r)
        p = lambda v: "–" if not v else f"{100 * v['ER_d_R@0.30']['value']:.1f} [{100 * v['ER_d_R@0.30']['ci'][0]:.1f}, {100 * v['ER_d_R@0.30']['ci'][1]:.1f}]"
        L.append(f"| {r} | {p(g)} | {p(n)} |")
    (ev / "stage4_rank.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


PROXY = {  # reflection-sizing 541a234 (DECISIONS): est. dsplit / dlong-range vs frozen; different-material d pairs in one group (of 40)
    "v1_cand_c0.10_a200": (-0.19, -6.52, 13), "v1_cand_c0.08_a50": (-0.53, -4.68, 10), "v2_cand_c0.10_a200_g0.7": (-0.81, -2.91, 8),
    "v2_frozen_c0.10_a200_g0.7": (0.04, -3.61, 11), "v3_frozen_tier2_c0.06_a200": (0.26, -3.73, 13), "split_cand_far0.15": (-0.68, -2.85, 8),
    "split_cand_far0.20": (-0.70, -3.04, 8), "split_frozen_far0.15": (0.12, -3.92, 10), "split_frozen_far0.20": (0.03, -4.36, 11),
    "v4_frozen": (0.39, -4.74, 11), "v2b_cand_c0.10_a200_g0.7": (-0.60, -3.61, 9), "v2b_cand_c0.15_a200_g0.7": (-0.59, -4.62, 9), "cand": (None, None, 6), "candlink": (-0.55, -2.78, 10), "frozen": (None, None, 8)}


def variants(ev, ref, arms, carry_rule=True):
    """Stage 4 rule against ref for each arm; carry = the qualifying arm with the lowest S, plus the second within 0.5."""
    res = json.loads((ev / "results.json").read_text())
    stems = res["scopes"]["train"]["images"]
    tr = res["scopes"]["train"]["runs"]
    rows = {}
    for a in arms:
        s = status(res, a, stems, CONT)
        d = res.get("compare", {}).get(f"{a} - {ref}", {}).get("train", {})
        lr, sp = d.get("long_range"), d.get("split")
        v = a.split(".r_")[1]
        s.update(variant=v, vs_reference=dict(long_range=lr, split=sp, ER_i=d.get("ER_i"), ER_m=d.get("ER_m")),
                 long_range_improves=bool(lr and lr["ci"][1] is not None and lr["ci"][1] < 0),
                 split_tolerance_ok=bool(sp and sp["ci"][0] is not None and sp["ci"][0] <= 0.5),
                 long_range=100 * tr[a]["ER_d_R@0.30"]["value"], proxy=PROXY.get(v))
        s["qualifies"] = s["long_range_improves"] and s["split_tolerance_ok"] and not s["blocked"] and s["stable"]
        rows[a] = s
    q = sorted([a for a in arms if rows[a]["qualifies"]], key=lambda a: rows[a]["S"])
    # amended screen (owner): point estimates on the 12 -- long-range change < 0, split change <= +0.5, not blocked;
    # carry the two lowest S (ties: larger long-range gain, then arm order) plus the largest long-range gain (max 3)
    for a in arms:
        lr, sp = rows[a]["vs_reference"]["long_range"], rows[a]["vs_reference"]["split"]
        rows[a]["point_eligible"] = bool(lr and sp and lr["value"] < 0 and sp["value"] <= 0.5 and not rows[a]["blocked"])
    pe = sorted([a for a in arms if rows[a]["point_eligible"]],
                key=lambda a: (rows[a]["S"], rows[a]["vs_reference"]["long_range"]["value"], arms.index(a)))
    carry_points = pe[:2]
    if pe:
        best_lr = min(pe, key=lambda a: (rows[a]["vs_reference"]["long_range"]["value"], arms.index(a)))
        if best_lr not in carry_points:
            carry_points.append(best_lr)
    carry = q[:1] + ([q[1]] if len(q) > 1 and rows[q[1]]["S"] - rows[q[0]]["S"] <= 0.5 else [])
    out = dict(reference=status(res, ref, stems, CONT), arms=rows, qualifying=q, carry=carry, point_eligible=pe, carry_points=carry_points)
    (ev / "variants_rank.json").write_text(json.dumps(out, indent=1, default=float))
    L = [f"# Region arms against {ref} (Stage 4 rule; DECISIONS 33b5d49)", "",
         "| arm | S | ΔS vs frozen [CI] (proxy) | Δlong-range vs frozen [CI] (proxy) | ΔER_i | ΔER_m | LR improves | split tol. | blocked | qualifies (full rule) | point-eligible | diff-material d (of 40) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    pr = lambda x: "" if x is None else f" ({x:+.2f})"
    for a, s in rows.items():
        p = s["proxy"] or (None, None, None)
        L.append(f"| {s['variant']} | {s['S']:.2f} | {f2(s['vs_reference']['split'])}{pr(p[0])} | {f2(s['vs_reference']['long_range'])}{pr(p[1])} | "
                 f"{f2(s['vs_reference']['ER_i'])} | {f2(s['vs_reference']['ER_m'])} | {s['long_range_improves']} | {s['split_tolerance_ok']} | "
                 f"{', '.join(s['blocked']) or 'none'} | {s['qualifies']} | {s['point_eligible']} | {'–' if p[2] is None else p[2]} |")
    L += ["", f"Reference {ref}: S {out['reference']['S']:.2f}", f"Qualifying under the full Stage 4 rule, by S: {q}; full-rule carry {carry}",
          f"Point-eligible (amended 12-image screen), by S: {pe}", f"**Amended screen carry (12 -> 60): {carry_points}**", "",
          "## Per scope (against configuration 3)", ""]
    L += headline_rows(res, [ref] + arms)
    L += ["", "## Long-range error on the 42: glossy vs non-glossy (points)", "", "| run | glossy | non-glossy |", "|---|---|---|"]
    for r in [ref] + arms:
        g = res["scopes"].get("the42_glossy", {}).get("runs", {}).get(r)
        n = res["scopes"].get("the42_non_glossy", {}).get("runs", {}).get(r)
        pp = lambda v: "–" if not v else f"{100 * v['ER_d_R@0.30']['value']:.1f} [{100 * v['ER_d_R@0.30']['ci'][0]:.1f}, {100 * v['ER_d_R@0.30']['ci'][1]:.1f}]"
        L.append(f"| {r} | {pp(g)} | {pp(n)} |")
    (ev / "variants_rank.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "stage3":
        stage3(Path(sys.argv[2]))
    elif sys.argv[1] == "variants":
        variants(Path(sys.argv[2]), sys.argv[3], sys.argv[4:])
    else:
        stage4(Path(sys.argv[2]), sys.argv[3:])
