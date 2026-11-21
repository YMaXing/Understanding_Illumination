#!/usr/bin/env python3
"""Render outputs/dperp/p2x_results.json (S_A / theta channels, re-tuned baseline) as markdown (aggregates only).

    illumination_edge/run.sh dperp/p2x_md.py > outputs/dperp/p2x_section.md
"""
import json

import dpcommon as P

R = json.loads((P.OUT / "p2x_results.json").read_text())
RATES = ["1%", "2%", "5%", "10%", "15%", "20%", "30%", "43%"]
LABEL = {"sa_rep": "S_A REPLACE (primary test of Maxwell's cue)", "sa_or": "S_A OR (secondary: S_A added as a channel)",
         "th_rep": "θ REPLACE (exploratory, post hoc; not adoption-eligible on dev alone)",
         "th_or": "θ OR (exploratory, post hoc; not adoption-eligible on dev alone)",
         "dre": "Re-tuned current D(0.06), H29 fine threshold only (fair baseline)"}
ci = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]"


def main():
    L = ["#### Out-of-sample (leave-one-image-out selection by pass/fail D(0.25); nested image bootstrap, 2000 draws)", "",
         "| family | form | Δrecall | Δconfusion | D(0.25) | D(0.5) | D(0.25) − re-tuned | D(0.5) − re-tuned | outcome vs working default |",
         "|---|---|---|---|---|---|---|---|---|"]
    for fam, e in R["loio"].items():
        for form in ("pass/fail", "continuous"):
            x = e[form]
            L.append(f"| {LABEL[fam]} | {form} | {ci(x['d_recall'])} | {ci(x['d_conf'])} | {ci(x['D(0.25)'])} | {ci(x['D(0.5)'])} | "
                     f"{ci(x['D(0.25)_minus_retuned']) if 'D(0.25)_minus_retuned' in x else '—'} | "
                     f"{ci(x['D(0.5)_minus_retuned']) if 'D(0.5)_minus_retuned' in x else '—'} | "
                     f"{e['outcome_vs_working_default'] if form == 'pass/fail' else '(secondary)'} |")
    L += ["", "Selections (LOIO: how often each grid point was chosen for a held-out image; full-46: the threshold chosen on all 46, "
          "**selected on dev**):", ""]
    for fam, e in R["loio"].items():
        cnt = ", ".join(f"{RATES[i]} (t {e['thresholds'][i]:.4g}): {c}" for i, c in enumerate(e["loio_selected_counts"].values()) if c)
        s = e["selected_on_dev_full46"]
        L.append(f"- **{LABEL[fam]}:** LOIO picks {cnt}. Full-46 pick: {RATES[s['index']]} rate, t = {s['t']:.5g} (selected on dev).")
    L += ["", "#### D(0.25) vs threshold (in-sample, every grid arm vs the working default; |s(4)|-weighted; 95% image bootstrap)", ""]
    for fam, e in R["loio"].items():
        L += [f"**{LABEL[fam]}**", "",
              "| i/b rate | t | Δrecall p/f | Δconf p/f | D(0.25) p/f | D(0.5) p/f | D(0.25) continuous | D(0.25) p/f without 037 |",
              "|---|---|---|---|---|---|---|---|"]
        for i, arm in enumerate(e["arms"]):
            a = R["per_arm"][arm]
            p, c, n = a["pooled"]["pass/fail"], a["pooled"]["continuous"], a["pooled_no037"]["pass/fail"]
            L.append(f"| {RATES[i]} | {e['thresholds'][i]:.5g} | {ci(p['d_recall'])} | {ci(p['d_conf'])} | {ci(p['D(0.25)'])} | {ci(p['D(0.5)'])} | "
                     f"{ci(c['D(0.25)'])} | {ci(n['D(0.25)'])} |")
        L.append("")
    L += ["#### Breakdowns per arm (pass/fail, point estimates; CIs in `outputs/dperp/p2x_results.json`)", ""]
    for fam, e in R["loio"].items():
        L += [f"**{LABEL[fam]}**", "",
              "| i/b rate | Δconf lightness-like | Δconf chromatic | D(0.25) glossy 21 | D(0.25) non-glossy 25 | Δrecall by |d∥| tertile T1 / T2 / T3 | "
              "Δconf lightness / chromatic without 037 | images with D(0.25) < 0 |", "|---|---|---|---|---|---|---|---|"]
        for i, arm in enumerate(e["arms"]):
            a = R["per_arm"][arm]
            s = a["conf_by_m_stratum"]
            tr = a["recall_by_dpar_tertile"]["rows"]
            neg = sum(v["pass/fail"]["D025"] < 0 for v in a["per_image"].values())
            L.append(f"| {RATES[i]} | {s['all|lightness|pass/fail']['d_conf'][0]:+.3f} | {s['all|chromatic|pass/fail']['d_conf'][0]:+.3f} | "
                     f"{a['glossy']['pass/fail']['D(0.25)'][0]:+.4f} | {a['non_glossy']['pass/fail']['D(0.25)'][0]:+.4f} | "
                     f"{tr['all|T1|pass/fail']['d_recall'][0]:+.3f} / {tr['all|T2|pass/fail']['d_recall'][0]:+.3f} / {tr['all|T3|pass/fail']['d_recall'][0]:+.3f} | "
                     f"{s['no037|lightness|pass/fail']['d_conf'][0]:+.3f} / {s['no037|chromatic|pass/fail']['d_conf'][0]:+.3f} | {neg} of {len(a['per_image'])} |")
        L.append("")
    L += ["#### By image: the full-46 selected arm of each S_A family (pass/fail D(0.25), point estimates)", ""]
    sa = [f for f in ("sa_rep", "sa_or", "dre")]
    arms = {f: R["loio"][f]["arms"][R["loio"][f]["selected_on_dev_full46"]["index"]] for f in sa}
    L += ["| set | image | " + " | ".join(f"{f} ({RATES[R['loio'][f]['selected_on_dev_full46']['index']]})" for f in sa) + " |",
          "|---|---|" + "---|" * len(sa)]
    for k in R["per_arm"][arms["sa_rep"]]["per_image"]:
        s_, im = k.split("|")
        L.append(f"| {s_} | {im} | " + " | ".join(f"{R['per_arm'][arms[f]]['per_image'][k]['pass/fail']['D025']:+.3f}" for f in sa) + " |")
    print("\n".join(L))


if __name__ == "__main__":
    main()
