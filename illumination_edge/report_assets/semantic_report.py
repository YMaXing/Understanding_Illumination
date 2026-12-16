"""Semantic class boundaries as material edges, step 5 report (owner 2026-12-15; information only; val only; any numpy env):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

Needs: OUT/semantic/work/plan.json (semantic_jobs.py), the solves under OUT/semantic/solves/<cell>_<split|split_edge>/<stem>/
(semantic_solve.py), OUT/work/grades_semantic.json (`mt_grade.py semantic`), OUT/semantic/a4/part1.csv
(`mt_a4.py OUT/semantic/solves OUT/semantic/a4`) and OUT/work/stored_convergence.json (anchor follow-up).
Per arm (cell x sub-variant), beside the stored configuration 3 control: eligible passes at tau 0.30 of shadow (i),
material (m; all and lightness-like separately, Study 1 class from OUT/sizing/work/link.json) and distant same-material
(d_R) pairs, pooled and per image; the A4 Part 2 measures (L's share of the inside - ring darkening, R offset vs ring);
final relative gap and iterations per solve. Reused images (plan.json) take the stored solve, or for split_edge the
split solve. Splits with more regions than the solver's padding (R_PAD 384) were solved at R_PAD 1024
(semantic_solve_rpad.py; parity on stored adke_neel_026 reported); an image not solved in the time box counts with the
stored solve, is flagged UNSOLVED, and a same-images table compares solved images only.
Success criterion (owner, fixed before any solve): lightness-like m passes rise by >= 10 pooled, shadow passes fall by
<= 2, and total passes (i + m + d_R) rise.
Writes OUT/semantic/report.md, report.json, per_image.csv.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402
import semantic_common as SC  # noqa: E402

KEYS = ("i", "m", "m_light", "d_R")
SUBS = ("split", "split_edge")


def passes(g, light):
    out = {k: [0, 0] for k in KEYS}
    for pid, p in g["pairs"].items():
        if not p["eligible"] or p["kind"] not in ("i", "m", "d_R"):
            continue
        ks = [p["kind"]] + (["m_light"] if p["kind"] == "m" and pid in light else [])
        for k in ks:
            out[k][0] += int(p["passed"])
            out[k][1] += 1
    return out


def solve_info(d, stem):
    j = json.loads((Path(d) / f"{stem}_optimum.json").read_text())
    gap = j.get("gap_rel", j.get("gap", {}).get("rel") if isinstance(j.get("gap"), dict) else j.get("gap"))
    return dict(it=j.get("it"), gap=gap, converged=j.get("converged"))


def main():
    P = json.loads((SC.SEM / "work" / "plan.json").read_text())
    plan, cells = P["plan"], P["cells"]
    grades = json.loads((MT.OUT / "work" / "grades_semantic.json").read_text())["grades"]
    a4 = list(csv.DictReader(open(SC.SEM / "a4" / "part1.csv")))
    link = json.loads((MT.OUT / "sizing" / "work" / "link.json").read_text())
    conv = {x["stem"]: x for x in json.loads((MT.OUT / "work" / "stored_convergence.json").read_text())["cfg3"]}
    S = SC.stems()
    import re
    rpad = set()                     # solves run at R_PAD 1024: every job line in the R_PAD 1024 logs
    for lf in [SC.SEM / "parity_rpad1024.log"] + sorted(SC.SEM.glob("solves_rpad_t*.log")):
        if lf.exists():
            rpad |= set(re.findall(r"^(\S+/\S+) it \d+ P/N .* lam", lf.read_text(), re.M))
    parity = None
    pdir = SC.SEM / "parity_rpad1024" / "adke_neel_026"
    if (pdir / "adke_neel_026_optimum.npz").exists():
        import numpy as np
        a = np.load(pdir / "adke_neel_026_optimum.npz")
        b = np.load(MT.stored_run("cfg3", "adke_neel_026") / "adke_neel_026_optimum.npz")
        g = grades["adke_neel_026"].get("parity_rpad1024")
        parity = dict(max_abs_dlogR=float(np.abs(a["log_R"].astype(np.float64) - b["log_R"]).max()),
                      max_abs_dlogL=float(np.abs(a["log_L"].astype(np.float64) - b["log_L"]).max()),
                      calls_changed=(None if g is None else sum(g["pairs"][k]["passed"] != v["passed"] or g["pairs"][k]["eligible"] != v["eligible"]
                                                               for k, v in grades["adke_neel_026"]["stored_cfg3"]["pairs"].items())))
    light = {s: {k for k, a in link[s]["angle"].items() if a["cls"] == "lightness"} for s in S}

    def a4row(stem, obj, arm):
        for r in a4:
            if r["stem"] == stem and r["object"] == obj and r["arm"] == arm:
                ls = float(r["L_share_grey"]) if r["L_share_grey"] not in ("", "nan") else None
                ro = (float(r["R_in_grey"]) - float(r["R_ring_grey"])) if r["R_ring_grey"] not in ("", "nan") else None
                return dict(L_share=ls, R_offset=ro)
        return None

    st = {s: passes(grades[s]["stored_cfg3"], light[s]) for s in S}
    tot = lambda pi: {k: sum(pi[s][k][0] for s in S) for k in KEYS}  # noqa: E731
    st_tot = tot(st)
    all3 = lambda t: t["i"] + t["m"] + t["d_R"]  # noqa: E731
    objs = [(s, o) for s in MT.GLOSS_POLYS for o in MT.GLOSS_POLYS[s] if s in S]
    res = dict(stored=dict(passes=st_tot, all=all3(st_tot), a4={f"{s}/{o}": a4row(s, o, "cfg3") for s, o in objs}), arms={},
               parity_rpad1024=parity, rpad1024_jobs=sorted(rpad))
    rows = []
    for cell in cells:
        for sub in SUBS:
            arm = f"{cell}_{sub}"
            pi, gaps, src = {}, {}, {}
            for s in S:
                r = plan[cell][s]["a" if sub == "split" else "b"]
                reuse = r["reuse"]
                if sub == "split_edge" and reuse == "a":
                    reuse = plan[cell][s]["a"]["reuse"] or "a"
                if reuse == "stored":
                    pi[s], gaps[s], src[s] = st[s], dict(it=conv[s]["it"], gap=conv[s]["gap"], converged=conv[s]["conv"]), "stored"
                else:
                    name = arm if reuse is None else f"{cell}_split"
                    if name not in grades[s]:            # not solved in the time box: stored solve counted, flagged
                        pi[s], gaps[s], src[s] = st[s], dict(it=conv[s]["it"], gap=conv[s]["gap"], converged=conv[s]["conv"]), "UNSOLVED"
                    else:
                        pi[s] = passes(grades[s][name], light[s])
                        gaps[s] = solve_info(SC.SEM / "solves" / name / s, s)
                        src[s] = name
                rows.append(dict(arm=arm, stem=s, source=src[s], **{f"{k}_pass": pi[s][k][0] for k in KEYS},
                                 **{f"{k}_elig": pi[s][k][1] for k in KEYS}, it=gaps[s]["it"], gap=gaps[s]["gap"], gap_stored=conv[s]["gap"]))
            t = tot(pi)
            solved = [s for s in S if src[s] not in ("stored", "UNSOLVED")]
            same = dict(images=len(solved), arm={k: sum(pi[s][k][0] for s in solved) for k in KEYS},
                        stored={k: sum(st[s][k][0] for s in solved) for k in KEYS})
            a4r = {}
            for s, o in objs:
                a4r[f"{s}/{o}"] = res["stored"]["a4"][f"{s}/{o}"] if src[s] == "stored" else a4row(s, o, src[s])
            crit = dict(m_light_rise=t["m_light"] - st_tot["m_light"], i_drop=st_tot["i"] - t["i"], all_rise=all3(t) - all3(st_tot))
            crit["PASS"] = bool(crit["m_light_rise"] >= 10 and crit["i_drop"] <= 2 and crit["all_rise"] > 0)
            res["arms"][arm] = dict(passes=t, all=all3(t), per_image=pi, gaps=gaps, source=src, a4=a4r, criterion=crit,
                                    solved_images=same, unsolved=[s for s in S if src[s] == "UNSOLVED"],
                                    rpad1024=[s for s in S if f"{src[s]}/{s}" in rpad])
    (SC.SEM / "report.json").write_text(json.dumps(res, indent=1, default=float))
    with open(SC.SEM / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    arms = list(res["arms"])
    L = ["# Semantic class boundaries as material edges: configuration 3 re-solved (SAM 3 label maps; val 19; information only)", "",
         "Success criterion (fixed before any solve): lightness-like m passes +10 or more pooled, shadow passes down by 2 or fewer, "
         "total passes (i + m + d_R) up.", "",
         "## Pooled passes and criterion", "", "| arm | i | m | m lightness-like | d_R | all three | Δ m light | Δ i | Δ all | criterion |",
         "|---|---|---|---|---|---|---|---|---|---|",
         f"| stored | {st_tot['i']} | {st_tot['m']} | {st_tot['m_light']} | {st_tot['d_R']} | {res['stored']['all']} | - | - | - | - |"]
    for a in arms:
        e = res["arms"][a]
        t, c = e["passes"], e["criterion"]
        L.append(f"| {a} | {t['i']} | {t['m']} | {t['m_light']} | {t['d_R']} | {e['all']} | {c['m_light_rise']:+d} | {-c['i_drop']:+d} | "
                 f"{c['all_rise']:+d} | {'PASS' if c['PASS'] else 'FAIL'} |")
    L += ["", "## Same images only (solved images of each arm vs the stored solve on those images)", "",
          "| arm | images solved | unsolved (stored counted above) | Δ i | Δ m | Δ m light | Δ d_R | solved at R_PAD 1024 |", "|---|---|---|---|---|---|---|---|"]
    for a in arms:
        e = res["arms"][a]
        d = {k: e["solved_images"]["arm"][k] - e["solved_images"]["stored"][k] for k in KEYS}
        L.append(f"| {a} | {e['solved_images']['images']} | {', '.join(e['unsolved']) or '-'} | {d['i']:+d} | {d['m']:+d} | {d['m_light']:+d} | {d['d_R']:+d} | "
                 f"{', '.join(e['rpad1024']) or '-'} |")
    if parity:
        L += ["", f"R_PAD 1024 parity (stored adke_neel_026 inputs re-solved at R_PAD 1024): max |Δ log R| {parity['max_abs_dlogR']:.2e}, "
              f"max |Δ log L| {parity['max_abs_dlogL']:.2e}, pair calls changed {parity['calls_changed']}."]
    n_el = {k: sum(st[s][k][1] for s in S) for k in KEYS}
    L += ["", "Eligible pairs: i %d, m %d (lightness-like %d), d_R %d." % (n_el["i"], n_el["m"], n_el["m_light"], n_el["d_R"]), "",
          "## Per image passes (i / m / m lightness-like / d_R)", "", "| image | stored | " + " | ".join(arms) + " |", "|---|---|" + "---|" * len(arms)]
    fm = lambda p: "/".join(str(p[k][0]) for k in KEYS)  # noqa: E731
    for s in S:
        L.append(f"| {s} | {fm(st[s])} | " + " | ".join(fm(res['arms'][a]['per_image'][s]) + (" (r)" if res['arms'][a]['source'][s] != a else "")
                                                       for a in arms) + " |")
    L += ["", "(r) = reused: the stored solve (split map unchanged) or, for split_edge, the split solve (w unchanged).", "",
          "## A4 Part 2 measures (L share of the inside - ring darkening; R offset vs ring)", "", "| object | stored | " + " | ".join(arms) + " |",
          "|---|---|" + "---|" * len(arms)]
    ce = lambda x: "-" if x is None or x["L_share"] is None else f"{x['L_share']:.2f}; {x['R_offset']:+.2f}"  # noqa: E731
    for k, v in res["stored"]["a4"].items():
        L.append(f"| {k} | {ce(v)} | " + " | ".join(ce(res['arms'][a]['a4'][k]) for a in arms) + " |")
    L += ["", "## Final relative gap (iterations) per solve; tolerance 1e-3, cap 20,000", "", "| image | stored | " + " | ".join(arms) + " |",
          "|---|---|" + "---|" * len(arms)]
    gf = lambda x, r: f"{x['gap']:.4f} ({x['it']}{', conv' if x['converged'] else ''}){' r' if r else ''}"  # noqa: E731
    for s in S:
        L.append(f"| {s} | {conv[s]['gap']:.4f} ({conv[s]['it']}) | " + " | ".join(gf(res['arms'][a]['gaps'][s], res['arms'][a]['source'][s] != a) for a in arms) + " |")
    (SC.SEM / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
