"""Object masks, step 4 report (owner 2026-12-15; information only; val only; any numpy env):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

Needs: OUT/objmask/work/plan.json (objmask_jobs.py), the solves under OUT/objmask/solves/<cell>/<stem>/ (mt_solve.py),
OUT/work/grades_objmask.json (`mt_grade.py objmask`), OUT/objmask/a4/part1.csv (`mt_a4.py OUT/objmask/solves OUT/objmask/a4`).
A cell's image whose split map equals the stored one uses the stored configuration 3 solve (listed per cell).
Per cell (score threshold t x boundary shift s), beside the stored control:
- A4 Part 2 measures: L's share of the object's inside - ring darkening (grey medians) and the object's log R offset
  against the ring (mt_a4.py);
- input-vs-R offset table (as mt_anchor_inputq.py, with the cell's own regions and solve): per A4 object, shared regions
  = regions with >= 50 valid pixels outside the polygon; input offset = q 0.95 of mean-channel log I over the region's
  eligible pixels minus the object's median log I (log I = log R + log L); anchor offset = the region's anchor minus the
  object's median log R; pixel-weighted over the shared regions (pixels inside the object);
- eligible passes of shadow (i), material (m) and distant same-material (d_R) pairs, per image and pooled;
- final relative gap and iterations per solve.
Success criterion (owner, fixed before any solve; unchanged): L's share of the darkening falls by at least half (cell
<= 0.5 x stored) on the dark grey car and the bin (gade_surabhi_008) and on the silver and blue cars (amir_adnan_037),
and total passes (i + m + d_R) on the 19 images fall by no more than 2.
The acharya_mrudula_094 sensitivity cells (<cell>_keep094i2: SAM 3 instance 2 kept) are reported separately.
Writes OUT/objmask/report.md, report.json, per_image.csv.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

TYPES = ("i", "m", "d_R")
CRIT = [("gade_surabhi_008", "dark_grey_car"), ("gade_surabhi_008", "dark_bin"), ("amir_adnan_037", "silver_car"), ("amir_adnan_037", "blue_car")]
MIN_OUT = MT.GLOSS_MIN_OVERLAP_PX
OM = MT.OUT / "objmask"


def passes(g):
    out = {}
    for t in TYPES:
        el = [p for p in g["pairs"].values() if p["kind"] == t and p["eligible"]]   # kind: i, m, d_R (type is d for d_R)
        out[t] = [sum(p["passed"] for p in el), len(el)]
    return out


def solve_info(d, stem):
    j = json.loads((Path(d) / f"{stem}_optimum.json").read_text())
    return dict(it=j.get("it"), gap=j.get("gap_rel", j.get("gap", {}).get("rel") if isinstance(j.get("gap"), dict) else j.get("gap")),
                converged=j.get("converged"))


def offsets(stem, regions, sol, b):
    masks = {k: b[f"region/mask/{k}"].astype(bool) for k in ("band", "sky", "saturated", "small")}
    elig = ~(masks["band"] | masks["sky"] | masks["saturated"] | masks["small"])
    valid = ~(masks["sky"] | masks["saturated"])
    lR, lL, c = sol["log_R"].astype(np.float64), sol["log_L"].astype(np.float64), sol["c"].astype(np.float64)
    uniq = np.unique(regions[elig])
    assert len(uniq) == len(c), (stem, len(uniq), c.shape)
    mR, mI = lR.mean(-1), (lR + lL).mean(-1)
    H, W = regions.shape
    out = {}
    for obj, poly in MT.GLOSS_POLYS[stem].items():
        pm = MT.poly_mask((H, W), [poly])
        inside = pm & valid
        medR, medI = float(np.median(mR[inside])), float(np.median(mI[inside]))
        wi = wa = wsum = 0.0
        share = 0.0
        for g in np.unique(regions[inside]):
            rm = regions == g
            if int((rm & ~pm & valid).sum()) < MIN_OUT:
                continue
            n_in = int((rm & inside).sum())
            share += n_in / int(inside.sum())
            ae = rm & elig
            i = np.searchsorted(uniq, g)
            if not ae.any() or i >= len(uniq) or uniq[i] != g:
                continue
            wi += (float(np.quantile(mI[ae], 0.95)) - medI) * n_in
            wa += (float(c[i].mean()) - medR) * n_in
            wsum += n_in
        out[obj] = dict(share_shared=share, input_offset=wi / wsum if wsum else None, anchor_offset=wa / wsum if wsum else None)
    return out


def main():
    plan = json.loads((OM / "work" / "plan.json").read_text())
    grades = json.loads((MT.OUT / "work" / "grades_objmask.json").read_text())["grades"]
    a4 = list(csv.DictReader(open(OM / "a4" / "part1.csv")))
    S = json.loads((MT.PS / "eval" / "stage6" / "results.json").read_text())["scopes"]["val_without_084"]["images"]
    conv = {x["stem"]: x for x in json.loads((MT.OUT / "work" / "stored_convergence.json").read_text())["cfg3"]}
    cells = list(plan)
    main_cells = [c for c in cells if not c.endswith("_keep094i2")]
    sens_cells = [c for c in cells if c.endswith("_keep094i2")]

    def a4row(stem, obj, arm):
        for r in a4:
            if r["stem"] == stem and r["object"] == obj and r["arm"] == arm:
                return dict(L_share=float(r["L_share_grey"]) if r["L_share_grey"] not in ("", "nan") else None,
                            R_offset=(float(r["R_in_grey"]) - float(r["R_ring_grey"])) if r["R_ring_grey"] not in ("", "nan") else None)
        return None

    res = dict(cells={}, stored={}, criterion={})
    # stored control
    st_pass = {s: passes(grades[s]["stored_cfg3"]) for s in S}
    st_tot = {t: sum(st_pass[s][t][0] for s in S) for t in TYPES}
    res["stored"] = dict(passes=st_tot, all=sum(st_tot.values()),
                         a4={f"{s}/{o}": a4row(s, o, "cfg3") for s in MT.GLOSS_POLYS for o in MT.GLOSS_POLYS[s]})
    off_cache = {}
    for stem in MT.GLOSS_POLYS:
        b = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
        off_cache[("stored", stem)] = offsets(stem, b["group_ids"].astype(np.int64), np.load(MT.stored_run("cfg3", stem) / f"{stem}_optimum.npz"), b)
    res["stored"]["offsets"] = {f"{s}/{o}": v for s in MT.GLOSS_POLYS for o, v in off_cache[("stored", s)].items()}
    rows = []
    for cn in cells:
        stems = list(plan[cn])
        reuse = [s for s in stems if plan[cn][s]["identical_to_stored"]]
        pi, gaps = {}, {}
        for s in stems:
            if s in reuse:
                pi[s] = st_pass[s]
                gaps[s] = dict(it=conv[s]["it"], gap=conv[s]["gap"], converged=conv[s]["conv"], reused=True)
            else:
                pi[s] = passes(grades[s][cn])
                gaps[s] = dict(**solve_info(OM / "solves" / cn / s, s), reused=False)
            rows.append(dict(cell=cn, stem=s, reused=s in reuse, **{f"{t}_pass": pi[s][t][0] for t in TYPES},
                             **{f"{t}_elig": pi[s][t][1] for t in TYPES}, it=gaps[s]["it"], gap=gaps[s]["gap"],
                             gap_stored=conv[s]["gap"]))
        e = dict(reused=reuse, per_image=pi, gaps=gaps)
        if cn in main_cells:
            tot = {t: sum(pi[s][t][0] for s in S) for t in TYPES}
            e["passes"], e["all"] = tot, sum(tot.values())
            e["a4"], e["offsets"] = {}, {}
            for stem in MT.GLOSS_POLYS:
                if stem in reuse:
                    a = {o: res["stored"]["a4"][f"{stem}/{o}"] for o in MT.GLOSS_POLYS[stem]}
                    off = off_cache[("stored", stem)]
                else:
                    a = {o: a4row(stem, o, cn) for o in MT.GLOSS_POLYS[stem]}
                    b = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
                    reg = np.load(OM / "work" / cn / f"{stem}_regions.npz")["regions"].astype(np.int64)
                    off = offsets(stem, reg, np.load(OM / "solves" / cn / stem / f"{stem}_optimum.npz"), b)
                for o in MT.GLOSS_POLYS[stem]:
                    e["a4"][f"{stem}/{o}"] = a[o]
                    e["offsets"][f"{stem}/{o}"] = off[o]
            # criterion
            objs = {}
            for s, o in CRIT:
                st = res["stored"]["a4"][f"{s}/{o}"]["L_share"]
                ce = e["a4"][f"{s}/{o}"]["L_share"]
                objs[f"{s}/{o}"] = dict(stored=st, cell=ce, halved=bool(ce is not None and st is not None and ce <= 0.5 * st))
            drop = res["stored"]["all"] - e["all"]
            e["criterion"] = dict(objects=objs, all_halved=all(v["halved"] for v in objs.values()), pass_drop=drop,
                                  passes_ok=bool(drop <= 2))
            e["criterion"]["PASS"] = bool(e["criterion"]["all_halved"] and e["criterion"]["passes_ok"])
        res["cells"][cn] = e
    (OM / "report.json").write_text(json.dumps(res, indent=1, default=float))
    with open(OM / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # markdown
    f2 = lambda v, fmt="{:.2f}": "-" if v is None else fmt.format(v)  # noqa: E731
    L = ["# Object masks as region bounds: configuration 3 re-solved per cell (SAM 3 masks; val 19; information only)", "",
         "Success criterion (fixed before any solve): L share <= 0.5 x stored on the 008 dark grey car and bin and the 037 silver"
         " and blue cars, and total passes (i + m + d_R) down by no more than 2.", "",
         "## Criterion per cell", "", "| cell | 008 car | 008 bin | 037 silver | 037 blue | total passes (stored %d) | drop | PASS |" % res["stored"]["all"],
         "|---|---|---|---|---|---|---|---|"]
    for cn in main_cells:
        c = res["cells"][cn]["criterion"]
        ob = [c["objects"][f"{s}/{o}"] for s, o in CRIT]
        L.append(f"| {cn} | " + " | ".join(f"{f2(x['stored'])} -> {f2(x['cell'])}{' ok' if x['halved'] else ''}" for x in ob) +
                 f" | {res['cells'][cn]['all']} | {c['pass_drop']:+d} | {'PASS' if c['PASS'] else 'FAIL'} |")
    L += ["", "## Pooled passes (i / m / d_R)", "", "| cell | i | m | d_R | all three | images reusing the stored solve |", "|---|---|---|---|---|---|",
          f"| stored | {st_tot['i']} | {st_tot['m']} | {st_tot['d_R']} | {res['stored']['all']} | - |"]
    for cn in main_cells:
        p = res["cells"][cn]["passes"]
        L.append(f"| {cn} | {p['i']} | {p['m']} | {p['d_R']} | {res['cells'][cn]['all']} | {len(res['cells'][cn]['reused'])}: {', '.join(res['cells'][cn]['reused'])} |")
    L += ["", "## Per image passes (i/m/d_R)", "", "| image | stored | " + " | ".join(main_cells) + " |", "|---|---|" + "---|" * len(main_cells)]
    for s in S:
        L.append(f"| {s} | " + "/".join(str(st_pass[s][t][0]) for t in TYPES) + " | " +
                 " | ".join("/".join(str(res["cells"][cn]["per_image"][s][t][0]) for t in TYPES) + (" (r)" if s in res["cells"][cn]["reused"] else "") for cn in main_cells) + " |")
    L += ["", "(r) = split map identical to the stored one: stored solve reused.", "",
          "## A4 Part 2 measures (L share; R offset vs ring)", "", "| object | stored | " + " | ".join(main_cells) + " |", "|---|---|" + "---|" * len(main_cells)]
    for k, st in res["stored"]["a4"].items():
        cell = lambda a: "-" if a is None or a["L_share"] is None else f"{a['L_share']:.2f}; {a['R_offset']:+.2f}"  # noqa: E731
        L.append(f"| {k} | {cell(st)} | " + " | ".join(cell(res['cells'][cn]['a4'][k]) for cn in main_cells) + " |")
    L += ["", "## Input vs R offsets of the shared regions (px-weighted: input q0.95 offset; anchor offset; share of object in shared regions)", "",
          "| object | stored | " + " | ".join(main_cells) + " |", "|---|---|" + "---|" * len(main_cells)]
    for k, st in res["stored"]["offsets"].items():
        cell = lambda a: "-" if a is None or a["input_offset"] is None else f"{a['input_offset']:+.2f}; {a['anchor_offset']:+.2f}; {a['share_shared']:.2f}"  # noqa: E731
        L.append(f"| {k} | {cell(st)} | " + " | ".join(cell(res['cells'][cn]['offsets'][k]) for cn in main_cells) + " |")
    L += ["", "## Final relative gap (iterations) per solve; tolerance 1e-3, cap 20,000", "", "| image | stored | " + " | ".join(main_cells) + " |", "|---|---|" + "---|" * len(main_cells)]
    for s in S:
        g = lambda x: f"{x['gap']:.4f} ({x['it']}{', conv' if x['converged'] else ''}){' r' if x['reused'] else ''}"  # noqa: E731
        L.append(f"| {s} | {conv[s]['gap']:.4f} ({conv[s]['it']}) | " + " | ".join(g(res['cells'][cn]['gaps'][s]) for cn in main_cells) + " |")
    L += ["", "## acharya_mrudula_094 sensitivity: SAM 3 instance 2 (cast shadow) kept", "", "| cell | 094 passes excluded (i/m/d_R) | kept | gap excluded | gap kept |", "|---|---|---|---|---|"]
    for cn in sens_cells:
        base = cn.replace("_keep094i2", "")
        s = "acharya_mrudula_094"
        pe, pk = res["cells"][base]["per_image"][s], res["cells"][cn]["per_image"][s]
        L.append(f"| {base} | " + "/".join(str(pe[t][0]) for t in TYPES) + " | " + "/".join(str(pk[t][0]) for t in TYPES) +
                 f" | {res['cells'][base]['gaps'][s]['gap']:.4f} | {res['cells'][cn]['gaps'][s]['gap']:.4f} |")
    (OM / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
