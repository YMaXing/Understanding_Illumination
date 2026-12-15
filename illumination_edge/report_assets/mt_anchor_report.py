"""Material anchor counterfactuals, variant 1 report (any numpy + scipy env; reads the solves, OUT/work/grades_anchor.json
from `mt_grade.py anchor`, OUT/anchor/a4/part1.csv from `mt_a4.py OUT/anchor OUT/anchor/a4`, and the bright-objects
flags OUT/bright_objects/bright.json):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

Per variant (stored control, q 0.50 / 0.75 / 0.90 / 0.95), per image and pooled over the 19 decision-scope val images:
a. A4 measures on the A4 objects (037 blue / silver car, 079 red car / hydrant, 008 dark grey car / dark bin): share of
   the object's inside - ring log I step carried by L, and the object's log R offset against the ring (grey).
b. Eligible passes (registered evaluator, tau 0.30) for shadow (i), material (m) and distant same-material (d_R) pairs.
c. Share of valid (non-sky, non-saturated) pixels where R is darker than I, i.e. mean-channel log L > 0:
   - lit-normalised: log L minus the image's lit level, lit level = median of mean-channel log L over the brighter Otsu
     class of valid pixels (computed per solve);
   - raw: log L as stored (the pipeline does not normalise L).
   Each inside the flagged reflection-like regions (bright-objects item 3; their pixels inside the object polygon) and
   elsewhere.
d. Final relative gap and iterations per solve against the stored control (tolerance 1e-3, cap 20,000).
Also: parity of q 0.95 against the stored solve, and each variant's image-wide median log R shift.
Writes OUT/anchor/anchor.md, anchor.json, per_image.csv.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402
import mt_anchor_jobs as AJ  # noqa: E402

VARS = ["stored", "q0.50", "q0.75", "q0.90", "q0.95"]
TYPES = ("i", "m", "d_R")


def otsu(v, bins=256):
    h, e = np.histogram(v, bins=bins)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return float(c[int(np.argmax(w0 * w1 * (m0 - m1) ** 2))])


def solve(v, stem):
    d = MT.stored_run("cfg3", stem) if v == "stored" else MT.OUT / "anchor" / v / stem
    z = np.load(d / f"{stem}_optimum.npz")
    return z["log_R"].astype(np.float64), z["log_L"].astype(np.float64), json.loads((d / f"{stem}_optimum.json").read_text())


def flagged_masks(stem, shape):
    B = json.loads((MT.OUT / "bright_objects" / "bright.json").read_text())
    groups = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")["group_ids"]
    m = np.zeros(shape, bool)
    for key, r in B.items():
        s, obj = key.split("/")
        if s != stem:
            continue
        pm = MT.poly_mask(shape, [MT.GLOSS_POLYS[s][obj]])
        for e in r["regions"]:
            if e["reflection_like"]:
                m |= pm & (groups == e["region"])
    return m


def main():
    stems = AJ.scope()
    G = json.loads((MT.OUT / "work" / "grades_anchor.json").read_text())["grades"]
    a4 = list(csv.DictReader(open(MT.OUT / "anchor" / "a4" / "part1.csv")))
    out = dict(images={}, pooled={}, a4=[], parity={})
    rows = []
    pooled = {v: dict(**{t: [0, 0] for t in TYPES}, c_in=[0, 0, 0], c_out=[0, 0, 0]) for v in VARS}
    for stem in stems:
        z = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
        valid = ~(z["region/mask/sky"].astype(bool) | z["region/mask/saturated"].astype(bool))
        fl = flagged_masks(stem, valid.shape) & valid
        rest = valid & ~fl
        R0, _, j0 = solve("stored", stem)
        for v in VARS:
            lR, lL, j = solve(v, stem)
            mL = lL.mean(-1)
            lit = float(np.median(mL[valid & (mL >= otsu(mL[valid]))]))
            gk = "stored_cfg3" if v == "stored" else v
            gp = G[stem][gk]["pairs"]
            cnt = {t: [sum(1 for p in gp.values() if p["kind"] == t and p["eligible"] and p["passed"]),
                       sum(1 for p in gp.values() if p["kind"] == t and p["eligible"])] for t in TYPES}
            e = dict(image=stem, variant=v, it=j["it"], converged=bool(j["converged"]), gap=j["gap_rel"],
                     gap_stored=j0["gap_rel"], lit_level=lit,
                     shift=float(np.median((lR - R0)[valid].mean(-1))),
                     dark_lit_in=float(((mL - lit) > 0)[fl].mean()) if fl.any() else None,
                     dark_lit_out=float(((mL - lit) > 0)[rest].mean()),
                     dark_raw_in=float((mL > 0)[fl].mean()) if fl.any() else None,
                     dark_raw_out=float((mL > 0)[rest].mean()), px_in=int(fl.sum()), px_out=int(rest.sum()),
                     **{f"{t}_pass": cnt[t][0] for t in TYPES}, **{f"{t}_elig": cnt[t][1] for t in TYPES})
            rows.append(e)
            P = pooled[v]
            for t in TYPES:
                P[t][0] += cnt[t][0]
                P[t][1] += cnt[t][1]
            P["c_out"][0] += int(((mL - lit) > 0)[rest].sum())
            P["c_out"][1] += int((mL > 0)[rest].sum())
            P["c_out"][2] += int(rest.sum())
            if fl.any():
                P["c_in"][0] += int(((mL - lit) > 0)[fl].sum())
                P["c_in"][1] += int((mL > 0)[fl].sum())
                P["c_in"][2] += int(fl.sum())
            if v == "q0.95":
                g0 = G[stem]["stored_cfg3"]["pairs"]
                ch = [t for t in gp if gp[t]["eligible"] != g0[t]["eligible"] or gp[t]["passed"] != g0[t]["passed"]]
                out["parity"][stem] = dict(max_abs_dlogR=float(np.abs(lR - R0).max()), calls_changed=ch,
                                           PN=j["P_over_N"], PN_stored=j0["P_over_N"])
        print(stem, "done", flush=True)
    out["pooled"] = pooled
    out["rows"] = rows
    # a. A4 measures
    for r in a4:
        if r["arm"] in VARS or r["arm"] == "cfg3":
            out["a4"].append(dict(stem=r["stem"], object=r["object"], variant="stored" if r["arm"] == "cfg3" else r["arm"],
                                  L_share=float(r["L_share_grey"]) if r["L_share_grey"] not in ("", "nan") else None,
                                  R_offset=(float(r["R_in_grey"]) - float(r["R_ring_grey"])) if r["R_ring_grey"] not in ("", "nan") else None,
                                  px_ring=int(r["px_ring"])))
    with open(MT.OUT / "anchor" / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for e in rows:
            w.writerow({k: (f"{x:.5f}" if isinstance(x, float) else x) for k, x in e.items()})
    (MT.OUT / "anchor" / "anchor.json").write_text(json.dumps(out, indent=1, default=float))
    # markdown
    md = ["# Material anchor counterfactuals, variant 1 (configuration 3; 19 decision-scope val images; information only)", ""]
    md += ["## Parity: q 0.95 re-solve vs the stored control", "", "| image | max abs dlogR | P/N | P/N stored | calls changed |", "|---|---|---|---|---|"]
    for s, p in out["parity"].items():
        md.append(f"| {s} | {p['max_abs_dlogR']:.1e} | {p['PN']:.6f} | {p['PN_stored']:.6f} | {len(p['calls_changed'])} |")
    md += ["", "## b. Eligible passes, pooled (i / m / d_R)", "", "| variant | i | m | d_R | all three |", "|---|---|---|---|---|"]
    for v in VARS:
        P = pooled[v]
        md.append(f"| {v} | {P['i'][0]} / {P['i'][1]} | {P['m'][0]} / {P['m'][1]} | {P['d_R'][0]} / {P['d_R'][1]} | "
                  f"{sum(P[t][0] for t in TYPES)} / {sum(P[t][1] for t in TYPES)} |")
    md += ["", "Per image (pass i / m / d_R; stored → q 0.50 / 0.75 / 0.90 / 0.95)", "", "| image | stored | q0.50 | q0.75 | q0.90 | q0.95 |", "|---|---|---|---|---|---|"]
    for s in stems:
        cells = []
        for v in VARS:
            e = next(x for x in rows if x["image"] == s and x["variant"] == v)
            cells.append(f"{e['i_pass']}/{e['m_pass']}/{e['d_R_pass']}")
        md.append(f"| {s} | " + " | ".join(cells) + " |")
    md += ["", "## c. Share of valid pixels with R darker than I (mean-channel log L > 0), pooled", "",
           "| variant | flagged reflection regions: lit-normalised / raw (px) | elsewhere: lit-normalised / raw (px) |", "|---|---|---|"]
    for v in VARS:
        P = pooled[v]
        ci = f"{P['c_in'][0] / P['c_in'][2]:.3f} / {P['c_in'][1] / P['c_in'][2]:.3f} ({P['c_in'][2]})" if P["c_in"][2] else "-"
        md.append(f"| {v} | {ci} | {P['c_out'][0] / P['c_out'][2]:.3f} / {P['c_out'][1] / P['c_out'][2]:.3f} ({P['c_out'][2]}) |")
    md += ["", "## a. A4 measures on the A4 objects (L share of the step; object log R offset vs ring, grey)", "",
           "| image | object | " + " | ".join(VARS) + " |", "|---|---|" + "---|" * len(VARS)]
    keys = sorted({(r["stem"], r["object"]) for r in out["a4"]})
    for s, o in keys:
        cells = []
        for v in VARS:
            r = next((x for x in out["a4"] if x["stem"] == s and x["object"] == o and x["variant"] == v), None)
            cells.append("-" if r is None or r["L_share"] is None else f"{r['L_share']:.2f}; {r['R_offset']:+.2f}")
        md.append(f"| {s} | {o} | " + " | ".join(cells) + " |")
    md += ["", "## d. Final relative gap (iterations) per solve; tolerance 1e-3, cap 20,000", "", "| image | " + " | ".join(VARS) + " |", "|---|" + "---|" * len(VARS)]
    for s in stems:
        cells = []
        for v in VARS:
            e = next(x for x in rows if x["image"] == s and x["variant"] == v)
            cells.append(f"{e['gap']:.4f} ({e['it']}{', conv' if e['converged'] else ''})")
        md.append(f"| {s} | " + " | ".join(cells) + " |")
    md += ["", "Image-wide median log R shift against the stored solve (channel mean, valid pixels)", "", "| image | " + " | ".join(VARS[1:]) + " |", "|---|" + "---|" * (len(VARS) - 1)]
    for s in stems:
        md.append(f"| {s} | " + " | ".join(f"{next(x for x in rows if x['image'] == s and x['variant'] == v)['shift']:+.3f}" for v in VARS[1:]) + " |")
    (MT.OUT / "anchor" / "anchor.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
