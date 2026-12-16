"""Material term, part A3 report (any numpy + cv2 env; reads the solves, OUT/work/grades_A.json and OUT/A2/groups.csv):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

- Parity: a_rerun against the stored solve (max / median |Δ log R|, P/N, calls changed).
- Per glossy group (A2's rows with eligible pixels): median log R over the group's pixels per channel, per variant, and
  its difference from the stored solve.
- All eligible pairs on the 5 images: pass / eligible by type and in all, per variant, and every call that changes
  against the stored solve.
- Crops of R and L per glossy object: rows = variants (stored first), columns R | L; one tone scale per quantity per
  image (the stored solve's 99th percentile over eligible pixels), native resolution plus a 2x view.
Writes OUT/A3/.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

VARIANTS = ["stored", "a_rerun", "q0.75", "q0.85", "q0.90", "hx0.5", "hx0.7", "hx0.85"]
TYPES = ["i", "m", "s_random", "d_R", "b"]


def load(stem, v):
    d = MT.stored_run("cfg3", stem) if v == "stored" else MT.OUT / "solves" / "A" / v / stem
    z = np.load(d / f"{stem}_optimum.npz")
    rec = json.loads((d / f"{stem}_optimum.json").read_text())
    return z["log_R"].astype(np.float64), z["log_L"].astype(np.float64), rec


def main():
    import cv2
    od = MT.OUT / "A3"
    od.mkdir(parents=True, exist_ok=True)
    G = json.loads((MT.OUT / "work" / "grades_A.json").read_text())["grades"]
    a2 = [r for r in csv.DictReader(open(MT.OUT / "A2" / "groups.csv")) if int(r["px_eligible"]) > 0]
    out = dict(parity={}, groups=[], pairs={}, changed={})
    md = ["# Part A3: counterfactual anchors (configuration 3)", ""]
    sols = {}
    for stem in MT.A_STEMS:
        MT.split_guard(stem)
        sols[stem] = {v: load(stem, v) for v in VARIANTS}
        R0, _, rec0 = sols[stem]["stored"]
        R1, _, rec1 = sols[stem]["a_rerun"]
        d = np.abs(R1 - R0)
        g0, g1 = G[stem]["stored_cfg3"]["pairs"], G[stem]["a_rerun"]["pairs"]
        ch = [t for t in g0 if g0[t]["eligible"] and (g0[t]["passed"] != g1[t]["passed"])]
        out["parity"][stem] = dict(max_abs_dlogR=float(d.max()), median_abs_dlogR=float(np.median(d)), PN_stored=rec0["P_over_N"],
                                   PN_rerun=rec1["P_over_N"], calls_changed=ch)
    md += ["## Parity (a_rerun vs stored)", "", "| image | max abs dlogR | median | P/N stored | P/N rerun | calls changed |", "|---|---|---|---|---|---|"]
    for s, p in out["parity"].items():
        md.append(f"| {s} | {p['max_abs_dlogR']:.1e} | {p['median_abs_dlogR']:.1e} | {p['PN_stored']:.6f} | {p['PN_rerun']:.6f} | {len(p['calls_changed'])} |")
    # ---- image-wide shift (median over eligible pixels of the channel-mean Δ log R): the model's near-free global offset
    shift = {}
    md += ["", "## Image-wide shift: median (10th / 90th percentile) over eligible pixels of the channel-mean log R minus stored", "",
           "| image | " + " | ".join(VARIANTS[1:]) + " |", "|" + "---|" * len(VARIANTS)]
    for stem in MT.A_STEMS:
        el = np.load(MT.OUT / "work" / "A" / f"{stem}_prep.npz")["eligible"]
        cells = []
        for v in VARIANTS:
            dd = (sols[stem][v][0] - sols[stem]["stored"][0])[el].mean(1)
            shift[(stem, v)] = float(np.median(dd))
            if v != "stored":
                cells.append(f"{np.median(dd):+.3f} ({np.percentile(dd, 10):+.3f} / {np.percentile(dd, 90):+.3f})")
        out.setdefault("shift", {})[stem] = {v: shift[(stem, v)] for v in VARIANTS}
        md.append(f"| {stem} | " + " | ".join(cells) + " |")
    # ---- glossy groups
    md += ["", "## Glossy groups: median log R (r g b over the group's pixels); difference from stored in brackets", "",
           "| image | object | group | px | " + " | ".join(VARIANTS) + " |", "|" + "---|" * (4 + len(VARIANTS))]
    md2 = ["", "## Glossy groups, image-wide shift removed: (group median − stored) − the image's median shift", "",
           "| image | object | group | " + " | ".join(VARIANTS[1:]) + " |", "|" + "---|" * (3 + len(VARIANTS) - 1)]
    for r in a2:
        stem, g = r["stem"], int(r["group"])
        z = np.load(MT.OUT / "work" / "A" / f"{stem}_prep.npz")
        gm = z["groups"] == g
        meds = {v: np.median(sols[stem][v][0][gm], axis=0) for v in VARIANTS}
        row = dict(stem=stem, object=r["object"], group=g, px=int(r["px"]), **{f"median_{v}": meds[v].tolist() for v in VARIANTS},
                   **{f"diff_{v}": (meds[v] - meds["stored"]).tolist() for v in VARIANTS})
        row.update({f"diff_minus_shift_{v}": (meds[v] - meds["stored"] - shift[(stem, v)]).tolist() for v in VARIANTS})
        out["groups"].append(row)
        cells = [" ".join(f"{x:.2f}" for x in meds["stored"])]
        cells += [" ".join(f"{x:+.2f}" for x in meds[v] - meds["stored"]) for v in VARIANTS[1:]]
        md.append(f"| {stem} | {r['object']} | {g} | {r['px']} | " + " | ".join(cells) + " |")
        cells2 = [" ".join(f"{x:+.2f}" for x in meds[v] - meds["stored"] - shift[(stem, v)]) for v in VARIANTS[1:]]
        md2.append(f"| {stem} | {r['object']} | {g} | " + " | ".join(cells2) + " |")
    md += md2
    # ---- pairs
    md += ["", "## All eligible pairs: pass / eligible", "", "| image | variant | " + " | ".join(TYPES) + " | all |", "|" + "---|" * (3 + len(TYPES))]
    tot = {v: [0, 0] for v in VARIANTS}
    for stem in MT.A_STEMS:
        for v in VARIANTS:
            g = G[stem]["stored_cfg3" if v == "stored" else v]["pairs"]
            cnt = {}
            for t, p in g.items():
                if p["eligible"]:
                    c = cnt.setdefault(p["kind"], [0, 0])
                    c[0] += p["passed"]
                    c[1] += 1
            a = [sum(c[0] for c in cnt.values()), sum(c[1] for c in cnt.values())]
            tot[v][0] += a[0]
            tot[v][1] += a[1]
            out["pairs"].setdefault(stem, {})[v] = dict(by_type=cnt, all=a)
            md.append(f"| {stem} | {v} | " + " | ".join(f"{cnt[k][0]} / {cnt[k][1]}" if k in cnt else "-" for k in TYPES) + f" | {a[0]} / {a[1]} |")
            if v != "stored":
                g0 = G[stem]["stored_cfg3"]["pairs"]
                out["changed"].setdefault(stem, {})[v] = [dict(t=t, kind=p["kind"], E0=g0[t]["E"], E=p["E"], now="pass" if p["passed"] else "fail")
                                                          for t, p in g.items() if p["eligible"] and p["passed"] != g0[t]["passed"]]
    md += ["", "| all 5 images | " + " | ".join(f"{v} {tot[v][0]} / {tot[v][1]}" for v in VARIANTS) + " |", ""]
    md += ["## Calls that change against the stored solve", ""]
    for stem, vv in out["changed"].items():
        for v, lst in vv.items():
            if lst:
                md.append(f"- {stem}, {v}: " + "; ".join(f"{x['kind']} {x['t']} now {x['now']} (E {x['E0']:.3f} -> {x['E']:.3f})" for x in lst))
    (od / "a3.json").write_text(json.dumps(out, indent=1, default=float))
    (od / "a3.md").write_text("\n".join(md) + "\n")
    # ---- crops
    for stem in MT.GLOSSY:
        R0, L0, _ = sols[stem]["stored"]
        el = np.load(MT.OUT / "work" / "A" / f"{stem}_prep.npz")["eligible"]
        H, W = el.shape
        rR, rL = np.exp(R0)[el], np.exp(L0)[el]
        for obj, poly in MT.GLOSS_POLYS[stem].items():
            xs, ys = [p[0] for p in poly], [p[1] for p in poly]
            crop = (slice(max(min(ys) - 24, 0), min(max(ys) + 25, H)), slice(max(min(xs) - 24, 0), min(max(xs) + 25, W)))
            rows = []
            for v in VARIANTS:
                R, L, _ = sols[stem][v]
                a, b = MT.tone(np.exp(R), ref=rR)[crop], MT.tone(np.exp(L), ref=rL)[crop]
                lab = np.zeros((14, a.shape[1] * 2 + 4, 3), np.uint8)
                cv2.putText(lab, v, (2, 11), 0, 0.4, (255, 255, 255), 1)
                rows += [lab, np.concatenate([a, np.full((a.shape[0], 4, 3), 255, np.uint8), b], 1)]
            img = np.concatenate(rows, 0)
            cv2.imwrite(str(od / f"{stem}_{obj}_R_L.png"), img)
            cv2.imwrite(str(od / f"{stem}_{obj}_R_L_2x.png"), cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
    print("\n".join(md))


if __name__ == "__main__":
    main()
