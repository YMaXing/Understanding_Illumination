#!/usr/bin/env python3
"""Section 4, item 5: failure analysis of the default detector (h29_h35sb) on the dev_v2 images, train/val only.

    python3 reports/section4/failure_summary.py

Read-only join of two existing failure-review outputs (illumination_edge/failure_review*.py, centre rule, v2 pairs):
  default  illumination_edge/outputs/failure_review/dev_default/dev_default_data/records.json  (2026-11-16; per pair:
           failure under h29_h35sb, prev_failure under step_minus_material, flip fixed/broken)
  classes  illumination_edge/outputs/failure_review/dev/dev_data/records.json  (2026-11-11; walkthrough taxonomy class
           wt.class, computed for step_minus_material failures; TAXONOMY.md)
A failure = an i/b pair not hit ("recall miss") or an m pair hit ("m confused") by the arm's illumination mask.
Default failures that also failed under step_minus_material keep that pair's taxonomy class; pairs newly broken by the
default have no class ("other: new under default"). Images in the test split (split100.json) are excluded.
Category map (Section 4 categories <- TAXONOMY.md classes):
  thin shadows                         <- R-THIN
  glossy / specular                    <- R-ADD
  lightness-only material boundaries   <- P-COLOURBLIND
  material edge missed by material detector, caught by step  <- P-GATING, P-SCALE?, P-OFFSET
  narrow geometric seams               <- P-SEAM
  other                                <- every other class, unclassified, and new-under-default
Outputs: reports/section4/failures/summary.md, failures.csv, examples.json
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
FR = REPO / "illumination_edge/outputs/failure_review"
DEF = FR / "dev_default/dev_default_data/records.json"
CLS = FR / "dev/dev_data/records.json"
SPLIT_OF = {x["stem"]: x["split"] for x in json.loads((REPO / "metrics/splits/split100.json").read_text())["images"]}
CAT = {"R-THIN": "thin shadows", "R-ADD": "glossy/specular", "P-COLOURBLIND": "lightness-only material boundaries",
       "P-GATING": "material edge missed by material detector, caught by step", "P-SCALE?": "material edge missed by material detector, caught by step",
       "P-OFFSET": "material edge missed by material detector, caught by step", "P-SEAM": "narrow geometric seams"}
ORDER = ["thin shadows", "glossy/specular", "lightness-only material boundaries",
         "material edge missed by material detector, caught by step", "narrow geometric seams", "other"]


def main():
    dflt = json.loads(DEF.read_text())
    cls = {(r["image"], r["t"]): r for r in json.loads(CLS.read_text())}
    out, excluded = [], Counter()
    for r in dflt:
        sp = SPLIT_OF[r["image"]]
        if sp == "test":
            excluded["test-split pairs (taiwei_cui_084)"] += 1
            continue
        c = cls.get((r["image"], r["t"]), {})
        wt = (c.get("wt") or {})
        k = wt.get("class")
        row = dict(image=r["image"], split=sp, t=r["t"], id=f"t={r['t']}", type=r["type"], failure=r["failure"],
                   prev_failure=r["prev_failure"], flip=r["flip"], cause=r.get("cause", ""), cls=k or "",
                   flags=";".join(wt.get("flags") or []), w4=r.get("w4"), harmful=r.get("harmful", ""),
                   a_row=r["a"][0], a_col=r["a"][1], b_row=r["b"][0], b_col=r["b"][1], half_a=r["half"][0], half_b=r["half"][1])
        if r["failure"]:
            row["category"] = ("other" if r["flip"] == "broken" or not k else CAT.get(k, "other"))
        else:
            row["category"] = ""
        out.append(row)
    D = HERE / "failures"
    D.mkdir(parents=True, exist_ok=True)
    with open(D / "failures.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    fails = [r for r in out if r["failure"]]
    cnt = defaultdict(Counter)
    for r in fails:
        cnt[r["category"]][("recall miss" if r["type"] in ("i", "b") else "m confused")] += 1
    ex = {}
    for c in ORDER:
        rs = sorted([r for r in fails if r["category"] == c], key=lambda r: -(r["w4"] or 0))
        ex[c] = [dict(image=r["image"], id=r["id"], type=r["type"], cls=r["cls"], failure=r["failure"],
                      a=[r["a_row"], r["a_col"]], b=[r["b_row"], r["b_col"]], half=[r["half_a"], r["half_b"]], w4=r["w4"]) for r in rs[:2]]
    (D / "examples.json").write_text(json.dumps(ex, indent=1))
    imgs = sorted({r["image"] for r in out})
    flips = Counter(r["flip"] for r in out if r["flip"])
    L = ["# Default-detector failures, dev_v2 train/val images (reports/section4/failure_summary.py)", "",
         f"Images ({len(imgs)}): {', '.join(imgs)}; pairs {len(out)}; excluded: {dict(excluded)}", "",
         f"Default (h29_h35sb) failures: {len(fails)} (recall misses {sum(r['type'] in ('i','b') for r in fails)}, "
         f"m confused {sum(r['type'] == 'm' for r in fails)}); step_minus_material: recall misses "
         f"{sum(bool(r['prev_failure']) and r['type'] in ('i','b') for r in out)}, m confused "
         f"{sum(bool(r['prev_failure']) and r['type'] == 'm' for r in out)}", "",
         f"Flips default vs step_minus_material: {dict(flips)}", "",
         "| category | recall misses | m confused | total | taxonomy classes (n) | examples |", "|---|---|---|---|---|---|"]
    for c in ORDER:
        cl = Counter(r["cls"] or ("new under default" if r["flip"] == "broken" else "unclassified") for r in fails if r["category"] == c)
        e = "; ".join(f"{x['image']} {x['id']} ({x['type']}, {x['cls'] or 'no class'})" for x in ex[c])
        L.append(f"| {c} | {cnt[c]['recall miss']} | {cnt[c]['m confused']} | {sum(cnt[c].values())} | "
                 f"{', '.join(f'{k} {v}' for k, v in cl.most_common())} | {e or '-'} |")
    fx = Counter((r["type"], r["cls"] or "?") for r in out if r["flip"] == "fixed")
    br = [f"{r['image']} {r['id']} ({r['type']}, {r['failure']})" for r in out if r["flip"] == "broken"]
    L += ["", f"Fixed by default (type, class): {dict(fx)}", "", f"Broken by default: {br}", ""]
    (D / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
