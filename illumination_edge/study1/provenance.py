#!/usr/bin/env python3
"""Read-only provenance table: one row per stem in the local dataset (image_data/), with set membership, annotation
status and every recorded use. No detection, scoring or image reading: only existing lists, pair files and DECISIONS.md.

    illumination_edge/run.sh study1/provenance.py build
    illumination_edge/run.sh study1/provenance.py report        # -> outputs/study1/provenance/provenance.md

Sources:
  stems        image_data/val_set, image_data/glossy, image_data/depth_and_surface_normal_edges (*.tif)
  dev10        common.IMAGE_DIR (= image_data/depth_and_surface_normal_edges); pairs snapshot v2
  draw rank    heldout_frozen/sample.json (seed 20261109 permutation of the 492 eligible val_set stems)
  heldout15    heldout_frozen/frozen.json "included" (ranks 1-14 and 16; rank 15 visaria_keval_087 excluded in the tool)
  fresh        sample.json ranks 26-199 (DECISIONS.md 2026-11-11 validation protocol revised / post-validation review;
               2026-11-12 "the fresh set's maximum range, counted image 160 = position 199")
  glossy_screen  glossy_test/screening/screen_list.json (ranks >= 200)
  glossy40     image_data/glossy; glossy_dev12 / glossy_confirm9: their frozen label files (glossy_*/frozen/*.csv);
               lists also in failure_review.set_config
  new batch of 15  not defined in any repository file (searched *.md, *.py, *.json)
  annotation   every pair file found (pairs_*.json, heldout_frozen, glossy_*/, outputs/annotate, outputs/heldout/snapshot);
               counts by type from the frozen file of the stem's set (dev: frozen_v2_pairs.csv; held-out: heldout_pairs.csv;
               glossy: glossy_*_pairs.csv)
  uses         outputs/study1/provenance/usage.json: uses extracted from DECISIONS.md (each with its heading line and class
               selection / confirmation / diagnostic / annotation / viewed_only), spot-checked
Lists: (a) no recorded use other than the two pool-wide image-only computations that touched every val_set stem (the
draw's thumbnail correlation to dev, 492 stems; the gloss score, 503 stems; both numbers only, no labels, no detector); (b) only uses that set no parameter (diagnostic, confirmation, annotation, viewed only);
(c) at least one use classed selection (tuning, fitting, calibration later used, variant / arm / default choice).
"""

import argparse
import csv
import glob
import json
from collections import Counter
from pathlib import Path

import s1common as S

import common as C

OUT = S.OUT / "provenance"
ROOT = C.ROOT


def load_sets():
    smp = json.loads((ROOT / "heldout_frozen" / "sample.json").read_text())
    rank = {x["stem"]: x["rank"] for x in smp["sequence"]}
    F = json.loads((ROOT / "heldout_frozen" / "frozen.json").read_text())
    stems_of = lambda p: sorted({q["image"] for q in csv.DictReader(open(p))})
    sets = {
        "dev10": dict(stems=sorted(p.stem for p in C.list_images()), defined_in="common.IMAGE_DIR; outputs/annotate/frozen_v2_pairs.csv"),
        "heldout15": dict(stems=list(F["included"]), defined_in="heldout_frozen/frozen.json 'included' (sample.json ranks 1-16 minus 15)"),
        "fresh": dict(stems=sorted(s for s, r in rank.items() if 26 <= r <= 199),
                      defined_in="sample.json ranks 26-199 (DECISIONS.md 2026-11-11 validation protocol; 2026-11-12 glossy screen entry)"),
        "draw_17_25": dict(stems=sorted(s for s, r in rank.items() if 17 <= r <= 25), defined_in="sample.json ranks 17-25: in no defined set"),
        "glossy_screen": dict(stems=[x["stem"] for x in json.loads((ROOT / "glossy_test" / "screening" / "screen_list.json").read_text())["items"]],
                              defined_in="glossy_test/screening/screen_list.json (ranks >= 200)"),
        "glossy40": dict(stems=sorted(Path(p).stem for p in glob.glob(str(C.CODEBASE / "image_data" / "glossy" / "*.tif"))),
                         defined_in="image_data/glossy"),
        "glossy_dev12": dict(stems=stems_of(ROOT / "glossy_dev" / "frozen" / "glossy_dev_pairs.csv"),
                             defined_in="glossy_dev/frozen/glossy_dev_pairs.csv; failure_review.set_config('glossy')"),
        "glossy_confirm9": dict(stems=stems_of(ROOT / "glossy_confirm" / "frozen" / "glossy_confirm_pairs.csv"),
                                defined_in="glossy_confirm/frozen/glossy_confirm_pairs.csv; failure_review.set_config('glossy_confirm')"),
        "new_batch_15": dict(stems=[], defined_in="not defined in any repository file"),
    }
    return sets, rank


def annotations():
    files = sorted(set(glob.glob(str(ROOT / "pairs_*.json")) + glob.glob(str(ROOT / "heldout_frozen" / "*")) + glob.glob(str(ROOT / "glossy_*" / "**" / "*"), recursive=True)
                       + glob.glob(str(C.OUT / "annotate" / "*")) + glob.glob(str(C.OUT / "heldout" / "snapshot" / "*"))))
    per = {}
    for f in files:
        try:
            if f.endswith(".json"):
                d = json.loads(Path(f).read_text())
                if not (isinstance(d, dict) and isinstance(d.get("pairs"), list)):
                    continue
                P = d["pairs"]
            elif f.endswith(".csv"):
                P = list(csv.DictReader(open(f)))
                if not P or "image" not in P[0] or "type" not in P[0]:
                    continue
            else:
                continue
        except Exception:
            continue
        rel = str(Path(f).relative_to(ROOT)) if str(f).startswith(str(ROOT)) else f
        for s, c in Counter((q["image"], q["type"]) for q in P).items():
            per.setdefault(s[0], {}).setdefault(rel, Counter())[s[1]] = c
    return per


FROZEN_ANN = {"dev10": "outputs/annotate/frozen_v2_pairs.csv", "heldout15": "heldout_frozen/heldout_pairs.csv",
              "glossy_dev12": "glossy_dev/frozen/glossy_dev_pairs.csv", "glossy_confirm9": "glossy_confirm/frozen/glossy_confirm_pairs.csv"}


def cmd_build(a):
    sets, rank = load_sets()
    U = json.loads((OUT / "usage.json").read_text())
    ann = annotations()
    folders = {}
    for sub in ("val_set", "glossy", "depth_and_surface_normal_edges"):
        for p in glob.glob(str(C.CODEBASE / "image_data" / sub / "*.tif")):
            folders.setdefault(Path(p).stem, []).append(sub)
    member = {s: [k for k, v in sets.items() if s in v["stems"]] for s in folders}
    # set names in usage.json -> stems: explicit lists there, else ours; pair-level and synthetic sets map to the images
    # they were drawn from; the two pool-wide image-only computations map to their pools
    dev, the25 = sets["dev10"]["stems"], sets["dev10"]["stems"] + sets["heldout15"]["stems"]
    MAP = {"the25": the25, "colourblind97": the25, "the56": dev, "check_set23": dev, "dev_prototype_boundaries26": dev,
           "val_set_pool503": sorted(s for s, f in folders.items() if "val_set" in f), "val_set_drawpool492": sorted(rank)}
    POOLWIDE = {"val_set_pool503", "val_set_drawpool492"}
    rows = []
    unknown_sets = Counter()
    for s in sorted(folders, key=lambda x: (rank.get(x, 0), x)):
        uses = []
        for u in U["uses"]:
            hit = s in (u.get("stems") or [])
            for st in u.get("sets", []):
                st_stems = (U["sets"].get(st, {}) or {}).get("stems") or MAP.get(st) or (sets[st]["stems"] if st in sets else None)
                if st_stems is None and st.startswith("synth"):
                    st_stems = dev                                  # every synthetic family is built from dev10
                if st_stems is None:
                    unknown_sets[st] += 1
                    continue
                hit |= s in st_stems
            if hit:
                uses.append(u)
        cls = Counter(u["class"] for u in uses)
        specific = [u for u in uses if not set(u.get("sets", [])) <= POOLWIDE]
        cat = "c" if cls["selection"] else ("b" if specific else "a")
        main_set = next((m for m in ("dev10", "heldout15", "glossy_dev12", "glossy_confirm9") if m in member[s]), None)
        fa = ann.get(s, {}).get(FROZEN_ANN.get(main_set, ""), {})
        rows.append(dict(stem=s, folders=" + ".join(folders[s]), draw_rank=rank.get(s, ""), sets=", ".join(member[s]) or "other",
                         pairs_i=fa.get("i", 0), pairs_b=fa.get("b", 0), pairs_m=fa.get("m", 0),
                         annotation_file=FROZEN_ANN.get(main_set, "") if fa else ("other files: " + "; ".join(ann[s]) if s in ann else "none"),
                         n_uses=len(uses), n_selection=cls["selection"], n_confirmation=cls["confirmation"], n_diagnostic=cls["diagnostic"],
                         n_annotation=cls["annotation"], n_viewed=cls["viewed_only"], category=cat,
                         uses="; ".join(f"{u['id']} [{u['class']}, DECISIONS.md:{u['decisions_line']}]" for u in uses)))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "provenance.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "sets.json").write_text(json.dumps(sets, indent=1))
    # overlaps between lists
    names = [k for k in sets if sets[k]["stems"]]
    ov = {f"{x} & {y}": sorted(set(sets[x]["stems"]) & set(sets[y]["stems"])) for i, x in enumerate(names) for y in names[i + 1:]
          if set(sets[x]["stems"]) & set(sets[y]["stems"])}
    (OUT / "overlaps.json").write_text(json.dumps(ov, indent=1))
    print("rows", len(rows), "categories", Counter(r["category"] for r in rows), "unknown set names in usage.json", dict(unknown_sets))
    for k, v in ov.items():
        print(f"overlap {k}: {len(v)}")


def cmd_report(a):
    R = list(csv.DictReader(open(OUT / "provenance.csv")))
    sets = json.loads((OUT / "sets.json").read_text())
    ov = json.loads((OUT / "overlaps.json").read_text())
    U = json.loads((OUT / "usage.json").read_text())
    by = {r["stem"]: r for r in R}
    L = ["# Image provenance (read-only; Study 1, Checkpoint 1a item 3)", "",
         "One row per stem in `image_data/` (503 stems; the 40 glossy and 10 dev TIFFs are copies of val_set stems). Full table: "
         "`provenance.csv`; uses: `usage.json` (extracted from DECISIONS.md, each with its heading line, class and quote). "
         "Built by `study1/provenance.py` from existing files only: no detection, scoring or image reading.", "",
         "## Sets and where they are defined", "", "| set | stems | defined in |", "|---|---|---|"]
    for k, v in sets.items():
        L.append(f"| {k} | {len(v['stems'])} | {v['defined_in']} |")
    L += ["", "**Overlaps:** " + "; ".join(f"{k}: {len(v)}" for k, v in ov.items()) + ".", "",
          "- **fresh ∩ glossy40 = 14 stems** (draw ranks 78–187): " + ", ".join(ov.get("fresh & glossy40", [])) + ". "
          "Of these, 2 are glossy dev and 5 glossy confirmation; all 14 are in list (c).",
          "- **new batch of 15:** not defined in any repository file; no stems.", "",
          "## Annotation status (pairs by type, frozen file of the stem's set)", "",
          "Only 46 stems have pairs anywhere: dev 10, held-out 15, glossy dev 12, glossy confirmation 9. No other pair file names "
          "any other stem.", "", "| stem | set | draw rank | i | b | m | category | uses (selection / confirmation / diagnostic / "
          "annotation / viewed) |", "|---|---|---|---|---|---|---|---|"]
    key = lambda r: (r["category"] != "c", r["sets"], int(r["draw_rank"] or 0), r["stem"])
    for r in sorted((r for r in R if r["category"] == "c" or not r["sets"].startswith(("glossy_screen", "fresh"))), key=key):
        L.append(f"| {r['stem']} | {r['sets']} | {r['draw_rank']} | {r['pairs_i']} | {r['pairs_b']} | {r['pairs_m']} | {r['category']} | "
                 f"{r['n_selection']} / {r['n_confirmation']} / {r['n_diagnostic']} / {r['n_annotation']} / {r['n_viewed']} |")
    L += ["", "Rows not listed above: the 160 non-glossy fresh stems (category a) and the 267 glossy-screen stems (category b), "
          "no pairs; all in `provenance.csv`.", "", "## Uses that read non-dev images", "",
          "| use | DECISIONS.md | class | sets | evidence |", "|---|---|---|---|---|"]
    for u in U["uses"]:
        if set(u["sets"]) - {"dev10", "the56", "check_set23", "dev_prototype_boundaries26"} - {x for x in u["sets"] if x.startswith("synth")}:
            L.append(f"| {u['id']} | L{u['decisions_line']} | {u['class']} | {', '.join(u['sets'])} | {u['evidence'][:140].replace('|', '/')} |")
    for c, title in (("a", "(a) No recorded use other than the two pool-wide image-only computations"),
                     ("b", "(b) Used only without selecting a parameter (diagnostic, confirmation, annotation, viewed only)"),
                     ("c", "(c) Used in tuning or selection")):
        X = sorted((r for r in R if r["category"] == c), key=key)
        L += ["", f"## {title}: {len(X)} stems", ""]
        for grp, n in Counter(r["sets"] for r in X).most_common():
            st = [r["stem"] for r in X if r["sets"] == grp]
            L.append(f"- **{grp}** ({n}): " + ", ".join(st))
    L += ["", "## Caveats", "",
          "- Every val_set stem was touched by two pool-wide image-only computations: the draw's thumbnail correlation "
          "to the dev images (492 stems, DECISIONS.md L1525) and the gloss score (503 stems, L2285; the criterion failed its "
          "check and was dropped). List (a) ignores these two; strictly, no stem is untouched.",
          "- glossy_screen (267): a preview page was built (L2317), but the screen never started (no screening.csv; L2671) and "
          "the plan was dropped (L2991). Whether any preview was opened is not recorded. These stems are in (b) as 'viewed only'.",
          "- Ranks 17–25: prepared reserves shown in the annotation tool and skipped (L1618), no pairs. visaria_keval_087: rank 15, "
          "excluded in the tool as too hard to annotate (L1607).",
          "- The fresh range (26–199) is not clean: 14 of its stems are glossy40 images used in selection (gate midpoint fit, "
          "H35-SB selection, confirmation).",
          "- Held-out stems influenced work before their 2026-11-11 validation (walkthrough taxonomy reclassification, "
          "H33 → candidate 1's soft-map width, orientation-aware subtraction dropped); they are in (c) either way.",
          "- Use classes are judgement calls by the extraction (`usage.json` 'unclear' lists 11), spot-checked against "
          "DECISIONS.md: every cited line is a heading, and the contested cases (walkthroughs, reserves, gloss pool, glossy "
          "calibration) were read in full."]
    (OUT / "provenance.md").write_text("\n".join(L) + "\n")
    print(OUT / "provenance.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("report")
    a = ap.parse_args()
    {"build": cmd_build, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
