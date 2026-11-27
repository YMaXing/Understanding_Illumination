#!/usr/bin/env python3
"""Phase 1 read-only check: per-image label diff on the 42 - annotations-v1.1 vs frozen pairs vs labels_v2.

    edge_pipeline/run.sh tools/label_diff.py

Sources
  frozen     failure_review.set_config(set)["pairs"], the frozen labels every earlier metric used (dev v2: v2
             snapshot with the sky rule; sky-excluded pairs are read too and reported separately)
  v1.1       metrics/annotations/<stem>.json read from git tag annotations-v1.1 (git show), not the working copy
  labels_v2  illumination_edge/outputs/study1/phaseb/labels_v2/frozen_v2_pairs_labels_v2.csv (dev v2 only, 10 images)
Matching: v1.1 pair id "t=<t>" <-> frozen pair t (the migration key, metrics/migrate_v0.py).
Per image: counts by type in each source; frozen -> v1.1 matched / retyped / moved (A or B centre or half-size
changed) / removed (frozen t absent from v1.1 pairs) / added (v1.1 pairs without a frozen t), by type. v1.1 types s and
d have no frozen counterpart (new pair types) and are counted separately. labels_v2 vs v1.1: retyped on matched t;
labels_v2 indifferent / unresolved counts are listed (status only, not a type).
Writes edge_pipeline/outputs/phase1/label_diff.{json,md}. The 4 network-test images are never read.
"""

import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256, sha256_text  # noqa: E402

OUT = SRC.OUT / "phase1"
LV2 = SRC.IE_OUT / "study1" / "phaseb" / "labels_v2" / "frozen_v2_pairs_labels_v2.csv"
NEAR = ("i", "b", "m")


def v11(stem):
    SRC.assert_allowed(stem)
    txt = subprocess.run(["git", "show", f"{SRC.ANNOTATIONS_TAG}:metrics/annotations/{stem}.json"], cwd=SRC.CODEBASE,
                         check=True, capture_output=True, text=True).stdout
    return json.loads(txt), sha256_text(txt)


def geom_frozen(q):
    return (float(q["a_row"]), float(q["a_col"]), float(q["b_row"]), float(q["b_col"]), float(q["half_a"]), float(q["half_b"]))


def geom_v11(p):
    return (float(p["A"]["y"]), float(p["A"]["x"]), float(p["B"]["y"]), float(p["B"]["x"]), float(p["A"]["r"]), float(p["B"]["r"]))


def frozen_all(name, stems):
    """(scored pairs, sky-excluded pairs) per stem."""
    SRC.ie_path()
    import pairs_score as PS
    cfg = SRC.set_config(name)
    sky = []
    if name == "dev":
        import os
        os.environ["PAIRS_SNAPSHOT"] = "v2"
        allp = PS.read_pairs(PS.snapshot()[1]["csv"], exclude_sky=True)
        sky = list(PS.SKY_EXCLUDED)
        assert len(allp) + len(sky) >= len(cfg["pairs"])
    return cfg, {s: [q for q in cfg["pairs"] if q["image"] == s] for s in stems}, {s: [q for q in sky if q["image"] == s] for s in stems}


def main():
    lv2 = {}
    with open(LV2, newline="") as f:
        for r in csv.DictReader(f):
            lv2.setdefault(r["image"], {})[str(r["t"])] = r
    rows, tot = [], Counter()
    for name in SRC.IE_SETS:
        cfg = SRC.set_config(name)
        stems = cfg["stems"]
        _, fz, sky = frozen_all(name, stems)
        for s in stems:
            ann, ann_sha = v11(s)
            P = ann["pairs"]
            F = {str(q["t"]): q for q in fz[s]}
            K = {str(q["t"]): q for q in sky[s]}
            V = {}
            added = Counter()
            for p in P:
                pid = str(p["id"])
                if pid.startswith("t=") and (pid[2:] in F or pid[2:] in K):
                    V[pid[2:]] = p
                else:
                    added[p["type"]] += 1
            r = dict(set=name, image=s, v11_sha256=ann_sha,
                     frozen=dict(Counter(q["type"] for q in fz[s])), frozen_sky_excluded=dict(Counter(q["type"] for q in sky[s])),
                     v11=dict(Counter(p["type"] for p in P)), v11_deleted=len(ann.get("deleted_pairs", [])))
            matched = [t for t in F if t in V]
            r["matched"] = len(matched)
            r["retyped"] = dict(Counter(f"{F[t]['type']}->{V[t]['type']}" for t in matched if F[t]["type"] != V[t]["type"]))
            r["moved"] = sum(geom_frozen(F[t]) != geom_v11(V[t]) for t in matched)
            r["removed"] = dict(Counter(F[t]["type"] for t in F if t not in V))
            r["sky_excluded_in_v11"] = dict(Counter(K[t]["type"] for t in K if t in V))
            r["added"] = dict(added)
            if s in lv2:
                L = lv2[s]
                r["labels_v2"] = dict(types=dict(Counter(x["type"] for x in L.values())),
                                      status=dict(Counter(x["v2_status"] for x in L.values() if x["v2_status"])),
                                      retyped_vs_v11=dict(Counter(f"{x['type']}->{V[t]['type']}" for t, x in L.items()
                                                                  if t in V and x["type"] != V[t]["type"])),
                                      not_in_v11=sum(t not in V for t in L), not_in_frozen=sum(t not in F for t in L))
            rows.append(r)
            for k in ("frozen", "v11", "added", "removed", "frozen_sky_excluded", "sky_excluded_in_v11"):
                for ty, n in r[k].items():
                    tot[f"{k}.{ty}"] += n
            tot["matched"] += r["matched"]
            tot["moved"] += r["moved"]
            for k, n in r["retyped"].items():
                tot[f"retyped.{k}"] += n
    out = dict(tag=SRC.ANNOTATIONS_TAG, labels_v2=str(LV2.relative_to(SRC.CODEBASE)), labels_v2_sha256=file_sha256(LV2),
               images=len(rows), totals=dict(sorted(tot.items())), per_image=rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "label_diff.json").write_text(json.dumps(out, indent=1))
    fmt = lambda c, keys=NEAR: " / ".join(str(c.get(k, 0)) for k in keys)
    L = ["# Label diff on the 42: annotations-v1.1 vs frozen vs labels_v2 (Phase 1, read-only)", "",
         f"v1.1 read from tag `{SRC.ANNOTATIONS_TAG}`; labels_v2 `{out['labels_v2']}` (SHA-256 `{out['labels_v2_sha256']}`).",
         "Counts are i / b / m unless stated. s and d exist only in v1.1 (new pair types).", "",
         "| set | image | frozen | v1.1 (i/b/m) | v1.1 s / d | matched | retyped | moved | removed | added (i/b/m) | added s / d | labels_v2 retyped / indiff / unres |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lv = r.get("labels_v2")
        lvs = (f"{sum(lv['retyped_vs_v11'].values())} / {lv['status'].get('indifferent', 0)} / {lv['status'].get('unresolved', 0)}"
               if lv else "-")
        L.append(f"| {r['set']} | {r['image']} | {fmt(r['frozen'])} | {fmt(r['v11'])} | {fmt(r['v11'], ('s', 'd'))} | {r['matched']} | "
                 f"{sum(r['retyped'].values())} | {r['moved']} | {sum(r['removed'].values())} | {fmt(r['added'])} | "
                 f"{fmt(r['added'], ('s', 'd'))} | {lvs} |")
    t = out["totals"]
    g = lambda pre, keys=NEAR: " / ".join(str(t.get(f"{pre}.{k}", 0)) for k in keys)
    L += ["", "## Totals (42 images)", "",
          f"- frozen i/b/m: {g('frozen')} (dev sky-excluded, not scored: {g('frozen_sky_excluded')})",
          f"- v1.1 i/b/m: {g('v11')}; s / d: {g('v11', ('s', 'd'))}",
          f"- matched by t: {t.get('matched', 0)}; moved: {t.get('moved', 0)}; retyped: "
          + (", ".join(f"{k[8:]} {v}" for k, v in t.items() if k.startswith("retyped.")) or "0"),
          f"- removed (frozen, absent from v1.1) i/b/m: {g('removed')}",
          f"- added (v1.1 without a frozen t) i/b/m: {g('added')}; s / d: {g('added', ('s', 'd'))}",
          f"- sky-excluded frozen pairs present in v1.1 i/b/m: {g('sky_excluded_in_v11')}"]
    (OUT / "label_diff.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
