#!/usr/bin/env python3
"""Phase 4b: v1.1 label tables with fresh descriptors for the 42 and the 38, and the descriptor-path check on the 42.

    edge_pipeline/run.sh tools/phase4b_labels.py [--workers 8]

Descriptors: labels.fresh_desc (the walkthrough expressions, pair code only; METRICS.md), for every v1.1 i / b / m pair.
Gate (the 42): for every v1.1 pair shared with the frozen labels (same t, type, A / B centres and radii), fresh w2, w4,
w8 and edge_pos equal outputs/walkthrough/desc_<set>.json exactly. Also: the 42's fresh tables equal the Phase 4 tables
(outputs/phase4/labels.json) in pairs, types, geometry, w4 and edge_pos.
Writes outputs/phase4b/labels.json (the 42 and the 38). Aggregates only are printed. The network test split is never read.
"""

import argparse
import json
import multiprocessing
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

OUT = SRC.OUT / "phase4b"
P4 = SRC.OUT / "phase4" / "labels.json"
QKEYS = ("a_row", "a_col", "b_row", "b_col", "half_a", "half_b")


def compact(p):
    return dict(t=p["t"], type=p["type"], w4=p["w4"], edge_pos=p["edge_pos"], w2=p["w2"], w8=p["w8"], desc_source=p["desc_source"],
                q={k: float(p["q"][k]) for k in QKEYS})


def _one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import labels as LB
    setname, stem = job
    v, info = LB.v11_pairs_fresh(setname, stem)
    return dict(set=setname, stem=stem, v11=[compact(p) for p in v], info=info)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs = SRC.jobs_42() + SRC.jobs_38()
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_one, jobs))
    r42 = [r for r in res if r["set"] != SRC.FRESH_SET]
    r38 = [r for r in res if r["set"] == SRC.FRESH_SET]
    sh = dict(n=sum(r["info"]["shared"]["n"] for r in r42), equal=sum(r["info"]["shared"]["equal"] for r in r42),
              by_key={k: sum(r["info"]["shared"]["by_key"][k] for r in r42) for k in ("w2", "w4", "w8", "edge_pos")},
              by_type={t: [sum(r["info"]["shared"]["by_type"].get(t, [0, 0])[i] for r in r42) for i in (0, 1)] for t in ("i", "b", "m")})
    # the 42's fresh tables vs Phase 4's
    p4 = {(r["set"], r["stem"]): {p["t"]: p for p in r["v11"]} for r in json.loads(P4.read_text())["images"]}
    n4 = same4 = 0
    for r in r42:
        old = p4[(r["set"], r["stem"])]
        for p in r["v11"]:
            o = old.get(p["t"])
            n4 += 1
            same4 += bool(o and o["type"] == p["type"] and o["q"] == p["q"] and o["w4"] == p["w4"] and o["edge_pos"] == p["edge_pos"])
        n4 += len(set(old) - {p["t"] for p in r["v11"]})
    S = dict(descriptor_check_42=sh, phase4_tables_equal=dict(n=n4, equal=same4),
             kinds_42=dict(sum((Counter(r["info"]["kind"]) for r in r42), Counter())),
             counts_42=dict(Counter(p["type"] for r in r42 for p in r["v11"])),
             counts_38=dict(Counter(p["type"] for r in r38 for p in r["v11"])),
             excluded_by_name_38=dict(sum((Counter(r["info"]["n_excluded_by_name"]) for r in r38), Counter())),
             excluded_by_name_42=dict(sum((Counter(r["info"]["n_excluded_by_name"]) for r in r42), Counter())),
             images_42=len(r42), images_38=len(r38), phase4_labels_sha256=file_sha256(P4))
    S["pass"] = sh["n"] == sh["equal"] > 0 and n4 == same4
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "labels.json").write_text(json.dumps(dict(summary=S, images=res), indent=1))
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
