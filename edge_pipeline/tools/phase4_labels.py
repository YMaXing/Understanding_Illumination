#!/usr/bin/env python3
"""Phase 4: label tables for the harness on the 42 (edge_pipeline/labels.py; METRICS.md).

    edge_pipeline/run.sh tools/phase4_labels.py [--workers 8]

frozen  set_config pairs with the walkthrough descriptors (parity only)
v1.1    tag annotations-v1.1, i / b / m (s, d excluded by name; other types refused); frozen descriptor where the pair
        is unchanged, else importance.pair_s (i / b rule)
Control: for every v1.1 pair that takes a frozen descriptor, |pair_s(L_4, q, 4)| recomputed must equal the frozen w4
exactly, and its te the frozen edge_pos for i / b pairs.
Writes outputs/phase4/labels.json (pair geometry, type, w4, edge_pos; no labels are printed). The 4 network-test images
are never read.
"""

import argparse
import json
import multiprocessing
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import labels as LB  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402

OUT = SRC.OUT / "phase4"
QKEYS = ("a_row", "a_col", "b_row", "b_col", "half_a", "half_b")


def compact(p):
    return dict(t=p["t"], type=p["type"], w4=p["w4"], edge_pos=p["edge_pos"], desc_source=p["desc_source"],
                q={k: float(p["q"][k]) for k in QKEYS})


def _one(job):
    import cv2
    cv2.setNumThreads(1)
    setname, stem = job
    fz = LB.frozen_pairs(setname, stem)
    L4 = LB.image_L4(setname, stem)
    v, info = LB.v11_pairs(setname, stem, L4=L4, frozen=fz)
    ctrl = dict(n=0, w4_equal=0, edge_pos_equal=0, n_ib=0)
    for p in v:
        if p["desc_source"] != "frozen":
            continue
        w4, te = LB.pair_desc(L4, p["q"])
        ctrl["n"] += 1
        ctrl["w4_equal"] += w4 == p["w4"]
        if p["type"] in ("i", "b"):
            ctrl["n_ib"] += 1
            ctrl["edge_pos_equal"] += te == p["edge_pos"]
    return dict(set=setname, stem=stem, frozen=[compact(p) for p in fz], v11=[compact(p) for p in v], info=info, control=ctrl)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_one, SRC.jobs_42()))
    tot = dict(images=len(res), frozen=dict(Counter(p["type"] for r in res for p in r["frozen"])),
               v11=dict(Counter(p["type"] for r in res for p in r["v11"])),
               v11_desc_source=dict(Counter(p["desc_source"] for r in res for p in r["v11"])),
               v11_excluded_by_name=dict(sum((Counter(r["info"]["n_excluded_by_name"]) for r in res), Counter())),
               control={k: sum(r["control"][k] for r in res) for k in ("n", "w4_equal", "n_ib", "edge_pos_equal")})
    tot["pass"] = tot["control"]["n"] == tot["control"]["w4_equal"] and tot["control"]["n_ib"] == tot["control"]["edge_pos_equal"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "labels.json").write_text(json.dumps(dict(summary=tot, images=res), indent=1))
    print(json.dumps(tot, indent=1))


if __name__ == "__main__":
    main()
