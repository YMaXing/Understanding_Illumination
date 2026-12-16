#!/usr/bin/env python3
"""Targeted kit amendment (DECISIONS.md 2026-12-12, "Targeted kit amendment"): the 206 d_R items first, shuffled within
the block (numpy default_rng(20261213)); the other 1,236 after them in their current relative order. Carries the
pre-amendment labels over by item number only: label values and times are copied unchanged and never printed or
counted by value. Old-numbered files are archived outside the kit folder.

    training/grade.sh tools/reflection_kit_reorder.py
"""

import csv
import hashlib
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reflection_sizing as RS  # noqa: E402

OUT = RS.OUT
KIT = OUT / "label_kit_targeted"
ARCH = OUT / "label_kit_targeted_v1"
REG = {"labels.csv": "70dde5b76b51d64c63d6885e3589091e3a48d9ffcce284ffa927b63639df7fbd",
       "labels_log.csv": "bbed860b7ba0fa32a7c4575af4b31e75dfc176e4f79148d3fce9243252443946"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def restamp(job):
    import cv2
    cv2.setNumThreads(1)
    src, dst, n = job
    im = cv2.imread(str(src), cv2.IMREAD_COLOR)
    head = np.full((26, im.shape[1], 3), 40, np.uint8)
    cv2.putText(head, f"item {n:04d}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.imwrite(str(dst), np.concatenate([head, im[26:]], 0), [cv2.IMWRITE_PNG_COMPRESSION, 6])
    return n


def main():
    for f, h in REG.items():
        if sha(KIT / f) != h:
            raise SystemExit(f"{f} changed since the registration; stop")
    if ARCH.exists():
        raise SystemExit(f"{ARCH} exists; already reordered?")
    S = json.loads((OUT / "targeted_sample.json").read_text())
    items = S["items"]
    N = len(items)
    if [it["file"] for it in items] != [f"items/item_{n:04d}.png" for n in range(1, N + 1)]:
        raise SystemExit("sample record is not in item order")
    d_old = [n for n in range(1, N + 1) if items[n - 1]["kind"] == "d_R"]
    rest = [n for n in range(1, N + 1) if items[n - 1]["kind"] != "d_R"]
    perm = np.random.default_rng(20261213).permutation(len(d_old))
    order = [d_old[j] for j in perm] + rest                     # order[new - 1] = old
    new_of = {old: new for new, old in enumerate(order, 1)}
    # archive the first numbering outside the kit folder
    ARCH.mkdir()
    shutil.move(str(KIT / "items"), str(ARCH / "items"))
    for f in ("labels.csv", "labels_log.csv"):
        shutil.copy2(KIT / f, ARCH / f)
    shutil.copy2(OUT / "targeted_key.csv", OUT / "targeted_key_v1.csv")
    shutil.copy2(OUT / "targeted_sample.json", OUT / "targeted_sample_v1.json")
    (KIT / "items").mkdir()
    jobs = [(ARCH / "items" / f"item_{old:04d}.png", KIT / "items" / f"item_{new:04d}.png", new) for new, old in enumerate(order, 1)]
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(restamp, jobs, chunksize=16))
    # carry labels over by item number (values untouched)
    pre = []
    for f in ("labels.csv", "labels_log.csv"):
        with open(ARCH / f, newline="") as fh:
            rd = csv.reader(fh)
            head = next(rd)
            rows = [[str(new_of[int(r[0])])] + r[1:] for r in rd]
        if f == "labels.csv":
            rows.sort(key=lambda r: int(r[0]))
            pre = sorted(int(r[0]) for r in rows)
        with open(KIT / f, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(head)
            w.writerows(rows)
    # new numbering's key and sample record (outside the kit folder)
    new_items = []
    for new, old in enumerate(order, 1):
        it = dict(items[old - 1])
        it.update(file=f"items/item_{new:04d}.png", item_v1=old)
        new_items.append(it)
    with open(OUT / "targeted_key.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "image", "pair_id"])
        w.writerows([[it["file"], it["image"], it["pair_id"]] for it in new_items])
    S2 = dict(S, items=new_items, amendment=dict(d_block=[1, len(d_old)], d_shuffle_seed=20261213,
                                                 labelled_before_amendment=pre, labels_v1_sha256=REG))
    (OUT / "targeted_sample.json").write_text(json.dumps(S2, indent=1))
    assert all(it["kind"] == "d_R" for it in new_items[:len(d_old)]) and all(it["kind"] != "d_R" for it in new_items[len(d_old):])
    print(json.dumps(dict(items=N, d_block=len(d_old), d_failing=sum(it["status"] == "failing" for it in new_items[:len(d_old)]),
                          labelled_carried=len(pre), labelled_in_d_block=sum(n <= len(d_old) for n in pre),
                          labels_sha256=sha(KIT / "labels.csv"), log_sha256=sha(KIT / "labels_log.csv")), indent=1))


if __name__ == "__main__":
    main()
