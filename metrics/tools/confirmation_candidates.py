#!/usr/bin/env python3
"""Propose confirmation-set candidates from image_data/val_set (owner, Checkpoint 4). Read-only apart from --out.

    metrics/run.sh tools/confirmation_candidates.py [--n 25] [--seed 20261118] [--keep-fresh-span]

Eligible = val_set TIFFs minus: every annotated image (config splits.eval), the glossy pool (image_data/glossy/*.tif),
acharya_mrudula_068 (held-out protocol exclusion), visaria_keval_087 (excluded by the held-out annotator as too hard to
annotate), and, unless --keep-fresh-span, the stems at positions 17-109 of the held-out draw sequence
(illumination_edge/heldout_frozen/sample.json, seed 20261109): FRESH_PROTOCOL.md reserves 17-25 and counts 26-109
for the fresh bundle test, and forbids computing anything on them first.
Draw: numpy default_rng(seed).permutation over the eligible stems sorted by name; the first n. Writes
metrics/confirmation/candidates.json (tracked) and a contact sheet metrics/runs/confirmation/candidates.png.
"""

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import config as K  # noqa: E402

FRESH_SPAN = (17, 109)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--seed", type=int, default=20261118)
    ap.add_argument("--keep-fresh-span", action="store_true")
    a = ap.parse_args()
    cfg = K.load_config()
    pool = K.REPO / "image_data" / "val_set"
    stems = sorted(p.stem for p in pool.glob("*.tif"))
    annotated = set(K.eval_stems(cfg))
    glossy = {p.stem for p in (K.REPO / "image_data" / "glossy").glob("*.tif")}
    seq = json.loads((K.REPO / "illumination_edge" / "heldout_frozen" / "sample.json").read_text())["sequence"]
    fresh = {x["stem"] for x in seq if FRESH_SPAN[0] <= x["rank"] <= FRESH_SPAN[1]} if not a.keep_fresh_span else set()
    fixed = {"acharya_mrudula_068": "held-out protocol exclusion", "visaria_keval_087": "excluded by the held-out annotator (too hard)"}
    excl = {}
    for s in stems:
        why = [w for w, c in (("annotated", s in annotated), ("glossy pool", s in glossy),
                              (fixed.get(s, ""), s in fixed), ("fresh protocol span 17-109", s in fresh)) if c]
        if why:
            excl[s] = why
    elig = [s for s in stems if s not in excl]
    perm = np.random.default_rng(a.seed).permutation(len(elig))
    pick = [elig[i] for i in perm[: a.n]]
    rows = []
    thumbs = []
    for k, s in enumerate(pick, 1):
        p = pool / f"{s}.tif"
        I = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)[..., ::-1]
        ref = max(np.percentile(I, 99.5), 1)
        t = (np.clip(I / ref, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
        H, W = t.shape[:2]
        sc = 300 / max(H, W)
        t = cv2.resize(t, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA)
        tile = np.full((330, 300, 3), 24, np.uint8)
        tile[:t.shape[0], (300 - t.shape[1]) // 2:(300 - t.shape[1]) // 2 + t.shape[1]] = t
        cv2.putText(tile, f"{k}. {s}", (4, 322), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
        thumbs.append(tile[..., ::-1])
        rows.append(dict(rank=k, stem=s, H=H, W=W, sha256=K.sha256(p), path=str(p.relative_to(K.REPO))))
    cols = 5
    while len(thumbs) % cols:
        thumbs.append(np.full_like(thumbs[0], 24))
    sheet = np.vstack([np.hstack(thumbs[r * cols:(r + 1) * cols]) for r in range(len(thumbs) // cols)])
    od = K.METRICS / "runs" / "confirmation"
    od.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(od / "candidates.png"), sheet)
    out = dict(drawn_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), pool=str(pool.relative_to(K.REPO)),
               pool_tiffs=len(stems), n_eligible=len(elig), seed=a.seed,
               method="numpy default_rng(seed).permutation over the eligible stems sorted by name; first n",
               excluded_counts={w: sum(w in v for v in excl.values()) for w in
                                ("annotated", "glossy pool", "fresh protocol span 17-109", *fixed.values())},
               fresh_span_excluded=not a.keep_fresh_span, candidates=rows, picked=None,
               note="the owner picks about 15 non-glossy candidates; record them in 'picked' and in config splits.eval.confirmation")
    cd = K.METRICS / "confirmation"
    cd.mkdir(exist_ok=True)
    (cd / "candidates.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "candidates"}, indent=1))
    for r in rows:
        print(f"{r['rank']:2d}. {r['stem']}  {r['W']}x{r['H']}")
    print(od / "candidates.png")


if __name__ == "__main__":
    main()
