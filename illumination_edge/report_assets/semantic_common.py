"""Semantic class boundaries as material edges: label maps, boundaries and region splits (owner 2026-12-15; information
only; val only; numpy + scipy; imported by semantic_check.py, semantic_jobs.py and semantic_report.py).

Masks: OUT/semantic/masks/sam3/<stem>.npz (semantic_masks.py). Score threshold t in {0.3, 0.5} (instances with score >= t).
Excluded: the instances semantic_masks flagged as the earlier 094 #2 (IoU >= 0.5; record.json "exclusion").

Variants (fixed before the step 3 check):
- "cls" (the main variant, brief steps 1-2): the 16 class prompts only. Instance map: every kept instance is painted in
  descending mask area, so where masks overlap the smaller mask wins. Label = the instance's class; unmasked pixels get
  the background label 0. Class boundaries = 4-neighbour label changes (instances of one class share a label, so instance
  boundaries within a class do not count; boundaries to background do).
- "piece_d0.1", "piece_d0.2" (amendment 1): the 16 class prompts plus tile, paving stone, brick, in one instance map
  (smaller wins over all 19). Pixels of non-piece classes get their class label as in "cls". Instance difference =
  RMS over the three channels of the per-channel medians of log I over the instance's own non-saturated, positive
  pixels. Instance boundaries in other classes never count.
  - Pair check (step 3; piece_separated): two patch centres are separated when their class labels differ, or when they
    lie on two different instances of one piece class whose difference exceeds d (the amendment's rule, pairwise).
  - Partition (region split, boundaries and band; label_map): the split needs one label per pixel, so the instances of
    one piece class are joined (union-find) when their difference is <= d, over every pair of the class's instances in
    the image (touching or not); joined instances share a label. Joins chain, so two instances that differ by more than
    d can end up in one component through others: such pairs are counted (all pairs and touching pairs) and listed.
  First pass (superseded, outputs kept as check/firstpass_*): joins only between touching instances (4-neighbours in
  the instance map) and the pair check read the partition, so two same-class instances that do not touch (tiles with
  unmasked grout between them) were always separated, with no d test; this contradicted the amendment's rule.
Label encoding: class index k in semantic_masks.PROMPTS -> k + 1; piece components -> 1000 + component id; background 0.
Boundary pixels (MT.crack): a pixel whose upper or left neighbour has another label (one side of each crack).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

CLASS_PROMPTS = ["car", "truck", "van", "trash can", "fire hydrant", "bench", "sign", "railing", "window", "door", "wall",
                 "road", "sidewalk", "road marking", "curb", "grass"]
PIECE_PROMPTS = ["tile", "paving stone", "brick"]
PROMPTS = CLASS_PROMPTS + PIECE_PROMPTS
THRS = (0.3, 0.5)
DS = (0.1, 0.2)
VARIANTS = ["cls"] + [f"piece_d{d}" for d in DS]
MIN_PIECE = 50
BAND_PX = 2.0
SAT = 65000.0
SEM = MT.OUT / "semantic"
MASKS = SEM / "masks" / "sam3"


def stems():
    S = json.loads((MT.PS / "eval" / "stage6" / "results.json").read_text())["scopes"]["val_without_084"]["images"]
    for s in S:
        MT.split_guard(s)
    return S


def excluded(stem):
    rec = json.loads((MASKS / "record.json").read_text())["exclusion"]
    return set(rec["excluded"]) if stem == rec["stem"] else set()


def load(stem):
    MT.split_guard(stem)
    z = np.load(MASKS / f"{stem}.npz")
    return z["masks"], z["scores"], [str(x) for x in z["labels"]]


def name(lab_value):
    v = int(lab_value)
    if v == 0:
        return "background"
    if v >= 1000:
        return f"piece#{v - 1000}"
    return PROMPTS[v - 1]


def instance_map(masks, scores, labels, t, prompts, excl):
    """(H, W) int: index of the winning instance, -1 = unmasked. Smaller masks are painted later and win."""
    H, W = masks.shape[1:]
    keep = [k for k in range(len(scores)) if scores[k] >= t and labels[k] in prompts and k not in excl]
    area = {k: int(masks[k].sum()) for k in keep}
    inst = np.full((H, W), -1, np.int64)
    for k in sorted(keep, key=lambda k: (-area[k], k)):
        inst[masks[k]] = k
    return inst, keep


def _adjacent_pairs(inst):
    a = np.concatenate([inst[:, :-1].ravel(), inst[:-1, :].ravel()])
    b = np.concatenate([inst[:, 1:].ravel(), inst[1:, :].ravel()])
    sel = (a != b) & (a >= 0) & (b >= 0)
    p = np.stack([np.minimum(a[sel], b[sel]), np.maximum(a[sel], b[sel])], 1)
    return np.unique(p, axis=0) if len(p) else np.zeros((0, 2), np.int64)


def label_map(stem, t, variant, lin=None, cache=None, extra=None):
    """Returns (lab (H, W) int32, info); for a piece variant, fills `extra` (if given) with inst, cls, med, d for
    piece_separated."""
    masks, scores, labels = cache if cache is not None else load(stem)
    excl = excluded(stem)
    if variant == "cls":
        inst, keep = instance_map(masks, scores, labels, t, set(CLASS_PROMPTS), excl)
        cls_of = np.array([PROMPTS.index(lb) + 1 for lb in labels] + [0], np.int32)   # index -1 -> 0
        lab = cls_of[inst]
        return lab.astype(np.int32), dict(instances=len(keep), visible=int(len(np.unique(inst[inst >= 0]))))
    d = float(variant.split("_d")[1])
    inst, keep = instance_map(masks, scores, labels, t, set(PROMPTS), excl)
    cls_of = np.array([PROMPTS.index(lb) + 1 for lb in labels] + [0], np.int32)
    lab = cls_of[inst].astype(np.int64)
    if lin is None:
        lin = MT.load_linear(stem)
    ok = (lin > 0).all(-1) & (lin < SAT).all(-1)
    logI = np.log(np.maximum(lin, 1e-12))
    vis = [int(k) for k in np.unique(inst[inst >= 0]) if labels[k] in PIECE_PROMPTS]
    med = {}
    for k in vis:
        m = (inst == k) & ok
        med[k] = np.median(logI[m], axis=0) if m.sum() >= 1 else None
    parent = {k: k for k in vis}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    touch = {(int(a), int(b)) for a, b in _adjacent_pairs(inst)}
    pairs, diffs = [], {}
    for i, a in enumerate(vis):
        for b in vis[i + 1:]:
            if labels[a] != labels[b]:
                continue
            diffs[(a, b)] = idiff(med, a, b)
            pairs.append((a, b))
    for a, b in sorted(pairs, key=lambda p: diffs[p]):
        if diffs[(a, b)] <= d:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    comp = {}
    for k in vis:
        comp.setdefault(find(k), len(comp))
    for k in vis:
        lab[inst == k] = 1000 + comp[find(k)]
    if extra is not None:
        extra.update(inst=inst, cls=cls_of[inst], med=med, d=d)
    chained = [dict(a=a, b=b, diff=diffs[(a, b)], touching=(a, b) in touch) for (a, b) in pairs if diffs[(a, b)] > d and find(a) == find(b)]
    tp = [p for p in pairs if p in touch]
    info = dict(instances=len(keep), visible=int(len(np.unique(inst[inst >= 0]))), piece_instances=len(vis),
                piece_components=len(comp), same_class_pairs=len(pairs), pairs_over_d=int(sum(diffs[p] > d for p in pairs)),
                touching_same_class_pairs=len(tp), touching_pairs_over_d=int(sum(diffs[p] > d for p in tp)),
                chained_over_d=chained, chained_touching_over_d=int(sum(c["touching"] for c in chained)),
                piece_medians={int(k): (None if med[k] is None else [float(x) for x in med[k]]) for k in vis},
                piece_component_of={int(k): int(comp[find(k)]) for k in vis},
                piece_class_of={int(k): labels[k] for k in vis})
    return lab.astype(np.int32), info


def idiff(med, a, b):
    if med.get(a) is None or med.get(b) is None:
        return float("inf")
    return float(np.sqrt(np.mean((med[a] - med[b]) ** 2)))


def piece_separated(extra, ya, xa, yb, xb):
    """The amendment's pair rule: class labels differ, or two different instances of one piece class differ by > d."""
    ca, cb = int(extra["cls"][ya, xa]), int(extra["cls"][yb, xb])
    if ca != cb:
        return True
    ia, ib = int(extra["inst"][ya, xa]), int(extra["inst"][yb, xb])
    if ia == ib or ia not in extra["med"] or ib not in extra["med"]:
        return False
    return idiff(extra["med"], min(ia, ib), max(ia, ib)) > extra["d"]


def boundary(lab):
    return MT.crack(lab)


def band(lab, px=BAND_PX):
    from scipy import ndimage as ndi
    b = boundary(lab)
    if not b.any():
        return b
    return ndi.distance_transform_edt(~b) <= px


def split_regions(groups, lab, min_piece=MIN_PIECE):
    """Split every stored region by label: within region g, the largest label piece keeps id g, every other piece with
    >= min_piece px gets a new id (after the image's largest), pieces under min_piece px stay with g. A region with one
    piece of >= min_piece px is unchanged, so an unchanged partition gives the stored array exactly."""
    new = groups.copy()
    nid = int(groups.max()) + 1
    pairs, cnt = np.unique(np.stack([groups.ravel(), lab.ravel()], 1), axis=0, return_counts=True)
    pieces, moved = 0, 0
    order = np.lexsort((-cnt, pairs[:, 0]))
    seen = set()
    for i in order:
        g, c = int(pairs[i, 0]), int(pairs[i, 1])
        n = int(cnt[i])
        if g not in seen:          # the largest piece of g keeps the id
            seen.add(g)
            continue
        if n < min_piece:
            continue
        new[(groups == g) & (lab == c)] = nid
        nid += 1
        pieces += 1
        moved += n
    return new, dict(new_regions=pieces, px_moved=moved)
