#!/usr/bin/env python3
"""The owner's labels of the two annotation queues (METRICS.md "Owner labels of the two annotation queues"). CPU only.

    taskset -c 0-3 edge_pipeline/run.sh tools/owner_labels_1130.py

Validation (rows, item IDs and every original column against the queue; allowed labels; counts; blanks), then:
  pairs     per key.csv decision (linked / near): same / different / unsure / blank; linked precision; near gain and cost;
            Wilson 95% intervals; near split by the witnessed flag;
  contours  the label breakdown by tier; the frozen method's contour score (outputs/phase8f/cscores) material vs shadow:
            AUC with an image-cluster bootstrap (2000, rng 0), recall and shadow share at the 1% / 5% marks; the queue's
            own score (prep outputs/phase8j/cscores) AUC for reference.
Queues, key and the queue's own score are read in place (read-only) in the prep worktree. "unsure" is excluded from
every metric. No score is refitted. Writes outputs/owner_labels_1130/report.json.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

LAB = SRC.ROOT / "data" / "labels"
F8J = LAB / "contours_8j_labels_yueren_2026-11-30.csv"
F8M = LAB / "pairs_8m_labels_yueren_2026-11-30.csv"
PREP = PP.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs"
Q8J = PREP / "phase8j" / "annotation_queue" / "queue.csv"
Q8M = PREP / "phase8m" / "queue" / "queue.csv"
K8M = PREP / "phase8m" / "queue" / "key.csv"
CS_QUEUE = PREP / "phase8j" / "cscores"
CS_FROZEN = SRC.OUT / "phase8f" / "cscores"
ALLOWED = {"contours": ("material", "shadow", "both", "unsure"), "pairs": ("same material", "different material", "unsure")}
OUT = SRC.OUT / "owner_labels_1130"


def rows(p):
    with open(p, newline="") as f:
        r = list(csv.reader(f))
    return r[0], r[1:]


def validate(kind, fl, fq, id_cols):
    hl, rl = rows(fl)
    hq, rq = rows(fq)
    res = dict(file=str(fl), sha256=file_sha256(fl), queue=str(fq), queue_sha256=file_sha256(fq), n_rows=len(rl), n_queue=len(rq))
    res["header_ok"] = hl == hq or (hl[:len(hq)] == hq and hl[len(hq):] == ["notes"])
    il, iq = {h: i for i, h in enumerate(hl)}, {h: i for i, h in enumerate(hq)}
    res["ids_match_in_order"] = len(rl) == len(rq) and all(tuple(a[il[c]] for c in id_cols) == tuple(b[iq[c]] for c in id_cols)
                                                         for a, b in zip(rl, rq))
    other = [h for h in hq if h not in ("label", "notes")]
    res["other_columns_verbatim"] = len(rl) == len(rq) and all(a[il[h]] == b[iq[h]] for a, b in zip(rl, rq) for h in other)
    labels = [r[il["label"]].strip() for r in rl]
    res["counts"] = dict(Counter(labels))
    res["blanks"] = sum(x == "" for x in labels)
    res["not_allowed"] = sorted({x for x in labels if x and x not in ALLOWED[kind]})
    res["n_notes"] = sum(bool(r[il["notes"]].strip()) for r in rl) if "notes" in il else 0
    res["ok"] = bool(res["header_ok"] and res["ids_match_in_order"] and res["other_columns_verbatim"] and not res["not_allowed"])
    return res, [dict(zip(hl, r)) for r in rl]


def wilson(k, n, z=1.959964):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return dict(value=p, k=k, n=n, ci=[float(c - h), float(c + h)])


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return None
    allv = np.concatenate([pos, neg])
    ranks = np.argsort(np.argsort(allv, kind="mergesort"), kind="mergesort").astype(float) + 1
    for v in np.unique(allv):                              # mid-ranks for ties
        m = allv == v
        ranks[m] = ranks[m].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def auc_boot(items, key, B=2000, seed=0):
    """items: dicts with stem, label (material / shadow), key score. Image-cluster percentile bootstrap."""
    stems = sorted({x["stem"] for x in items})
    by = {s: [x for x in items if x["stem"] == s] for s in stems}
    val = auc([x[key] for x in items if x["label"] == "material"], [x[key] for x in items if x["label"] == "shadow"])
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(B):
        pick = [x for s in rng.choice(stems, len(stems), replace=True) for x in by[s]]
        a = auc([x[key] for x in pick if x["label"] == "material"], [x[key] for x in pick if x["label"] == "shadow"])
        if a is not None:
            bs.append(a)
    return dict(value=val, ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n_boot=len(bs),
                n_material=sum(x["label"] == "material" for x in items), n_shadow=sum(x["label"] == "shadow" for x in items),
                n_images=len(stems))


def scores(d, stem):
    with np.load(d / f"{stem}.npz") as z:
        return dict(zip(z["ids"].tolist(), z["logit"].tolist()))


def main():
    R = dict(protocol="METRICS.md 'Owner labels of the two annotation queues'")
    v8j, L8J = validate("contours", F8J, Q8J, ("rank", "stem", "contour_id"))
    v8m, L8M = validate("pairs", F8M, Q8M, ("item", "stem"))
    R["validation"] = dict(contours=v8j, pairs=v8m)
    print(json.dumps(R["validation"], indent=1), flush=True)
    if not (v8j["ok"] and v8m["ok"]):
        raise SystemExit("validation FAILED")
    # ---- pairs
    key = {r["item"]: r for r in csv.DictReader(open(K8M, newline=""))}
    if set(key) != {r["item"] for r in L8M}:
        raise SystemExit("key.csv items differ from the queue's")
    P = {}
    for dec in ("linked", "near"):
        sel = [r for r in L8M if key[r["item"]]["decision"] == dec]
        c = Counter(r["label"].strip() or "blank" for r in sel)
        same, diff = c.get("same material", 0), c.get("different material", 0)
        P[dec] = dict(n=len(sel), n_images=len({r["stem"] for r in sel}), counts=dict(c),
                      share_same=wilson(same, same + diff), share_different=wilson(diff, same + diff))
        if dec == "near":
            P[dec]["by_witnessed"] = {w: dict(Counter(r["label"].strip() or "blank" for r in sel if key[r["item"]]["witnessed"] == w))
                                      for w in sorted({key[r["item"]]["witnessed"] for r in sel})}
    R["pairs"] = P
    # ---- contours
    split = SRC.split_table()
    items, missing = [], []
    for r in L8J:
        s, c = r["stem"], int(r["contour_id"])
        fz, qs = scores(CS_FROZEN, s), scores(CS_QUEUE, s)
        if c not in fz:
            missing.append(f"{s}:{c}")
        items.append(dict(stem=s, cid=c, tier=r["tier"], label=r["label"].strip(), split=split[s]["split"],
                          frozen=fz.get(c, np.nan), queue=qs.get(c, np.nan), queue_csv_logit=float(r["logit"])))
    th = json.loads((CS_FROZEN / "thresholds.json").read_text())["thresholds"]
    C = dict(n=len(items), splits=dict(Counter(x["split"] for x in items)), n_images=len({x["stem"] for x in items}),
             by_tier={t: dict(Counter(x["label"] or "blank" for x in items if x["tier"] == t)) for t in sorted({x["tier"] for x in items})},
             queue_csv_logit_equals_queue_score=sum(abs(x["queue"] - x["queue_csv_logit"]) < 1e-12 for x in items),
             frozen_score_missing=missing, frozen_score_negative=sum(x["frozen"] < 0 for x in items if np.isfinite(x["frozen"])),
             frozen_vs_queue_corr=float(np.corrcoef([x["frozen"] for x in items], [x["queue"] for x in items])[0, 1]))
    ms = [x for x in items if x["label"] in ("material", "shadow") and np.isfinite(x["frozen"])]
    C["auc_frozen"] = auc_boot(ms, "frozen")
    C["auc_queue_score"] = auc_boot([x for x in items if x["label"] in ("material", "shadow")], "queue")
    C["marks"] = {f: dict(threshold=th[f], recall_material=wilson(sum(x["frozen"] >= th[f] for x in ms if x["label"] == "material"),
                                                                   sum(x["label"] == "material" for x in ms)),
                          shadow_at_or_above=wilson(sum(x["frozen"] >= th[f] for x in ms if x["label"] == "shadow"),
                                                    sum(x["label"] == "shadow" for x in ms))) for f in ("0.01", "0.05")}
    for lab in ("material", "shadow", "both"):
        v = [x["frozen"] for x in items if x["label"] == lab and np.isfinite(x["frozen"])]
        C[f"frozen_logit_{lab}"] = dict(n=len(v), median=float(np.median(v)) if v else None,
                                        q25=float(np.percentile(v, 25)) if v else None, q75=float(np.percentile(v, 75)) if v else None)
    R["contours"] = C
    R["inputs"] = dict(key_sha256=file_sha256(K8M), thresholds_sha256=file_sha256(CS_FROZEN / "thresholds.json"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(R, indent=1, default=float))
    print(json.dumps(dict(pairs=P, contours=C), indent=1, default=float), flush=True)
    print("report.json", file_sha256(OUT / "report.json"), flush=True)


if __name__ == "__main__":
    main()
