#!/usr/bin/env python3
"""Dev sub-deck verdicts: CSV -> merge_verdicts JSON conversion with a byte-exact round trip, merge, and blind summaries.
Phase A (owner, 2026-11-24): key.json is NOT opened. Item ids, stems and pair ids come from the sub-deck page's own item list
(outputs/study1/review_subdeck/review_dev_sub.html, which carries no case/control or harm field); anchors are the 12 ids
fixed earlier (11 targets + control R-dev-013), listed below as constants.

    illumination_edge/run.sh study1/subdeck_verdicts.py convert CSV            # -> CSV stem + ".json" next to it; round trip
    illumination_edge/run.sh study1/subdeck_verdicts.py check MERGED.json      # coverage of the 118 items, groups
    illumination_edge/run.sh study1/subdeck_verdicts.py conflicts A.json B.json  # every id whose records differ, both values
    illumination_edge/run.sh study1/subdeck_verdicts.py summary MERGED.json    # blind counts, non-anchor items only
Record format (the page's save1): every form field (empty string if unanswered), note, at.
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import s1common as S

KEY = "precision_review_v1__dev"
PAGE = S.OUT / "review_subdeck" / "review_dev_sub.html"
ANCHORS = {"R-dev-033", "R-dev-062", "R-dev-168", "R-dev-174", "R-dev-209", "R-dev-213", "R-dev-260", "R-dev-286", "R-dev-320",
           "R-dev-337", "R-dev-348", "R-dev-013"}
HIDDEN = ["R-dev-001", "R-dev-002", "R-dev-003", "R-dev-004", "R-dev-006", "R-dev-008", "R-dev-010", "R-dev-011", "R-dev-012",
          "R-dev-013", "R-dev-360"]                     # carried over: verdicts in review_dev storage, not shown on the sub-deck
NEW = {"R-dev-379"}


def page_data():
    h = PAGE.read_text(encoding="utf-8")
    i = h.index('{"key": "precision_review_v1__dev"')
    d, _ = json.JSONDecoder().raw_decode(h[i:])
    return d


def form_fields(d):
    return [f[0] for f in d["form"]]


def cmd_convert(csv_path):
    d = page_data()
    fields = form_fields(d)
    src = Path(csv_path)
    rows = list(csv.DictReader(open(src, newline="", encoding="utf-8")))
    rec = {}
    for r in rows:
        x = {k: r[k] for k in fields}
        x["note"] = r["note"]
        x["at"] = r["at"]
        rec[r["rid"]] = x
    out = src.with_suffix(".json")
    if out.exists():
        raise SystemExit(f"refused: {out} exists")
    doc = dict(key=KEY, saved_at=max(x["at"] for x in rec.values()), rec=rec, converted_from=src.name)
    out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    # round trip: the page's CSV writer (D.items without the carried ids, those with a record, all values quoted)
    items = [x for x in d["items"] if x["rid"] not in set(HIDDEN)]
    q = lambda v: '"' + str("" if v is None else v).replace('"', '""') + '"'
    cols = ["rid", "stem", "pair"] + fields + ["note", "at"]
    lines = [",".join(cols)] + [",".join(q(v) for v in [x["rid"], x["stem"], x["t"]] + [rec[x["rid"]][k] for k in fields] +
                                         [rec[x["rid"]]["note"], rec[x["rid"]]["at"]]) for x in items if x["rid"] in rec]
    rt = ("\n".join(lines) + "\n").encode("utf-8")
    orig = src.read_bytes()
    rt_path = src.with_name(src.stem + ".roundtrip.csv")
    rt_path.write_bytes(rt)
    same = rt == orig
    print(dict(rows=len(rows), records=len(rec), json=str(out), roundtrip=str(rt_path), roundtrip_bytes_identical=same,
               bytes=(len(orig), len(rt))))
    if not same:
        n = next(i for i, (a, b) in enumerate(zip(orig, rt)) if a != b) if any(a != b for a, b in zip(orig, rt)) else min(len(orig), len(rt))
        print("first difference at byte", n, orig[max(0, n - 40): n + 40], rt[max(0, n - 40): n + 40])


def cmd_check(merged):
    d = page_data()
    deck = [x["rid"] for x in d["items"]]
    rec = json.loads(Path(merged).read_text(encoding="utf-8"))["rec"]
    have = [r for r in deck if r in rec]
    groups = Counter("anchor" if r in ANCHORS else "R-dev-379" if r in NEW else "non-anchor review_dev" for r in deck)
    covered = Counter("anchor" if r in ANCHORS else "R-dev-379" if r in NEW else "non-anchor review_dev" for r in have)
    print(dict(deck_items=len(deck), deck_unique=len(set(deck)), with_verdict=len(have), missing=[r for r in deck if r not in rec],
               hidden_with_verdict=sum(r in rec for r in HIDDEN), shown_with_verdict=sum(r in rec for r in deck if r not in HIDDEN),
               records_outside_deck=len(set(rec) - set(deck)), groups_in_deck=dict(groups), groups_with_verdict=dict(covered)))


def cmd_conflicts(a, b):
    A = json.loads(Path(a).read_text(encoding="utf-8"))["rec"]
    B = json.loads(Path(b).read_text(encoding="utf-8"))["rec"]
    deck = {x["rid"] for x in page_data()["items"]}
    out = []
    for rid in sorted(set(A) & set(B), key=lambda r: int(r.split("-")[-1])):
        if A[rid] != B[rid]:
            diff = {k: (A[rid].get(k), B[rid].get(k)) for k in sorted(set(A[rid]) | set(B[rid])) if A[rid].get(k) != B[rid].get(k)}
            win = "A" if (A[rid].get("at") or "") >= (B[rid].get("at") or "") else "B"
            out.append(dict(rid=rid, in_deck=rid in deck, newest=win, differences=diff))
    print(json.dumps(dict(A=a, B=b, common=len(set(A) & set(B)), conflicts=len(out),
                          conflicts_only_in_at=sum(1 for c in out if set(c["differences"]) == {"at"}), list=out), indent=1, ensure_ascii=False))


def cmd_summary(merged):
    d = page_data()
    rec = json.loads(Path(merged).read_text(encoding="utf-8"))["rec"]
    items = [x["rid"] for x in d["items"] if x["rid"] not in ANCHORS and x["rid"] in rec]
    R = [rec[r] for r in items]
    out = dict(n_non_anchor=len(R))
    for k in ("label", "structure", "groove", "sharp", "plane", "metal_glass", "dark_sun", "occluder", "orient", "repeat",
              "dark_mat_shadow", "bright_vs_sun"):
        out[k] = dict(Counter(x[k] or "(blank)" for x in R).most_common())
    for sig in ("dark_sun", "occluder", "orient", "repeat", "groove"):
        ct = {}
        for x in R:
            ct.setdefault(x["label"] or "(blank)", Counter())[x[sig] or "(blank)"] += 1
        out[f"label_x_{sig}"] = {k: dict(v) for k, v in ct.items()}
    out["with_note"] = sum(1 for x in R if x["note"].strip())
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    c, args = sys.argv[1], sys.argv[2:]
    dict(convert=cmd_convert, check=cmd_check, conflicts=cmd_conflicts, summary=cmd_summary)[c](*args)
