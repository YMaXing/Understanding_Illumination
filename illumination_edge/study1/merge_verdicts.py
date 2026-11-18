#!/usr/bin/env python3
"""Merge precision-review verdict exports (the review pages' "save JSON" files) by item ID, newest verdict wins.

    illumination_edge/run.sh study1/merge_verdicts.py OUT.json IN1.json IN2.json ... [--selftest]

Why: the pages' "load JSON" merges by item ID, but on a conflict the loaded file's record replaces the stored one even when
it is older (tested 2026-11-18 on a copy of review_dev.html). This script merges offline instead:
  - every input must carry the same page key (e.g. precision_review_v1__dev); otherwise it refuses;
  - per item ID, the record with the latest "at" timestamp wins (ties: the later input file); records are never mixed
    field by field;
  - conflicts (the same ID with different records) are listed with both timestamps;
  - the output has the pages' format {key, saved_at, rec}, so it can be loaded into review_dev.html or the sub-deck: its
    records are the newest, so the page's file-wins rule then does no harm.
Inputs are only read.
"""

import argparse
import datetime as dt
import json
import sys
from pathlib import Path


def merge(docs):
    keys = {d["key"] for d in docs}
    if len(keys) != 1:
        raise SystemExit(f"refused: inputs belong to different pages: {sorted(keys)}")
    out, src, conflicts = {}, {}, []
    for i, d in enumerate(docs):
        for rid, r in d["rec"].items():
            if rid in out and out[rid] != r:
                old = out[rid]
                win = r if (r.get("at") or "") >= (old.get("at") or "") else old
                conflicts.append(dict(rid=rid, kept_from=i if win is r else src[rid], at_kept=win.get("at"),
                                      at_dropped=(old if win is r else r).get("at")))
                if win is r:
                    out[rid], src[rid] = r, i
            elif rid not in out:
                out[rid], src[rid] = r, i
    return dict(key=keys.pop(), saved_at=dt.datetime.now(dt.timezone.utc).isoformat(), rec=out), conflicts


def selftest():
    K = "precision_review_v1__dev"
    a = dict(key=K, rec={"R-dev-001": dict(label="x", at="2026-11-18T10:00:00Z"), "R-dev-002": dict(label="new", at="2026-11-18T12:00:00Z")})
    b = dict(key=K, rec={"R-dev-002": dict(label="old", at="2026-11-18T09:00:00Z"), "R-dev-003": dict(label="y", at="2026-11-18T11:00:00Z")})
    m, c = merge([a, b])
    assert m["rec"]["R-dev-002"]["label"] == "new" and set(m["rec"]) == {"R-dev-001", "R-dev-002", "R-dev-003"}, m
    assert len(c) == 1 and c[0]["rid"] == "R-dev-002" and c[0]["at_kept"] == "2026-11-18T12:00:00Z", c
    m2, _ = merge([b, a])
    assert m2["rec"] == m["rec"], "order-dependent"
    try:
        merge([a, dict(key="other", rec={})])
        raise AssertionError("mixed keys accepted")
    except SystemExit:
        pass
    print("selftest OK: union of IDs, newest verdict wins in either input order, conflicts listed, mixed page keys refused")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?")
    ap.add_argument("inputs", nargs="*")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    if not a.out or len(a.inputs) < 1:
        ap.error("need OUT.json and at least one input")
    if any(Path(a.out).resolve() == Path(p).resolve() for p in a.inputs):
        raise SystemExit("refused: OUT is one of the inputs")
    m, c = merge([json.loads(Path(p).read_text()) for p in a.inputs])
    Path(a.out).write_text(json.dumps(m, indent=1))
    print(f"{len(m['rec'])} items -> {a.out}; conflicts {len(c)}")
    for x in c:
        print(f"  {x['rid']}: kept {x['at_kept']} (input {x['kept_from']}), dropped {x['at_dropped']}", file=sys.stderr)


if __name__ == "__main__":
    main()
