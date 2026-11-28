#!/usr/bin/env python3
"""Phase 7 read-only check: the grader's per-pair output joins the harness's per-pair cells by pair id.

    training/grade.sh tools/join_check.py

Grader side: core.api.Grader("train") and ("val") graded once with the trivial prediction (ℓR = ℓI; pair records and ids
do not depend on the prediction); keys (image, id) of kinds i / b / m. Harness side: edge_pipeline/outputs/phase4b/
labels.json v1.1 cells (i / b / m) keyed (stem, "t=" + t). Reported for the 42 and the 38: counts per side, matched keys,
keys on one side only, and type agreement on matched keys. Writes outputs/phase7/join_check.json.
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import common as CM  # noqa: E402
from training import grade as GR  # noqa: E402


def main():
    L = json.loads((CM.EDGE / "outputs" / "phase4b" / "labels.json").read_text())
    harness = {}
    for r in L["images"]:
        grp = "the 38" if r["set"] == "draw54" else "the 42"
        for p in r["v11"]:
            harness[(r["stem"], "t=" + p["t"])] = (grp, p["type"])
    grader = {}
    for sp in ("train", "val"):
        G = GR.grader(sp)
        res = G.grade({s: G.log_I[s] for s in G.stems})
        for p in res["pairs"]:
            rec = p["rec"]
            if rec["kind"] in ("i", "b", "m"):
                grader[(rec["image"], rec["id"])] = rec["kind"]
    out = {}
    for grp in ("the 42", "the 38"):
        hk = {k for k, v in harness.items() if v[0] == grp}
        stems = {k[0] for k in hk}
        gk = {k for k in grader if k[0] in stems}
        m = hk & gk
        out[grp] = dict(images=len(stems), harness_pairs=len(hk), grader_pairs=len(gk), matched=len(m), harness_only=len(hk - gk),
                        grader_only=len(gk - hk), type_agree=sum(harness[k][1] == grader[k] for k in m),
                        by_type=dict(Counter(harness[k][1] for k in m)), ids_unique=len(gk) == len({k for k in gk}))
    out["grader_images_total"] = len({k[0] for k in grader})
    CM.OUT.joinpath("phase7").mkdir(parents=True, exist_ok=True)
    (CM.OUT / "phase7" / "join_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
