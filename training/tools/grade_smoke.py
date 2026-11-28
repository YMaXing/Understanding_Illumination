#!/usr/bin/env python3
"""Phase 7 Part E: one grader call end to end on one val image, from the smoke test's predicted a (grader env).

    training/grade.sh tools/grade_smoke.py [phase7 | phase7b]

log R = ℓI − a·n, with ℓI from the grader's own loader (Grader keep_log_I) and n the bundle isd (bundle_reader);
Grader("val", images=[stem]) (never test). Writes outputs/phase7/smoke_grade.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import common as CM  # noqa: E402
from training import grade as GR  # noqa: E402


def main():
    sub = sys.argv[1] if len(sys.argv) > 1 else "phase7"
    z = np.load(CM.OUT / sub / "smoke_val_a.npz")
    stem, arm = str(z["stem"]), str(z["arm"])
    CM.assert_allowed(stem)
    if str(CM.METRICS) not in sys.path:
        sys.path.insert(0, str(CM.METRICS))
    from core.api import Grader
    G = Grader("val", images=[stem], keep_log_I=True)
    n = CM.read_bundle(arm, stem)["isd"]
    pred = GR.pred_from_a(G.log_I[stem], z["a"], n)
    res = G.grade({stem: pred})
    out = dict(stem=stem, arm=arm, headline=GR.headline(res), n_pairs=len(res["pairs"]), warnings=res.get("warnings"), seconds=res.get("seconds"),
               trivial=GR.headline(G.grade({stem: G.log_I[stem]})))
    (CM.OUT / sub / "smoke_grade.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
