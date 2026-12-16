#!/usr/bin/env python3
"""Report tables, cross-check of the 14 Dec presentation (derived scope details for the mismatch notes). Read-only.

(a) Soft step + confidence with the Hessian loss, loss-term screen (12 train images, screen12), tau* 0.30: shadow pairs
    failing / eligible, pooled over the 12 images, for configuration 3 (20k snapshot), soft step + confidence (first
    derivative) and soft step + confidence + Hessian (2x and stop-at-G saves), from eval/stage2_all/rows.json
    (SHA-256 prefix 52e771cf63f4d71f2dc1 recorded in pipeline-study DECISIONS 679c629). Self-check: each pooled rate
    equals the stored ER_i@0.30 in eval/stage2_all/results.json (prefix 38764a626bab358a6689, same entry).
(b) Validation diagnosis, shadow pairs failing under soft step + confidence and passing under configuration 3
    (eval/stage6_diag/results.json, full SHA-256 recorded in DECISIONS d807f41): self-check of the stored counts
    (55 / 42; relaxed >= 0.5: 36 / 32) and the stored median 0.730 [q1 0.652, q3 0.827] over the 36 (quantiles as
    stage6_diag.q: np.median, np.percentile 25 / 75); then the same quantiles over the 32 relaxed pairs of val without
    taiwei_cui_084, and per-image counts of the relaxed pairs.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import hashlib
import json
from pathlib import Path

import numpy as np

PS = PP.root("pipeline_study") / "eval"
ROWS = PS / "stage2_all" / "rows.json"
RES2 = PS / "stage2_all" / "results.json"
DIAG = PS / "stage6_diag" / "results.json"
RECORDED = {ROWS: "52e771cf63f4d71f2dc1", RES2: "38764a626bab358a6689",
            DIAG: "7f95c8e27515ad3125de0324b02d7ebb533a88b62ce88b69297eb930a95a3048"}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def q(v):
    v = np.array(v, float)
    return dict(n=len(v), median=float(np.median(v)), q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)))


def main():
    for p, rec in RECORDED.items():
        h = sha(p)
        assert h.startswith(rec), (p, h, rec)
        print("input", p, "sha256", h, "(matches recorded", rec[:20] + ")")

    # (a)
    rows, res = json.loads(ROWS.read_text()), json.loads(RES2.read_text())
    stored = res["scopes"]["train"]["runs"]
    print("\n(a) loss-term screen, screen12 train, shadow pairs at tau* 0.30 (pooled over images)")
    for run in ("a_cfg3.snapshot20k", "d_soft_conf.g_none.r_frozen", "d_soft_conf.g_none.r_frozen.l_hessian",
                "d_soft_conf.g_none.r_frozen.l_hessian.stopG"):
        el = fail = 0
        for prs in rows[run].values():
            for p in prs:
                if p["kind"] == "i" and p["el0.30"]:
                    el += 1
                    fail += bool(p["fail0.30"])
        v = stored[run]["ER_i@0.30"]["value"]
        assert fail / el == v, (run, fail, el, v)
        print(f"  {run}: {fail} / {el} = {fail / el!r} (stored ER_i {v!r}; self-check ok)")

    # (b)
    r = json.loads(DIAG.read_text())
    cases = r["new_fail_cases"]["cases"]
    wo = [c for c in cases if c["image"] != "taiwei_cui_084"]
    rel = [c for c in cases if c["d_cause"].startswith("relaxed")]
    rel_wo = [c for c in wo if c["d_cause"].startswith("relaxed")]
    assert (len(cases), len(wo), len(rel), len(rel_wo)) == (55, 42, 36, 32)
    assert all(c["d_relax"] >= 0.5 for c in rel) and all(c["d_relax"] < 0.5 for c in cases if c not in rel)
    s36 = q([c["d_relax"] for c in rel])
    st = r["supplementary_strength"]["new_fail_relaxed_d_relax"]
    assert s36 == st, (s36, st)
    print("\n(b) validation diagnosis: newly failing shadow pairs 55 (val 20) / 42 (val without 084); relaxed (d >= 0.5)"
          " 36 / 32 (self-check ok)")
    print(f"  relaxed, val (20), n {s36['n']}: median {s36['median']!r}, q1 {s36['q1']!r}, q3 {s36['q3']!r}"
          " (equals stored supplementary_strength.new_fail_relaxed_d_relax)")
    s32 = q([c["d_relax"] for c in rel_wo])
    print(f"  relaxed, val without 084, n {s32['n']}: median {s32['median']!r}, q1 {s32['q1']!r}, q3 {s32['q3']!r}")
    s4 = q([c["d_relax"] for c in rel if c["image"] == "taiwei_cui_084"])
    print(f"  relaxed, taiwei_cui_084 only, n {s4['n']}: median {s4['median']!r}")
    per = {}
    for c in rel:
        per[c["image"]] = per.get(c["image"], 0) + 1
    print("  relaxed newly failing pairs per image:", ", ".join(f"{k} {v}" for k, v in sorted(per.items())))
    print("  images with any newly failing pair:", len({c["image"] for c in cases}))


if __name__ == "__main__":
    main()
