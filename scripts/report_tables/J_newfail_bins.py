#!/usr/bin/env python3
"""Report tables, item J (derived; owner ruling 4c): on val without taiwei_cui_084 (19) and val (20), kept separate:
  - shadow pairs failing under soft step + confidence (final.d_long) but not under configuration 3 (cfg3.batch20k),
    eligible at tau* 0.30 (newly failing);
  - their soft step + confidence relaxation at the crossing, binned < 0.5, [0.5, 0.9), >= 0.9, with the median per bin;
  - shadow pairs newly passing (fail under configuration 3, pass under soft step + confidence), so the net is visible;
  - for the [0.5, 0.9) bin on val without 084: the newly failing pair whose relaxation is closest to the bin median.

Relaxation of a pair = the pair readout of the label-free weight export (weights/export_pairs.json, arm d_soft_conf):
the maximum over the pixels within 1 px of the pair's segment of 0.95 * R_d (R_d in [0, 1]), so at most 0.95
(registration 8efa6d9; stage6_diag new_fail_cases d_relax is the same number).

Inputs (SHA-256 printed; each checked against the hash recorded in pipeline-study DECISIONS @ d05f4ac):
  pipeline_study/eval/stage6/rows.json            (87f7ae3, prefix ad5f1244ab888099d93d)
  pipeline_study/eval/stage6_diag/results.json    (d807f41, full hash 7f95c8e2...)
  codebase-pipeline/edge_pipeline/outputs/pipeline_study/weights/export_pairs.json (Stage 0 entry, prefix 52c3bd0bea58ea45da73)
Self-checks: newly failing sets equal stage6_diag new_fail_cases (55 / 42) and their relaxations equal d_relax;
newly passing counts equal stage6_diag per_image d_new_i_pass; failing totals equal DECISIONS df8e584 (cfg3 121 / 66,
soft step + confidence 159 / 92).

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python J_newfail_bins.py
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import hashlib
import json
from pathlib import Path

import numpy as np

PROJ = PP.root("project")
ROWS = PP.root("pipeline_study") / "eval" / "stage6" / "rows.json"
DIAG = PP.root("pipeline_study") / "eval" / "stage6_diag" / "results.json"
EXP = PP.legacy("codebase-pipeline") / "edge_pipeline" / "outputs" / "pipeline_study" / "weights" / "export_pairs.json"
EXPECT = {ROWS: "ad5f1244ab888099d93d", DIAG: "7f95c8e27515ad3125de0324b02d7ebb533a88b62ce88b69297eb930a95a3048", EXP: "52c3bd0bea58ea45da73"}
STEM084 = "taiwei_cui_084"


def main():
    for p, e in EXPECT.items():
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        assert h.startswith(e), (p, h, e)
        print(f"input {p} sha256 {h} (matches recorded {e[:20]})")
    rows = json.loads(ROWS.read_text())
    diag = json.loads(DIAG.read_text())
    exp = json.loads(EXP.read_text())
    A, D = rows["cfg3.batch20k"], rows["final.d_long"]
    val = sorted(A)
    assert len(val) == 20 and STEM084 in val
    relax = {(s, q["id"]): q["value"] for s in val for q in exp[s]["d_soft_conf"]}
    newf, newp, totals = [], [], {"cfg3": {}, "d": {}}
    for s in val:
        Dm = {q["id"]: q for q in D[s]}
        for q in A[s]:
            if q["kind"] != "i":
                continue
            d = Dm[q["id"]]
            assert d["el0.30"] == q["el0.30"]
            if not q["el0.30"]:
                continue
            totals["cfg3"][(s, q["id"])] = q["fail0.30"]
            totals["d"][(s, q["id"])] = d["fail0.30"]
            if d["fail0.30"] and not q["fail0.30"]:
                newf.append(dict(image=s, id=q["id"], relax=relax[(s, q["id"])]))
            if q["fail0.30"] and not d["fail0.30"]:
                newp.append(dict(image=s, id=q["id"], relax=relax[(s, q["id"])]))
    # ---- self-checks
    cases = {(c["image"], c["id"]): c for c in diag["new_fail_cases"]["cases"]}
    assert {(c["image"], c["id"]) for c in newf} == set(cases), "newly failing set differs from stage6_diag"
    mx = max(abs(c["relax"] - cases[(c["image"], c["id"])]["d_relax"]) for c in newf)
    print(f"check OK newly failing set equals stage6_diag new_fail_cases ({len(newf)}); max |relax - d_relax| {mx:.1e}")
    assert mx < 1e-6
    pi = {r["image"]: r for r in diag["per_image"]}
    for s in val:
        assert sum(c["image"] == s for c in newp) == pi[s]["d_new_i_pass"], s
        assert sum(c["image"] == s for c in newf) == pi[s]["d_new_i_fail"], s
    print("check OK newly passing / failing per image equal stage6_diag per_image d_new_i_pass / d_new_i_fail")
    for arm, (t20, t19) in (("cfg3", (121, 66)), ("d", (159, 92))):
        f20 = sum(totals[arm].values())
        f19 = sum(v for k, v in totals[arm].items() if k[0] != STEM084)
        assert (f20, f19) == (t20, t19), (arm, f20, f19)
    print("check OK failing shadow totals equal DECISIONS df8e584 (configuration 3 121 / 66, soft step + confidence 159 / 92)")
    mxr = max(relax.values())
    print(f"maximum relaxation over all val pairs in the export (d_soft_conf): {mxr!r}")

    # ---- tables
    bins = (("< 0.5", lambda v: v < 0.5), ("[0.5, 0.9)", lambda v: 0.5 <= v < 0.9), (">= 0.9", lambda v: v >= 0.9))
    out = {}
    for scope, sel in (("val without 084 (19)", lambda c: c["image"] != STEM084), ("val (20)", lambda c: True), ("taiwei_cui_084 alone", lambda c: c["image"] == STEM084)):
        F = [c for c in newf if sel(c)]
        P = [c for c in newp if sel(c)]
        print(f"\n## {scope}: newly failing {len(F)}, newly passing {len(P)}, net {len(F) - len(P):+d}")
        print("| set | bin | n | median relaxation | min | max |")
        print("|---|---|---|---|---|---|")
        out[scope] = {}
        for nm, S in (("newly failing", F), ("newly passing", P)):
            for b, f in bins:
                v = np.array([c["relax"] for c in S if f(c["relax"])])
                med = float(np.median(v)) if len(v) else None
                out[scope][(nm, b)] = (len(v), med)
                print(f"| {nm} | {b} | {len(v)} | {med if med is not None else '-'} | {float(v.min()) if len(v) else '-'} | {float(v.max()) if len(v) else '-'} |")
        if scope.startswith("val without"):
            B = [c for c in F if 0.5 <= c["relax"] < 0.9]
            med = float(np.median([c["relax"] for c in B]))
            B.sort(key=lambda c: (abs(c["relax"] - med), c["image"], c["id"]))
            print(f"\n[0.5, 0.9) bin median {med!r}; closest newly failing pairs:")
            for c in B[:3]:
                print(f"  {c['image']} {c['id']} relaxation {c['relax']!r} |diff| {abs(c['relax'] - med):.6f}")


if __name__ == "__main__":
    main()
