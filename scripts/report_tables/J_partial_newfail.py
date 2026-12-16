#!/usr/bin/env python3
"""Report tables, item J (derived): from pipeline_study/eval/stage6_diag/results.json (SHA-256 recorded in pipeline-study
DECISIONS d807f41):
  (a) shadow pairs newly failing under soft step + confidence (d) against configuration 3 on val, by d's relaxation band
      (< 0.5, [0.5, 0.9) = partly relaxed, >= 0.9), on val (20) and val without taiwei_cui_084;
  (b) the weak-band prevalence: share of d's relaxed (>= 0.5) eligible shadow pairs whose relaxation is in [0.5, 0.8),
      train / val / val without 084, from the supplementary_strength counts.
Read-only; numbers only.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import hashlib
import json
from pathlib import Path

P = PP.root("pipeline_study") / "eval" / "stage6_diag" / "results.json"


def main():
    print("input", P, "sha256", hashlib.sha256(P.read_bytes()).hexdigest())
    r = json.loads(P.read_text())
    cases = r["new_fail_cases"]["cases"]
    for name, sel in (("val (20)", lambda c: True), ("val without 084", lambda c: c["image"] != "taiwei_cui_084")):
        cs = [c for c in cases if sel(c)]
        lo = sum(c["d_relax"] < 0.5 for c in cs)
        part = sum(0.5 <= c["d_relax"] < 0.9 for c in cs)
        full = sum(c["d_relax"] >= 0.9 for c in cs)
        part_c = sum(0.5 <= c["c_relax"] < 0.9 for c in cs)
        print(f"{name}: newly failing {len(cs)}; d relaxation < 0.5: {lo}; [0.5, 0.9): {part}; >= 0.9: {full}"
              f" | same pairs under c in [0.5, 0.9): {part_c}")
    s = r["supplementary_strength"]
    for sc in ("train", "val", "val_without_084"):
        n = [s[f"{sc}/{b}"]["n"] for b in ("0.50-0.80", "0.80-0.90", "0.90-0.95")]
        print(f"{sc}: d-relaxed eligible shadow pairs {sum(n)}; in [0.5, 0.8): {n[0]} = {100 * n[0] / sum(n)!r} %;"
              f" in [0.5, 0.9): {n[0] + n[1]} = {100 * (n[0] + n[1]) / sum(n)!r} %")


if __name__ == "__main__":
    main()
