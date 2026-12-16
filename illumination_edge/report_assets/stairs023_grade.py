"""Stairs diagnostic, grading (metrics env, the evaluator read-only, as val_pairs_measure.py):

    cd <repo>/training && env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 \
        uv run --offline --frozen --project ../metrics python <abs path of this file>

Grades amir_adnan_023 only (val) for: the stored solves cfg3 / d / c (the review's), and the counterfactual solves
a / b / c (stairs023_solve.py) and d with grouping (b) (stairs023_solve_d.py). Gate: for the stored three, the call at tau 0.30 and ||Δ log R|| / ||Δ log L|| must equal the
review CSV (amir_adnan_023_pairs.csv) on every pair, else nothing is written. Writes OUT/work/grades.json.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stairs023_common as SC  # noqa: E402

CP = PP.REPO
sys.path.insert(0, str(CP))
sys.path.insert(0, str(CP / "training" / "tools"))
import phase7l as P7  # noqa: E402
import pipeline_eval as PE  # noqa: E402

TAU = 0.30
SOLVES = dict(stored_cfg3=SC.RUNS["cfg3"].parent, stored_d=SC.RUNS["d"].parent, stored_c=SC.RUNS["c"].parent,
              cf_a=SC.OUT / "solves" / "a", cf_b=SC.OUT / "solves" / "b", cf_c=SC.OUT / "solves" / "c",
              cf_d_b=SC.OUT / "solves" / "d_b" / SC.STEM)   # follow-up item 3 (harness layout: <out>/<stem>/)


def main():
    SC.split_guard()
    G = P7.grader("val", [0.10, TAU], images=[SC.STEM])
    out = {}
    for nm, d in SOLVES.items():
        lR, lL, rec, f = PE.load_run(d, SC.STEM)
        res = G.grade({SC.STEM: lR}, log_L={SC.STEM: lL})
        rows = {}
        for p in res["pairs"]:
            r = p["rec"]
            j = P7.J(p, TAU)
            el = not j["exclusions"]
            rows[str(r["id"])] = dict(kind=r["kind"], type=r["type"], E=r.get("E"), nR=r.get("nR"), nL=r.get("nL"), nI=r.get("nI"),
                                      eligible=el, excl=list(j["exclusions"]), passed=bool(el and j["pass_wide"]),
                                      fail=bool(el and not j["pass_wide"]), tolE=j.get("tolE_wide"), used_in_loss=r.get("used_in_loss"),
                                      ax=r.get("ax"), ay=r.get("ay"), bx=r.get("bx"), by=r.get("by"))
        out[nm] = dict(file=str(f), it=(rec or {}).get("it"), pairs=rows)
        print(nm, "graded", len(rows), "pairs", flush=True)
    bad = []
    arm = dict(stored_cfg3="cfg3", stored_d="d", stored_c="c")
    for p in SC.pairs():
        t = p["pair_id"]
        for nm, a in arm.items():
            g = out[nm]["pairs"].get(t)
            if g is None:
                bad.append(f"{nm} {t} missing")
                continue
            call = "not scored" if not g["eligible"] else ("pass" if g["passed"] else "fail")
            if call != p[f"{a}_call_tau0.30"]:
                bad.append(f"{nm} {t} call {call} vs {p[f'{a}_call_tau0.30']}")
            for k, c in (("nR", f"{a}_R_diff"), ("nL", f"{a}_L_diff")):
                if p[c] != "" and abs(float(g[k]) - float(p[c])) > 6e-6:
                    bad.append(f"{nm} {t} {k} {g[k]} vs {p[c]}")
    print("gate differences:", len(bad))
    if bad:
        for b in bad[:20]:
            print("  ", b)
        raise SystemExit("gate failed: nothing written")
    (SC.OUT / "work" / "grades.json").write_text(json.dumps(dict(tau=TAU, gate=dict(pairs=len(SC.pairs()), differences=0), solves=out),
                                                             default=float, allow_nan=True))
    print("wrote grades.json")


if __name__ == "__main__":
    main()
