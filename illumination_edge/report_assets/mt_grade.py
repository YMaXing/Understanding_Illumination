"""Material term, grading (metrics env, the evaluator read-only, as stairs023_grade.py / val_pairs_measure.py):

    cd <repo>/training && env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 \
        uv run --offline --frozen --project ../metrics python <abs path of this file> A|B|A4|anchor|objmask|semantic

Part A: the stored configuration-3 solve and every solve under OUT/solves/A/<variant>/<stem>/ on the 5 part-A images.
Part B: the stored configuration-3 and d solves and every solve under OUT/solves/B/<arm>/<variant>/<stem>/ on the 2
part-B images. Gate: for each stored solve, the call at tau 0.30 and ||Δ log R|| / ||Δ log L|| equal the review CSV
(<stem>_pairs.csv) on every pair, else nothing is written. Val only (split_guard). Writes OUT/work/grades_<part>.json.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

CP = PP.REPO
sys.path.insert(0, str(CP))
sys.path.insert(0, str(CP / "training" / "tools"))
import phase7l as P7  # noqa: E402
import pipeline_eval as PE  # noqa: E402

TAU = 0.30


def solves(part):
    out = []
    if part in ("anchor", "objmask", "semantic"):          # anchor variant 1 / object masks / semantic boundaries: the 19 decision-scope val images
        r = json.loads((MT.PS / "eval" / "stage6" / "results.json").read_text())
        stems = r["scopes"]["val_without_084"]["images"]
    else:
        stems = {"A": MT.A_STEMS, "B": MT.B_STEMS, "A4": ("amir_adnan_037", "acharya_mrudula_079", "gade_surabhi_008")}[part]
    for stem in stems:
        MT.split_guard(stem)
        out.append(("stored_cfg3", stem, MT.stored_run("cfg3", stem), "cfg3"))
        if part in ("B", "A4"):
            out.append(("stored_d", stem, MT.stored_run("d", stem), "d"))
        root = {"anchor": MT.OUT / "anchor", "objmask": MT.OUT / "objmask" / "solves",
                "semantic": MT.OUT / "semantic" / "solves"}.get(part, MT.OUT / "solves" / part)
        for f in sorted(root.glob(f"**/{stem}/{stem}_optimum.json")):
            out.append((str(f.parent.parent.relative_to(root)), stem, f.parent, None))
        if part == "semantic":                             # the R_PAD 1024 parity re-solve of a stored image
            for f in sorted((MT.OUT / "semantic" / "parity_rpad1024").glob(f"{stem}/{stem}_optimum.json")):
                out.append(("parity_rpad1024", stem, f.parent, None))
    return out


def main():
    part = sys.argv[1]
    todo = solves(part)
    stems = sorted({s for _, s, _, _ in todo})
    graders = {s: P7.grader("val", [0.10, TAU], images=[s]) for s in stems}     # one per image: grade() wants every image it holds
    res, bad = {}, []
    for nm, stem, d, arm in todo:
        lR, lL, rec, f = PE.load_run(d, stem)
        r = graders[stem].grade({stem: lR}, log_L={stem: lL})
        rows = {}
        for p in r["pairs"]:
            q = p["rec"]
            j = P7.J(p, TAU)
            el = not j["exclusions"]
            rows[str(q["id"])] = dict(kind=q["kind"], type=q["type"], E=q.get("E"), nR=q.get("nR"), nL=q.get("nL"), eligible=el,
                                      passed=bool(el and j["pass_wide"]), tolE=j.get("tolE_wide"))
        res.setdefault(stem, {})[nm] = dict(file=str(f), it=(rec or {}).get("it"), pairs=rows)
        if arm:
            for p in MT.pairs(stem):
                g = rows.get(p["pair_id"])
                if g is None:
                    bad.append(f"{stem} {nm} {p['pair_id']} missing")
                    continue
                call = "not scored" if not g["eligible"] else ("pass" if g["passed"] else "fail")
                if call != p[f"{arm}_call_tau0.30"]:
                    bad.append(f"{stem} {nm} {p['pair_id']} call {call} vs {p[f'{arm}_call_tau0.30']}")
                for k, c in (("nR", f"{arm}_R_diff"), ("nL", f"{arm}_L_diff")):
                    if p[c] != "" and abs(float(g[k]) - float(p[c])) > 6e-6:
                        bad.append(f"{stem} {nm} {p['pair_id']} {k} {g[k]} vs {p[c]}")
        print(stem, nm, "graded", len(rows), flush=True)
    print("gate differences:", len(bad))
    if bad:
        for b in bad[:20]:
            print("  ", b)
        raise SystemExit("gate failed: nothing written")
    (MT.OUT / "work" / f"grades_{part}.json").write_text(json.dumps(dict(tau=TAU, gate_differences=0, grades=res), default=float, allow_nan=True))
    print("wrote", MT.OUT / "work" / f"grades_{part}.json")


if __name__ == "__main__":
    main()
