"""Per-pair measurement for the val comparison exports, with the evaluator itself (read-only), metrics env:

    cd <repo>/training && env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 \
        uv run --offline --frozen --project ../metrics python <this file>

Why: Stage 6's rows.json keeps E (= ||Δ log R|| for i, s, d_R; ||Δ log L|| for m, d_L; none for b, d_unscored), nI and
alpha, but not ||Δ log R|| for every pair. This re-runs the same grader (phase7l.grader -> core.api.Grader, as
pipeline_eval.grade does) on the same three solves per val image (configuration 3 batch_cfg3 20k; d and c as Stage 6
scored them, 20k or the 40k continuation) and keeps the full record per pair. Gate: E, nI, alpha and eligible / fail at
tau 0.10 and 0.30 must reproduce rows.json for every pair and arm, else nothing is written.

Val images only; nothing from the test split. Writes <Project>/report_assets/val_page/pairs_measured.json.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import hashlib
import json
import math
import sys
from pathlib import Path

PROJECT = PP.root("project")  # project folder (project_paths.py)
assert (PP.root("pipeline_study")).is_dir(), PROJECT
CP = PP.REPO
sys.path.insert(0, str(CP))
sys.path.insert(0, str(CP / "training" / "tools"))
import numpy as np  # noqa: E402
import phase7l as P7  # noqa: E402
import pipeline_eval as PE  # noqa: E402  (load_run only)

PS = PP.root("pipeline_study")
OUT = PP.root("report_assets") / "val_page"
CFG3_DIR = PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M" / "batch_cfg3"
RUNS = {"cfg3.batch20k": None, "final.d_long": "d_soft_conf.g_none.r_frozen", "info.c_long": "c_disc_conf.g_none.r_frozen"}
TAUS = (0.10, 0.30)
KEEP = ("id", "type", "kind", "pool", "lighting", "material", "illumination", "confidence", "used_in_loss", "ax", "ay", "ar", "bx", "by",
        "br", "length_px", "nI", "nR", "nL", "E_kind", "E", "alpha", "dR", "invalid")


def same(a, b):
    if a is None or b is None:
        return a is None and b is None
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= 1e-9 * max(1.0, abs(a))


def main():
    res6 = json.loads((PS / "eval" / "stage6" / "results.json").read_text())
    rows_p = PS / "eval" / "stage6" / "rows.json"
    rows = json.loads(rows_p.read_text())
    val = res6["scopes"]["val"]["images"]
    G = P7.grader("val", list(TAUS), images=val)
    assert sorted(G.stems) == sorted(val)
    out, files, bad = {}, {}, []
    for run, bundle in RUNS.items():
        P, L = {}, {}
        for s in G.stems:
            it = res6["checks"][run][s]["it"]
            d = CFG3_DIR if bundle is None else PS / "runs" / (bundle + (".cap40k" if it == 40000 else ""))
            lR, lL, rec, f = PE.load_run(d, s)
            if rec is not None:
                assert rec.get("it") == it, (run, s, rec.get("it"), it)
            P[s], L[s] = lR, lL
            files.setdefault(run, {})[s] = dict(file=f, it=it, sha256=hashlib.sha256(Path(f).read_bytes()).hexdigest())
        res = G.grade(P, log_L=L)
        for p in res["pairs"]:
            r = p["rec"]
            row = {k: r.get(k) for k in KEEP}
            for t in TAUS:
                j = P7.J(p, t)
                row[f"el{t:.2f}"] = not j["exclusions"]
                row[f"fail{t:.2f}"] = bool(row[f"el{t:.2f}"] and not j["pass_wide"])
                row[f"excl{t:.2f}"] = list(j["exclusions"])
                row[f"tolE{t:.2f}"] = j.get("tolE_wide")
            out.setdefault(run, {}).setdefault(r["image"], []).append(row)
        print(run, "graded", flush=True)
    # gate against rows.json (the rows leave out used_in_loss pairs, as pipeline_eval does)
    n = 0
    for run in RUNS:
        for s in val:
            mine = {r["id"]: r for r in out[run][s] if not r["used_in_loss"]}
            theirs = rows[run][s]
            if set(mine) != {r["id"] for r in theirs}:
                bad.append(f"{run} {s}: pair id sets differ")
                continue
            for t in theirs:
                m = mine[t["id"]]
                n += 1
                for k in ("E", "nI", "alpha"):
                    if not same(m[k], t[k]):
                        bad.append(f"{run} {s} {t['id']} {k}: {m[k]} vs rows {t[k]}")
                for k in ("el0.10", "fail0.10", "el0.30", "fail0.30"):
                    if m[k] != t[k]:
                        bad.append(f"{run} {s} {t['id']} {k}: {m[k]} vs rows {t[k]}")
                if m["kind"] != t["kind"]:
                    bad.append(f"{run} {s} {t['id']} kind")
    print(f"gate: {n} pair x arm rows compared, {len(bad)} differences")
    if bad:
        for b in bad[:20]:
            print("  ", b)
        raise SystemExit("gate failed: nothing written")
    OUT.mkdir(parents=True, exist_ok=True)
    doc = dict(note="per-pair records re-measured with the evaluator on the Stage 6 val solves; reproduce eval/stage6/rows.json "
                    "(E, nI, alpha, eligible / fail at 0.10 and 0.30) on every pair", rows_sha256=hashlib.sha256(rows_p.read_bytes()).hexdigest(),
               gate=dict(compared=n, differences=0), files=files, pairs=out)
    (OUT / "pairs_measured.json").write_text(json.dumps(doc, allow_nan=True))
    print("wrote", OUT / "pairs_measured.json")


if __name__ == "__main__":
    main()
