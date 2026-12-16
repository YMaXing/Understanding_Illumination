"""Profiles along each pair for the val crop sheets (metrics env; the evaluator, read-only):

    cd <repo>/training && env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 \
        uv run --offline --frozen --project ../metrics python <this file> adke_neel_074 acharya_mrudula_039

Val images only (refused otherwise). Grades the three Stage 6 val solves of the named images with
Grader.grade(..., profiles=True) and keeps, per pair and arm, the evaluator's own smoothed band profiles p_I, p_R and
p_L (core/profiles.py profile_R) with the sample positions t. Gate: E and H equal review/val_pairs/pairs_full.json
(the full val re-grade, itself equal to Stage 6's rows.json). Writes review/val_pairs/profiles_<stem>.json.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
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
import pipeline_eval as PE  # noqa: E402

PS = PP.root("pipeline_study")
OUT = PP.root("report_assets") / "review" / "val_pairs"
CFG3_DIR = PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M" / "batch_cfg3"
RUNS = {"cfg3": ("cfg3.batch20k", None), "d": ("final.d_long", "d_soft_conf.g_none.r_frozen"), "c": ("info.c_long", "c_disc_conf.g_none.r_frozen")}


def same(a, b):
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= 1e-9 * max(1.0, abs(a))


def main():
    stems = sys.argv[1:]
    res6 = json.loads((PS / "eval" / "stage6" / "results.json").read_text())
    val = res6["scopes"]["val"]["images"]
    bad = [s for s in stems if s not in val]
    if not stems or bad:
        raise SystemExit(f"val images only; refused: {bad or 'none given'}")
    full = json.loads((OUT / "pairs_full.json").read_text())["pairs"]
    G = P7.grader("val", [0.10, 0.30], images=stems)
    out = {s: {} for s in stems}
    for k, (run, bundle) in RUNS.items():
        P, L = {}, {}
        for s in G.stems:
            it = res6["checks"][run][s]["it"]
            d = CFG3_DIR if bundle is None else PS / "runs" / (bundle + (".cap40k" if it == 40000 else ""))
            P[s], L[s], _, _ = PE.load_run(d, s)
        res = G.grade(P, log_L=L, profiles=True)
        for p in res["pairs"]:
            r, pr = p["rec"], p["prof"]
            ref = {x["id"]: x for x in full[k][r["image"]]}[r["id"]]
            for x in ("E", "H", "H_I"):
                if not same(r[x], ref[x]):
                    raise SystemExit(f"gate: {k} {r['image']} {r['id']} {x} {r[x]} vs pairs_full {ref[x]}")
            out[r["image"]].setdefault(r["id"], {})[k] = dict(t=pr["t"].tolist(), I=pr["I"].tolist(), R=pr["R"].tolist(), L=pr["L"].tolist(),
                                                              sigma_t=pr["sigma_t"])
        print(k, "graded", flush=True)
    for s in stems:
        (OUT / f"profiles_{s}.json").write_text(json.dumps(out[s], allow_nan=True))
        print("wrote", OUT / f"profiles_{s}.json")


if __name__ == "__main__":
    main()
