"""Retinex baseline row: score the rebuilt maps with the pipeline-study evaluation tool, read-only from ../codebase-pipeline
(registered 5507635, amendment be28ee1). Runs the tool unchanged via its own training/grade.sh:

    python3 retinex_eval.py all80      # every row + configuration 3 + the two trivial rows on all 80
    python3 retinex_eval.py screen12   # the selected and Phase 7 rows on the 12 screening images

Selection (each family): the lowest train S of the all80 run; ties to the larger threshold (colour: larger T_Y, then T_rho).
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import json
import subprocess
import sys
from pathlib import Path

PROJECT = PP.root("project")
PIPE = PP.REPO
R = PP.root("report_assets") / "retinex"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from retinex_rebuild import ROWS, TRIVIAL  # noqa: E402

REF = "a_cfg3.g_none.r_frozen"
PH7 = ["retinex_classic_t0.005", "retinex_colour_y0.05_r0.005"]


def run_tool(setname, runs, out):
    cmd = [str(PIPE / "training" / "grade.sh"), "tools/pipeline_eval.py", "--stage", f"retinex_baseline_{setname}", "--set", setname,
           "--runs", REF, *runs, "--ref", REF, "--runs-root", str(R / "runs"), "--out", str(out), "--no-panels", "--stage-kind", "weights"]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "tool.log", "w") as log:
        p = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        raise SystemExit(f"pipeline_eval failed ({p.returncode}); see {out / 'tool.log'}")


def select(res):
    T = res["scopes"]["train"]["runs"]
    S = {r: T[r]["S"]["value"] for r in T}
    pick = {}
    for fam in ("classic", "colour"):
        cand = [(rid, par) for rid, f, par in ROWS if f == fam]
        key = (lambda x: (S[x[0]], -x[1])) if fam == "classic" else (lambda x: (S[x[0]], -x[1][0], -x[1][1]))
        pick[fam] = min(cand, key=key)[0]
    return pick, S


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "all80":
        run_tool("all80", [r for r, _, _ in ROWS] + [r for r, _, _ in TRIVIAL], R / "eval" / "all80")
        res = json.loads((R / "eval" / "all80" / "results.json").read_text())
        pick, S = select(res)
        (R / "eval" / "selection.json").write_text(json.dumps(dict(pick=pick, train_S=S, phase7=PH7), indent=1))
        print(pick)
    else:
        sel = json.loads((R / "eval" / "selection.json").read_text())["pick"]
        keep = list(dict.fromkeys([sel["classic"], sel["colour"], *PH7]))
        run_tool("screen12", keep + [r for r, _, _ in TRIVIAL], R / "eval" / "screen12")
        print("screen12 done", keep)
