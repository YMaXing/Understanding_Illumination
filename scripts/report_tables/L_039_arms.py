#!/usr/bin/env python3
"""Report tables, item L (owner's ruling 4b): val image acharya_mrudula_039 for every arm with a stored, hash-verified
val solve on it: S, shadow (i) failure % and material (m) failure % at tau* 0.30.

Derived with pipeline_eval's own per_image / stats / col code, read from git at pipeline-study d05f4ac
(training/tools/pipeline_eval.py) and executed unchanged, on the per-pair val rows of five evaluations. Each rows.json
and results.json is hash-checked against the SHA-256 (or the prefix) recorded in the committed DECISIONS entry named in
EXPECT. Self-check first: the per-image S of every run must equal results.json["per_image_S"] (written by
pipeline_eval's per_image_S) before anything is reported.
Writes report/derived/L_039/039_by_arm.json (relative to this worktree) and prints it. Read-only otherwise.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import ast
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

PROJECT = PP.root("project")
REPO, PIN = PP.legacy("codebase"), "d05f4ac"
EV = PP.root("pipeline_study") / "eval"
OUT = Path(__file__).resolve().parents[2] / "report" / "derived" / "L_039" / "039_by_arm.json"
STEM = "acharya_mrudula_039"
# file: (recorded SHA-256 or prefix, recording DECISIONS entry commit at d05f4ac)
EXPECT = {
    "stage6/rows.json": ("ad5f1244ab888099d93d", "87f7ae3"),
    "stage6/results.json": ("0cbee1117ae97fe52dc5", "87f7ae3"),
    "cceil_val/rows.json": ("e6e44660", "20158c6"),
    "cceil_val/results.json": ("aadf9e80", "20158c6"),
    "cfuse_val/rows.json": ("ec6becd8", "471aaf2"),
    "cfuse_val/results.json": ("69c91ab7", "471aaf2"),
    "cfcomb_val/rows.json": ("5f43a409", "771faa6"),
    "cfcomb_val/results.json": ("a4df977f", "771faa6"),
    "e2_val/rows.json": ("bc926368bfc760d7b6964dfb845aecee16bb87a0bda6269b3c4b6f16f94382c5", "dcd06b7"),
    "e2_val/results.json": ("4d75c140c7df5168e29caa78780f0dafb55d4a6b315ea9913fd5795cef575112", "dcd06b7"),
}
EVALS = ["stage6", "cceil_val", "cfuse_val", "cfcomb_val", "e2_val"]


def git_show(path):
    return subprocess.run(["git", "-C", str(REPO), "show", f"{PIN}:{path}"], check=True, capture_output=True, text=True).stdout


def load_pe():
    tree = ast.parse(git_show("training/tools/pipeline_eval.py"))
    keep_assign = {"T0", "TS", "TAUS", "KINDS", "B", "SEED", "HEADLINE3", "NC"}
    keep_def = {"per_image", "col", "stats", "ci", "paired"}
    body = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in keep_def:
            body.append(node)
        elif isinstance(node, ast.Assign):
            names = set()
            for t in node.targets:
                names |= {n.id for n in ast.walk(t) if isinstance(n, ast.Name)}
            if names & keep_assign:
                body.append(node)
    ns = {"np": np}
    exec(compile(ast.Module(body=body, type_ignores=[]), "pipeline_eval@" + PIN, "exec"), ns)
    return ns


def main():
    hashes = {}
    for rel, (rec, entry) in EXPECT.items():
        got = hashlib.sha256((EV / rel).read_bytes()).hexdigest()
        if not got.startswith(rec):
            raise SystemExit(f"hash mismatch {rel}: {got} vs recorded {rec} ({entry})")
        hashes[rel] = dict(sha256=got, recorded=rec, recorded_in=f"illumination_edge/DECISIONS.md @ {entry}")
    PE = load_pe()
    TS, col = PE["TS"], PE["col"]
    out = dict(image=STEM, tau=TS, inputs=hashes, self_check="passed", runs={})
    for ev in EVALS:
        rows = json.loads((EV / ev / "rows.json").read_text())
        ref_S = json.loads((EV / ev / "results.json").read_text())["per_image_S"][STEM]["S"]
        for run, by_img in rows.items():
            A = PE["per_image"](by_img, [STEM])[0]
            fi, ni = A[col(TS, "i")], A[col(TS, "i") + 1]
            fm, nm = A[col(TS, "m")], A[col(TS, "m") + 1]
            S = float(PE["stats"](A)["S"])
            if not np.isclose(S, ref_S[run], atol=1e-9):
                raise SystemExit(f"self-check failed {ev}/{run}: S {S} vs per_image_S {ref_S[run]}")
            out["runs"][f"{ev}/{run}"] = dict(S=S, shadow_fail=int(fi), shadow_eligible=int(ni),
                                              shadow_fail_pct=100 * fi / ni, material_fail=int(fm),
                                              material_eligible=int(nm), material_fail_pct=100 * fm / nm)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    print("wrote", OUT, hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
