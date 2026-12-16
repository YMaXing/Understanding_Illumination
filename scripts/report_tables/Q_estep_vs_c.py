#!/usr/bin/env python3
"""Report tables, item Q: e_step settings against arm c (discrete candidate + confidence) on the 12 screening images.

Not computed in any committed file. Derived with pipeline_eval's own per_image / stats / ci / paired code, read from
git at pipeline-study d05f4ac (training/tools/pipeline_eval.py) and executed unchanged (B 2000, default_rng(0), ratio of
per-image sums), on hash-verified rows:
  - pipeline_study/eval/estep_train/rows.json (SHA-256 404f1142..., recorded in DECISIONS @ 756c4bd)
  - pipeline_study/eval/e2_train/rows.json    (SHA-256 3607f1ed..., recorded in DECISIONS @ dcd06b7); arm c = "c_tr"
Image order: imagesets.json "screen12" at d05f4ac (the order estep_pool.py uses).
Self-check first: reproduces the committed e_step - e and e_step - configuration 3 paired results exactly.
Read-only; prints JSON.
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
EXPECT = {"estep_train/rows.json": "404f1142a30354e46028ea5b33a8b0282e1286c55ca0c4ffe050c807a369a2fc",
          "e2_train/rows.json": "3607f1edabdf6c1b974e0c51117b5a5260638c8545287120c23c8fae4bae41da",
          "estep/results.json": "ee2840985d2170d7e46cf94159bede6e8ff7a5485b4250263cd3d74597d8c6fb"}


def git_show(path):
    return subprocess.run(["git", "-C", str(REPO), "show", f"{PIN}:{path}"], check=True, capture_output=True, text=True).stdout


def load_pe():
    src = git_show("training/tools/pipeline_eval.py")
    tree = ast.parse(src)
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
    mod = ast.Module(body=body, type_ignores=[])
    ns = {"np": np}
    exec(compile(mod, "pipeline_eval@" + PIN, "exec"), ns)
    return ns


def main():
    for rel, h in EXPECT.items():
        got = hashlib.sha256((EV / rel).read_bytes()).hexdigest()
        if got != h:
            raise SystemExit(f"hash mismatch {rel}: {got}")
    PE = load_pe()
    stems = json.loads(git_show("edge_pipeline/configs/pipeline_study/imagesets.json"))["sets"]["screen12"]
    rows = json.loads((EV / "estep_train" / "rows.json").read_text())
    e2 = json.loads((EV / "e2_train" / "rows.json").read_text())
    rows["c_tr"] = {s: e2["c_tr"][s] for s in stems}
    committed = json.loads((EV / "estep" / "results.json").read_text())["compare"]
    settings = ["e_step_r03_k08", "e_step_r03_k16", "e_step_r05_k08", "e_step_r05_k16"]
    # self-check against the committed paired results
    for x in settings:
        for y in ("e_sobel_cont", "a_cfg3.snapshot20k"):
            mine = PE["paired"](rows, x, y, stems)
            ref = committed[f"{x} - {y}"]
            for k in ("split", "ER_i", "ER_m", "meanE_i"):
                if not (np.isclose(mine[k]["value"], ref[k]["value"], atol=1e-12)
                        and np.allclose(mine[k]["ci"], ref[k]["ci"], atol=1e-12)):
                    raise SystemExit(f"self-check failed {x} - {y} {k}: {mine[k]} vs {ref[k]}")
    # eligibility of c_tr equals the e_step runs' on these images
    A = {r: PE["per_image"](rows[r], stems) for r in ["c_tr", "e_sobel_cont"]}
    elcols = [PE["col"](t, k) + 1 for t in PE["TAUS"] for k in PE["KINDS"]]
    same_el = bool(np.array_equal(A["c_tr"][:, elcols], A["e_sobel_cont"][:, elcols]))
    out = {"self_check": "passed", "eligibility_same_c_vs_e": same_el, "images": stems,
           "S_c_tr": float(PE["stats"](A["c_tr"].sum(0))["S"]), "vs_c": {}}
    for x in ["e_sobel_cont"] + settings:
        p = PE["paired"](rows, x, "c_tr", stems)
        out["vs_c"][x] = {k: p[k] for k in ("split", "ER_i", "ER_m", "meanE_i")}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
