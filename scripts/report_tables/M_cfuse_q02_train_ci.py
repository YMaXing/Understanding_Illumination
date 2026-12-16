#!/usr/bin/env python3
"""Report tables, item M (owner's ruling 5a): cue fusion q02 - configuration 3 on train 60, recomputed with the
registered bootstrap (pipeline_eval's paired: B and SEED as in pipeline_eval.py @ d05f4ac, default_rng(SEED), ratio of
per-image sums) from the stored per-image rows, to settle -5.01 (DECISIONS entry 471aaf2) vs -5.06 (eval/cfuse tables).

Replicates cceil_pool.py --prefix cfuse (d05f4ac) exactly: train rows from eval/cfuse_train/rows.json
(a_cfg3.snapshot20k -> cfg3, c_tr -> c), val rows from eval/cfuse_val/rows.json (cfg3.batch20k -> cfg3, c_long -> c),
train = sorted train stems. Self-check first: every q02 / q05 / q10 - cfg3 and - c paired value and CI in
eval/cfuse/results.json for scopes pooled79, train60, val_without_084, val20 must be reproduced exactly.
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
X084 = "taiwei_cui_084"
# file: (recorded SHA-256 or prefix, recording DECISIONS entry at d05f4ac)
EXPECT = {"cfuse_train/rows.json": ("3a222417", "471aaf2"),
          "cfuse_val/rows.json": ("ec6becd8", "471aaf2"),
          "cfuse/results.json": ("08cfe69f6dc24a44180cd3b92b0b6bf16edf16721fa794c6c96d1860d5449396", "471aaf2"),
          "cfuse/tables.md": ("b58ec043238dd93a32d046340f210160c812a353b9877b2498cc47ecc7dda2ea", "471aaf2")}
ARMS = ["c_fuse_q02", "c_fuse_q05", "c_fuse_q10"]
NAMES = {"train": {"a_cfg3.snapshot20k": "cfg3", "c_tr": "c", **{x: x for x in ARMS}},
         "val": {"cfg3.batch20k": "cfg3", "c_long": "c", **{x: x for x in ARMS}}}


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
            raise SystemExit(f"hash mismatch {rel}: {got} vs recorded {rec}")
        hashes[rel] = dict(sha256=got, recorded=rec, recorded_in=f"illumination_edge/DECISIONS.md @ {entry}")
    PE = load_pe()
    rows, split = {r: {} for r in ["cfg3", "c"] + ARMS}, {}
    for sp in ("train", "val"):
        R = json.loads((EV / f"cfuse_{sp}" / "rows.json").read_text())
        for src, dst in NAMES[sp].items():
            for s, L in R[src].items():
                rows[dst][s] = L
                split[s] = sp
    train = sorted(s for s in split if split[s] == "train")
    val = sorted(s for s in split if split[s] == "val")
    scopes = {"pooled79": train + [s for s in val if s != X084], "train60": train,
              "val_without_084": [s for s in val if s != X084], "val20": val}
    committed = json.loads((EV / "cfuse" / "results.json").read_text())["compare"]
    for x in ARMS:
        for y in ("c", "cfg3"):
            for sc, im in scopes.items():
                mine, ref = PE["paired"](rows, x, y, im), committed[f"{x} - {y}"][sc]
                for k in mine:
                    if not (np.isclose(mine[k]["value"], ref[k]["value"], atol=1e-12)
                            and np.allclose(mine[k]["ci"], ref[k]["ci"], atol=1e-12)):
                        raise SystemExit(f"self-check failed {x} - {y} {sc} {k}: {mine[k]} vs {ref[k]}")
    p = PE["paired"](rows, "c_fuse_q02", "cfg3", train)["split"]
    lo = p["ci"][0]
    out = dict(inputs=hashes, B=PE["B"], seed=PE["SEED"], n_train=len(train), self_check="passed",
               q02_minus_cfg3_train60=p, reproduces=("-5.06 (eval/cfuse tables.md / results.json)" if round(lo, 2) == -5.06
                                                     else "-5.01 (DECISIONS 471aaf2)" if round(lo, 2) == -5.01 else "neither"))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
