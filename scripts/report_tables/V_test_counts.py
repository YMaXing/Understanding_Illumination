"""Item V (derived counts only): eligible shadow / material pairs at tau* 0.30 per arm on the 20 test images, from the
committed test look's rows (pipeline_study/eval/test_look/rows.json, SHA-256 585f47f0... recorded in pipeline-study
ba0d300). Counts only; the registered result itself is read from results.json / protocol/test_look.json.

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import hashlib
import json
from pathlib import Path

PROJECT = PP.root("project")  # project folder (project_paths.py)
F = PP.root("pipeline_study") / "eval" / "test_look" / "rows.json"
SHA = "585f47f085f585cf6f4e9d880a9aa104ea6ef01c709b3d26b13f502210f7b5ca"


def main():
    h = hashlib.sha256(F.read_bytes()).hexdigest()
    assert h == SHA, ("rows.json hash differs from ba0d300", h)
    rows = json.loads(F.read_text())
    for run, per in rows.items():
        n = {"i": 0, "m": 0}
        for stem, qs in per.items():
            for q in qs:
                if q.get("kind") in n and q.get("el0.30"):
                    n[q["kind"]] += 1
        print(run, "images", len(per), "eligible i", n["i"], "eligible m", n["m"])


if __name__ == "__main__":
    main()
