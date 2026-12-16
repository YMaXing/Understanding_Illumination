#!/usr/bin/env python3
"""Report tables, item S (derived): re-run the committed 084 ISD diagnostic (illumination_edge/report_assets/
isd084_diag.py @ report-assets 4b68b92, with its ra_common.py) read-only into a scratch folder, and compare its outputs
byte for byte with <Project>/report_assets/review/isd084/ (whose SHA-256 is not recorded in any committed file).

Nothing is written outside the scratch folder given as argv[1]: Part's folder creation and its sources/part_isd084.json
write are disabled; DEST is redirected. Val images only (the script reads no test image).
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import hashlib
import importlib
import subprocess
import sys
from pathlib import Path

PROJ = PP.root("project")
PIN = "4b68b92"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    scratch = Path(sys.argv[1]).resolve()
    code = scratch / "code"
    out = scratch / "isd084"
    code.mkdir(parents=True, exist_ok=True)
    for f in ("isd084_diag.py", "ra_common.py"):
        src = subprocess.run(["git", "-C", str(PP.legacy("codebase")), "show", f"{PIN}:illumination_edge/report_assets/{f}"],
                             check=True, capture_output=True).stdout
        (code / f).write_bytes(src)
        print(f"code {f} @ {PIN} sha256 {hashlib.sha256(src).hexdigest()}")
    sys.path.insert(0, str(code))
    rc = importlib.import_module("ra_common")

    class ReadOnlyPart(rc.Part):
        def __init__(self, part, title):
            self.part, self.title = part, title
            self.sources, self.items, self.mismatches, self.notes = {}, [], [], []

        def write(self):
            for s in self.sources.values():
                print("source", s["path"], s["sha256"])
            print("mismatches:", self.mismatches)

    rc.Part = ReadOnlyPart
    m = importlib.import_module("isd084_diag")
    m.Part = ReadOnlyPart
    m.DEST = out
    m.main()
    for f in ("numbers.json", "pairs.csv", "README.md"):
        a, b = sha(out / f), sha(PP.root("report_assets") / "review" / "isd084" / f)
        print(f"{f}: rerun {a} | existing {b} | {'IDENTICAL' if a == b else 'DIFFERENT'}")


if __name__ == "__main__":
    main()
