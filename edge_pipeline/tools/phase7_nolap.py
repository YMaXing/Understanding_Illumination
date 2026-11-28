#!/usr/bin/env python3
"""Phase 7, ruling 1: gate, then build, the Laplacian-free geometry weight for the 80 (export-only; geometry code
unchanged), via tools/geom_nolap_worker.py in the geometry/dedicated uv project.

    edge_pipeline/run.sh tools/phase7_nolap.py gate  [--workers 4]   # all three channels must reproduce the stored w, 80 / 80
    edge_pipeline/run.sh tools/phase7_nolap.py write [--workers 4]   # only after a passing gate: outputs/geom_nolap/<stem>.npz

Writes outputs/phase7/nolap_{gate,write}.json.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import adapters as AD  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402

OUT = SRC.OUT / "phase7"
NOLAP_DIR = SRC.OUT / "geom_nolap"
GEO = SRC.CODEBASE / "geometry" / "dedicated"
WORKER = Path(__file__).resolve().with_name("geom_nolap_worker.py")


def jobs():
    J = []
    for setname, stem in SRC.jobs_42() + SRC.jobs_38():
        SRC.assert_allowed(stem)
        g = Path(AD.image_inputs(setname, stem)["geom"])
        J.append(dict(stem=stem, geom=str(g), run_dir=str(g.parent), stage_a=str(g.parent.parent.parent / "stage_a")))
    return J


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["gate", "write"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.mode == "write":
        g = json.loads((OUT / "nolap_gate.json").read_text())
        if g["summary"]["w_equal"] != 80:
            raise SystemExit("gate failed: the arm is skipped")
    jf = OUT / f"nolap_{a.mode}_jobs.json"
    jf.write_text(json.dumps(dict(mode=a.mode, out=str(NOLAP_DIR), workers=a.workers, jobs=jobs()), indent=1))
    rf = OUT / f"nolap_{a.mode}_per_image.json"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    out = subprocess.run(["uv", "run", "--offline", "--frozen", "python", str(WORKER), str(jf), str(rf)], cwd=GEO, env=env,
                         check=True, capture_output=True, text=True)
    S = json.loads(out.stdout[out.stdout.index("{"):])
    (OUT / f"nolap_{a.mode}.json").write_text(json.dumps(dict(summary=S, per_image=json.loads(rf.read_text())), indent=1))
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
