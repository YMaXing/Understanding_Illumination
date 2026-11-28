#!/usr/bin/env python3
"""Phase 6 Part B: the geometry recipe check on all 80 (read-only), via tools/geom_recipe_worker.py in the
geometry/dedicated uv project (the geometry code's own functions; nothing in geometry/ is modified).

    edge_pipeline/run.sh tools/phase6_geom_recipe.py [--nolap]

Jobs: for each of the 80 train + val images (split guard), its stored geom_v1_1 npz and its stage-A frames record
(<geom root>/stage_a/<stem>.json). --nolap is allowed only after a passing check (all 80 bit-exact): it then writes
w_geom_nolap to outputs/phase6/geom_nolap/. Writes outputs/phase6/geom_recipe.json.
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

OUT = SRC.OUT / "phase6"
GEO = SRC.CODEBASE / "geometry" / "dedicated"
WORKER = Path(__file__).resolve().with_name("geom_recipe_worker.py")


def jobs():
    J = []
    for setname, stem in SRC.jobs_42() + SRC.jobs_38():
        SRC.assert_allowed(stem)
        g = Path(AD.image_inputs(setname, stem)["geom"])
        J.append(dict(set=setname, stem=stem, geom=str(g), stage_a_json=str(g.parent.parent.parent / "stage_a" / f"{stem}.json")))
    return J


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nolap", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.nolap:
        prev = json.loads((OUT / "geom_recipe.json").read_text())
        if prev["summary"]["w_equal"] != 80:
            raise SystemExit("the recipe check did not reproduce the stored w on all 80: the nolap arm is skipped")
    J = dict(jobs=jobs(), nolap_dir=str(OUT / "geom_nolap") if a.nolap else None)
    jf = OUT / ("geom_recipe_jobs_nolap.json" if a.nolap else "geom_recipe_jobs.json")
    jf.write_text(json.dumps(J, indent=1))
    res_f = OUT / ("geom_nolap_run.json" if a.nolap else "geom_recipe_per_image.json")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    out = subprocess.run(["uv", "run", "--offline", "--frozen", "python", str(WORKER), str(jf), str(res_f)], cwd=GEO, env=env,
                         check=True, capture_output=True, text=True).stdout
    S = json.loads(out)
    if not a.nolap:
        (OUT / "geom_recipe.json").write_text(json.dumps(dict(summary=S, per_image=json.loads(res_f.read_text())), indent=1))
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
