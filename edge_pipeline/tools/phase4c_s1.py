#!/usr/bin/env python3
"""Phase 4c: S1 units for the region builder (label-free), via tools/s1_worker.py in the ../edges uv project.

    edge_pipeline/run.sh tools/phase4c_s1.py [--sets 42 38] [--stems S ...] [--h-grid 0.25 0.5 1] [--min-marker-area 16]
                                            [--out outputs/regions] [--workers 6]

Builds the job list (image, raw step, export_fields, geom_v1_1, step probe for each image; the 42 from their set_config
folders, the 38 from outputs/fresh38/), through the split guard, and runs the worker. Reads no labels.
Writes <out>/s1_run.json (per-image unit counts, probe check, timing) besides the worker's caches.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import adapters as AD  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402

WORKER = Path(__file__).resolve().with_name("s1_worker.py")
PROBE_42 = SRC.IE_OUT / "walkthrough" / "cache" / "step"


def jobs(sets, stems=None):
    J = []
    for setname, stem in (SRC.jobs_42() if "42" in sets else []) + (SRC.jobs_38() if "38" in sets else []):
        if stems and stem not in stems:
            continue
        SRC.assert_allowed(stem)
        p = AD.image_inputs(setname, stem)
        probe = (SRC.FRESH / "step_probe" if setname == SRC.FRESH_SET else PROBE_42) / f"{stem}_step.npz"
        J.append(dict(set=setname, stem=stem, image=str(p["image"]), raw=str(p["raw"]), export=str(p["export"]),
                      geom=str(p["geom"]), probe=str(probe)))
    return J


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["42", "38"], choices=["42", "38"])
    ap.add_argument("--stems", nargs="+")
    ap.add_argument("--h-grid", nargs="+", type=float, default=[0.25, 0.5, 1.0])
    ap.add_argument("--min-marker-area", type=int, default=16)
    ap.add_argument("--out", default=str(SRC.OUT / "regions"))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    J = dict(out=str(out), workers=a.workers, h_grid=a.h_grid, min_marker_area=a.min_marker_area, jobs=jobs(a.sets, a.stems),
             result=str(out / "s1_worker_result.json"))
    (out / "s1_jobs.json").write_text(json.dumps(J, indent=1))
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    t0 = time.time()
    subprocess.run(["uv", "run", "--offline", "--frozen", "--project", str(SRC.CODEBASE / "edges"), "python", str(WORKER),
                    str(out / "s1_jobs.json")], cwd=SRC.CODEBASE, env=env, check=True)
    R = json.loads((out / "s1_worker_result.json").read_text())
    S = dict(n=len(R), wall_s=round(time.time() - t0, 1), h_grid=a.h_grid, min_marker_area=a.min_marker_area,
             probe_test4_equal=sum(r["probe_eq"] for r in R),
             units={h: sorted(r["units"][f"{h:g}"] for r in R) for h in a.h_grid}, per_image=R)
    (out / "s1_run.json").write_text(json.dumps(S, indent=1))
    print(json.dumps({k: (v if k != "units" else {h: dict(min=u[0], median=u[len(u) // 2], max=u[-1]) for h, u in v.items()})
                      for k, v in S.items() if k != "per_image"}, indent=1))


if __name__ == "__main__":
    main()
