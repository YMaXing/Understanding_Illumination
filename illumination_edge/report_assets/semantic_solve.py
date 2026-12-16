"""Semantic class boundaries, step 4 solves: mt_solve.py unchanged (configuration 3's solver and settings as stored), with
the GPU courtesy narrowed to pipeline-study workers (torch env, GPU):

    <Project>/codebase/training/run.sh <abs path of this file> <abs path of OUT/semantic/work/jobs.json>

mt_common.yield_gpu waits while ANY other process holds a CUDA context. Another report-side diagnostic's solve queue
(mt_solve.py, also yielding to every other GPU process) ran at the same time on 2026-12-15, and two such queues each
holding a context would wait on each other indefinitely. Here each job waits only while a pipeline-study worker runs
(the owner's rule: the pipeline session goes first) and otherwise shares the GPU (a solve uses about 2 GB of 16).
With SEMANTIC_SHARE_GPU=1 it does not wait at all (owner's go, 2026-12-15 ~13:40, to finish by 15:00).
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402


def yield_pipeline_only(poll=30):
    import os
    if os.environ.get("SEMANTIC_SHARE_GPU") == "1":     # owner, 2026-12-15 13:40: share the GPU until 15:00
        return 0.0
    t0 = time.time()
    while True:
        busy = MT.gpu_busy_by_pipeline()
        if not busy:
            return time.time() - t0
        print(f"waiting: pipeline-study worker(s) {busy}", time.strftime("%H:%M:%S"), flush=True)
        time.sleep(poll)


MT.yield_gpu = yield_pipeline_only
import mt_solve  # noqa: E402


def main():
    """Jobs run t 0.3 first (time box); a job whose split exceeds the solver's region padding (pd_solver R_PAD, a
    compile-time constant; the solver is not changed) is skipped and listed in OUT/semantic/work/skipped.json."""
    import json
    src = Path(sys.argv[1])
    jobs = json.loads(src.read_text())
    jobs = sorted(jobs, key=lambda j: (0 if "_t0.3_" in j["name"] else 1))
    skf = src.parent / "skipped.json"
    skipped = json.loads(skf.read_text()) if skf.exists() else {}
    run = src.parent / "jobs_run.json"
    while True:
        todo = [j for j in jobs if j["name"] not in skipped]
        run.write_text(json.dumps(todo, indent=1))
        sys.argv = [sys.argv[0], str(run)]
        try:
            mt_solve.main()
            return
        except ValueError as e:
            if "R_PAD" not in str(e):
                raise
            cur = next(j for j in todo if not (Path(j["out"]) / f"{j['stem']}_optimum.json").exists())
            skipped[cur["name"]] = str(e)
            skf.write_text(json.dumps(skipped, indent=1))
            print("skipped (region cap)", cur["name"], e, flush=True)


if __name__ == "__main__":
    main()
