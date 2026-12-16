"""Semantic class boundaries, step 4: the jobs semantic_solve.py skipped because a split has more regions than the
solver's region padding (torch env, GPU):

    <Project>/codebase/training/run.sh <abs path of this file> <abs path of OUT/semantic/work/jobs.json> [--parity-only]

pd_solver.R_PAD (384) is the size every problem's region arrays are padded to, so that one static compile serves every
image. Its docstring states the padding is inert (padded regions hold no pixels, isq 0, link weights 0). Here R_PAD is
set to 1024 in this process only (a different static compile; the solver code and every setting are unchanged).
Parity first: the stored configuration 3 solve of adke_neel_026 (stored inputs, no replacement) is re-solved at
R_PAD 1024 into OUT/semantic/parity_rpad1024/adke_neel_026/; then every job listed in OUT/semantic/work/skipped.json
runs (mt_solve.py job format; outputs in the job's own folder). --threshold 0.3|0.5 (owner's go to share the GPU,
~13:40): every not-yet-solved job of that threshold at R_PAD 1024, no parity; done jobs are skipped by mt_solve. semantic_report.py lists the parity readout and which
solves used R_PAD 1024.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import semantic_solve as SS  # noqa: E402  (pipeline-only GPU courtesy, mt_solve imported)
import mt_common as MT  # noqa: E402

R_PAD_NEW = 1024
PARITY_STEM = "adke_neel_026"


def main():
    SS.mt_solve.ES.PD.R_PAD = R_PAD_NEW
    src = Path(sys.argv[1])
    sem = src.parent.parent
    par = dict(name=f"parity_rpad1024/{PARITY_STEM}", stem=PARITY_STEM, arm="cfg3", q=0.95, lam=1.0, regions=None,
               eligible=None, w=None, out=str(sem / "parity_rpad1024" / PARITY_STEM))
    todo = [par]
    if "--threshold" in sys.argv:          # owner's go 13:40: every remaining job of one threshold at R_PAD 1024, two processes
        t = sys.argv[sys.argv.index("--threshold") + 1]
        todo = [j for j in json.loads(src.read_text()) if f"_t{t}_" in j["name"]]
        run = src.parent / f"jobs_rpad1024_t{t}.json"
        run.write_text(json.dumps(todo, indent=1))
        sys.argv = [sys.argv[0], str(run)]
        SS.mt_solve.main()
        return
    if "--parity-only" not in sys.argv:
        skipped = json.loads((src.parent / "skipped.json").read_text())
        todo += [j for j in json.loads(src.read_text()) if j["name"] in skipped]
    run = src.parent / "jobs_rpad1024.json"
    run.write_text(json.dumps(todo, indent=1))
    sys.argv = [sys.argv[0], str(run)]
    SS.mt_solve.main()


if __name__ == "__main__":
    main()
