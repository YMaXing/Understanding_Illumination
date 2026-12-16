"""Object masks, combo and highlight-trim follow-ups: pair grading on gade_surabhi_008 and amir_adnan_037 (metrics env, the
evaluator read-only):

    cd <Project>/codebase-pipeline/training && env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 \
        uv run --offline --frozen --project ../metrics python <abs path of this file> combo|trim

mt_grade.py's grading loop (one grader per image, tau 0.30, the stored configuration 3 solve gated against the review CSV)
on the stored solve, the t 0.5 shift 0 split, the lit6 solve and every solve under OUT/objmask/<combo|trim>/solves/<arm>/<stem>/.
mt_grade.py itself is not edited: its solve list is replaced here. Writes OUT/work/grades_objmask_<combo|trim>.json.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402
import mt_grade as MG  # noqa: E402

STEMS = ("gade_surabhi_008", "amir_adnan_037")
OM = MT.OUT / "objmask"


MODE = sys.argv[1] if len(sys.argv) > 1 else "combo"


def solves(part):
    out = []
    for stem in STEMS:
        MT.split_guard(stem)
        out.append(("stored_cfg3", stem, MT.stored_run("cfg3", stem), "cfg3"))
        out.append(("t0.5_s+0", stem, OM / "solves" / "t0.5_s+0" / stem, None))
        out.append(("lit6", stem, OM / "outline_lit" / "solves" / "lit6" / stem, None))
        for f in sorted((OM / MODE / "solves").glob(f"*/{stem}/{stem}_optimum.json")):
            out.append((f.parent.parent.name, stem, f.parent, None))
    return out


if __name__ == "__main__":
    MG.solves = solves
    sys.argv = [sys.argv[0], f"objmask_{MODE}"]
    MG.main()
