"""Material term, part A3 job list (any numpy env; reads OUT/work/A/<stem>_prep.npz from mt_a_prep.py):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

Configuration 3 only, on the 3 glossy images and the 2 controls:
  a_rerun  q 0.95, stored inputs (solver parity against the stored solve; the "as stored" row is the stored solve itself)
  q0.75 / q0.85 / q0.90   q for every group, stored inputs
  hx0.5 / hx0.7 / hx0.85  q 0.95 with the highlight candidates (s 0.5 / 0.7 / 0.85) dropped from the eligible set, so they
                          neither set the anchor nor pay the pinball term; lam = N_new / N_stored keeps every remaining
                          pixel's pinball weight as stored.
Writes OUT/work/A/<stem>_cf.npz (eligible_hx<s>) and OUT/work/A/jobs.json; solves go to OUT/solves/A/<variant>/<stem>/.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402


def main():
    wd = MT.OUT / "work" / "A"
    jobs = []
    for stem in MT.A_STEMS:
        MT.split_guard(stem)
        z = np.load(wd / f"{stem}_prep.npz")
        el = z["eligible"]
        cf = {f"eligible_hx{s}": el & ~z[f"hl_{s}"] for s in MT.A_S}
        np.savez_compressed(wd / f"{stem}_cf.npz", **cf)
        base = dict(stem=stem, arm="cfg3", regions=None, eligible=None, q=0.95, lam=1.0)
        jobs.append(dict(base, name=f"a_rerun/{stem}"))
        for q in MT.A_Q:
            jobs.append(dict(base, name=f"q{q:.2f}/{stem}", q=q))
        for s in MT.A_S:
            k = f"eligible_hx{s}"
            jobs.append(dict(base, name=f"hx{s}/{stem}", eligible=[str(wd / f"{stem}_cf.npz"), k],
                             lam=float(cf[k].sum()) / float(el.sum())))
    for j in jobs:
        j["out"] = str(MT.OUT / "solves" / "A" / j["name"])
    (wd / "jobs.json").write_text(json.dumps(jobs, indent=1))
    for j in jobs:
        print(j["name"], j["q"], "%.4f" % j["lam"])


if __name__ == "__main__":
    main()
