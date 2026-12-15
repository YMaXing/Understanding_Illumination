"""Material anchor counterfactuals, variant 1 job list (any numpy env; owner go 2026-12-14; configuration 3 only):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

The 19 val images of the decision scope (Stage 6 scope val_without_084), anchor quantile q in {0.50, 0.75, 0.90, 0.95}
for every group, every other input as stored (lam 1, the stored eligible mask, groups and w). q 0.95 is the parity
re-solve of the stored control. Solves go to OUT/anchor/q<q>/<stem>/ via mt_solve.py (e2e_solve.solve_stem).
Variant 2 (per-region averaged material term) is deferred and variant 3 dropped (owner, 2026-12-14).
Writes OUT/anchor/work/jobs.json.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

QS = (0.50, 0.75, 0.90, 0.95)


def scope():
    r = json.loads((MT.PS / "eval" / "stage6" / "results.json").read_text())
    stems = r["scopes"]["val_without_084"]["images"]
    assert len(stems) == 19 and "taiwei_cui_084" not in stems
    for s in stems:
        MT.split_guard(s)
    return stems


def main():
    wd = MT.OUT / "anchor" / "work"
    wd.mkdir(parents=True, exist_ok=True)
    jobs = []
    for q in QS:
        for stem in scope():
            jobs.append(dict(name=f"q{q:.2f}/{stem}", stem=stem, arm="cfg3", q=q, lam=1.0, regions=None, eligible=None, w=None,
                             out=str(MT.OUT / "anchor" / f"q{q:.2f}" / stem)))
    (wd / "jobs.json").write_text(json.dumps(jobs, indent=1))
    print(len(jobs), "jobs")


if __name__ == "__main__":
    main()
