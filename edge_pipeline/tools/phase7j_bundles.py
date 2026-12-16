#!/usr/bin/env python3
"""Phase 7j bundles (train + val only, the 80 of sources.jobs_42() + jobs_38(); CPU, <= 4 workers).

    taskset -c 0-3 edge_pipeline/run.sh tools/phase7j_bundles.py regcheck               # policy.evaluate on 3 stored bundles
    taskset -c 0-3 edge_pipeline/run.sh tools/phase7j_bundles.py combined --workers 4   # rebuild Phase 8j Part 17's bundle, compare

combined: Phase 8j Part 17's combined bundle (configs/phase8j/illum_only_regions_v1_band2-4_combined.yaml, from branch
  prep-8j) rebuilt with the code path of tools/phase8j.py _b12_bundle_one (config.load -> pipeline.run ->
  writer.bundle_from_run(created=2026-11-29T00:00:00) -> write) into outputs/phase7j/bundles/<config>/, then compared
  with the prep worktree's outputs/phase8j/bundles17/<config>/ (every npz array byte-identical, json byte-identical,
  content hash equal) and Part 17's gates re-run. Summary: outputs/phase7j/bundles_combined_compare.json.
The light bundle (Task 2) was dropped before it was built (coordinator, 2026-11-29).

Caches are read in place from the prep worktree (read-only; --prep-out): the resolvers' module-level CACHE paths
(score_marks: <prep>/phase8j/marks_v4, h35sb_glossy: <prep>/phase8i/h35g) are pointed there in every process; the
manifests' SHA-256s are still checked against the configs' pins. Every file opened under the project folder during the
builds is recorded (audit hook) and listed in the summaries.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

OUT = SRC.OUT / "phase7j"
BDIR = OUT / "bundles"
CREATED = "2026-11-29T00:00:00"                       # tools/phase8j.py CREATED
PREP_OUT_DEFAULT = PP.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs"
NARROW_CFG = SRC.ROOT / "configs" / "phase8i" / "illum_only_regions_v1_band2-4.yaml"
COMBINED = "illum_only_regions_v1_band2-4_combined"
COMBINED_CFG = SRC.ROOT / "configs" / "phase8j" / f"{COMBINED}.yaml"
EXPECTED_DIFF = {"w", "w_illum_term", "mask/unresolved"}           # plus graph/* label arrays and delta/* (tools/phase8j.py)

_PREP = None
_OPENED = set()


def prep_paths(prep_out: Path) -> dict:
    return dict(marks=prep_out / "phase8j" / "marks_v4", h35g=prep_out / "phase8i" / "h35g",
                narrow_base=prep_out / "phase8i" / "bundles" / "illum_only_regions_v1_band2-4",
                bundles17=prep_out / "phase8j" / "bundles17" / COMBINED, bundles17_json=prep_out / "phase8j" / "bundles17.json",
                part17_json=prep_out / "phase8j" / "part17.json")


def _audit(event, args):
    if event == "open" and args and isinstance(args[0], (str, os.PathLike)):
        mode = args[1] if len(args) > 1 else None   # audit "open": (path, mode, flags); os.open passes mode None
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        if isinstance(mode, str) and any(c in mode for c in "wax+"):
            return
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):  # e.g. the writer's atomic temp files
            return
        try:
            p = str(Path(os.fsdecode(args[0])).resolve())
        except Exception:
            return
        if p.startswith(str(SRC.CODEBASE.parent)):
            _OPENED.add(p)


def init_worker(prep_out: str):
    """Point the resolvers' caches at the prep worktree (read-only) and record every file opened."""
    global _PREP
    _PREP = prep_paths(Path(prep_out))
    from edge_pipeline.resolvers import h35sb_glossy, score_marks
    score_marks.CACHE = _PREP["marks"]
    h35sb_glossy.CACHE = _PREP["h35g"]
    sys.addaudithook(_audit)
    import cv2
    cv2.setNumThreads(1)


def templ(paths, stems):
    """Opened paths -> templates (<stem> for any of the 80 stems), sorted."""
    out = set()
    for p in paths:
        if p.endswith((".py", ".pyc")) or "/.venv/" in p:
            continue
        q = p
        for s in stems:
            if s in q:
                q = q.replace(s, "<stem>")
        out.add(q)
    return sorted(out)


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def load_npz(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def build_one(job):
    """(config path, setname, stem, out_dir or None) -> the bundle (written when out_dir) and its array hashes."""
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import writer as WR
    from edge_pipeline.hashing import array_sha256
    cfg_path, setname, stem, out_dir = job
    SRC.assert_allowed(stem)
    _OPENED.clear()
    cfg = CF.load(Path(cfg_path))
    run = PL.run(cfg, setname, stem)
    b = WR.bundle_from_run(run, cfg, created=CREATED)
    if out_dir:
        b.write(out_dir)
    return dict(stem=stem, set=setname, config_hash=CF.config_hash(cfg), content_hash=b.content_hash(),
                arrays={k: array_sha256(v) for k, v in sorted(b.arrays().items())}, opened=sorted(_OPENED))


def pool(fn, jobs, workers, prep_out):
    import multiprocessing as mp   # spawn: forked workers deadlocked on a lock held at fork time
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=init_worker,
                             initargs=(str(prep_out),)) as ex:
        return list(ex.map(fn, jobs))


def jobs80():
    return SRC.jobs_42() + SRC.jobs_38()


def dump(path: Path, obj) -> str:
    txt = json.dumps(obj, indent=1, sort_keys=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(txt)
    return hashlib.sha256(txt.encode()).hexdigest()


def sorted_content(rows):
    return hashlib.sha256("\n".join(sorted(f"{r['stem']}:{r['content_hash']}" for r in rows)).encode()).hexdigest()


# ---------------------------------------------------------------- existing-bundle regression check
def cmd_regcheck(a):
    from edge_pipeline import bundle as BU
    from edge_pipeline import config as CF
    from edge_pipeline import harness as HA
    from edge_pipeline import policy as PO
    D = SRC.OUT / "bundles" / "illum_only_regions_v1"
    stems = sorted(p.stem for p in D.glob("*.npz"))[::27][:3]
    cf = CF.config_hash(CF.load(SRC.ROOT / "configs" / "illum_only_regions_v1.yaml"))
    rows = []
    for s in stems:
        b = BU.read(D, s)
        out = PO.evaluate(b.graph, b.w_geom_term, HA.policy_config(b))
        rows.append(dict(stem=s, w_illum_term_equal=same(out.w_illum_term, b.w_illum_term), w_equal=same(out.w, b.w),
                         config_hash_equal=cf == b.provenance["config_hash"], content_hash=b.content_hash()))
        print(json.dumps(rows[-1]))
    print("PASS" if all(r["w_illum_term_equal"] and r["w_equal"] and r["config_hash_equal"] for r in rows) else "FAIL")


# ---------------------------------------------------------------- Task 1: the combined bundle, rebuilt and compared
def _cmp_combined(job):
    """Compare the rebuilt bundle with the prep one; re-run Part 17's per-image gates (tools/phase8j.py _b12_bundle_one)."""
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline.provenance import LOCK
    stem, here_dir = job
    P = _PREP
    na, pa = load_npz(Path(here_dir) / f"{stem}.npz"), load_npz(P["bundles17"] / f"{stem}.npz")
    keys = sorted(set(na) | set(pa))
    arr_diff = [k for k in keys if not (k in na and k in pa and same(na[k], pa[k]))]
    jh, jp = (Path(here_dir) / f"{stem}.json").read_bytes(), (P["bundles17"] / f"{stem}.json").read_bytes()
    mh, mp = json.loads(jh), json.loads(jp)
    json_diff = []

    def walk(x, y, path):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y)):
                walk(x.get(k, "<absent>"), y.get(k, "<absent>"), f"{path}/{k}")
        elif x != y:
            json_diff.append(path)
    walk(mh, mp, "")
    lock = file_sha256(LOCK)
    r = BR.read_bundle(here_dir, stem, expect_env_hash=lock)
    oa = load_npz(P["narrow_base"] / f"{stem}.npz")
    fixed = sorted(k for k in oa if k.startswith("region/")) + ["group_ids", "isd", "w_geom_term"]
    differ = sorted(k for k in set(na) | set(oa) if not (k in na and k in oa and same(na[k], oa[k])))
    unexpected = [k for k in differ if k not in EXPECTED_DIFF and not k.startswith("graph/") and not k.startswith("delta/")]
    return dict(stem=stem, n_arrays=len(keys), arrays_identical=not arr_diff, arrays_differing=arr_diff, json_identical=jh == jp,
                json_fields_differing=json_diff, content_hash=mh["content_hash"], content_hash_equal=mh["content_hash"] == mp["content_hash"],
                npz_file_identical=file_sha256(Path(here_dir) / f"{stem}.npz") == file_sha256(P["bundles17"] / f"{stem}.npz"),
                reader_ok=r["content_hash"] == mh["content_hash"], env_hash_is_lock=mh["provenance"]["env"]["env_hash"] == lock,
                fixed_identical=bool(all(k in na and same(na[k], oa[k]) for k in fixed)), only_expected_differ=not unexpected,
                differ_vs_base=differ, unexpected=unexpected)


def cmd_combined(a):
    prep = Path(a.prep_out)
    P = prep_paths(prep)
    out_dir = BDIR / COMBINED
    J = jobs80()
    stems = [t for _, t in J]
    built = pool(build_one, [(str(COMBINED_CFG), s, t, str(out_dir)) for s, t in J], a.workers, prep)
    cmp_ = pool(_cmp_combined, [(t, str(out_dir)) for t in stems], a.workers, prep)
    E17 = json.loads(P["part17_json"].read_text())
    S17 = json.loads(P["bundles17_json"].read_text())["summary"][COMBINED]
    from edge_pipeline.hashing import array_sha256
    for c in cmp_:
        w = load_npz(out_dir / f"{c['stem']}.npz")["w"]
        c["w_equals_part17_eval"] = E17["w_sha256"][c["stem"]][COMBINED] == array_sha256(w)
    gates = ("reader_ok", "env_hash_is_lock", "fixed_identical", "only_expected_differ", "w_equals_part17_eval")
    checks = ("arrays_identical", "json_identical", "content_hash_equal", "npz_file_identical")
    hashes = {b["config_hash"] for b in built}
    S = dict(config=COMBINED, config_file=str(COMBINED_CFG.relative_to(SRC.CODEBASE)), config_file_sha256=file_sha256(COMBINED_CFG),
             config_hash=sorted(hashes), config_hash_equals_prep=hashes == {S17["config_hash"]}, n=len(cmp_),
             **{k: sum(c[k] for c in cmp_) for k in checks}, gates={k: sum(c[k] for c in cmp_) for k in gates},
             arrays_differing_vs_base=sorted({k for c in cmp_ for k in c["differ_vs_base"]}),
             arrays_differing_vs_base_equals_prep=sorted({k for c in cmp_ for k in c["differ_vs_base"]}) == S17["arrays_differing"],
             sha256_sorted_content_hashes=sorted_content(cmp_), prep_sha256_sorted_content_hashes=S17["sha256_sorted_content_hashes"],
             json_fields_differing=sorted({f for c in cmp_ for f in c["json_fields_differing"]}),
             prep_inputs=dict(bundles17=str(P["bundles17"]), bundles17_json_sha256=file_sha256(P["bundles17_json"]),
                              part17_json_sha256=file_sha256(P["part17_json"]), narrow_base=str(P["narrow_base"]),
                              marks_manifest_sha256=file_sha256(P["marks"] / "manifest.json"),
                              h35g_manifest_sha256=file_sha256(P["h35g"] / "r8_t2.5" / "manifest.json")),
             files_read_during_build=templ({p for b in built for p in b["opened"]}, stems))
    S["pass"] = all(S[k] == len(J) for k in checks if k != "npz_file_identical") and all(v == len(J) for v in S["gates"].values()) \
        and S["config_hash_equals_prep"] and S["sha256_sorted_content_hashes"] == S["prep_sha256_sorted_content_hashes"]
    per = [{k: v for k, v in c.items()} for c in cmp_]
    sha = dump(OUT / "bundles_combined_compare.json", dict(summary=S, per_image=per))
    print(json.dumps({k: v for k, v in S.items() if k != "files_read_during_build"}, indent=1))
    print(f"bundles_combined_compare.json SHA-256 {sha}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("regcheck")
    for n in ("combined",):
        p = sub.add_parser(n)
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--prep-out", default=str(PREP_OUT_DEFAULT), help="the prep worktree's edge_pipeline/outputs (read-only)")
    a = ap.parse_args()
    if getattr(a, "workers", 1) > 4:
        raise SystemExit("at most 4 workers")
    dict(regcheck=cmd_regcheck, combined=cmd_combined)[a.cmd](a)


if __name__ == "__main__":
    main()
