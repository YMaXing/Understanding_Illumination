#!/usr/bin/env python3
"""Phase 7m Part M amended, A (METRICS.md "Part M, amended"): the gate for configuration 3 (soft score merger) on this
branch. Train + val only (sources.jobs_42() + jobs_38()).

    taskset -c 0-3 edge_pipeline/run.sh tools/phase7m_cfg3.py gate --workers 4

(a) configuration 3's bundles rebuilt here (pipeline.run -> writer.bundle_from_run, created 2026-11-28T00:00:00 as
    tools/phase8f.py) into outputs/phase7m/bundles/illum_only_regions_v3_soft_b4_g0.5/: every .npz and .json byte-identical
    to the prep bundle Part L used;
(b) ρ (tools/phase8d.py _rho_one) and the contour scores (tools/phase8f.py _cs_one), recomputed into
    outputs/phase7m/cfg3_gate/{rho,cscores}: each npz byte-identical to this branch's caches (verified copies of the
    prep caches), each json equal;
(c) the ISD of illum_only_regions_v1 equals working_default_regions_v1's bitwise (ρ and the scores read the latter).
Summary: outputs/phase7m/cfg3_gate.json.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

NAME = "illum_only_regions_v3_soft_b4_g0.5"
CFG = SRC.ROOT / "configs" / "phase8f" / "C" / f"{NAME}.yaml"
CREATED = "2026-11-28T00:00:00"                       # tools/phase8f.py CREATED
OUT = SRC.OUT / "phase7m"
BDIR = OUT / "bundles" / NAME
GATE = OUT / "cfg3_gate"
PREP = PP.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs" / "phase8f" / "bundles" / "C" / NAME
RHO_CACHE = SRC.OUT / "phase8d_rev" / "rho"
CS_CACHE = SRC.OUT / "phase8f" / "cscores"


def same_file(a, b):
    return Path(a).read_bytes() == Path(b).read_bytes()


def one(job):
    import cv2
    cv2.setNumThreads(1)
    import phase8d as P8D
    import phase8f as P8F
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import writer as WR
    from edge_pipeline.provenance import LOCK
    setname, stem = job
    lock = file_sha256(LOCK)
    res = dict(stem=stem, set=setname)
    # (b) rho and contour scores, recomputed into the gate folder (this process's module folders only)
    P8D.RHO = GATE / "rho"
    P8F.CS = GATE / "cscores"
    P8D._rho_one(job)
    P8F._cs_one(job)
    res["rho_npz_equal"] = same_file(GATE / "rho" / f"{stem}.npz", RHO_CACHE / f"{stem}.npz")
    res["rho_json_equal"] = json.loads((GATE / "rho" / f"{stem}.json").read_text()) == json.loads((RHO_CACHE / f"{stem}.json").read_text())
    res["cs_npz_equal"] = same_file(GATE / "cscores" / f"{stem}.npz", CS_CACHE / f"{stem}.npz")
    res["cs_json_equal"] = json.loads((GATE / "cscores" / f"{stem}.json").read_text()) == json.loads((CS_CACHE / f"{stem}.json").read_text())
    # (c) the two ISD sources
    a = BR.read_bundle(SRC.OUT / "bundles" / "illum_only_regions_v1", stem, expect_env_hash=lock)["isd"]
    b = BR.read_bundle(SRC.OUT / "bundles" / "working_default_regions_v1", stem, expect_env_hash=lock)["isd"]
    res["isd_equal"] = bool(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes())
    # (a) the bundle, rebuilt from this branch's caches (the verified copies)
    cfg = CF.load(CFG)
    run = PL.run(cfg, setname, stem)
    bd = WR.bundle_from_run(run, cfg, created=CREATED)
    bd.write(BDIR)
    r = BR.read_bundle(BDIR, stem, expect_env_hash=lock)
    res |= dict(content_hash=bd.content_hash(), reader_ok=r["content_hash"] == bd.content_hash(),
                npz_equal=same_file(BDIR / f"{stem}.npz", PREP / f"{stem}.npz"),
                json_equal=same_file(BDIR / f"{stem}.json", PREP / f"{stem}.json"),
                content_hash_equal=bd.content_hash() == json.loads((PREP / f"{stem}.json").read_text())["content_hash"])
    if not res["npz_equal"]:
        with np.load(BDIR / f"{stem}.npz") as zn, np.load(PREP / f"{stem}.npz") as zo:
            res["differing_arrays"] = sorted(k for k in set(zn.files) | set(zo.files)
                                             if k not in zn.files or k not in zo.files or zn[k].tobytes() != zo[k].tobytes())
    print(stem, {k: v for k, v in res.items() if isinstance(v, bool)}, flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["gate"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.workers > 4:
        raise SystemExit("at most 4 workers")
    jobs = SRC.jobs_42() + SRC.jobs_38()
    if len(jobs) != 80:
        raise SystemExit("expected 80 jobs")
    for d in (BDIR, GATE / "rho", GATE / "cscores"):
        d.mkdir(parents=True, exist_ok=True)
    import multiprocessing as mp
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        R = list(ex.map(one, jobs))
    keys = ("rho_npz_equal", "rho_json_equal", "cs_npz_equal", "cs_json_equal", "isd_equal", "reader_ok", "npz_equal", "json_equal",
            "content_hash_equal")
    S = dict(n=len(R), **{k: sum(r[k] for r in R) for k in keys})
    S["sha256_sorted_content_hashes"] = hashlib.sha256("\n".join(sorted(f"{r['stem']}:{r['content_hash']}" for r in R)).encode()).hexdigest()
    S["recorded_part_L_digest"] = "8661086bdc450b4ca58bcf2c1387ef55fd346fc096a4d6055ad365078b1435a7"
    S["digest_equal_part_L"] = S["sha256_sorted_content_hashes"] == S["recorded_part_L_digest"]
    S["pass"] = all(S[k] == 80 for k in keys) and S["digest_equal_part_L"]
    S["config"] = dict(path=str(CFG.relative_to(SRC.ROOT)), sha256=file_sha256(CFG))
    (OUT / "cfg3_gate.json").write_text(json.dumps(dict(summary=S, run=R), indent=1))
    print(json.dumps(S, indent=1), flush=True)
    if not S["pass"]:
        raise SystemExit("gate FAILED")


if __name__ == "__main__":
    main()
