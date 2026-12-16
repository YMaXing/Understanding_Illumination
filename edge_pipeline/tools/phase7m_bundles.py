#!/usr/bin/env python3
"""Phase 7m Part L, configuration 8 (METRICS.md "Phase 7m, consolidated"): rebuild Phase 8e Part A's depth keep-split
bundle at δ 1.0 (illum_only) and gate it against the Phase 8e manifest. Train + val only (sources.jobs_42() + jobs_38()).

    taskset -c 0-3 edge_pipeline/run.sh tools/phase7m_bundles.py --workers 4

The build path of prep-8e's tools/phase8e.py _bundle_one at ac81462: config.load -> pipeline.run ->
writer.bundle_from_run(created=2026-11-28T00:00:00) -> write, into outputs/phase7m/bundles/<config>/. The config is
configs/phase8e/A/illum_only_regions_v4_A_d1.yaml (from a0b6cd8); regions_v4.py / regions_v5.py are whole files from
d66d4e5; the ρ cache outputs/phase8d_rev/rho is a byte copy of the prep worktree's.
Gate: Phase 8e's per-image checks (reader_ok, env_hash_is_lock, groups_in_reader, nonregion_identical against
illum_only_regions_v1, meta_ok, prov_ok), plus the config hash, every per-image content hash and the sorted-hash SHA-256
equal to the prep manifest outputs/phase8e/bundles_A.json (read-only). Summary: outputs/phase7m/bundles_A_d1.json.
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

NAME = "illum_only_regions_v4_A_d1"
CFG = SRC.ROOT / "configs" / "phase8e" / "A" / f"{NAME}.yaml"
OUT = SRC.OUT / "phase7m"
BDIR = OUT / "bundles" / NAME
CREATED = "2026-11-28T00:00:00"                       # tools/phase8e.py CREATED at ac81462
REF = SRC.OUT / "bundles" / "illum_only_regions_v1"
MANIFEST = PP.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs" / "phase8e" / "bundles_A.json"
ALLOWED_META = {"content_hash", "groups", "region", "provenance", "created"}


def one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import writer as WR
    from edge_pipeline.provenance import LOCK
    setname, stem = job
    cfg = CF.load(CFG)
    run = PL.run(cfg, setname, stem)
    b = WR.bundle_from_run(run, cfg, created=CREATED)
    b.write(BDIR)
    lock = file_sha256(LOCK)
    r = BR.read_bundle(BDIR, stem, expect_env_hash=lock)
    reg = r["region"]
    gref = reg["groups"] if "groups" in reg else reg["s2"]
    res = dict(stem=stem, content_hash=b.content_hash(), reader_ok=r["content_hash"] == b.content_hash(),
               env_hash_is_lock=b.provenance["env"]["env_hash"] == lock, region_hash=b.region["meta"]["content_hash"],
               config_hash=b.provenance["config_hash"], groups_in_reader=bool(np.array_equal(gref, r["group_ids"])),
               groups_hash=hashlib.sha256(np.ascontiguousarray(r["group_ids"]).tobytes()).hexdigest())
    with np.load(BDIR / f"{stem}.npz") as z:
        na = {k: z[k] for k in z.files}
    with np.load(REF / f"{stem}.npz") as z:
        oa = {k: z[k] for k in z.files}
    nonreg = sorted(k for k in oa if k != "group_ids" and not k.startswith("region/"))
    same = sorted(k for k in na if k != "group_ids" and not k.startswith("region/")) == nonreg and all(
        na[k].dtype == oa[k].dtype and na[k].shape == oa[k].shape and na[k].tobytes() == oa[k].tobytes() for k in nonreg)
    nm = json.loads((BDIR / f"{stem}.json").read_text())
    om = json.loads((REF / f"{stem}.json").read_text())
    meta_ok = set(nm) == set(om) and all(nm[k] == om[k] for k in om if k not in ALLOWED_META)
    pn, po = dict(nm["provenance"]), dict(om["provenance"])
    cn, co = pn.pop("components"), po.pop("components")
    for k in ("config_name", "config_hash", "config"):
        pn.pop(k), po.pop(k)
    prov_ok = pn == po and {k: v for k, v in cn.items() if k != "regions.builder"} == {k: v for k, v in co.items() if k != "regions.builder"}
    res |= dict(nonregion_identical=bool(same), meta_ok=bool(meta_ok), prov_ok=bool(prov_ok))
    print(stem, res["content_hash"][:12], flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.workers > 4:
        raise SystemExit("at most 4 workers")
    M = json.loads(MANIFEST.read_text())
    ms = M["summary"][NAME]
    mrun = {r["stem"]: r for r in M["run1"] if r["config"] == NAME}
    jobs = SRC.jobs_42() + SRC.jobs_38()
    if len(jobs) != 80 or set(s for _, s in jobs) != set(mrun):
        raise SystemExit("the 80 jobs do not match the manifest's images")
    BDIR.mkdir(parents=True, exist_ok=True)
    import multiprocessing as mp   # spawn: forked workers deadlock on a lock held at fork time (as tools/phase7j_bundles.py)
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        R = list(ex.map(one, jobs))
    keys = ("reader_ok", "env_hash_is_lock", "groups_in_reader", "nonregion_identical", "meta_ok", "prov_ok")
    S = dict(n=len(R), **{k: sum(r[k] for r in R) for k in keys})
    S["content_hash_equal_manifest"] = sum(r["content_hash"] == mrun[r["stem"]]["content_hash"] for r in R)
    S["region_hash_equal_manifest"] = sum(r["region_hash"] == mrun[r["stem"]]["region_hash"] for r in R)
    S["groups_hash_equal_manifest"] = sum(r["groups_hash"] == mrun[r["stem"]]["groups_hash"] for r in R)
    S["config_hash"] = sorted({r["config_hash"] for r in R})
    S["config_hash_equal_manifest"] = S["config_hash"] == [ms["config_hash"]]
    S["sha256_sorted_content_hashes"] = hashlib.sha256("\n".join(sorted(f"{r['stem']}:{r['content_hash']}" for r in R)).encode()).hexdigest()
    S["sorted_equal_manifest"] = S["sha256_sorted_content_hashes"] == ms["sha256_sorted_content_hashes"]
    S["pass"] = all(S[k] == 80 for k in keys + ("content_hash_equal_manifest", "region_hash_equal_manifest", "groups_hash_equal_manifest")) \
        and S["config_hash_equal_manifest"] and S["sorted_equal_manifest"]
    S["manifest"] = dict(path=str(MANIFEST), sha256=file_sha256(MANIFEST))
    S["config"] = dict(path=str(CFG.relative_to(SRC.ROOT)), sha256=file_sha256(CFG))
    (OUT / "bundles_A_d1.json").write_text(json.dumps(dict(summary=S, run=R), indent=1))
    print(json.dumps(S, indent=1), flush=True)
    if not S["pass"]:
        raise SystemExit("gate FAILED")


if __name__ == "__main__":
    main()
