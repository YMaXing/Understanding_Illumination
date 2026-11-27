#!/usr/bin/env python3
"""Phase 4: working_default bundles on the 42, attribution arms, read-back and determinism (DECISIONS.md 2026-11-27).

    edge_pipeline/run.sh tools/phase4_bundles.py [--workers 8]

Per image: pipeline.run -> writer.bundle_from_run -> Bundle.write to outputs/bundles/working_default/; the attribution
arms (writer.arms over the H35-SB tags release, piece_drop) to outputs/phase4/variants/<stem>.npz.
Checks: every bundle read back with the standalone bundle_reader (expect_env_hash = SHA-256 of env.lock) gives the
writer's content hash; edge_pipeline.bundle.read agrees; the all-deltas arm equals the bundle's w.
Determinism: a second, independent process pool writes every bundle again to outputs/phase4/bundles_run2/; the content
hashes must be identical (file SHA-256s are reported; the npz zip entries carry write times). Writes outputs/phase4/bundles.json.
The 4 network-test images are never read (sources.jobs_42).
"""

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import array_sha256, file_sha256  # noqa: E402

WD = SRC.ROOT / "configs" / "working_default.yaml"
BUNDLES = SRC.OUT / "bundles" / "working_default"
RUN2 = SRC.OUT / "phase4" / "bundles_run2"
VARIANTS = SRC.OUT / "phase4" / "variants"
OUT = SRC.OUT / "phase4"
TAGS = ["h35sb:release", "h35sb:piece_drop"]
CREATED = "2026-11-27T00:00:00"        # fixed, so the json files are byte-identical across runs (created is not hashed)


def arm_key(name):
    return name.replace(":", ".")


def _one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import writer as WR
    from edge_pipeline import bundle as BU
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline.provenance import LOCK
    setname, stem, out_dir, with_arms = job
    cfg = CF.load(WD)
    run = PL.run(cfg, setname, stem)
    b = WR.bundle_from_run(run, cfg, created=CREATED)
    b.write(out_dir)
    ch = b.content_hash()
    lock = file_sha256(LOCK)
    r = BR.read_bundle(out_dir, stem, expect_env_hash=lock)
    full = BU.read(out_dir, stem)
    res = dict(set=setname, stem=stem, content_hash=ch, reader_hash=r["content_hash"], reader_ok=r["content_hash"] == ch,
               full_reader_ok=full.content_hash() == ch, env_hash=b.provenance["env"]["env_hash"], env_hash_is_lock=b.provenance["env"]["env_hash"] == lock,
               installed_matches_lock=b.provenance["env"]["installed_matches_lock"],
               npz_sha256=file_sha256(Path(out_dir) / f"{stem}.npz"), json_sha256=file_sha256(Path(out_dir) / f"{stem}.json"),
               w_sha256=array_sha256(b.w), config_hash=b.provenance["config_hash"],
               deltas={d.tag: int(len(d.idx)) for d in b.deltas}, masks=b.mask_status)
    if with_arms:
        A = WR.arms(run, cfg, TAGS)
        VARIANTS.mkdir(parents=True, exist_ok=True)
        arrays = {f"{arm_key(k)}/{f}": v[f] for k, v in A.items() for f in ("w", "w_illum_term")}
        np.savez_compressed(VARIANTS / f"{stem}.npz", **arrays)
        res["arms"] = {k: dict(w=array_sha256(v["w"]), w_illum_term=array_sha256(v["w_illum_term"])) for k, v in A.items()}
        res["arm_all_eq_bundle"] = bool(np.array_equal(A["all"]["w"], b.w))
        res["variants_sha256"] = file_sha256(VARIANTS / f"{stem}.npz")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs = SRC.jobs_42()
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        r1 = list(ex.map(_one, [(s, t, str(BUNDLES), True) for s, t in jobs]))
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:          # second, independent run
        r2 = list(ex.map(_one, [(s, t, str(RUN2), False) for s, t in jobs]))
    det = dict(content_hash=sum(x["content_hash"] == y["content_hash"] for x, y in zip(r1, r2)),
               npz_sha256=sum(x["npz_sha256"] == y["npz_sha256"] for x, y in zip(r1, r2)),
               json_sha256=sum(x["json_sha256"] == y["json_sha256"] for x, y in zip(r1, r2)), n=len(jobs))
    S = dict(n=len(r1), reader_ok=sum(x["reader_ok"] for x in r1), full_reader_ok=sum(x["full_reader_ok"] for x in r1),
             env_hash_is_lock=sum(x["env_hash_is_lock"] for x in r1), installed_matches_lock=sum(x["installed_matches_lock"] for x in r1),
             arm_all_eq_bundle=sum(x["arm_all_eq_bundle"] for x in r1), config_hashes=sorted({x["config_hash"] for x in r1}),
             env_hashes=sorted({x["env_hash"] for x in r1}), determinism=det)
    S["pass"] = (S["reader_ok"] == S["full_reader_ok"] == S["env_hash_is_lock"] == S["arm_all_eq_bundle"] == len(r1)
                 and det["content_hash"] == len(r1))     # npz files carry zip timestamps; content hashes are the criterion
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bundles.json").write_text(json.dumps(dict(summary=S, per_image=r1, run2=r2), indent=1))
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
