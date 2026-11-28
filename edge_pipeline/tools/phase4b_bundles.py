#!/usr/bin/env python3
"""Phase 4b: working_default bundles for the 38 (the Phase 4 writer; DECISIONS.md 2026-11-27).

    edge_pipeline/run.sh tools/phase4b_bundles.py [--workers 8]

Per image: tools/phase4_bundles._one (pipeline.run -> writer.bundle_from_run -> Bundle.write), into
outputs/bundles/working_default/ next to the 42, read back by the standalone bundle_reader with expect_env_hash =
SHA-256 of env.lock. No attribution arms (not needed for the 38's baseline). A second, independent process pool writes
every bundle again to outputs/phase4b/bundles_run2/; content hashes must be identical. Writes outputs/phase4b/bundles.json.
"""

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase4_bundles as P4  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402

RUN2 = SRC.OUT / "phase4b" / "bundles_run2"
OUT = SRC.OUT / "phase4b"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs = SRC.jobs_38()
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        r1 = list(ex.map(P4._one, [(s, t, str(P4.BUNDLES), False) for s, t in jobs]))
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        r2 = list(ex.map(P4._one, [(s, t, str(RUN2), False) for s, t in jobs]))
    det = dict(content_hash=sum(x["content_hash"] == y["content_hash"] for x, y in zip(r1, r2)),
               npz_sha256=sum(x["npz_sha256"] == y["npz_sha256"] for x, y in zip(r1, r2)),
               json_sha256=sum(x["json_sha256"] == y["json_sha256"] for x, y in zip(r1, r2)), n=len(jobs))
    S = dict(n=len(r1), reader_ok=sum(x["reader_ok"] for x in r1), full_reader_ok=sum(x["full_reader_ok"] for x in r1),
             env_hash_is_lock=sum(x["env_hash_is_lock"] for x in r1), installed_matches_lock=sum(x["installed_matches_lock"] for x in r1),
             config_hashes=sorted({x["config_hash"] for x in r1}), env_hashes=sorted({x["env_hash"] for x in r1}), determinism=det)
    S["pass"] = S["reader_ok"] == S["full_reader_ok"] == S["env_hash_is_lock"] == det["content_hash"] == len(r1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bundles.json").write_text(json.dumps(dict(summary=S, per_image=r1, run2=r2), indent=1))
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
