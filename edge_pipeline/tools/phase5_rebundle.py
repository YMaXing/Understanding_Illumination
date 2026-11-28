#!/usr/bin/env python3
"""Phase 5 housekeeping (Phase 4c review): rewrite the bundles of working_default_regions_v1 and illum_only_regions_v1
with the edges-env lock record in the region provenance, and check that nothing else changed.

    edge_pipeline/run.sh tools/phase5_rebundle.py [--workers 8]

The Phase 4c bundles are kept, byte for byte, as their second run in outputs/phase4c/bundles_run2/<config>/ (identical
content hashes to the first run: outputs/phase4c/bundles.json). This tool first checks that, then rewrites
outputs/bundles/<config>/ (tools/phase4c_bundles._one, the same writer path) and a second, independent run into
outputs/phase5/bundles_run2/<config>/.
Checks per bundle: every npz array (w, both terms, group_ids, masks, graph, deltas, region slot) is byte-identical
(dtype, shape, bytes) to the Phase 4c bundle; every meta field except provenance and content_hash is equal, and the
region meta differs only by its new provenance key; provenance differs only by env_s1; the bundle reads back through
bundle_reader with the edge_pipeline env hash, and its env_s1 / region provenance env hash equal edges/uv.lock's.
Writes outputs/phase5/rebundle.json.
"""

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase4c_bundles as P4C  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

OLD = SRC.OUT / "phase4c" / "bundles_run2"
OUT = SRC.OUT / "phase5"


def load(d, stem):
    meta = json.loads((Path(d) / f"{stem}.json").read_text())
    with np.load(Path(d) / f"{stem}.npz", allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    return meta, a


def compare(job):
    name, stem = job
    om, oa = load(OLD / name, stem)
    nm, na = load(SRC.OUT / "bundles" / name, stem)
    arr_equal = set(oa) == set(na) and all(oa[k].dtype == na[k].dtype and oa[k].shape == na[k].shape and oa[k].tobytes() == na[k].tobytes()
                                           for k in oa)
    key_sets = set(om) == set(nm)
    other_meta = all(om[k] == nm[k] for k in om if k not in ("provenance", "content_hash", "region", "created"))
    reg_ok = {k: v for k, v in om["region"].items()} == {k: v for k, v in nm["region"].items() if k != "provenance"}
    prov_ok = {k: v for k, v in om["provenance"].items()} == {k: v for k, v in nm["provenance"].items() if k != "env_s1"}
    lock = file_sha256(SRC.CODEBASE / "edges" / "uv.lock")
    env_s1 = nm["provenance"].get("env_s1", {}).get("env_hash") == lock == nm["region"]["provenance"]["env"]["env_hash"]
    both_envs = bool(nm["provenance"]["env"]["env_hash"]) and env_s1
    return dict(config=name, stem=stem, arrays_identical=bool(arr_equal), n_arrays=len(na), meta_keys_equal=key_sets,
                other_meta_equal=bool(other_meta), region_meta_equal_but_provenance=bool(reg_ok), provenance_equal_but_env_s1=bool(prov_ok),
                env_s1_is_edges_lock=bool(env_s1), both_env_hashes=both_envs, old_content_hash=om["content_hash"],
                new_content_hash=nm["content_hash"], npz_sha256=file_sha256(SRC.OUT / "bundles" / name / f"{stem}.npz"),
                json_sha256=file_sha256(SRC.OUT / "bundles" / name / f"{stem}.json"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    P = json.loads((SRC.OUT / "phase4c" / "bundles.json").read_text())
    old1 = {(r["config"], r["stem"]): r["content_hash"] for r in P["per_image"]}
    old2 = {(r["config"], r["stem"]): r["content_hash"] for r in P["run2"]}
    if old1 != old2:
        raise SystemExit("the Phase 4c run-2 copies are not identical to the Phase 4c bundles")
    jobs80 = SRC.jobs_42() + SRC.jobs_38()
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        r1 = list(ex.map(P4C._one, [(n, s, t, str(SRC.OUT / "bundles" / n)) for n in P4C.CONFIGS for s, t in jobs80]))
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        r2 = list(ex.map(P4C._one, [(n, s, t, str(OUT / "bundles_run2" / n)) for n in P4C.CONFIGS for s, t in jobs80]))
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        cmp_ = list(ex.map(compare, [(n, t) for n in P4C.CONFIGS for _, t in jobs80]))
    h2 = {(r["config"], r["stem"]): r["content_hash"] for r in r2}
    S = {}
    for n in P4C.CONFIGS:
        x = [r for r in r1 if r["config"] == n]
        c = [r for r in cmp_ if r["config"] == n]
        S[n] = dict(n=len(x), reader_ok=sum(r["reader_ok"] for r in x), env_hash_is_lock=sum(r["env_hash_is_lock"] for r in x),
                    determinism=sum(r["content_hash"] == h2[(n, r["stem"])] for r in x),
                    **{k: sum(r[k] for r in c) for k in ("arrays_identical", "meta_keys_equal", "other_meta_equal",
                                                         "region_meta_equal_but_provenance", "provenance_equal_but_env_s1",
                                                         "env_s1_is_edges_lock", "both_env_hashes")},
                    content_hash_changed=sum(r["old_content_hash"] != r["new_content_hash"] for r in c))
    S["edges_lock_sha256"] = file_sha256(SRC.CODEBASE / "edges" / "uv.lock")
    S["pass"] = all(S[n][k] == 80 for n in P4C.CONFIGS for k in ("reader_ok", "env_hash_is_lock", "determinism", "arrays_identical",
                                                               "meta_keys_equal", "other_meta_equal", "region_meta_equal_but_provenance",
                                                               "provenance_equal_but_env_s1", "env_s1_is_edges_lock", "both_env_hashes"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rebundle.json").write_text(json.dumps(dict(summary=S, compare=cmp_, run1=r1, run2=r2), indent=1))
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
