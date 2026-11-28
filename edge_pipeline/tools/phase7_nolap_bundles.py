#!/usr/bin/env python3
"""Phase 7, ruling 1: schema-0.4 bundles of working_default_nolap_regions_v1 for the 80, and their checks.

    edge_pipeline/run.sh tools/phase7_nolap_bundles.py [--workers 8]

Per image: pipeline.run(working_default_nolap_regions_v1) -> writer.bundle_from_run -> outputs/bundles/<config>/, read back
by bundle_reader (expect_env_hash = env.lock). A second, independent run goes to outputs/phase7/bundles_run2/<config>/.
Against the working_default_regions_v1 bundle of the same image: every array except w and w_geom_term byte-identical
(isd, group_ids, policy masks, graph, deltas, region slot); w_geom_term = clip(w_nolap, 0.05, 1); w =
clip(min(w_illum_term, w_geom_term), 0.05, 1); region content hash equal. Writes outputs/phase7/nolap_bundles.json.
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
from edge_pipeline.hashing import file_sha256  # noqa: E402

NAME = "working_default_nolap_regions_v1"
REF = "working_default_regions_v1"
OUT = SRC.OUT / "phase7"
CREATED = "2026-11-27T00:00:00"


def _one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import writer as WR
    from edge_pipeline.provenance import LOCK
    setname, stem, out_dir, check = job
    cfg = CF.load(SRC.ROOT / "configs" / f"{NAME}.yaml")
    run = PL.run(cfg, setname, stem)
    b = WR.bundle_from_run(run, cfg, created=CREATED)
    b.write(out_dir)
    lock = file_sha256(LOCK)
    r = BR.read_bundle(out_dir, stem, expect_env_hash=lock)
    res = dict(stem=stem, content_hash=b.content_hash(), reader_ok=r["content_hash"] == b.content_hash(),
               config_hash=b.provenance["config_hash"], bundle_schema=r["meta"]["bundle_schema"])
    if check:
        with np.load(Path(out_dir) / f"{stem}.npz") as z:
            na = {k: z[k] for k in z.files}
        with np.load(SRC.OUT / "bundles" / REF / f"{stem}.npz") as z:
            oa = {k: z[k] for k in z.files}
        same = set(na) == set(oa) and all(na[k].dtype == oa[k].dtype and na[k].shape == oa[k].shape and na[k].tobytes() == oa[k].tobytes()
                                          for k in oa if k not in ("w", "w_geom_term"))
        with np.load(SRC.OUT / "geom_nolap" / f"{stem}.npz") as z:
            wl = z["w"].astype(np.float32)
        tg = np.clip(wl, 0.05, 1).astype(np.float32)
        om = json.loads((SRC.OUT / "bundles" / REF / f"{stem}.json").read_text())
        res |= dict(other_arrays_identical=bool(same), w_geom_term_is_nolap=bool(np.array_equal(na["w_geom_term"], tg)),
                    w_is_min=bool(np.array_equal(na["w"], np.clip(np.minimum(na["w_illum_term"], tg), 0.05, 1).astype(np.float32))),
                    region_hash_equal=r["meta"]["region"]["content_hash"] == om["region"]["content_hash"],
                    w_differs_from_ref=bool(not np.array_equal(na["w"], oa["w"])),
                    frac_w_lt_05=float((na["w"] < 0.5).mean()), frac_w_lt_05_ref=float((oa["w"] < 0.5).mean()))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs80 = SRC.jobs_42() + SRC.jobs_38()
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        r1 = list(ex.map(_one, [(s, t, str(SRC.OUT / "bundles" / NAME), True) for s, t in jobs80]))
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        r2 = list(ex.map(_one, [(s, t, str(OUT / "bundles_run2" / NAME), False) for s, t in jobs80]))
    h2 = {r["stem"]: r["content_hash"] for r in r2}
    keys = ("reader_ok", "other_arrays_identical", "w_geom_term_is_nolap", "w_is_min", "region_hash_equal")
    S = dict(n=len(r1), **{k: sum(r[k] for r in r1) for k in keys}, determinism=sum(r["content_hash"] == h2[r["stem"]] for r in r1),
             w_differs_from_ref=sum(r["w_differs_from_ref"] for r in r1), config_hashes=sorted({r["config_hash"] for r in r1}),
             bundle_schema=sorted({r["bundle_schema"] for r in r1}),
             mean_frac_w_lt_05=float(np.mean([r["frac_w_lt_05"] for r in r1])), mean_frac_w_lt_05_ref=float(np.mean([r["frac_w_lt_05_ref"] for r in r1])))
    S["pass"] = all(S[k] == 80 for k in keys) and S["determinism"] == 80
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "nolap_bundles.json").write_text(json.dumps(dict(summary=S, per_image=r1, run2=r2), indent=1))
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
