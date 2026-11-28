#!/usr/bin/env python3
"""Phase 6 Part A: bundle schema 0.4 (ISD field) for every region config, and its gate (DECISIONS.md 2026-11-27).

    edge_pipeline/run.sh tools/phase6_isd_rebundle.py [--configs working_default_regions_v1 illum_only_regions_v1] [--workers 8]

Reference: the Phase 5 bundles, kept byte for byte as their second run in outputs/phase5/bundles_run2/<config>/ (identical
content hashes to the Phase 5 first run: outputs/phase5/rebundle.json; checked first). working_default (no regions) is not
rewritten: it stays the schema-0.3 parity artefact.
Per bundle (rewritten in outputs/bundles/<config>/ with tools/phase4c_bundles._one; a second independent run in
outputs/phase6/bundles_run2/<config>/):
  arrays      every Phase 5 array byte-identical (dtype, shape, bytes); the only new array is isd
  meta        equal except bundle_schema, schema_versions.bundle, provenance.components["schema.bundle"], content_hash and
              the new isd key; region meta equal
  isd         equals the detector's own input after orientation, recomputed independently: the stored ISD tiff read with
              cv2 IMREAD_UNCHANGED, material_edges.boundary_strength's normalisation lines, then the sign of
              common.unit; unit norm (|‖n‖ − 1| ≤ 1e-6) and positive component sum at every pixel; the tiff is the one
              export_fields' run_image gate consumed (SHA-256 equal)
  reader      bundle_reader (numpy only) reads it with expect_env_hash = env.lock; second run identical content hashes
Writes outputs/phase6/isd_rebundle.json.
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

OLD = SRC.OUT / "phase5" / "bundles_run2"
OUT = SRC.OUT / "phase6"
ALLOWED_META = {"bundle_schema", "schema_versions", "provenance", "content_hash", "isd", "created"}


def load(d, stem):
    meta = json.loads((Path(d) / f"{stem}.json").read_text())
    with np.load(Path(d) / f"{stem}.npz", allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    return meta, a


def compare(job):
    import cv2
    cv2.setNumThreads(1)
    SRC.ie_path()
    import common as C
    from edge_pipeline import adapters as AD
    name, setname, stem = job
    om, oa = load(OLD / name, stem)
    nm, na = load(SRC.OUT / "bundles" / name, stem)
    arrays_ok = set(na) - set(oa) == {"isd"} and set(oa) <= set(na) and all(
        oa[k].dtype == na[k].dtype and oa[k].shape == na[k].shape and oa[k].tobytes() == na[k].tobytes() for k in oa)
    meta_ok = set(nm) - set(om) == {"isd"} and all(om[k] == nm[k] for k in om if k not in ALLOWED_META)
    sv = {k: v for k, v in nm["schema_versions"].items() if k != "bundle"} == {k: v for k, v in om["schema_versions"].items() if k != "bundle"}
    pc_o = dict(om["provenance"])
    pc_n = dict(nm["provenance"])
    comp_o, comp_n = pc_o.pop("components"), pc_n.pop("components")
    prov_ok = pc_o == pc_n and {k: v for k, v in comp_o.items() if k != "schema.bundle"} == {k: v for k, v in comp_n.items() if k != "schema.bundle"}
    # independent ISD reconstruction (the detector's lines + common.unit's sign)
    isd_path = Path(AD.image_inputs(setname, stem)["isd"])
    raw = cv2.imread(str(isd_path), cv2.IMREAD_UNCHANGED)
    u = raw.astype(np.float64)
    u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)          # material_edges.boundary_strength
    u32 = u.astype(np.float32)
    sign = np.where((C.unit(raw.astype(np.float64)) * u).sum(-1) < 0, -1.0, 1.0).astype(np.float32)
    ref = (u32 * sign[..., None]).astype(np.float32)
    n = na["isd"]
    norm = np.linalg.norm(n.astype(np.float64), axis=-1)
    ssum = n.astype(np.float64).sum(-1)
    exp_info = json.loads((SRC.export_dir(setname) / f"{stem}.json").read_text())
    return dict(config=name, stem=stem, arrays_identical_plus_isd=bool(arrays_ok), meta_ok=bool(meta_ok and sv), prov_ok=bool(prov_ok),
                region_meta_equal=om.get("region") == nm.get("region"), bundle_schema=nm["bundle_schema"],
                isd_eq_detector_input=bool(n.dtype == np.float32 and np.array_equal(n, ref)),
                isd_unit=bool(np.abs(norm - 1).max() <= 1e-6), isd_norm_max_dev=float(np.abs(norm - 1).max()),
                isd_positive_sum=bool((ssum > 0).all()), isd_min_sum=float(ssum.min()), isd_flipped_px=int((sign < 0).sum()),
                isd_file_is_detector_input=file_sha256(isd_path) == exp_info["inputs"]["isd"] == nm["provenance"]["inputs"]["isd"],
                old_content_hash=om["content_hash"], new_content_hash=nm["content_hash"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=list(P4C.CONFIGS))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    R5 = json.loads((SRC.OUT / "phase5" / "rebundle.json").read_text())
    h1 = {(r["config"], r["stem"]): r["content_hash"] for r in R5["run1"]}
    h2 = {(r["config"], r["stem"]): r["content_hash"] for r in R5["run2"]}
    if h1 != h2:
        raise SystemExit("the Phase 5 run-2 copies are not identical to the Phase 5 bundles")
    jobs80 = SRC.jobs_42() + SRC.jobs_38()
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        r1 = list(ex.map(P4C._one, [(n, s, t, str(SRC.OUT / "bundles" / n)) for n in a.configs for s, t in jobs80]))
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        r2 = list(ex.map(P4C._one, [(n, s, t, str(OUT / "bundles_run2" / n)) for n in a.configs for s, t in jobs80]))
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        cmp_ = list(ex.map(compare, [(n, s, t) for n in a.configs for s, t in jobs80]))
    d2 = {(r["config"], r["stem"]): r["content_hash"] for r in r2}
    S = {}
    keys = ("arrays_identical_plus_isd", "meta_ok", "prov_ok", "region_meta_equal", "isd_eq_detector_input", "isd_unit",
            "isd_positive_sum", "isd_file_is_detector_input")
    for n in a.configs:
        x = [r for r in r1 if r["config"] == n]
        c = [r for r in cmp_ if r["config"] == n]
        S[n] = dict(n=len(x), reader_ok=sum(r["reader_ok"] for r in x), env_hash_is_lock=sum(r["env_hash_is_lock"] for r in x),
                    determinism=sum(r["content_hash"] == d2[(n, r["stem"])] for r in x), **{k: sum(r[k] for r in c) for k in keys},
                    bundle_schema=sorted({r["bundle_schema"] for r in c}), isd_norm_max_dev=max(r["isd_norm_max_dev"] for r in c),
                    isd_min_sum=min(r["isd_min_sum"] for r in c), isd_flipped_px=sum(r["isd_flipped_px"] for r in c),
                    content_hash_changed=sum(r["old_content_hash"] != r["new_content_hash"] for r in c))
    S["pass"] = all(S[n][k] == 80 for n in a.configs for k in ("reader_ok", "env_hash_is_lock", "determinism") + keys)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "isd_rebundle.json").write_text(json.dumps(dict(summary=S, compare=cmp_, run1=r1, run2=r2), indent=1))
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
