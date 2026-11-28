"""Standalone edge_pipeline bundle reader for the training repo (ruling 6, DECISIONS.md 2026-11-27).

Needs only numpy and the Python standard library. It imports nothing from edge_pipeline, so the file can be copied as
is. It verifies the bundle's content hash exactly as the writer computes it (edge_pipeline/bundle.py) and refuses a
bundle whose arrays or metadata disagree with it.

    from bundle_reader import read_bundle
    b = read_bundle("bundles/working_default", "taiwei_cui_070")
    w = b["w"]                 # float32 (H, W) in [w_min, 1]: multiply neighbour differences by it, never divide
    b["group_ids"]             # None when meta["groups"]["status"] == "n/a: no region source"
    b["masks"]                 # {name: bool (H, W)} for emitted masks
    b["region"]                # None, or the region slot: s1_units, s2, rag, merge_log, mask/<band|small|sky|saturated>, meta
    b["isd"]                   # schema 0.4: float32 (H, W, 3) unit ISD n (positive sum) for log L = a n; None in 0.3
    b["meta"]["provenance"]    # config hash, component versions, input SHA-256s, env hash
    read_bundle(d, stem, expect_env_hash="...")   # also refuse a bundle written under another env.lock

Hash definition (must stay identical to bundle._content_hash):
  array hash  = SHA-256 over dtype.str, repr(shape) and the C-order bytes
  content     = SHA-256 of canonical JSON {"arrays": {name: array hash}, "meta": meta without content_hash / created}
  canonical   = json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

READS_BUNDLE_SCHEMA = ("0.3", "0.4")      # 0.4 adds the isd field


class BundleHashError(ValueError):
    pass


def _array_sha256(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(a.dtype.str.encode())
    h.update(repr(tuple(a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def content_hash(arrays: dict, meta: dict) -> str:
    payload = {"arrays": {k: _array_sha256(v) for k, v in sorted(arrays.items())},
               "meta": {k: v for k, v in meta.items() if k not in ("content_hash", "created")}}
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def read_bundle(bundle_dir, stem: str, expect_env_hash: str | None = None) -> dict:
    """expect_env_hash: if given, refuse a bundle whose provenance.env.env_hash differs (e.g. the SHA-256 of the
    edge_pipeline env.lock the training repo was told to expect)."""
    d = Path(bundle_dir)
    meta = json.loads((d / f"{stem}.json").read_text())
    if meta.get("bundle_schema") not in READS_BUNDLE_SCHEMA:
        raise BundleHashError(f"{stem}: bundle schema {meta.get('bundle_schema')}, this reader reads {READS_BUNDLE_SCHEMA}")
    with np.load(d / f"{stem}.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    got = content_hash(arrays, meta)
    if got != meta.get("content_hash"):
        raise BundleHashError(f"{stem}: content hash mismatch (files {got[:12]}, recorded {str(meta.get('content_hash'))[:12]})")
    if expect_env_hash is not None and meta["provenance"].get("env", {}).get("env_hash") != expect_env_hash:
        raise BundleHashError(f"{stem}: env_hash {str(meta['provenance'].get('env', {}).get('env_hash'))[:12]} differs from the "
                              f"expected {expect_env_hash[:12]}")
    w = arrays["w"]
    if w.dtype != np.float32 or w.ndim != 2 or not np.all(np.isfinite(w)) or w.min() < np.float32(meta["w_min"]) or w.max() > 1:
        raise BundleHashError(f"{stem}: w must be finite float32 (H, W) in [w_min, 1]")
    return {"stem": stem, "w": w, "w_illum_term": arrays["w_illum_term"], "w_geom_term": arrays["w_geom_term"], "isd": arrays.get("isd"),
            "group_ids": arrays.get("group_ids"), "masks": {k[5:]: v for k, v in arrays.items() if k.startswith("mask/")},
            "graph": {k[6:]: v for k, v in arrays.items() if k.startswith("graph/")}, "meta": meta,
            "region": None if "region" not in meta else {"meta": meta["region"],
                                                       **{k[7:]: v for k, v in arrays.items() if k.startswith("region/")}},
            "content_hash": got}
