"""Loss-input bundle: the only thing the training repo reads.

Per image, two files in <bundle_dir>/:
  <stem>.npz   arrays (no pickle)
    w                float32 (H, W)  the smoothness weight, in [w_min, 1]; 1 = full smoothness, w_min = relaxed.
                                     Multiply neighbour differences by it, never divide.
    w_illum_term     float32 (H, W)  T_illum(R_i)  (diagnostic; the evaluation harness reads it)
    w_geom_term      float32 (H, W)  T_geom(R_g)   (diagnostic)
    group_ids        int32 (H, W)    only when a region source exists; absent when null (working_default)
    mask/<name>      bool (H, W)     emitted policy masks
    graph/*          the final edge graph (graph.EdgeGraph.to_arrays)
    delta/<i>/idx|old|new            every applied resolver delta, in application order
  <stem>.json  metadata
    bundle_schema, schema_versions, stem, shape
    groups           {"source": null, "status": "n/a: no region source"} or {"source": ..., "status": "emitted"}
    masks            {name: "emitted" | "disabled" | "n/a: no source"}
    deltas           [{module, version, label, field, n}]  headers for delta/<i>
    resolver_log     [{module, contour_id, n_changed, info}]  per-contour logs
    provenance       {config_name, config_hash, config (the hashed payload), components {name: version},
                      inputs {name: SHA-256}, env {env_hash = SHA-256 of edge_pipeline/env.lock, versions, ...},
                      graph_hash}
    content_hash     SHA-256 over every array hash and every field above except `created`
    created          ISO time (informational; not hashed, so identical runs give identical content hashes)
`read` recomputes content_hash and refuses a bundle whose files disagree with it. The training repo uses
bundle_reader.py instead: a standalone file that needs only numpy and performs the same hash check.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import SCHEMA_VERSIONS
from .cache import _atomic
from .graph import ContourLog, Delta, EdgeGraph
from .hashing import array_sha256, obj_hash
from .policy import NO_REGION_SOURCE

MASK_NAMES = ("unresolved", "glossy_eval_exclusion", "thin_shadow_deferral")
MASK_STATUS = ("emitted", "disabled", "n/a: no source")


class BundleError(ValueError):
    pass


@dataclass
class Bundle:
    stem: str
    w: np.ndarray
    w_illum_term: np.ndarray
    w_geom_term: np.ndarray
    graph: EdgeGraph
    provenance: dict
    w_min: float = 0.05
    group_ids: np.ndarray | None = None
    group_source: str | None = None
    masks: dict[str, np.ndarray] = field(default_factory=dict)
    mask_status: dict[str, str] = field(default_factory=dict)
    deltas: list[Delta] = field(default_factory=list)
    resolver_log: list[ContourLog] = field(default_factory=list)
    created: str = ""

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.w.shape)

    def validate(self) -> None:
        H, W = self.shape
        for nm in ("w", "w_illum_term", "w_geom_term"):
            a = getattr(self, nm)
            if a.dtype != np.float32 or a.shape != (H, W) or not np.all(np.isfinite(a)):
                raise BundleError(f"{nm}: finite float32 {(H, W)} required")
            if a.min() < np.float32(self.w_min) or a.max() > 1:
                raise BundleError(f"{nm}: values outside [{self.w_min}, 1]")
        if tuple(self.graph.shape) != (H, W):
            raise BundleError("graph shape differs from w")
        self.graph.validate()
        if (self.group_ids is None) != (self.group_source is None):
            raise BundleError("group_ids and group_source must be both null or both set")
        if self.group_ids is not None and (self.group_ids.dtype != np.int32 or self.group_ids.shape != (H, W)):
            raise BundleError("group_ids: int32 (H, W) required")
        if set(self.mask_status) != set(MASK_NAMES) or any(v not in MASK_STATUS for v in self.mask_status.values()):
            raise BundleError(f"mask_status must give one of {MASK_STATUS} for each of {MASK_NAMES}")
        emitted = {k for k, v in self.mask_status.items() if v == "emitted"}
        if set(self.masks) != emitted:
            raise BundleError("masks present must be exactly the ones with status 'emitted'")
        for k, m in self.masks.items():
            if m.dtype != bool or m.shape != (H, W):
                raise BundleError(f"mask {k}: bool (H, W) required")
        for key in ("config_name", "config_hash", "config", "components", "inputs", "env"):
            if key not in self.provenance:
                raise BundleError(f"provenance.{key} missing")
        if not isinstance(self.provenance["env"], dict) or not self.provenance["env"].get("env_hash"):
            raise BundleError("provenance.env.env_hash missing")

    # ---- files
    def arrays(self) -> dict[str, np.ndarray]:
        a = {"w": self.w, "w_illum_term": self.w_illum_term, "w_geom_term": self.w_geom_term}
        if self.group_ids is not None:
            a["group_ids"] = self.group_ids
        for k in sorted(self.masks):
            a[f"mask/{k}"] = self.masks[k]
        a |= self.graph.to_arrays()
        for i, d in enumerate(self.deltas):
            a |= d.to_arrays(f"delta/{i}/")
        return a

    def meta(self) -> dict:
        groups = ({"source": None, "status": NO_REGION_SOURCE} if self.group_source is None
                  else {"source": self.group_source, "status": "emitted"})
        return dict(bundle_schema=SCHEMA_VERSIONS["bundle"], schema_versions=dict(SCHEMA_VERSIONS), stem=self.stem,
                    shape=list(self.shape), w_min=self.w_min, groups=groups, masks=dict(sorted(self.mask_status.items())),
                    deltas=[dict(module=d.module, version=d.version, label=d.label, field=d.field, n=int(len(d.idx)))
                            for d in self.deltas],
                    resolver_log=[dict(module=l.module, source=l.source, contour_id=int(l.contour_id), n_changed=int(l.n_changed),
                                       info=l.info)
                                  for l in self.resolver_log],
                    provenance=self.provenance | {"graph_hash": self.graph.content_hash()})

    def content_hash(self) -> str:
        return _content_hash(self.arrays(), self.meta())

    def write(self, out_dir: str | Path) -> Path:
        self.validate()
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        arrays, meta = self.arrays(), self.meta()
        meta["content_hash"] = _content_hash(arrays, meta)
        meta["created"] = self.created or dt.datetime.now().isoformat(timespec="seconds")
        _atomic(out / f"{self.stem}.npz", lambda f: np.savez_compressed(f, **arrays))
        _atomic(out / f"{self.stem}.json", lambda f: f.write(json.dumps(meta, indent=1, sort_keys=True).encode()))
        return out / f"{self.stem}.npz"


def _content_hash(arrays: dict, meta: dict) -> str:
    return obj_hash(dict(arrays={k: array_sha256(v) for k, v in sorted(arrays.items())},
                         meta={k: v for k, v in meta.items() if k not in ("content_hash", "created")}))


def read(bundle_dir: str | Path, stem: str) -> Bundle:
    d = Path(bundle_dir)
    meta = json.loads((d / f"{stem}.json").read_text())
    with np.load(d / f"{stem}.npz", allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    want = meta.get("content_hash")
    got = _content_hash(a, meta)
    if want != got:
        raise BundleError(f"{stem}: content hash mismatch (files {got[:12]}, recorded {str(want)[:12]})")
    graph = EdgeGraph.from_arrays(a)
    deltas = [Delta(h["module"], h["version"], h["label"], a[f"delta/{i}/idx"], a[f"delta/{i}/old"], a[f"delta/{i}/new"], h["field"])
              for i, h in enumerate(meta["deltas"])]
    logs = [ContourLog(l["module"], l["source"], l["contour_id"], l["n_changed"], l["info"]) for l in meta["resolver_log"]]
    prov = {k: v for k, v in meta["provenance"].items() if k != "graph_hash"}
    b = Bundle(stem, a["w"], a["w_illum_term"], a["w_geom_term"], graph, prov, meta["w_min"],
               a.get("group_ids"), meta["groups"]["source"], {k[5:]: v for k, v in a.items() if k.startswith("mask/")},
               dict(meta["masks"]), deltas, logs, meta.get("created", ""))
    b.validate()
    return b
