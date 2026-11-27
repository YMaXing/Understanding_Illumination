"""Multi-label edge graph over detector pixels (schema 0.3).

Nodes (ruling 1, DECISIONS.md 2026-11-27) = raw step pixels ∪ H29 material pixels (reflection later), unique and in
row-major order. src_step / src_mat record which detector contributed each node. Each node carries four scores in
[0, 1]: p_illum, p_mat, p_geom, p_refl; a label without evidence at a node is 0. The graph is multi-label: there is NO
set difference inside it. "Relax iff step evidence and no material within r_sub" is a policy rule (policy.py).

Contours are kept per source detector, never per union component (union components would merge crossing contours and
break the legacy length rule):
  step_contour_id[i]  8-connected component of the raw step mask containing node i (-1 if i is not a step node),
                      numbered 0..Ks-1 by first pixel in row-major order; step_contour_len[k] = its pixel count
  mat_contour_id[i]   the same for the H29 material mask
Provenance: prov[label][i] indexes prov_table, the module@version:tag that last set node i's value (0 = "init", the
adapter). adjudicated[label][i] indexes prov_table too: the last resolver that examined node i for that label, changed
or not (0 = none). Ruling 4 (2026-11-27): "examined, no change" counts as adjudication. Ruling 3 (2026-11-27, Phase 2
review): a resolver adjudicates a node only for the labels in its may_modify.

Resolvers never edit a graph in place: they return Deltas plus the nodes they examined, which apply_deltas checks
against the resolver's declared contract (may_modify labels and directions) and applies to a copy.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
from scipy import ndimage as ndi

from . import SCHEMA_VERSIONS
from .hashing import array_sha256, obj_hash

LABELS = ("p_illum", "p_mat", "p_geom", "p_refl")
SOURCES = ("step", "mat")
DIRECTIONS = ("down", "up", "both")
ST8 = np.ones((3, 3), bool)


class ContractError(ValueError):
    """A delta or a graph violates the schema or the resolver's declared contract."""


def contour_labels(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(label image int32 with -1 off-mask, length per contour int32): 8-connected components of mask, numbered
    0..K-1 by each component's first pixel in row-major order."""
    lab, n = ndi.label(mask, structure=ST8)
    out = np.full(mask.shape, -1, np.int32)
    if not n:
        return out, np.zeros(0, np.int32)
    flat = lab.ravel()
    nz = np.flatnonzero(flat)
    u, first = np.unique(flat[nz], return_index=True)
    order = np.zeros(n + 1, np.int64)
    order[u] = np.argsort(np.argsort(first))
    out.ravel()[nz] = order[flat[nz]]
    return out, np.bincount(out.ravel()[nz], minlength=n).astype(np.int32)


@dataclass
class EdgeGraph:
    shape: tuple[int, int]
    rr: np.ndarray                         # int32 (N,)
    cc: np.ndarray                         # int32 (N,)
    src: dict[str, np.ndarray]             # "step" / "mat" -> bool (N,)
    contour_id: dict[str, np.ndarray]      # "step" / "mat" -> int32 (N,), -1 where the node is not from that source
    contour_len: dict[str, np.ndarray]     # "step" / "mat" -> int32 (K_source,)
    labels: dict[str, np.ndarray]          # label -> float32 (N,)
    prov: dict[str, np.ndarray]            # label -> uint16 (N,)
    adjudicated: dict[str, np.ndarray]     # label -> uint16 (N,), 0 = never examined by a resolver for that label
    prov_table: list[str] = field(default_factory=lambda: ["init"])
    node_source: dict = field(default_factory=dict)    # {"step": "<sha256>", "mat": "<sha256>"} of the source masks
    schema: str = SCHEMA_VERSIONS["graph"]

    @classmethod
    def from_masks(cls, step: np.ndarray, mat: np.ndarray, node_source: Mapping | None = None,
                   init: Mapping[str, np.ndarray] | None = None) -> "EdgeGraph":
        step, mat = step.astype(bool), mat.astype(bool)
        if step.shape != mat.shape:
            raise ContractError("step and material masks differ in shape")
        rr, cc = np.nonzero(step | mat)                   # row-major union
        n = len(rr)
        src, cid, clen = {}, {}, {}
        for nm, m in (("step", step), ("mat", mat)):
            lab, ln = contour_labels(m)
            src[nm], cid[nm], clen[nm] = m[rr, cc], lab[rr, cc], ln
        labels = {k: np.zeros(n, np.float32) for k in LABELS}
        for k, v in (init or {}).items():
            if k not in LABELS:
                raise ContractError(f"unknown label {k}")
            labels[k] = np.asarray(v, np.float32).copy()
        g = cls(tuple(int(x) for x in step.shape), rr.astype(np.int32), cc.astype(np.int32), src, cid, clen, labels,
                {k: np.zeros(n, np.uint16) for k in LABELS}, {k: np.zeros(n, np.uint16) for k in LABELS}, ["init"],
                dict(node_source or {}))
        g.validate()
        return g

    @property
    def n(self) -> int:
        return int(len(self.rr))

    def node_len(self, source: str) -> np.ndarray:
        """Contour length of each node's contour in `source` (0 where the node is not from that source)."""
        cid = self.contour_id[source]
        return np.where(cid >= 0, self.contour_len[source][np.maximum(cid, 0)], 0).astype(np.int32)

    def raster(self, values: np.ndarray, fill: float = 0.0, dtype=np.float32) -> np.ndarray:
        out = np.full(self.shape, fill, dtype)
        out[self.rr, self.cc] = values
        return out

    def label_map(self, label: str) -> np.ndarray:
        return self.raster(self.labels[label])

    def mask(self, source: str | None = None) -> np.ndarray:
        return self.raster(np.ones(self.n, bool) if source is None else self.src[source], False, bool)

    def validate(self) -> None:
        n = self.n
        H, W = self.shape
        for nm, a, dt in (("rr", self.rr, np.int32), ("cc", self.cc, np.int32)):
            if a.dtype != dt or a.shape != (n,):
                raise ContractError(f"{nm}: expected {np.dtype(dt)} ({n},), got {a.dtype} {a.shape}")
        if n and (self.rr.min() < 0 or self.rr.max() >= H or self.cc.min() < 0 or self.cc.max() >= W):
            raise ContractError("node outside the image")
        key = self.rr.astype(np.int64) * W + self.cc
        if n > 1 and not np.all(np.diff(key) > 0):
            raise ContractError("nodes must be unique and in row-major order")
        if set(self.src) != set(SOURCES) or set(self.contour_id) != set(SOURCES) or set(self.contour_len) != set(SOURCES):
            raise ContractError(f"src / contour_id / contour_len need exactly {SOURCES}")
        any_src = np.zeros(n, bool)
        for s in SOURCES:
            sv, cid, ln = self.src[s], self.contour_id[s], self.contour_len[s]
            if sv.dtype != bool or sv.shape != (n,) or cid.dtype != np.int32 or cid.shape != (n,) or ln.dtype != np.int32:
                raise ContractError(f"{s}: src bool / contour_id int32 ({n},), contour_len int32 required")
            if not np.array_equal(cid >= 0, sv):
                raise ContractError(f"{s}: contour_id must be >= 0 exactly at the nodes of that source")
            if n and cid.max(initial=-1) >= len(ln):
                raise ContractError(f"{s}: contour_id out of range")
            if not np.array_equal(np.bincount(cid[sv], minlength=len(ln)), ln):
                raise ContractError(f"{s}: contour_len must equal the node count per contour")
            any_src |= sv
        if not any_src.all():
            raise ContractError("every node must come from at least one source")
        if set(self.labels) != set(LABELS) or set(self.prov) != set(LABELS):
            raise ContractError(f"labels and prov must have exactly {LABELS}")
        for k in LABELS:
            v = self.labels[k]
            if v.dtype != np.float32 or v.shape != (n,) or not np.all(np.isfinite(v)) or (n and (v.min() < 0 or v.max() > 1)):
                raise ContractError(f"{k}: float32 ({n},) in [0, 1] required")
            p = self.prov[k]
            if p.dtype != np.uint16 or p.shape != (n,) or (n and p.max() >= len(self.prov_table)):
                raise ContractError(f"prov[{k}] invalid")
        if set(self.adjudicated) != set(LABELS):
            raise ContractError(f"adjudicated must have exactly {LABELS}")
        for k, a in self.adjudicated.items():
            if a.dtype != np.uint16 or a.shape != (n,) or (n and a.max() >= len(self.prov_table)):
                raise ContractError(f"adjudicated[{k}] invalid")

    def copy(self) -> "EdgeGraph":
        return dataclasses.replace(self, labels={k: v.copy() for k, v in self.labels.items()},
                                   prov={k: v.copy() for k, v in self.prov.items()}, adjudicated={k: v.copy() for k, v in self.adjudicated.items()},
                                   prov_table=list(self.prov_table))

    # ---- serialisation (npz, no pickle)
    def to_arrays(self, prefix: str = "graph/") -> dict[str, np.ndarray]:
        a = {f"{prefix}rr": self.rr, f"{prefix}cc": self.cc}
        for s in SOURCES:
            a[f"{prefix}src_{s}"] = self.src[s]
            a[f"{prefix}{s}_contour_id"] = self.contour_id[s]
            a[f"{prefix}{s}_contour_len"] = self.contour_len[s]
        for k in LABELS:
            a[f"{prefix}{k}"] = self.labels[k]
            a[f"{prefix}prov_{k}"] = self.prov[k]
            a[f"{prefix}adjudicated_{k}"] = self.adjudicated[k]
        a[f"{prefix}meta"] = np.array(json.dumps(dict(schema=self.schema, shape=list(self.shape), prov_table=self.prov_table,
                                                      node_source=self.node_source), sort_keys=True))
        return a

    @classmethod
    def from_arrays(cls, z: Mapping[str, np.ndarray], prefix: str = "graph/") -> "EdgeGraph":
        meta = json.loads(str(z[f"{prefix}meta"]))
        if meta["schema"] != SCHEMA_VERSIONS["graph"]:
            raise ContractError(f"graph schema {meta['schema']}, this code reads {SCHEMA_VERSIONS['graph']}")
        g = cls(tuple(meta["shape"]), z[f"{prefix}rr"], z[f"{prefix}cc"],
                {s: z[f"{prefix}src_{s}"] for s in SOURCES}, {s: z[f"{prefix}{s}_contour_id"] for s in SOURCES},
                {s: z[f"{prefix}{s}_contour_len"] for s in SOURCES}, {k: z[f"{prefix}{k}"] for k in LABELS},
                {k: z[f"{prefix}prov_{k}"] for k in LABELS}, {k: z[f"{prefix}adjudicated_{k}"] for k in LABELS}, meta["prov_table"],
                meta["node_source"], meta["schema"])
        g.validate()
        return g

    def content_hash(self) -> str:
        a = self.to_arrays()
        return obj_hash({k: (str(v) if k.endswith("meta") else array_sha256(v)) for k, v in a.items()})


@dataclass(frozen=True)
class Delta:
    """One resolver's change to one label: new values at node indices idx (sorted, unique). old must equal the graph's
    current values there (a stale delta is refused)."""
    module: str
    version: str
    label: str
    idx: np.ndarray        # int64 (M,)
    old: np.ndarray        # float32 (M,)
    new: np.ndarray        # float32 (M,)
    tag: str = ""          # the rule that produced it (ruling 2, 2026-11-27: attribution prices each tag on its own)

    def to_arrays(self, prefix: str) -> dict[str, np.ndarray]:
        return {f"{prefix}idx": self.idx, f"{prefix}old": self.old, f"{prefix}new": self.new}


@dataclass(frozen=True)
class ContourLog:
    """Per-contour record a resolver emits (JSON scalars only): what it looked at and why it changed or kept a contour.
    source names the contour numbering ("step" or "mat")."""
    module: str
    source: str
    contour_id: int
    n_changed: int
    info: dict


def check_idx(idx: np.ndarray, n: int, what: str) -> None:
    if idx.dtype != np.int64 or idx.ndim != 1:
        raise ContractError(f"{what}: int64 1-d indices required")
    if len(idx) and (idx.min() < 0 or idx.max() >= n or not np.all(np.diff(idx) > 0)):
        raise ContractError(f"{what}: indices must be sorted, unique and inside the graph")


def check_delta(d: Delta, g: EdgeGraph, may_modify: Mapping[str, str]) -> None:
    if d.label not in LABELS:
        raise ContractError(f"{d.module}: unknown label {d.label}")
    if d.label not in may_modify:
        raise ContractError(f"{d.module}: may not modify {d.label} (declared {dict(may_modify)})")
    m = len(d.idx)
    if d.old.dtype != np.float32 or d.new.dtype != np.float32 or d.old.shape != (m,) or d.new.shape != (m,):
        raise ContractError(f"{d.module}: delta old/new must be float32 of the idx length")
    check_idx(d.idx, g.n, d.module)
    if not np.all(np.isfinite(d.new)) or (m and (d.new.min() < 0 or d.new.max() > 1)):
        raise ContractError(f"{d.module}: new values must be in [0, 1]")
    if not np.array_equal(g.labels[d.label][d.idx], d.old):
        raise ContractError(f"{d.module}: stale delta on {d.label} (old values differ from the graph)")
    direction = may_modify[d.label]
    if direction == "down" and np.any(d.new > d.old):
        raise ContractError(f"{d.module}: {d.label} declared 'down' but a value increases")
    if direction == "up" and np.any(d.new < d.old):
        raise ContractError(f"{d.module}: {d.label} declared 'up' but a value decreases")


def _tag(out: EdgeGraph, tag: str) -> int:
    if tag not in out.prov_table:
        out.prov_table.append(tag)
        if len(out.prov_table) > np.iinfo(np.uint16).max:
            raise ContractError("prov_table overflow")
    return out.prov_table.index(tag)


def apply_deltas(g: EdgeGraph, deltas, may_modify: Mapping[str, str], examined: np.ndarray | None = None,
                 module: str = "", version: str = "") -> EdgeGraph:
    """Check every delta against the contract, then apply them in order to a copy. Every changed node and every node in
    `examined` is marked adjudicated by module@version, for the labels in may_modify only (rulings 4 and 3)."""
    out = g.copy()
    for d in deltas:
        check_delta(d, out, may_modify)
        t = _tag(out, f"{d.module}@{d.version}:{d.tag}" if d.tag else f"{d.module}@{d.version}")
        out.labels[d.label][d.idx] = d.new
        out.prov[d.label][d.idx] = t
    adj = [d.idx for d in deltas]
    if examined is not None:
        check_idx(examined, out.n, f"{module}: examined")
        adj.append(examined)
    if adj and module:
        t = _tag(out, f"{module}@{version}:examined")
        idx = np.unique(np.concatenate(adj)) if adj else np.zeros(0, np.int64)
        for k in may_modify:
            out.adjudicated[k][idx] = t
    elif deltas and not module:
        raise ContractError("apply_deltas: module/version required to record adjudication")
    out.validate()
    return out


def delta_hash(deltas) -> str:
    """SHA-256 over the deltas in order (module, version, label, tag and the idx / old / new arrays)."""
    return obj_hash([dict(module=d.module, version=d.version, label=d.label, tag=d.tag, idx=array_sha256(d.idx),
                          old=array_sha256(d.old), new=array_sha256(d.new)) for d in deltas])
