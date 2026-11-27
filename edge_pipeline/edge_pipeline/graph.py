"""Multi-label edge graph over step-contour pixels.

Nodes are the pixels of the raw step detection (before any subtraction), in row-major order. Each node carries four
scores in [0, 1]: p_illum, p_mat, p_geom, p_refl. The graph is multi-label: a node can be both illumination and
material evidence. There is NO set difference inside the graph. "Relax iff step and not material" is a policy rule
(policy.py), applied when the graph is mapped to weights.

Contours are 8-connected components of the node set. contour_id is dense (0..K-1) and numbered by each contour's
first node in row-major order, so the numbering is deterministic. contour_len[k] is the node count of contour k, the
length rule the frozen metrics use (major_edges.long_only).

Provenance: for each label, prov[label][i] indexes prov_table, the module@version:field that last set node i's value
(0 = "init", the value the adapter wrote).

Resolvers never edit a graph in place. They return Deltas, which apply_deltas checks against the resolver's declared
contract (may_modify labels and directions) and applies to a copy.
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
DIRECTIONS = ("down", "up", "both")
ST8 = np.ones((3, 3), bool)


class ContractError(ValueError):
    """A delta or a graph violates the schema or the resolver's declared contract."""


def contours_of(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(rr, cc, contour_id, contour_len) for a bool mask: row-major nodes, 8-connected contours numbered by first node."""
    lab, n = ndi.label(mask, structure=ST8)
    rr, cc = np.nonzero(mask)                      # row-major
    raw = lab[rr, cc]
    u, first = np.unique(raw, return_index=True)   # first-appearance numbering in row-major order
    order = np.zeros(n + 1, np.int64)
    order[u] = np.argsort(np.argsort(first))
    cid = order[raw].astype(np.int32)
    clen = np.bincount(cid, minlength=len(u)).astype(np.int32)
    return rr.astype(np.int32), cc.astype(np.int32), cid, clen


@dataclass
class EdgeGraph:
    shape: tuple[int, int]
    rr: np.ndarray                     # int32 (N,)
    cc: np.ndarray                     # int32 (N,)
    contour_id: np.ndarray             # int32 (N,)
    contour_len: np.ndarray            # int32 (K,)
    labels: dict[str, np.ndarray]      # label -> float32 (N,)
    prov: dict[str, np.ndarray]        # label -> uint16 (N,), index into prov_table
    prov_table: list[str] = field(default_factory=lambda: ["init"])
    node_source: str = ""              # what defined the nodes, e.g. "step.raw <sha256>"
    schema: str = SCHEMA_VERSIONS["graph"]

    @classmethod
    def from_mask(cls, mask: np.ndarray, node_source: str, init: Mapping[str, np.ndarray] | None = None) -> "EdgeGraph":
        rr, cc, cid, clen = contours_of(mask.astype(bool))
        n = len(rr)
        labels = {k: np.zeros(n, np.float32) for k in LABELS}
        for k, v in (init or {}).items():
            if k not in LABELS:
                raise ContractError(f"unknown label {k}")
            labels[k] = np.asarray(v, np.float32).copy()
        g = cls(tuple(int(x) for x in mask.shape), rr, cc, cid, clen, labels,
                {k: np.zeros(n, np.uint16) for k in LABELS}, ["init"], node_source)
        g.validate()
        return g

    @property
    def n(self) -> int:
        return int(len(self.rr))

    def node_len(self) -> np.ndarray:
        """Contour length of each node's contour."""
        return self.contour_len[self.contour_id]

    def raster(self, label: str, fill: float = 0.0) -> np.ndarray:
        out = np.full(self.shape, fill, np.float32)
        out[self.rr, self.cc] = self.labels[label]
        return out

    def mask(self) -> np.ndarray:
        m = np.zeros(self.shape, bool)
        m[self.rr, self.cc] = True
        return m

    def validate(self) -> None:
        n = self.n
        H, W = self.shape
        for nm, a, dt in (("rr", self.rr, np.int32), ("cc", self.cc, np.int32), ("contour_id", self.contour_id, np.int32)):
            if a.dtype != dt or a.shape != (n,):
                raise ContractError(f"{nm}: expected {np.dtype(dt)} ({n},), got {a.dtype} {a.shape}")
        if n and (self.rr.min() < 0 or self.rr.max() >= H or self.cc.min() < 0 or self.cc.max() >= W):
            raise ContractError("node outside the image")
        key = self.rr.astype(np.int64) * W + self.cc
        if n > 1 and not np.all(np.diff(key) > 0):
            raise ContractError("nodes must be unique and in row-major order")
        K = len(self.contour_len)
        if self.contour_len.dtype != np.int32 or (n and (self.contour_id.min() < 0 or self.contour_id.max() >= K)):
            raise ContractError("contour_id / contour_len inconsistent")
        if not np.array_equal(np.bincount(self.contour_id, minlength=K), self.contour_len):
            raise ContractError("contour_len must equal the node count per contour")
        if set(self.labels) != set(LABELS) or set(self.prov) != set(LABELS):
            raise ContractError(f"labels and prov must have exactly {LABELS}")
        for k in LABELS:
            v = self.labels[k]
            if v.dtype != np.float32 or v.shape != (n,) or not np.all(np.isfinite(v)) or (n and (v.min() < 0 or v.max() > 1)):
                raise ContractError(f"{k}: float32 ({n},) in [0, 1] required")
            p = self.prov[k]
            if p.dtype != np.uint16 or p.shape != (n,) or (n and p.max() >= len(self.prov_table)):
                raise ContractError(f"prov[{k}] invalid")

    def copy(self) -> "EdgeGraph":
        return dataclasses.replace(self, labels={k: v.copy() for k, v in self.labels.items()},
                                   prov={k: v.copy() for k, v in self.prov.items()}, prov_table=list(self.prov_table))

    # ---- serialisation (npz, no pickle)
    def to_arrays(self, prefix: str = "graph/") -> dict[str, np.ndarray]:
        a = {f"{prefix}rr": self.rr, f"{prefix}cc": self.cc, f"{prefix}contour_id": self.contour_id,
             f"{prefix}contour_len": self.contour_len}
        for k in LABELS:
            a[f"{prefix}{k}"] = self.labels[k]
            a[f"{prefix}prov_{k}"] = self.prov[k]
        a[f"{prefix}meta"] = np.array(json.dumps(dict(schema=self.schema, shape=list(self.shape), prov_table=self.prov_table,
                                                      node_source=self.node_source), sort_keys=True))
        return a

    @classmethod
    def from_arrays(cls, z: Mapping[str, np.ndarray], prefix: str = "graph/") -> "EdgeGraph":
        meta = json.loads(str(z[f"{prefix}meta"]))
        g = cls(tuple(meta["shape"]), z[f"{prefix}rr"], z[f"{prefix}cc"], z[f"{prefix}contour_id"], z[f"{prefix}contour_len"],
                {k: z[f"{prefix}{k}"] for k in LABELS}, {k: z[f"{prefix}prov_{k}"] for k in LABELS}, meta["prov_table"],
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
    field: str = ""        # evidence / rule that produced it (provenance)

    def to_arrays(self, prefix: str) -> dict[str, np.ndarray]:
        return {f"{prefix}idx": self.idx, f"{prefix}old": self.old, f"{prefix}new": self.new}


@dataclass(frozen=True)
class ContourLog:
    """Per-contour record a resolver emits (JSON scalars only): what it looked at and why it changed or kept a contour."""
    module: str
    contour_id: int
    n_changed: int
    info: dict


def check_delta(d: Delta, g: EdgeGraph, may_modify: Mapping[str, str]) -> None:
    if d.label not in LABELS:
        raise ContractError(f"{d.module}: unknown label {d.label}")
    if d.label not in may_modify:
        raise ContractError(f"{d.module}: may not modify {d.label} (declared {dict(may_modify)})")
    m = len(d.idx)
    if d.idx.dtype != np.int64 or d.old.dtype != np.float32 or d.new.dtype != np.float32 or d.old.shape != (m,) or d.new.shape != (m,):
        raise ContractError(f"{d.module}: delta arrays must be int64 idx and float32 old/new of one length")
    if m and (d.idx.min() < 0 or d.idx.max() >= g.n or not np.all(np.diff(d.idx) > 0)):
        raise ContractError(f"{d.module}: idx must be sorted, unique and inside the graph")
    if not np.all(np.isfinite(d.new)) or (m and (d.new.min() < 0 or d.new.max() > 1)):
        raise ContractError(f"{d.module}: new values must be in [0, 1]")
    if not np.array_equal(g.labels[d.label][d.idx], d.old):
        raise ContractError(f"{d.module}: stale delta on {d.label} (old values differ from the graph)")
    direction = may_modify[d.label]
    if direction == "down" and np.any(d.new > d.old):
        raise ContractError(f"{d.module}: {d.label} declared 'down' but a value increases")
    if direction == "up" and np.any(d.new < d.old):
        raise ContractError(f"{d.module}: {d.label} declared 'up' but a value decreases")


def apply_deltas(g: EdgeGraph, deltas, may_modify: Mapping[str, str]) -> EdgeGraph:
    """Check every delta against the contract, then apply them in order to a copy (provenance updated)."""
    out = g.copy()
    for d in deltas:
        check_delta(d, out, may_modify)
        tag = f"{d.module}@{d.version}:{d.field}" if d.field else f"{d.module}@{d.version}"
        if tag not in out.prov_table:
            out.prov_table.append(tag)
            if len(out.prov_table) > np.iinfo(np.uint16).max:
                raise ContractError("prov_table overflow")
        out.labels[d.label][d.idx] = d.new
        out.prov[d.label][d.idx] = out.prov_table.index(tag)
    out.validate()
    return out
