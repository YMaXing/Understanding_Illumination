"""Resolver contract.

A resolver is a deterministic module that reads evidence and the current edge graph, and proposes label changes:

  name        unique registry name
  version     bumped whenever its output can change; part of every cache key downstream
  pass_       "pass1" (local: uses only evidence near each node) or "pass2" (non-local; needs linking / regions)
  requires    evidence channel names it reads (checked against evidence.EVIDENCE and the loaded store)
  may_modify  {label: "down" | "up" | "both"}: the only labels it may change, and in which direction
  Params      frozen dataclass of its parameters (hashed into the config hash)
  run(graph, evidence, ctx) -> ResolverResult(deltas, log, examined)
              deltas:   graph.Delta per changed label (checked by graph.apply_deltas against may_modify)
              log:      graph.ContourLog per contour it examined (per-contour log; JSON scalars)
              examined: int64 node indices it examined, changed or not (ruling 4: "examined, no change" is
                        adjudication; the unresolved mask depends on it). Changed nodes count as examined anyway.

run must not mutate its inputs and must give identical output for identical inputs (no randomness, no clock, no
dependence on dict or set iteration order).
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, Mapping

from . import SCHEMA_VERSIONS
from .evidence import EVIDENCE, EvidenceStore
import numpy as np

from .graph import DIRECTIONS, LABELS, SOURCES, ContourLog, ContractError, Delta, EdgeGraph, apply_deltas
from .hashing import obj_hash

PASSES = ("pass1", "pass2")


@dataclass(frozen=True)
class RunContext:
    stem: str
    image_sha256: str
    shape: tuple[int, int]


@dataclass(frozen=True)
class ResolverResult:
    deltas: tuple[Delta, ...]
    log: tuple[ContourLog, ...]
    examined: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0, np.int64))


@dataclass(frozen=True)
class NoParams:
    pass


class Resolver(ABC):
    name: ClassVar[str]
    version: ClassVar[str]
    pass_: ClassVar[str] = "pass1"
    requires: ClassVar[tuple[str, ...]] = ()
    may_modify: ClassVar[Mapping[str, str]] = {}
    # change (delta tag) dependencies: {tag: (tags it requires)}. A dependent change cannot exist without its
    # prerequisites, so the harness prices it by leave-one-out only (no "alone", no interaction; Phase 4 review ruling 2)
    change_requires: ClassVar[Mapping[str, tuple[str, ...]]] = {}
    # False: the region builder sees the graph without this resolver's changes (Phase 8f score_lightness)
    affects_regions: ClassVar[bool] = True
    Params: ClassVar[type] = NoParams

    def __init__(self, params=None):
        self.params = params if params is not None else self.Params()
        if not isinstance(self.params, self.Params):
            raise ContractError(f"{self.name}: params must be {self.Params.__name__}")

    @classmethod
    def check_declaration(cls) -> None:
        for attr in ("name", "version"):
            if not isinstance(getattr(cls, attr, None), str) or not getattr(cls, attr):
                raise ContractError(f"{cls.__name__}: {attr} must be a non-empty string")
        if cls.pass_ not in PASSES:
            raise ContractError(f"{cls.name}: pass_ must be one of {PASSES}")
        bad = [r for r in cls.requires if r not in EVIDENCE]
        if bad:
            raise ContractError(f"{cls.name}: requires unknown evidence {bad}")
        for k, v in cls.may_modify.items():
            if k not in LABELS or v not in DIRECTIONS:
                raise ContractError(f"{cls.name}: may_modify {k}: {v} invalid")
        if not dataclasses.is_dataclass(cls.Params) or not cls.Params.__dataclass_params__.frozen:
            raise ContractError(f"{cls.name}: Params must be a frozen dataclass")

    def contract(self) -> dict:
        """What identifies this resolver's behaviour: hashed into cache keys and written to provenance."""
        return dict(name=self.name, version=self.version, pass_=self.pass_, requires=list(self.requires),
                    may_modify=dict(sorted(self.may_modify.items())), params=self.params,
                    schema=SCHEMA_VERSIONS["resolver"])

    def contract_hash(self) -> str:
        return obj_hash(self.contract())

    @abstractmethod
    def run(self, graph: EdgeGraph, evidence: EvidenceStore, ctx: RunContext) -> ResolverResult:
        ...

    def apply(self, graph: EdgeGraph, evidence: EvidenceStore, ctx: RunContext) -> tuple[EdgeGraph, ResolverResult]:
        """Run with contract enforcement: required evidence present, deltas tagged with this module, applied to a copy."""
        evidence.require(self.requires)
        res = self.run(graph, evidence, ctx)
        if not isinstance(res, ResolverResult):
            raise ContractError(f"{self.name}: run must return ResolverResult")
        for d in res.deltas:
            if d.module != self.name or d.version != self.version:
                raise ContractError(f"{self.name}: delta tagged {d.module}@{d.version}")
        for lg in res.log:
            if lg.module != self.name or lg.source not in SOURCES:
                raise ContractError(f"{self.name}: log entry tagged {lg.module} / source {lg.source}")
        return apply_deltas(graph, res.deltas, self.may_modify, res.examined, self.name, self.version), res
