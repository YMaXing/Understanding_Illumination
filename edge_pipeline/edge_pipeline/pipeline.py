"""One image through the pipeline: adapters -> pass-1 resolvers (config order) -> policy. The bundle writer (Phase 4)
wraps this; Phase 3 uses it for the working_default parity gate.

`variant` recomputes the policy with a subset of the applied deltas (by module and tag), for attribution: the deltas
kept are re-applied in their original order to the adapter graph, so every kept delta's old values still hold.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import adapters as AD
from . import policy as PO
from . import registry as RG
from .config import PipelineConfig, config_hash
from .graph import EdgeGraph, apply_deltas, delta_hash
from .resolver import ResolverResult, RunContext


@dataclass
class Step:
    name: str
    version: str
    may_modify: dict
    result: ResolverResult


@dataclass
class PipelineRun:
    stem: str
    config_hash: str
    graph0: EdgeGraph            # adapter graph
    graph: EdgeGraph             # after pass 1
    steps: list[Step]
    out: PO.PolicyOutput
    provenance: dict
    w_geom: np.ndarray = field(repr=False, default=None)

    @property
    def deltas(self):
        return [d for s in self.steps for d in s.result.deltas]

    def hashes(self) -> dict:
        from .hashing import array_sha256
        return dict(graph=self.graph.content_hash(), deltas=delta_hash(self.deltas), w=array_sha256(self.out.w))

    def variant(self, keep, cfg: PipelineConfig, path: str = "auto") -> PO.PolicyOutput:
        """Policy output with only the deltas for which keep(module, tag) is true (adjudication as in the full run)."""
        g = self.graph0
        for s in self.steps:
            ds = [d for d in s.result.deltas if keep(d.module, d.tag)]
            g = apply_deltas(g, ds, s.may_modify, s.result.examined, s.name, s.version)
        return PO.evaluate(g, self.w_geom, cfg.policy, path)


def run(cfg: PipelineConfig, setname: str, stem: str, path: str = "auto") -> PipelineRun:
    cfg.validate()
    ev, g0, prov = AD.load(setname, stem, w_min=cfg.policy.weight.w_min)
    plan = RG.build_plan(cfg)
    ctx = RunContext(stem, prov["inputs"]["image"], g0.shape)
    g, steps = g0, []
    for r in plan.pass1:
        g, res = r.apply(g, ev, ctx)
        steps.append(Step(r.name, r.version, dict(r.may_modify), res))
    w_geom = ev.get("geom.w")
    out = PO.evaluate(g, w_geom, cfg.policy, path)
    return PipelineRun(stem, config_hash(cfg), g0, g, steps, out, prov, w_geom)
