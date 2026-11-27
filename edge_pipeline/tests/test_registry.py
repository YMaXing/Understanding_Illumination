from dataclasses import dataclass

import numpy as np
import pytest

from edge_pipeline import config as CF
from edge_pipeline import registry as RG
from edge_pipeline.evidence import EvidenceStore
from edge_pipeline.graph import ContourLog, ContractError, Delta
from edge_pipeline.resolver import Resolver, ResolverResult, RunContext


@dataclass(frozen=True)
class DropParams:
    value: float = 0.0


class Drop(Resolver):
    """Test resolver: sets p_mat to `value` on material contour 0."""
    name, version, pass_, requires, may_modify, Params = "t_drop", "1", "pass1", ("step.raw",), {"p_mat": "down"}, DropParams

    def run(self, g, ev, ctx):
        idx = np.flatnonzero(g.contour_id["mat"] == 0).astype(np.int64)
        d = Delta(self.name, self.version, "p_mat", idx, g.labels["p_mat"][idx].copy(),
                  np.full(len(idx), self.params.value, np.float32), "test")
        return ResolverResult((d,), (ContourLog(self.name, "mat", 0, len(idx), {}),), idx)


class Raise(Resolver):
    name, version, pass_, requires, may_modify = "t_raise", "1", "pass1", (), {"p_mat": "down"}

    def run(self, g, ev, ctx):
        idx = np.flatnonzero(g.src["mat"])[:1].astype(np.int64)
        return ResolverResult((Delta(self.name, self.version, "p_mat", idx, g.labels["p_mat"][idx].copy(),
                                     np.ones(1, np.float32)),), ())


RG.register(Drop)
RG.register(Raise)


def cfg(entries):
    c = CF.PipelineConfig(name="t", pass1=tuple(CF.ResolverEntry(**e) for e in entries))
    c.validate()
    return c


def test_order_and_toggle():
    p = RG.build_plan(cfg([{"name": "t_raise"}, {"name": "t_drop", "params": {"value": 0.2}}]))
    assert [r.name for r in p.pass1] == ["t_raise", "t_drop"]
    p = RG.build_plan(cfg([{"name": "t_raise", "enabled": False}, {"name": "t_drop"}]))
    assert [r.name for r in p.pass1] == ["t_drop"]
    assert CF.config_hash(cfg([{"name": "t_raise"}, {"name": "t_drop"}])) != CF.config_hash(cfg([{"name": "t_drop"}, {"name": "t_raise"}]))


def test_duplicates_and_unknown_refused():
    with pytest.raises(ContractError):
        RG.build_plan(cfg([{"name": "t_drop"}, {"name": "t_drop"}]))
    with pytest.raises(ContractError):
        RG.build_plan(cfg([{"name": "nope"}]))


def test_declaration_checked():
    class BadEvidence(Resolver):
        name, version, requires = "t_bad", "1", ("no.such.channel",)
        def run(self, g, ev, ctx): ...
    with pytest.raises(ContractError):
        RG.register(BadEvidence)

    class BadLabel(Resolver):
        name, version, may_modify = "t_bad2", "1", {"p_foo": "down"}
        def run(self, g, ev, ctx): ...
    with pytest.raises(ContractError):
        RG.register(BadLabel)


def test_apply_enforces_contract(graph):
    ev = EvidenceStore(graph.shape, graph.n)
    ctx = RunContext("img", "a" * 64, graph.shape)
    with pytest.raises(Exception):          # required evidence missing
        Drop().apply(graph, ev, ctx)
    ev.put("step.raw", graph.mask("step"), {"source": "test"})
    g2, res = Drop(DropParams(0.0)).apply(graph, ev, ctx)
    on0 = graph.contour_id["mat"] == 0
    assert g2.labels["p_mat"][on0].max() == 0 and (g2.adjudicated["p_mat"][on0] > 0).all() and (g2.adjudicated["p_mat"][~on0] == 0).all()
    g3, _ = Drop(DropParams(0.0)).apply(g2, ev, ctx)        # idempotent re-run: values equal, delta still valid
    assert np.array_equal(g3.labels["p_mat"], g2.labels["p_mat"])
    with pytest.raises(ContractError):      # Raise increases a 'down' label
        Raise().apply(g2, ev, ctx)


def test_contract_hash_tracks_version_and_params():
    a, b = Drop(DropParams(0.0)), Drop(DropParams(0.1))
    assert a.contract_hash() != b.contract_hash()
    assert a.contract_hash() == Drop(DropParams(0.0)).contract_hash()


def test_working_default_plan():
    p = RG.build_plan(CF.load(CF.Path(__file__).resolve().parents[1] / "configs" / "working_default.yaml"))
    assert [r.name for r in p.pass1] == ["h35sb"] and p.linking is None and p.pass2 == ()
    assert p.pass1[0].may_modify == {"p_mat": "down"}
