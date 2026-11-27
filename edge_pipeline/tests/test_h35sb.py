"""H35-SB resolver on synthetic evidence: the two tagged deltas, the examined set, per-label adjudication, the
consistency refusal and the frozen params."""

import json

import numpy as np
import pytest

from edge_pipeline import policy as PO
from edge_pipeline import sources as SRC
from edge_pipeline.evidence import EvidenceStore
from edge_pipeline.graph import EdgeGraph
from edge_pipeline.resolver import RunContext
from edge_pipeline.resolvers.h35sb import H35SB, H35SBConsistencyError, H35SBParams


def scene():
    H, W = 30, 40
    raw = np.zeros((H, W), bool)
    raw[10, 2:30] = True
    h29 = np.zeros((H, W), bool)
    h29[11, 2:20] = True           # 18 px along the step: candidates
    h29[14:18, 25] = True          # 4 px piece away from the step: dropped short (< 10)
    h29[20, 5:30] = True           # 25 px piece away from the step: kept
    cand = h29 & (PO.dist_to(raw) <= 2.0)
    surf = np.full((H, W), -1, np.int32)
    surf[cand] = 0
    surf[11, 12:20] = 1
    S = np.array([0.3, -0.1], np.float32)          # surface 1 has S <= 0: never released
    D = np.full((H, W), np.nan, np.float32)
    cs = np.full((H, W), np.nan, np.float32)
    D[cand], cs[cand] = 1.0, 0.9
    D[11, 2] = 2.5                                  # fails D(S) < 2
    cs[11, 3] = 0.4                                 # fails cos >= 0.5
    release = cand & (surf == 0)
    release[11, 2] = release[11, 3] = False
    rest = h29 & ~release
    dropped = np.zeros((H, W), bool)
    dropped[14:18, 25] = True
    dropped[11, 2:4] = True                         # the 2 unreleased candidates left as a 2-px piece
    dropped[11, 12:20] = True                       # surface 1 (S <= 0) is kept by the rule but left as an 8-px piece
    final = rest & ~dropped
    ev = EvidenceStore((H, W), 0)
    for k, v in {"step.raw": raw, "mat.edges_h29": h29, "h35.cand": cand, "h35.surface": surf, "h35.S": S, "h35.D_S": D,
                 "h35.cos": cs, "h35.released": release, "h35.dropped_short": dropped, "h35.material_final": final}.items():
        ev.put(k, v, {"source": "test"})
    g = EdgeGraph.from_masks(raw, h29)
    g.labels["p_illum"] = g.src["step"].astype(np.float32)
    g.labels["p_mat"] = g.src["mat"].astype(np.float32)
    return ev, g, dict(raw=raw, h29=h29, cand=cand, release=release, dropped=dropped, final=final)


def test_two_tagged_deltas_and_examined():
    ev, g, m = scene()
    g2, res = H35SB().apply(g, ev, RunContext("t", "0" * 64, g.shape))
    tags = {d.tag: d for d in res.deltas}
    assert set(tags) == {"release", "piece_drop"} and all(d.label == "p_mat" for d in res.deltas)
    node = lambda x: x[g.rr, g.cc]
    assert np.array_equal(node(m["release"])[tags["release"].idx], np.ones(len(tags["release"].idx), bool))
    assert len(tags["release"].idx) == m["release"].sum() and len(tags["piece_drop"].idx) == m["dropped"].sum()
    assert np.array_equal(g2.raster(g2.labels["p_mat"] >= 0.5, False, bool), m["final"])
    ex = np.zeros(g.n, bool)
    ex[res.examined] = True
    assert np.array_equal(ex, node(m["cand"] | m["dropped"]))          # candidates + dropped pieces, no step-only node
    assert np.array_equal(g2.adjudicated["p_mat"] > 0, ex)
    assert (g2.adjudicated["p_illum"] == 0).all()                        # ruling 3: p_mat only
    sup = PO.suppressed(g2, 2.0)
    assert np.array_equal(PO.unresolved_nodes(g2, 2.0), sup)             # unresolved = every suppressed step node
    assert {lg.source for lg in res.log} == {"mat"} and sum(lg.n_changed for lg in res.log) == m["release"].sum() + m["dropped"].sum()


def test_refuses_when_export_disagrees():
    ev, g, m = scene()
    bad = EvidenceStore(g.shape, 0)
    for k in ev.names():
        v = ev.get(k)
        if k == "h35.released":
            v = v.copy()
            v[11, 2] = True
        bad.put(k, v, {"source": "test"})
    with pytest.raises(H35SBConsistencyError):
        H35SB().apply(g, bad, RunContext("t", "0" * 64, g.shape))


def test_deterministic():
    ev, g, _ = scene()
    ctx = RunContext("t", "0" * 64, g.shape)
    a, ra = H35SB().apply(g, ev, ctx)
    b, rb = H35SB().apply(g, ev, ctx)
    assert a.content_hash() == b.content_hash() and np.array_equal(ra.examined, rb.examined)


def test_params_equal_frozen():
    p = json.loads((SRC.IE / "frozen" / "h29_h35sb" / "params.json").read_text())
    P = H35SBParams()
    for k in ("bound_pct", "shared_s", "neutral", "tau", "cos", "chroma_r", "n_grid", "clip", "candidates_px", "min_len", "remove_px"):
        assert getattr(P, k) == p[k], k
