import numpy as np
import pytest

from edge_pipeline import SCHEMA_VERSIONS
from edge_pipeline.graph import LABELS, ContractError, Delta, EdgeGraph, apply_deltas, contour_labels


def test_schema_bumped():
    assert SCHEMA_VERSIONS["graph"] == "0.3"


def test_contours_numbered_by_first_pixel(masks):
    step, _ = masks
    lab, ln = contour_labels(step)
    assert list(ln) == [17, 3, 1]
    assert lab[5, 3] == 0 and lab[12, 25] == 1 and lab[18, 0] == 2 and lab[0, 0] == -1


def test_union_nodes_and_per_source_contours(graph, masks):
    step, mat = masks
    assert np.array_equal(graph.mask(), step | mat)
    assert np.array_equal(graph.mask("step"), step) and np.array_equal(graph.mask("mat"), mat)
    key = graph.rr.astype(np.int64) * step.shape[1] + graph.cc
    assert np.all(np.diff(key) > 0)
    # crossing contours stay separate per source: the crossing node is on step contour 0 and material contour 0
    i = int(np.flatnonzero((graph.rr == 5) & (graph.cc == 10))[0])
    assert graph.src["step"][i] and graph.src["mat"][i]
    assert graph.node_len("step")[i] == 17 and graph.node_len("mat")[i] == 7
    assert sorted(graph.contour_len["step"]) == [1, 3, 17] and sorted(graph.contour_len["mat"]) == [7, 8]
    mat_only = graph.src["mat"] & ~graph.src["step"]
    assert np.all(graph.contour_id["step"][mat_only] == -1) and np.all(graph.node_len("step")[mat_only] == 0)


def test_indicator_maps_equal_masks(graph, masks):
    step, mat = masks
    assert np.array_equal(graph.label_map("p_illum") == 1, step) and np.array_equal(graph.label_map("p_mat") == 1, mat)
    both = (graph.labels["p_illum"] == 1) & (graph.labels["p_mat"] == 1)
    assert both.sum() == 1                       # multi-label: no set difference in the graph


def test_deterministic_hash(masks):
    step, mat = masks
    a = EdgeGraph.from_masks(step, mat).content_hash()
    b = EdgeGraph.from_masks(step.copy(), mat.copy()).content_hash()
    assert a == b


def test_graph_round_trip(graph):
    g2 = EdgeGraph.from_arrays(graph.to_arrays())
    for k in LABELS:
        assert np.array_equal(g2.labels[k], graph.labels[k]) and g2.labels[k].dtype == np.float32
    for s in ("step", "mat"):
        assert np.array_equal(g2.contour_id[s], graph.contour_id[s]) and np.array_equal(g2.src[s], graph.src[s])
    assert g2.content_hash() == graph.content_hash() and g2.node_source == graph.node_source


def test_validate_rejects_bad_graphs(graph):
    g = graph.copy()
    g.labels["p_geom"][0] = 1.5
    with pytest.raises(ContractError):
        g.validate()
    g = graph.copy()
    g.contour_id = dict(g.contour_id, step=np.where(g.src["step"], g.contour_id["step"], 0).astype(np.int32))
    with pytest.raises(ContractError):            # contour id on a node that is not from that source
        g.validate()


def _delta(g, label, idx, new):
    idx = np.asarray(idx, np.int64)
    return Delta("r", "1", label, idx, g.labels[label][idx].copy(), np.asarray(new, np.float32), "f")


def mat_nodes(g, k):
    return np.flatnonzero(g.src["mat"])[:k].astype(np.int64)


def test_apply_delta_provenance_and_adjudication(graph):
    idx = mat_nodes(graph, 2)
    seen = np.flatnonzero(graph.src["mat"])[2:5].astype(np.int64)
    g2 = apply_deltas(graph, [_delta(graph, "p_mat", idx, [0.0, 0.0])], {"p_mat": "down"}, examined=seen, module="r", version="1")
    assert np.all(g2.labels["p_mat"][idx] == 0) and np.all(graph.labels["p_mat"][idx] == 1)      # input untouched
    assert g2.prov_table[g2.prov["p_mat"][idx[0]]] == "r@1:f"
    adj = g2.adjudicated["p_mat"] > 0
    assert adj[idx].all() and adj[seen].all() and adj.sum() == len(idx) + len(seen)            # changed + examined
    assert g2.prov_table[g2.adjudicated["p_mat"][seen[0]]] == "r@1:examined"
    for k in ("p_illum", "p_geom", "p_refl"):                                                  # only may_modify labels
        assert (g2.adjudicated[k] == 0).all()
    g3 = EdgeGraph.from_arrays(g2.to_arrays())                                                 # round trip keeps it
    assert all(np.array_equal(g3.adjudicated[k], g2.adjudicated[k]) for k in g2.adjudicated)


def test_contract_enforced(graph):
    mm = {"p_mat": "down"}
    i0 = mat_nodes(graph, 1)
    with pytest.raises(ContractError):               # label not declared
        apply_deltas(graph, [_delta(graph, "p_illum", [0], [0.0])], mm, module="r", version="1")
    with pytest.raises(ContractError):               # direction violated
        apply_deltas(graph, [_delta(graph, "p_geom", [0], [1.0])], {"p_geom": "down"}, module="r", version="1")
    with pytest.raises(ContractError):               # out of range
        apply_deltas(graph, [_delta(graph, "p_geom", [0], [2.0])], {"p_geom": "up"}, module="r", version="1")
    with pytest.raises(ContractError):               # unsorted idx
        apply_deltas(graph, [_delta(graph, "p_mat", [3, 1], [0.0, 0.0])], mm, module="r", version="1")
    d = _delta(graph, "p_mat", i0, [0.0])
    stale = Delta(d.module, d.version, d.label, d.idx, np.array([0.5], np.float32), d.new)
    with pytest.raises(ContractError):               # stale old values
        apply_deltas(graph, [stale], mm, module="r", version="1")
    with pytest.raises(ContractError):               # unsorted examined
        apply_deltas(graph, [], mm, examined=np.array([3, 1], np.int64), module="r", version="1")
