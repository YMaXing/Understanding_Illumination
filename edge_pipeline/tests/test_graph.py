import numpy as np
import pytest

from edge_pipeline.graph import LABELS, ContractError, Delta, EdgeGraph, apply_deltas, contours_of


def test_contours_numbered_by_first_node(mask):
    rr, cc, cid, clen = contours_of(mask)
    assert list(clen) == [17, 3, 1]
    assert cid[0] == 0 and cid[-1] == 2
    key = rr.astype(np.int64) * mask.shape[1] + cc
    assert np.all(np.diff(key) > 0)


def test_graph_round_trip(graph):
    g2 = EdgeGraph.from_arrays(graph.to_arrays())
    for k in LABELS:
        assert np.array_equal(g2.labels[k], graph.labels[k]) and g2.labels[k].dtype == np.float32
    assert np.array_equal(g2.rr, graph.rr) and g2.shape == graph.shape and g2.prov_table == graph.prov_table
    assert g2.content_hash() == graph.content_hash()
    assert np.array_equal(g2.mask(), graph.mask())


def test_validate_rejects_out_of_range(graph):
    graph.labels["p_geom"][0] = 1.5
    with pytest.raises(ContractError):
        graph.validate()


def test_multilabel_no_set_difference(graph):
    both = (graph.labels["p_illum"] == 1) & (graph.labels["p_mat"] == 1)
    assert both.any()            # a node may be illumination and material evidence at once


def _delta(g, label, idx, new, module="r", version="1"):
    idx = np.asarray(idx, np.int64)
    return Delta(module, version, label, idx, g.labels[label][idx].copy(), np.asarray(new, np.float32), "f")


def test_apply_delta_and_provenance(graph):
    d = _delta(graph, "p_mat", [0, 1], [0.0, 0.0])
    g2 = apply_deltas(graph, [d], {"p_mat": "down"})
    assert g2.labels["p_mat"][0] == 0 and graph.labels["p_mat"][0] == 1      # input untouched
    assert g2.prov_table[g2.prov["p_mat"][0]] == "r@1:f" and g2.prov["p_mat"][5] == graph.prov["p_mat"][5]


def test_contract_enforced(graph):
    with pytest.raises(ContractError):               # label not declared
        apply_deltas(graph, [_delta(graph, "p_illum", [0], [0.0])], {"p_mat": "down"})
    with pytest.raises(ContractError):               # direction violated
        apply_deltas(graph, [_delta(graph, "p_geom", [0], [1.0])], {"p_geom": "down"})
    with pytest.raises(ContractError):               # out of range
        apply_deltas(graph, [_delta(graph, "p_geom", [0], [2.0])], {"p_geom": "up"})
    with pytest.raises(ContractError):               # unsorted idx
        apply_deltas(graph, [_delta(graph, "p_mat", [3, 1], [0.0, 0.0])], {"p_mat": "down"})
    d = _delta(graph, "p_mat", [0], [0.0])
    stale = Delta(d.module, d.version, d.label, d.idx, np.array([0.5], np.float32), d.new)
    with pytest.raises(ContractError):               # stale old values
        apply_deltas(graph, [stale], {"p_mat": "down"})
