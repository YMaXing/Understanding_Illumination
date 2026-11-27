import numpy as np

from edge_pipeline import policy as PO
from edge_pipeline import sources as SRC
from edge_pipeline.graph import Delta, EdgeGraph, apply_deltas


def frozen_dist_to():
    SRC.ie_path()
    import common as C
    return C.dist_to


def test_subtraction_reproduces_frozen_expression():
    """suppressed() on the graph == raw & dist_to(material) <= 2, with the frozen common.dist_to, on random masks."""
    dist_to = frozen_dist_to()
    rng = np.random.default_rng(0)
    for trial in range(30):
        H, W = rng.integers(20, 80, 2)
        raw = rng.random((H, W)) < rng.uniform(0.01, 0.2)
        mat = rng.random((H, W)) < rng.uniform(0.0, 0.2)
        g = EdgeGraph.from_masks(raw, mat)
        g.labels["p_illum"] = g.src["step"].astype(np.float32)
        g.labels["p_mat"] = g.src["mat"].astype(np.float32)
        for r in (0.0, 1.0, 1.5, 2.0, 3.0):
            want = raw & ~(dist_to(mat) <= r)
            got = g.raster(g.src["step"] & ~PO.suppressed(g, r), False, bool)
            assert np.array_equal(got, want), (trial, r)


def test_subtraction_uses_p_mat_not_source():
    raw = np.zeros((10, 10), bool)
    raw[5, 2:8] = True
    mat = np.zeros((10, 10), bool)
    mat[6, 4] = True
    g = EdgeGraph.from_masks(raw, mat)
    g.labels["p_illum"] = g.src["step"].astype(np.float32)
    g.labels["p_mat"] = g.src["mat"].astype(np.float32)
    assert PO.suppressed(g, 2.0).sum() > 0
    i = np.flatnonzero(g.src["mat"]).astype(np.int64)
    d = Delta("r", "1", "p_mat", i, g.labels["p_mat"][i].copy(), np.zeros(len(i), np.float32))
    g2 = apply_deltas(g, [d], {"p_mat": "down"}, module="r", version="1")
    assert PO.suppressed(g2, 2.0).sum() == 0          # released material no longer suppresses


def test_unresolved_is_suppressed_minus_adjudicated(graph):
    sup = PO.suppressed(graph, 2.0)
    assert np.array_equal(PO.unresolved_nodes(graph, 2.0), sup)          # nothing adjudicated yet
    some = np.flatnonzero(sup)[:2].astype(np.int64)
    g1 = apply_deltas(graph, [], {"p_mat": "down"}, examined=some, module="r", version="1")   # p_mat only: no effect
    assert np.array_equal(PO.unresolved_nodes(g1, 2.0), sup)                                  # (Phase 2 ruling 3)
    g2 = apply_deltas(graph, [], {"p_illum": "both"}, examined=some, module="r", version="1")  # examined, no change
    un = PO.unresolved_nodes(g2, 2.0)
    assert not un[some].any() and un.sum() == sup.sum() - len(some)
    assert np.array_equal(g2.labels["p_illum"], graph.labels["p_illum"])


def test_geom_relaxation():
    w = np.array([0.05, 0.5, 1.0, 0.0, 1.2], np.float32)
    r = PO.geom_relaxation(w, 0.05)
    assert r.dtype == np.float32 and r[0] == 1 and r[2] == 0 and r[3] == 1 and r[4] == 0
    assert abs(r[1] - 0.5 / 0.95) < 1e-7


def test_r_sub_default_and_validation():
    p = PO.PolicyConfig()
    assert p.r_sub == 2.0 and p.masks.unresolved.enabled and p.masks.unresolved.source == "graph.adjudicated.p_illum"
    assert not p.masks.thin_shadow_deferral.enabled and p.masks.thin_shadow_deferral.tau == 0.4
