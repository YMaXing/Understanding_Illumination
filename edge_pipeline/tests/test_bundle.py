import json

import numpy as np
import pytest

from edge_pipeline.bundle import Bundle, BundleError, read
from edge_pipeline.graph import ContourLog, Delta

PROV = dict(config_name="t", config_hash="c" * 64, config={}, components={"h35sb": "1"}, inputs={"raw": "r" * 64},
            env={"env_hash": "e" * 64, "numpy": "x"})
STATUS_NONE = {"unresolved": "disabled", "glossy_eval_exclusion": "n/a: no source", "thin_shadow_deferral": "disabled"}


def make(graph, **kw):
    H, W = graph.shape
    rng = np.random.default_rng(0)
    w = rng.uniform(0.05, 1, (H, W)).astype(np.float32)
    d = Delta("h35sb", "1", "p_mat", np.array([0, 2], np.int64), graph.labels["p_mat"][[0, 2]].copy(),
              np.zeros(2, np.float32), "h35.released")
    base = dict(stem="img", w=w, w_illum_term=w.copy(), w_geom_term=np.ones((H, W), np.float32), graph=graph,
                provenance=dict(PROV), mask_status=dict(STATUS_NONE), deltas=[d],
                resolver_log=[ContourLog("h35sb", "mat", 0, 2, {"surface": 3, "S": 0.25})], created="2026-11-26T00:00:00")
    base.update(kw)
    return Bundle(**base)


def test_round_trip_null_groups(tmp_path, graph):
    b = make(graph)
    b.write(tmp_path)
    r = read(tmp_path, "img")
    assert np.array_equal(r.w, b.w) and r.group_ids is None and r.group_source is None
    assert json.loads((tmp_path / "img.json").read_text())["groups"]["status"] == "n/a: no region source"
    assert r.deltas[0].field == "h35.released" and np.array_equal(r.deltas[0].idx, b.deltas[0].idx)
    assert r.resolver_log[0].info == {"surface": 3, "S": 0.25} and r.resolver_log[0].source == "mat"
    assert r.content_hash() == b.content_hash()


def test_round_trip_groups_and_masks(tmp_path, graph):
    H, W = graph.shape
    m = np.zeros((H, W), bool)
    m[1, 1] = True
    b = make(graph, group_ids=np.arange(H * W, dtype=np.int32).reshape(H, W), group_source="future_builder",
             masks={"unresolved": m}, mask_status=STATUS_NONE | {"unresolved": "emitted"})
    b.write(tmp_path)
    r = read(tmp_path, "img")
    assert np.array_equal(r.group_ids, b.group_ids) and np.array_equal(r.masks["unresolved"], m)


def test_created_not_hashed(graph):
    assert make(graph, created="a").content_hash() == make(graph, created="b").content_hash()


def test_tampering_detected(tmp_path, graph):
    make(graph).write(tmp_path)
    p = tmp_path / "img.json"
    m = json.loads(p.read_text())
    m["provenance"]["config_hash"] = "d" * 64
    p.write_text(json.dumps(m))
    with pytest.raises(BundleError):
        read(tmp_path, "img")


def test_validation(graph):
    H, W = graph.shape
    with pytest.raises(BundleError):
        make(graph, w=np.zeros((H, W), np.float32)).validate()          # below w_min
    with pytest.raises(BundleError):
        make(graph, group_ids=np.zeros((H, W), np.int32)).validate()    # ids without a source
    with pytest.raises(BundleError):
        make(graph, mask_status=STATUS_NONE | {"unresolved": "emitted"}).validate()    # emitted but missing
    with pytest.raises(BundleError):
        make(graph, provenance={}).validate()
