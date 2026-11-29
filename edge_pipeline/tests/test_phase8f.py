"""Phase 8f (parallel): score v2 model names, the score_lightness resolver (score in the relax rule) and the soft score
term in the cost-based merger. Synthetic cases; no labels, no image files."""

import dataclasses
import json
from pathlib import Path

import numpy as np

from edge_pipeline import config as CF
from edge_pipeline import policy as PO
from edge_pipeline import regions as RE
from edge_pipeline import sources as SRC
from edge_pipeline.evidence import EvidenceStore
from edge_pipeline.hashing import file_sha256
from edge_pipeline.resolver import RunContext

ROOT = Path(__file__).resolve().parents[1]


def test_v2_model_scores_by_its_own_names_and_v1_files_are_unchanged():
    from edge_pipeline import cues as CU
    from edge_pipeline import shadow_score as SS
    rng = np.random.default_rng(1)
    V = rng.normal(size=(500, len(SS.FEATURES_V2)))
    j = SS.FEATURES_V2.index("mad")
    y = (V[:, j] > 0).astype(float)
    V[rng.uniform(size=V.shape) < 0.05] = np.nan
    for kind in ("lr", "gbt"):
        m2 = SS.fit(kind, V, y, SS.FEATURES_V2)
        assert m2["names"] == list(SS.FEATURES_V2)
        s = SS.score(m2, V)
        assert CU.auc(s[y == 1], s[y == 0]) > 0.9
        imp = SS.importances(m2)
        assert max(imp, key=imp.get) == "mad"
        m1 = SS.fit(kind, V[:, :len(SS.FEATURES)], y)
        assert "names" not in m1                      # v1 model files keep their 8e layout


def _cache(tmp, stem, ids, logit, thresholds):
    np.savez_compressed(tmp / f"{stem}.npz", ids=np.asarray(ids, int), logit=np.asarray(logit, float))
    (tmp / "thresholds.json").write_text(json.dumps(dict(thresholds=thresholds, npz_sha256={stem: file_sha256(tmp / f"{stem}.npz")})))
    return file_sha256(tmp / "thresholds.json")


def test_score_lightness_raises_p_mat_on_hot_contours_only(graph, masks, tmp_path, monkeypatch):
    from edge_pipeline import cues as CU
    from edge_pipeline.resolvers import score_lightness as SL
    stem = next(s for s, r in SRC.split_table().items() if r["split"] == "train")
    step, _ = masks
    big = np.zeros_like(step)
    big[5, 3:20] = True
    big[10, 2:28] = True                              # a second contour of 26 px (both ≥ 16 px)
    lab, ids = CU.contours(big)
    c1, c2 = int(lab[5, 3]), int(lab[10, 2])
    from edge_pipeline.graph import EdgeGraph
    g = EdgeGraph.from_masks(big, masks[1], node_source={"step": "s", "mat": "m"})
    g.labels["p_illum"] = g.src["step"].astype(np.float32)
    g.labels["p_mat"] = g.src["mat"].astype(np.float32)
    g.validate()
    sha = _cache(tmp_path, stem, [c1, c2], [2.0, -1.0], {"0.05": 0.5})
    monkeypatch.setattr(SL, "CACHE", tmp_path)
    ev = EvidenceStore(g.shape, g.n)
    ev.put("step.raw", big, {"source": "test"})
    r = SL.ScoreLightness(SL.ScoreLightnessParams(fpr=0.05, cache_sha256=sha))
    g2, res = r.apply(g, ev, RunContext(stem, "a" * 64, g.shape))
    on1 = (lab[g.rr, g.cc] == c1) & (g.labels["p_illum"] >= 0.5)
    on2 = (lab[g.rr, g.cc] == c2) & (g.labels["p_illum"] >= 0.5)
    assert (g2.labels["p_mat"][on1] == 1).all() and np.array_equal(g2.labels["p_mat"][on2], g.labels["p_mat"][on2])
    assert np.array_equal(g2.labels["p_illum"], g.labels["p_illum"])
    assert (g2.adjudicated["p_mat"][on1] > 0).all() and (g2.adjudicated["p_mat"][on2] == 0).all()
    assert all(d.tag == "lightness_edge" for d in res.deltas)
    assert PO.suppressed(g2, 2.0)[on1].all()          # through the subtraction rule they stop relaxing
    import pytest
    with pytest.raises(ValueError):                   # a different cache than the one pinned is refused
        SL.ScoreLightness(SL.ScoreLightnessParams(fpr=0.05, cache_sha256="0" * 64)).apply(g, ev, RunContext(stem, "a" * 64, g.shape))
    assert SL.ScoreLightness.affects_regions is False


def test_soft_term_blocks_a_merge_and_defaults_leave_hashes_unchanged():
    units = np.repeat(np.arange(1, 3, dtype=np.int32), 10)[None].repeat(20, 0)
    H, W = units.shape
    img = np.exp(np.full((H, W, 3), 5.0))
    im = RE.Image(img, np.full((H, W, 3), 1 / np.sqrt(3)), [(0.0, 0.0)] * 3, 65000)
    prm = dataclasses.replace(PO.RegionBuilderParams(), version="3.0", merge_rule="gaec", beta=4.0)
    R = RE.rag(units, np.zeros(units.shape, bool))
    st = RE.unit_stats(units, im, prm)
    rep0, log0, _ = RE.merge_gaec(units, R, im, prm, st)
    assert rep0[1] == rep0[2] and len(log0) == 1
    A = RE.gaec_weights(R, st, prm)[0, 0]
    rep1, log1, _ = RE.merge_gaec(units, R, im, dataclasses.replace(prm, score_gamma=1.0), st, T=np.array([A + 1.0]))
    assert rep1[1] != rep1[2] and len(log1) == 0      # c = A − γ·ℓ·logit < 0: kept apart
    rep2, _, _ = RE.merge_gaec(units, R, im, dataclasses.replace(prm, score_gamma=1.0), st, T=np.array([-5.0]))
    assert rep2[1] == rep2[2]                         # a shadow-like boundary (negative log-odds) only attracts
    assert "score_gamma" not in RE.region_params(prm)
    assert CF.config_hash(CF.load(ROOT / "configs" / "phase8b" / "illum_only_regions_v3_b2.yaml")) == \
        "1772390cfdfa011eb4c938356872258d1f984204adfc5c5cbf8a20741e408bb9"
