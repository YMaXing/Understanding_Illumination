"""Phase 8g (parallel): the coinciding_b resolver and the policy's subtraction lift. Synthetic cases; no labels."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from edge_pipeline import config as CF
from edge_pipeline import policy as PO
from edge_pipeline import sources as SRC
from edge_pipeline.evidence import EvidenceStore
from edge_pipeline.graph import EdgeGraph
from edge_pipeline.hashing import file_sha256
from edge_pipeline.resolver import RunContext

ROOT = Path(__file__).resolve().parents[1]


def scene():
    step = np.zeros((30, 40), bool)
    step[5, 2:30] = True                       # contour 1 (28 px)
    step[20, 2:30] = True                      # contour 2 (28 px)
    mat = np.zeros((30, 40), bool)
    mat[6, 2:12] = True                        # material evidence alongside part of both contours
    mat[21, 2:12] = True
    g = EdgeGraph.from_masks(step, mat, node_source={"step": "s", "mat": "m"})
    g.labels["p_illum"] = g.src["step"].astype(np.float32)
    g.labels["p_mat"] = g.src["mat"].astype(np.float32)
    g.validate()
    return step, g


def test_coinciding_b_lifts_only_shadow_like_suppressed_nodes(tmp_path, monkeypatch):
    from edge_pipeline import cues as CU
    from edge_pipeline.resolvers import coinciding_b as CB
    stem = next(s for s, r in SRC.split_table().items() if r["split"] == "train")
    step, g = scene()
    lab, _ = CU.contours(step)
    c1, c2 = int(lab[5, 2]), int(lab[20, 2])
    np.savez_compressed(tmp_path / f"{stem}.npz", ids=np.array([c1, c2]), logit=np.array([-1.0, 1.0]))
    (tmp_path / "thresholds.json").write_text(json.dumps(dict(thresholds={}, npz_sha256={stem: file_sha256(tmp_path / f"{stem}.npz")})))
    monkeypatch.setattr(CB, "CACHE", tmp_path)
    ev = EvidenceStore(g.shape, g.n)
    ev.put("step.raw", step, {"source": "test"})
    r = CB.CoincidingB(CB.CoincidingBParams(cache_sha256=file_sha256(tmp_path / "thresholds.json")))
    g2, res = r.apply(g, ev, RunContext(stem, "a" * 64, g.shape))
    sup = PO.suppressed(g, 2.0)
    on1, on2 = lab[g.rr, g.cc] == c1, lab[g.rr, g.cc] == c2
    lift = PO.lifted(g2, "coinciding_b")
    assert np.array_equal(lift, sup & on1) and lift.any() and not (lift & on2).any()
    for k in ("p_illum", "p_mat"):
        assert np.array_equal(g2.labels[k], g.labels[k])           # no label changes: material evidence kept
    cfg = dataclasses.replace(PO.PolicyConfig(), lift_subtraction="coinciding_b")
    eff = PO.effective_suppressed(g2, cfg)
    assert np.array_equal(eff, sup & ~on1)                          # the lifted nodes relax, contour 2 stays suppressed
    assert np.array_equal(PO.effective_suppressed(g2, PO.PolicyConfig()), sup)
    with pytest.raises(ValueError):
        CB.CoincidingB(CB.CoincidingBParams(cache_sha256="0" * 64)).apply(g, ev, RunContext(stem, "a" * 64, g.shape))
    assert CB.CoincidingB.affects_regions is False


def test_lift_field_hashed_only_when_set():
    cfg = CF.load(ROOT / "configs" / "illum_only_regions_v1.yaml")
    assert "lift_subtraction" not in CF.hash_payload(cfg)["policy"]
    c2 = dataclasses.replace(cfg, policy=dataclasses.replace(cfg.policy, lift_subtraction="coinciding_b"))
    assert CF.hash_payload(c2)["policy"]["lift_subtraction"] == "coinciding_b" and CF.config_hash(c2) != CF.config_hash(cfg)
