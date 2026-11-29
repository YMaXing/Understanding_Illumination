"""Phase 8i (parallel): min_relax_len (relax only long step contours). Synthetic; no labels."""

import dataclasses
from pathlib import Path

import numpy as np

from edge_pipeline import config as CF
from edge_pipeline import policy as PO
from edge_pipeline.graph import EdgeGraph

ROOT = Path(__file__).resolve().parents[1]


def test_min_relax_len_drops_only_short_contours_and_is_hashed_only_when_set():
    step = np.zeros((30, 40), bool)
    step[5, 2:30] = True                      # 28 px
    step[20, 2:12] = True                     # 10 px
    g = EdgeGraph.from_masks(step, np.zeros_like(step), node_source={"step": "s", "mat": "m"})
    g.labels["p_illum"] = g.src["step"].astype(np.float32)
    g.validate()
    cfg = PO.PolicyConfig()
    a0, _ = PO.illum_a(g, cfg)
    a1, _ = PO.illum_a(g, dataclasses.replace(cfg, min_relax_len=16))
    long_ = g.rr == 5
    assert a0.sum() == 38 and np.array_equal(a1 == 1, long_)
    w = np.ones(step.shape, np.float32)
    assert np.array_equal(PO.evaluate(g, w, dataclasses.replace(cfg, min_relax_len=16)).relaxed, g.raster(long_, False, bool))
    base = CF.load(ROOT / "configs" / "illum_only_regions_v1.yaml")
    assert "min_relax_len" not in CF.hash_payload(base)["policy"]
    c2 = dataclasses.replace(base, policy=dataclasses.replace(base.policy, min_relax_len=16))
    assert CF.config_hash(c2) != CF.config_hash(base)
