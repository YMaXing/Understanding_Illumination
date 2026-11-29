"""Phase 8j (parallel): the adaptive band and extra material evidence. Synthetic; no labels."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from edge_pipeline import config as CF
from edge_pipeline import policy as PO
from edge_pipeline.graph import EdgeGraph

ROOT = Path(__file__).resolve().parents[1]


def scene():
    step = np.zeros((60, 60), bool)
    step[10, 5:55] = True                     # contour 1
    step[40, 5:55] = True                     # contour 2
    g = EdgeGraph.from_masks(step, np.zeros_like(step), node_source={"step": "s", "mat": "m"})
    g.labels["p_illum"] = g.src["step"].astype(np.float32)
    g.validate()
    return g


def test_adaptive_band_uses_each_nodes_radius():
    g = scene()
    r = np.where(g.rr == 10, 3.0, 12.0).astype(np.float32)
    cfg = dataclasses.replace(PO.PolicyConfig(), band="adaptive", band_cache_sha256="x")
    w = PO.evaluate(g, np.ones(g.shape, np.float32), cfg, aux=dict(node_radius=r)).w
    assert w[10 + 3, 30] < 0.5 and w[10 + 6, 30] == 1.0             # radius 3: relaxed at 3 px, nothing by 6 (> 3 + 2)
    assert w[40 - 12, 30] < 0.5 and w[40 - 15, 30] == 1.0           # radius 12: relaxed at 12 px, nothing beyond 14
    fixed = PO.evaluate(g, np.ones(g.shape, np.float32), PO.PolicyConfig()).w
    r2 = np.full(g.n, 2.0, np.float32)
    cfg2 = dataclasses.replace(cfg, weight=dataclasses.replace(cfg.weight, sigma=2.0 / 3.0))
    assert np.array_equal(PO.evaluate(g, np.ones(g.shape, np.float32), cfg, aux=dict(node_radius=r2)).w,
                          PO.evaluate(g, np.ones(g.shape, np.float32), dataclasses.replace(cfg2, band="fixed")).w)
    assert not np.array_equal(fixed, PO.evaluate(g, np.ones(g.shape, np.float32), cfg, aux=dict(node_radius=r2)).w)
    with pytest.raises(PO.PolicyError):
        PO.evaluate(g, np.ones(g.shape, np.float32), cfg)


def test_extra_material_suppresses_and_fields_hash_only_when_set():
    g = scene()
    occ = np.zeros(g.shape, bool)
    occ[11, 5:20] = True                      # alongside part of contour 1
    cfg = dataclasses.replace(PO.PolicyConfig(), extra_material="occlusion")
    a, sup = PO.illum_a(g, cfg, dict(extra_material=occ))
    assert sup[(g.rr == 10) & (g.cc < 20)].all() and not sup[(g.rr == 10) & (g.cc > 25)].any() and not sup[g.rr == 40].any()
    base = CF.load(ROOT / "configs" / "illum_only_regions_v1.yaml")
    pol = CF.hash_payload(base)["policy"]
    assert not {"band", "band_cache_sha256", "extra_material"} & set(pol)
