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


def test_pinned_adaptive_band():
    g = scene()
    one = np.ones(g.shape, np.float32)
    cfg = dataclasses.replace(PO.PolicyConfig(), band="adaptive", band_cache_sha256="x")
    ns = np.where(g.rr == 10, 2.0, 16.0).astype(np.float32)
    ns[(g.rr == 40) & (g.cc < 12)] = 4.0                          # contour 2: 7 nodes at 4, 43 at 16 -> median 16
    w = PO.evaluate(g, one, cfg, aux=dict(node_sigma=ns)).w
    assert w[12, 30] < 0.5 and w[13, 30] > 0.5 and w[10 + 5, 30] == 1.0   # σ* 2: the 8i band (2 full, nothing beyond 4)
    assert w[40 - 16, 30] < 0.5 and w[40 - 19, 30] == 1.0         # σ* 16: full relax to 16, nothing beyond 18
    k = PO.adaptive_kernel(np.array([0, 2, 3, 4, 4.01], np.float32), 2.0, 1.0)
    assert np.allclose(k, [1, 1, np.exp(-0.5), np.exp(-2), 0])
    k = PO.adaptive_kernel(np.array([3.0], np.float32), 2.0)
    assert np.allclose(k, np.exp(-1 / (2 * (2 / 3) ** 2)))
    ns2 = ns.copy()
    ns2[g.rr == 40] = np.nan                                      # no σ*_node on a contour -> 2
    assert PO.contour_sigma(g, np.ones(g.n, np.float32), ns2)[g.rr == 40].max() == 2
    with pytest.raises(PO.PolicyError):
        PO.evaluate(g, one, cfg)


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
