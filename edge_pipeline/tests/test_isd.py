"""Phase 6 Part A: the bundle ISD field = material_edges' own input normalisation, oriented to a positive sum."""

import numpy as np

from edge_pipeline import adapters as AD


def test_isd_field_unit_positive_and_detector_normalisation():
    rng = np.random.default_rng(0)
    raw = (rng.standard_normal((20, 30, 3)) * 30000).astype(np.float32)
    n = AD.isd_field(raw)
    assert n.dtype == np.float32 and n.shape == raw.shape
    assert np.abs(np.linalg.norm(n.astype(np.float64), axis=-1) - 1).max() <= 1e-6
    assert (n.astype(np.float64).sum(-1) > 0).all()
    u = raw.astype(np.float64)
    u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)        # material_edges.boundary_strength
    u32 = u.astype(np.float32)
    assert np.array_equal(np.abs(n), np.abs(u32))                            # only the sign may change
    flip = u.sum(-1) < 0
    assert np.array_equal(n[flip], -u32[flip]) and np.array_equal(n[~flip], u32[~flip])
