"""Phase 8a Part A: region builder v2 (junction-aware coverage). Synthetic cases; no labels, no image files."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from edge_pipeline import config as CF
from edge_pipeline import policy as PO
from edge_pipeline import regions as RE

ROOT = Path(__file__).resolve().parents[1]
V1_HASHES = {"working_default_regions_v1": "158f9816d6aa288a0ea8c8df615e7077d637cc86034ec13b405f9544d12f197d",
             "illum_only_regions_v1": "a515f4b52c3bd528ceac9adfd56bb3ca30210f05c858d6742fee85fc30b69124",
             "working_default_nolap_regions_v1": "53cab9f18f835051e7f9231fb053df12a8d4161dadb0eb3118c8452853701bde"}
V2 = dataclasses.replace(PO.RegionBuilderParams(), version="2.0", coverage="junction_v2", theta_tol_deg=30.0)


@pytest.mark.parametrize("name", sorted(V1_HASHES))
def test_v1_config_hashes_unchanged(name):
    assert CF.config_hash(CF.load(ROOT / "configs" / f"{name}.yaml")) == V1_HASHES[name]


def test_v1_region_params_omit_v2_fields_and_v2_keeps_them():
    assert not set(PO.V2_FIELDS) & set(RE.region_params(PO.RegionBuilderParams()))
    assert set(PO.V2_FIELDS) <= set(RE.region_params(V2))


def test_source_and_coverage_must_agree():
    cfg = CF.load(ROOT / "configs" / "working_default_regions_v1.yaml")
    bad = dataclasses.replace(cfg.policy, regions=dataclasses.replace(cfg.policy.regions, source="region_builder_v2"))
    with pytest.raises(PO.PolicyError):
        bad.validate()


@pytest.mark.parametrize("shape,want", [((7, 1), np.pi / 2), ((1, 7), 0.0)])
def test_tangent_of_straight_chains(shape, want):
    units = np.ones((20, 20), np.int32)
    if shape == (7, 1):
        units[:, 10:] = 2                                     # vertical boundary: Γ is the column 9
    else:
        units[10:, :] = 2                                     # horizontal boundary: Γ is the row 9
    T = RE.gamma_triples(units)
    phi, ok = RE.gamma_tangent(T, units.shape, 3)
    assert ok.all()
    assert np.allclose(np.abs(np.mod(phi - want + np.pi / 2, np.pi) - np.pi / 2), 0, atol=1e-12)


def test_tangent_of_a_diagonal_staircase():
    rr, cc = np.mgrid[:30, :30]
    units = np.where(cc > rr, 2, 1).astype(np.int32)
    T = RE.gamma_triples(units)
    phi, ok = RE.gamma_tangent(T, units.shape, 3)
    inner = (T[:, 2] // 30 > 4) & (T[:, 2] // 30 < 25)
    assert ok[inner].all()
    assert np.allclose(np.abs(np.mod(phi[inner] - np.pi / 4 + np.pi / 2, np.pi) - np.pi / 2), 0, atol=1e-9)


def junction():
    """Units 1 | 2 split by a vertical boundary (columns 14 / 15). Material nodes: a horizontal contour (normal angle π/2)
    crossing the boundary at row 10, and a vertical contour (normal angle 0) along the boundary in rows 25-34."""
    units = np.ones((40, 30), np.int32)
    units[:, 15:] = 2
    mat = np.zeros_like(units, bool)
    theta = np.zeros(units.shape, np.float32)
    mat[10, :] = True
    theta[10, :] = np.pi / 2
    mat[25:35, 15] = True
    theta[25:35, 15] = 0.0
    return units, mat, theta


def test_crossing_contour_stops_covering_but_a_running_one_still_does():
    units, mat, theta = junction()
    R1 = RE.rag(units, RE.covered_mask(mat, None, PO.RegionBuilderParams(), False))
    R2, info = RE.rag_v2(units, mat, theta, V2)
    assert R1[0, 2] == R2[0, 2] == 40                        # |Γ_12|
    # v1: rows 8-12 (the crossing, within 2 px) and rows 24-35 (column 15 is 1 px from Γ: √(1 + 1) ≤ 2, √(1 + 4) > 2)
    assert R1[0, 3] == 5 + 12
    # v2: only the running contour covers
    assert R2[0, 3] == 12
    assert info["n_covered_v1_rule"] == R1[0, 3]


def test_tol_90_equals_v1_everywhere():
    rng = np.random.default_rng(0)
    units = (np.arange(60)[:, None] // 12 * 5 + np.arange(70)[None] // 14 + 1).astype(np.int32)
    units[rng.uniform(size=units.shape) < 0.02] = 1             # ragged boundaries and junctions
    mat = rng.uniform(size=units.shape) < 0.05
    theta = rng.uniform(0, np.pi, units.shape).astype(np.float32)
    p90 = dataclasses.replace(V2, theta_tol_deg=90.0)
    R1 = RE.rag(units, RE.covered_mask(mat, None, PO.RegionBuilderParams(), False))
    R2, _ = RE.rag_v2(units, mat, theta, p90)
    assert np.array_equal(R1, R2)
    R3, _ = RE.rag_v2(units, mat, theta, V2)
    assert np.array_equal(R3[:, :3], R1[:, :3]) and (R3[:, 3] <= R1[:, 3]).all() and (R3[:, 3] < R1[:, 3]).any()


def test_disk_offsets_match_dist_to():
    m = np.zeros((11, 11), bool)
    m[5, 5] = True
    reach = PO.dist_to(m) <= 2.0
    off = {(r - 5, c - 5) for r, c in zip(*np.nonzero(reach))}
    assert off == set(RE.disk_offsets(2.0))
