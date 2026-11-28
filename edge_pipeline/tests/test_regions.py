"""Region builder spec v1 on synthetic data: Gamma / coverage / keep_split, constrained merge (cannot-link, appearance
veto, determinism), masks, pair-end majority mapping, and the config additions (hash unchanged when unused)."""

import dataclasses

import numpy as np
import pytest

from edge_pipeline import config as CF
from edge_pipeline import policy as PO
from edge_pipeline import region_eval as RV
from edge_pipeline import regions as RE
from edge_pipeline import sources as SRC


def scene(colors=((1000, 1000, 1000), (1000, 1000, 1000), (3000, 800, 500))):
    """Three vertical 20 x 20 units; unit k has a flat colour."""
    H, W = 20, 60
    units = np.zeros((H, W), np.int32)
    img = np.zeros((H, W, 3), np.uint16)
    for k in range(3):
        units[:, 20 * k:20 * (k + 1)] = k + 1
        img[:, 20 * k:20 * (k + 1)] = colors[k]
    rng = np.random.default_rng(0)
    img = np.clip(img.astype(np.float64) * (1 + 0.002 * rng.standard_normal(img.shape)), 1, 60000).astype(np.uint16)
    isd = np.ones((H, W, 3)) / np.sqrt(3)
    im = RE.Image(img, isd, [(0.5, 4.0)] * 3, 65000.0)
    return units, im


def test_gamma_is_one_sided_and_coverage_counts():
    units, _ = scene()
    mat = np.zeros(units.shape, bool)
    mat[:5, 19] = True                                    # 5 px of material on the 1|2 boundary
    R = RE.rag(units, RE.dist_to(mat) <= 2.0)
    e = {(int(u), int(v)): (int(g), int(c)) for u, v, g, c in R}
    assert set(e) == {(1, 2), (2, 3)}
    assert e[(1, 2)][0] == 20 and e[(2, 3)][0] == 20        # one pixel per boundary row (lower-id side)
    assert e[(1, 2)][1] == 7 and e[(2, 3)][1] == 0          # rows 0..6 lie within 2 px of the 5 material pixels
    prm = PO.RegionBuilderParams(L_min=16, phi=0.3)
    assert RE.cannot_links(R, prm).tolist() == [True, False]          # 7 / 20 >= 0.3
    assert RE.cannot_links(R, dataclasses.replace(prm, phi=0.5)).tolist() == [False, False]


def test_merge_respects_cannot_link_and_veto():
    units, im = scene()
    prm = PO.RegionBuilderParams(core_band_px=1.0, min_core_px=1)
    mat = np.zeros(units.shape, bool)
    out = RE.build(units, mat, None, None, im, prm, False)
    # units 1 and 2 have the same colour and merge; unit 3 differs chromatically and is vetoed
    assert out.stats["n_regions"] == 2 and out.stats["n_merge"] == 1 and out.stats["n_appearance_veto"] >= 1
    assert np.array_equal(out.s2 == out.s2[0, 0], units <= 2)
    mat[:, 19] = True                                     # a full material boundary between 1 and 2: cannot-link
    out2 = RE.build(units, mat, None, None, im, prm, False)
    assert out2.stats["n_regions"] == 3 and out2.stats["n_cannot_link"] >= 1 and out2.stats["n_merge"] == 0
    off = RE.build(units, np.zeros(units.shape, bool), None, None, im, dataclasses.replace(prm, appearance_veto=False), False)
    assert off.stats["n_regions"] == 1                    # without the veto and without cannot-links everything merges
    assert RE.build(units, mat, None, None, im, prm, False).content_hash() == out2.content_hash()


def test_masks():
    units, im = scene()
    prm = PO.RegionBuilderParams(core_band_px=1.0, min_core_px=1, A_min_frac=0.5)
    out = RE.build(units, np.zeros(units.shape, bool), None, None, im, prm, False)
    band = out.masks["band"]
    assert band[:, 38:42].all() and not band[:, 30].any()     # 2 px either side of the 2|3 crack (between cols 39 and 40)
    assert out.masks["small"][:, 45].all() and not out.masks["small"][:, 5].any()   # unit 3 alone is < half the image


def test_region_distance_ignores_shading():
    a = RE._finish(np.arange(10), np.log(np.array([1000.0, 800, 600])), np.ones(3) / np.sqrt(3), np.zeros(3), np.zeros((3, 3)), 0.0)
    b = RE._finish(np.arange(10), np.log(np.array([500.0, 400, 300])), np.ones(3) / np.sqrt(3), np.zeros(3), np.zeros((3, 3)), 0.0)
    prm = PO.RegionBuilderParams(texture_term="none")
    assert RE.region_distance(a, b, prm) == pytest.approx(0.0, abs=1e-9)   # a pure scaling along a neutral ISD


def test_end_label_majority_and_ties():
    lab = np.ones((9, 9), np.int32)
    lab[:, 5:] = 2
    assert RV.end_label(lab, 4, 4, 2) == 1                   # cols 2..6: three of 1, two of 2
    lab[:, 4] = 2
    assert RV.end_label(lab, 4, 4, 2) == 2
    lab2 = np.zeros((5, 5), np.int32)
    assert RV.end_label(lab2, 2, 2, 1) == -1                 # all masked: unassigned
    lab3 = np.ones((2, 4), np.int32)
    lab3[:, 2:] = 2
    assert RV.end_label(lab3, 0, 1, 2) == 1                  # tie (4 vs 4) goes to the smaller label


def test_config_additions_hash_only_when_used():
    wd = CF.load(SRC.ROOT / "configs" / "working_default.yaml")
    h0 = CF.config_hash(wd)
    pol = dataclasses.replace(wd.policy, regions=dataclasses.replace(wd.policy.regions, builder=PO.RegionBuilderParams(h=1.0)))
    assert CF.config_hash(dataclasses.replace(wd, policy=pol)) == h0          # builder params inert without a source
    pol2 = dataclasses.replace(wd.policy, regions=dataclasses.replace(wd.policy.regions, source="region_builder_v1"))
    h1 = CF.config_hash(dataclasses.replace(wd, policy=pol2))
    h2 = CF.config_hash(dataclasses.replace(wd, policy=dataclasses.replace(pol2, geometry_term=False)))
    assert len({h0, h1, h2}) == 3


def test_geometry_term_off():
    from edge_pipeline.graph import EdgeGraph
    rng = np.random.default_rng(5)
    raw = rng.random((30, 40)) < 0.05
    mat = rng.random((30, 40)) < 0.05
    g = EdgeGraph.from_masks(raw, mat)
    g.labels["p_illum"] = g.src["step"].astype(np.float32)
    g.labels["p_mat"] = g.src["mat"].astype(np.float32)
    gw = rng.uniform(0, 1, raw.shape).astype(np.float32)
    o = PO.evaluate(g, gw, PO.PolicyConfig(geometry_term=False))
    assert np.array_equal(o.w, np.clip(o.w_illum_term, 0.05, 1)) and (o.w_geom_term == 1).all()
