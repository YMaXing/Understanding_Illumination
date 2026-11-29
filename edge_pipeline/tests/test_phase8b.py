"""Phase 8b: builder v3 (greedy additive edge contraction), the split tracer, and the lighting-safe linking pieces.
Synthetic cases; no labels, no image files."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from edge_pipeline import config as CF
from edge_pipeline import linking as LK
from edge_pipeline import policy as PO
from edge_pipeline import regions as RE
from edge_pipeline import split_trace as ST

ROOT = Path(__file__).resolve().parents[1]
V3 = dataclasses.replace(PO.RegionBuilderParams(), version="3.0", merge_rule="gaec", beta=1.0)


def flat_image(levels: dict, units: np.ndarray):
    """An Image whose pixels in unit k have log-RGB levels[k] (noise-free, ISD (1, 1, 1)/√3)."""
    H, W = units.shape
    img = np.zeros((H, W, 3))
    for k, lv in levels.items():
        img[units == k] = np.exp(lv)
    isd = np.full((H, W, 3), 1 / np.sqrt(3))
    return RE.Image(img, isd, [(0.0, 0.0)] * 3, 65000)


def strip_units(n=4, w=10, H=20):
    return np.repeat(np.arange(1, n + 1, dtype=np.int32), w)[None].repeat(H, 0)


def test_v1_v2_hashes_unchanged_by_v3_fields():
    for name in ("working_default_regions_v1", "illum_only_regions_v1", "working_default_nolap_regions_v1"):
        cfg = CF.load(ROOT / "configs" / f"{name}.yaml")
        assert "merge_rule" not in CF.hash_payload(cfg)["policy"]["regions"]["builder"]
    assert not set(PO.V3_FIELDS) & set(RE.region_params(PO.RegionBuilderParams()))
    assert set(PO.V3_FIELDS) <= set(RE.region_params(V3))


def test_v3_source_needs_gaec():
    cfg = CF.load(ROOT / "configs" / "working_default_regions_v1.yaml")
    bad = dataclasses.replace(cfg.policy, regions=dataclasses.replace(cfg.policy.regions, source="region_builder_v3"))
    with pytest.raises(PO.PolicyError):
        bad.validate()


def test_gaec_merges_similar_uncovered_and_respects_repulsion():
    units = strip_units()
    im = flat_image({1: [5.0, 5.0, 5.0], 2: [5.0, 5.01, 4.99], 3: [5.0, 5.6, 4.4], 4: [5.0, 5.6, 4.41]}, units)
    mat = np.zeros(units.shape, bool)
    prm = dataclasses.replace(V3, beta=1.0)
    o = RE.build(units, mat, None, None, im, prm, False)
    assert o.s2[0, 0] == o.s2[0, 10] and o.s2[0, 20] == o.s2[0, 30] and o.s2[0, 10] != o.s2[0, 20]
    assert (o.merge_log[:, 4] == 0).all() and len(o.merge_log) == 2
    mat[:10, 10] = True                                           # a contour along half the 1 | 2 boundary (covers 12 of 20 px)
    o2 = RE.build(units, mat, None, None, im, dataclasses.replace(prm, beta=8.0), False)
    assert o2.s2[0, 0] != o2.s2[0, 10]
    o3 = RE.build(units, mat, None, None, im, dataclasses.replace(prm, beta=0.0), False)
    assert o3.s2[0, 0] == o3.s2[0, 10]


def test_gaec_sums_edges_to_a_common_neighbour():
    # 2x2 blocks: 1 2 / 3 4. Edges 1-3 and 2-4 attract; after 1+2 merge, (1,2)-(3,4) must carry A_13 + A_24 and R_13 + R_24.
    units = np.ones((20, 20), np.int32)
    units[:10, 10:] = 2
    units[10:, :10] = 3
    units[10:, 10:] = 4
    im = flat_image({1: [5, 5, 5], 2: [5, 5, 5], 3: [5, 5.02, 4.98], 4: [5, 5.02, 4.98]}, units)
    R = RE.rag(units, np.zeros(units.shape, bool))
    st = RE.unit_stats(units, im, V3)
    rep, log, _ = RE.merge_gaec(units, R, im, V3, st)
    assert len(np.unique(rep[1:])) == 1 and len(log) == 3
    AR = RE.gaec_weights(R, st, V3)
    assert (AR[:, 1] == 0).all() and (AR[:, 0] > 0).all()


def test_split_trace_direct_and_inherited():
    """Units 1 | 2 | 3 in strips; v1 merges nothing across keep_split edges. A material contour on the 1|2 boundary only."""
    units = strip_units(3)
    im = flat_image({1: [5, 5, 5], 2: [5.4, 5.4, 5.4], 3: [5.4, 5.4, 5.4]}, units)
    mat = np.zeros(units.shape, bool)
    mat[:, 9] = True
    prm = PO.RegionBuilderParams()
    o = RE.build(units, mat, None, None, im, prm, False)
    tr = ST.Tracer(o, units, mat, im, RE.unit_core(units, im, prm), prm, "v1")
    tr.replay({(int(min(o.s2[0, 0], o.s2[0, 15])), int(max(o.s2[0, 0], o.s2[0, 15])))})
    p = dict(type="i", w4=1.0, edge_pos=6.0, q=dict(a_row=10, a_col=4, b_row=10, b_col=15, half_a=1, half_b=1))
    cls, rec = tr.classify(p, {})
    assert cls == "a" and rec["direct"] and rec["last_outcome"] == 1 and rec["log_consistent"]
    p2 = dict(p, edge_pos=0.5)                                     # crossing far from the annotated edge: direct, not (a)
    cls2, rec2 = tr.classify(p2, {})
    assert cls2 in ("b3", "b4") and rec2["direct"]


def test_guarded_groups_skip_a_cannot_pair():
    links = {(1, 2): 3, (2, 3): 2, (3, 4): 1}
    g, info = LK.guarded_groups(4, links, 1, {1: {3}, 3: {1}})
    assert g[1] == g[2] and g[3] != g[1] and g[3] == g[4] and info["links_skipped_guard"] == 1
    g2, _ = LK.guarded_groups(4, links, 2, {})
    assert g2[1] == g2[2] == g2[3] and g2[4] != g2[1]


def test_lsafe_distance_conditions():
    K = 3
    N = LK.Nodes(np.ones((2, 2), np.int32), np.zeros(K + 1), np.zeros(K + 1, np.int64), np.ones(K + 1, bool),
                 np.zeros((K + 1, 3)), np.zeros((K + 1, 3)), np.zeros((K + 1, 3, 3)), np.zeros(K + 1), np.full(K + 1, 1e-4))
    n = np.array([0.6, 0.58, 0.55])
    n /= np.linalg.norm(n)
    N.isd[1:] = n
    N.level[1] = [-1, -1, -1]
    N.level[2] = N.level[1] + 0.5 * n                             # a lightness (along-ISD) step: D_mu = 0, |Δ·n̄| = 0.5
    N.level[3] = N.level[1] + 0.02 * n                            # nearly the same
    D = LK.lsafe_distance(N, np.arange(1, 4), PO.RegionBuilderParams(), 0.1, 2.0)
    assert LK.pairwise_dmu(N, np.arange(1, 4), PO.RegionBuilderParams())[0, 1] == 0.0
    assert D[0, 1] == pytest.approx(5.0) and D[0, 2] <= 1.0


# ---------------------------------------------------------------- Phase 8c: cue helpers
def test_cues_auc_mode_and_logistic():
    from edge_pipeline import cues as CU
    assert CU.auc([2, 3], [1, 1]) == 1.0 and CU.auc([1], [1]) == 0.5 and CU.auc([0], [1, 2]) == 0.0
    assert CU.auc([2, 0], [1], [3, 1], [1]) == pytest.approx(0.75)
    x = np.r_[np.full(10, -0.7), np.full(3, -2.0)]
    m, s = CU.kde_mode(x, np.ones(len(x)))
    assert abs(m + 0.7) <= 0.002 and s < 0.01
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 2))
    y = (X[:, 0] + 0.1 * rng.normal(size=400) > 0).astype(float)
    w, b = CU.fit_logistic(X, y, 1.0)
    assert w[0] > 2 and abs(w[1]) < 0.5


def test_cues_crossing_preserved_vs_changed():
    """A horizontal step contour crossing a vertical material line: equal along-n steps on both sides give 0; different
    steps give their difference."""
    from edge_pipeline import cues as CU
    lab = np.zeros((40, 40), np.int64)
    lab[20, 5:35] = 1
    mat = np.zeros((40, 40), bool)
    mat[:, 20] = True
    sp = np.full((40, 40), -0.5)
    assert CU.crossing_values(lab, [1], mat, sp)[1][0] == pytest.approx(0.0)
    sp[:, 21:] = -0.2
    assert CU.crossing_values(lab, [1], mat, sp)[1][0] == pytest.approx(0.3)


# ---------------------------------------------------------------- Phase 8d (revised): builder v4 tiered (V2 / V3)
def tiered_scene(seed=0):
    rng = np.random.default_rng(seed)
    units = (np.arange(48)[:, None] // 8 * 6 + np.arange(48)[None] // 8 + 1).astype(np.int32)
    lv = {k: np.array([5.0, 5.0, 5.0]) + rng.normal(0, 0.02, 3) - (0.8 if (k - 1) // 6 >= 3 else 0.0) / np.sqrt(3) for k in range(1, 37)}
    im = flat_image(lv, units)
    mat = np.zeros(units.shape, bool)
    mat[:, 24] = True
    mat[8:16, 8] = True
    relaxed = np.zeros(units.shape, bool)
    relaxed[24, :] = True
    pr, pc = np.nonzero(relaxed)
    pts = dict(pr=pr[::8], pc=pc[::8], depth=np.full(len(pr[::8]), -0.8), contour=np.ones(len(pr[::8]), int),
               dark_r=pr[::8] + 3, dark_c=pc[::8], group3=np.zeros(len(pr[::8]), int))
    return units, im, mat, dict(relaxed=relaxed, h29=mat, rho=dict(rho=-0.8, anchor=99.0, pts=pts, sha256="x"))


@pytest.mark.parametrize("v3", [None, 0.5])
def test_tiered_respects_cannot_links_and_is_deterministic(v3):
    units, im, mat, extra = tiered_scene()
    prm = dataclasses.replace(PO.RegionBuilderParams(), version="4.0", merge_rule="tiered", L_min=8, phi=0.5, v3_delta_rho=v3)
    o1 = RE.build(units, mat, None, None, im, prm, False, extra=extra)
    o2 = RE.build(units, mat, None, None, im, prm, False, extra=extra)
    assert np.array_equal(o1.s2, o2.s2) and np.array_equal(o1.merge_log, o2.merge_log) and np.array_equal(o1.cannot_added, o2.cannot_added)
    reg = {int(u): int(o1.s2[units == u][0]) for u in np.unique(units)}
    for (u, v, _, _, ks), ad in zip(o1.rag, o1.cannot_added):
        if ks or ad:
            assert reg[int(u)] != reg[int(v)]
    assert o1.s2[0, 0] != o1.s2[0, 40]
    assert "region/cannot_added" in o1.arrays()


def test_v1_v3_hashes_unchanged_by_v4_fields():
    assert CF.config_hash(CF.load(ROOT / "configs" / "phase8b" / "illum_only_regions_v3_b2.yaml")) == \
        "1772390cfdfa011eb4c938356872258d1f984204adfc5c5cbf8a20741e408bb9"
    assert not {"s1_tau_g", "tier1_dpar", "v3_delta_rho"} & set(RE.region_params(PO.RegionBuilderParams()))


# ---------------------------------------------------------------- Phase 8e
def test_gbt_and_lr_fit_separable_data():
    from edge_pipeline import shadow_score as SS
    rng = np.random.default_rng(0)
    V = rng.normal(size=(600, len(SS.FEATURES)))
    y = (V[:, 0] - 0.5 * V[:, 2] > 0).astype(float)
    V[rng.uniform(size=V.shape) < 0.05] = np.nan
    for kind in ("lr", "gbt"):
        m = SS.fit(kind, V, y)
        from edge_pipeline import cues as CU
        s = SS.score(m, V)
        assert CU.auc(s[y == 1], s[y == 0]) > 0.9, kind
        imp = SS.importances(m)
        assert max(imp, key=imp.get) == "match"


def test_tiered_v1_order_without_repair_equals_v1():
    units, im, mat, extra = tiered_scene(1)
    p1 = dataclasses.replace(PO.RegionBuilderParams(), L_min=8, phi=0.5)
    pt = dataclasses.replace(p1, version="4.0", merge_rule="tiered", order="v1", repair=False)
    assert np.array_equal(RE.build(units, mat, None, None, im, p1, False).s2, RE.build(units, mat, None, None, im, pt, False, extra=extra).s2)


def test_sun_directions_and_a_cast_shadow():
    from edge_pipeline import sun as SU
    S, el, az = SU.directions()
    assert (S @ SU.UP >= -1e-12).all() and np.allclose(np.linalg.norm(S, axis=1), 1)
    # a floor at depth rising with the row, a box in front of it; sun from the upper left behind the camera
    h, w = 60, 80
    D = np.full((h, w), 5.0)
    D[20:30, 30:40] = 3.0
    s = np.array([0.0, -0.6, -0.8])
    s /= np.linalg.norm(s)
    m = SU.shadow_mask(D, np.zeros((h, w), bool), s, 60.0, w / 2, h / 2)
    assert not m[20:30, 30:40].any() and m.any()
