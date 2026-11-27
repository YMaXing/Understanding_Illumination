"""Harness (Phase 4): legacy cells = the frozen armb2.cells_of, skeleton length rule, calibration choice, paired
combinations, type filter."""

import numpy as np
import pytest

from edge_pipeline import harness as HA
from edge_pipeline import labels as LB
from edge_pipeline import sources as SRC


def frozen():
    SRC.ie_path()
    import armb2 as AB
    import candidates_v2 as CV
    return AB, CV


def synthetic_pairs(rng, shape, n=30):
    H, W = shape
    out = []
    for k in range(n):
        a = rng.integers(5, [H - 5, W - 5])
        b = np.clip(a + rng.integers(-12, 13, 2), 2, [H - 3, W - 3])
        q = dict(t=str(k), type="ibm"[k % 3], a_row=float(a[0]), a_col=float(a[1]), b_row=float(b[0]), b_col=float(b[1]),
                 half_a=2.0, half_b=2.0)
        L = float(np.hypot(*(b - a)))
        out.append(dict(t=str(k), type=q["type"], q=q, w4=float(rng.uniform(0.01, 0.5)), edge_pos=float(rng.uniform(0, L))))
    return out


def test_legacy_cells_equal_frozen_cells_of():
    AB, CV = frozen()
    rng = np.random.default_rng(0)
    for _ in range(8):
        H, W = rng.integers(40, 90, 2)
        mask = np.zeros((H, W), bool)
        for _ in range(rng.integers(1, 5)):                  # a few line segments of random length
            r, c0 = rng.integers(3, H - 3), rng.integers(0, W - 10)
            mask[r, c0:c0 + rng.integers(3, 40)] = True
        gw = rng.uniform(0, 1, (H, W)).astype(np.float32)
        P = synthetic_pairs(rng, (H, W))
        ref, _ = AB.cells_of(mask, {p["t"]: {"edge_pos": p["edge_pos"]} for p in P}, {p["t"]: p["q"] for p in P}, gw)
        got = HA.legacy_cells(mask, CV.w_illum(mask, 2.0, 1.0), gw, P)
        for t, c in ref.items():
            assert all(got[t][k] == c[k] for k in ("wrel", "wrel_long", "harm", "relax", "relax_long")), t


def test_skeleton_ends_and_length():
    Z = np.zeros((20, 60), bool)
    Z[8:13, 10:40] = True                                   # a 30 x 5 band
    lab, n, cnt, e = HA.skeleton_components(Z)
    assert n == 1 and e[1] == 2 and 20 <= cnt[1] <= 30
    Z2 = np.zeros((10, 10), bool)
    Z2[4, 4] = True                                         # an isolated pixel: 1 skeleton pixel, 2 ends
    _, _, cnt2, e2 = HA.skeleton_components(Z2)
    assert cnt2[1] == 1 and e2[1] == 2
    short = np.zeros((20, 40), bool)
    short[8:13, 10:24] = True                               # 14 x 5: skeleton < 16, long only with an end correction
    _, _, cs, es = HA.skeleton_components(short)
    assert not HA.long_map(short, 0.0).any() and cs[1] < 16
    assert HA.long_map(short, 8.0)[short].all()
    assert not HA.long_map(short, 8.0)[~short].any()


def test_end_correction_required():
    if HA.C_END is None:
        with pytest.raises(HA.HarnessError):
            HA.end_correction(None)
    assert HA.end_correction(2.5) == 2.5


def test_choose_c_ties_to_smallest():
    t = [dict(c=0.0, agree=0.8), dict(c=0.5, agree=0.9), dict(c=1.0, agree=0.9), dict(c=1.5, agree=0.85)]
    assert HA.choose_c(t) == 0.5


def test_calibration_agreement_counts():
    comps = [dict(cnt=np.array([10.0, 20.0]), ends=np.array([2.0, 2.0]), p_long=np.array([30, 50]), p_short=np.array([20, 0]))]
    tab = {r["c"]: r for r in HA.calibration_agreement(comps, [0.0, 3.0])}
    assert tab[0.0]["agree"] == pytest.approx((20 + 50) / 100)       # comp 1 short, comp 2 long
    assert tab[3.0]["agree"] == pytest.approx((30 + 50) / 100)       # 10 + 6 = 16: both long


def test_combo_table_is_linear_and_paired():
    rng = np.random.default_rng(1)
    mk = lambda: {f: {k: np.c_[rng.uniform(0, 1, 6), np.full(6, 2.0)] for k in ("w", "u")} for f in HA.FORMS}
    A, B, C_, D = mk(), mk(), mk(), mk()
    idx = HA.boot_index(6)
    inter = HA.combo_table([(1.0, A), (-1.0, B), (-1.0, C_), (1.0, D)], idx)
    d1, d2 = HA.delta_table(A, B, idx), HA.delta_table(C_, D, idx)
    for f in HA.FORMS:
        assert inter[f]["w"]["value"] == pytest.approx(d1[f]["w"]["value"] - d2[f]["w"]["value"])
    assert "D_pf_0.25" in inter and "D_cont_0.5" in inter
    bad = mk()
    bad["recall_pf"]["w"][:, 1] = 3.0
    with pytest.raises(HA.HarnessError):
        HA.delta_table(A, bad, idx)


def test_type_filter():
    assert LB.type_filter("i") and LB.type_filter("b") and LB.type_filter("m")
    assert not LB.type_filter("s") and not LB.type_filter("d")
    with pytest.raises(LB.LabelError):
        LB.type_filter("x")
