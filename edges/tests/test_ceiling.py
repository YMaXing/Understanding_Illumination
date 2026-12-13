"""Tests for edges/ceiling.py (metrics env):

    env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 uv run --offline --frozen --project metrics \
        python -m pytest -q -p no:cacheprovider edges/tests/test_ceiling.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edges import ceiling as CE        # noqa: E402
from edges import edge_profile as EP   # noqa: E402

N = np.array([0.60, 0.60, 0.53])
N = N / np.linalg.norm(N)
ASPHALT = np.array([7.90, 8.00, 8.05])
PAINT = np.array([8.60, 8.60, 8.60])
H = W = 161
CY = CX = 80


def render(logmap, seed=0):
    rng = np.random.default_rng(seed)
    L = logmap + rng.normal(scale=0.01, size=logmap.shape)
    return np.clip(np.round(np.exp(L)), 1, 65535).astype(np.uint16)


def run(img, ang=0.0, Rp=40, P=75, delta=0.06, m1=0.1, m2=0.1):
    isd = np.broadcast_to(N, img.shape).copy()
    b, chi, sat = CE.maps(img, isd)
    logI = np.log(np.maximum(img.astype(np.float64), 1.0)).astype(np.float32)
    L = CE.point_levels(logI, chi, sat.astype(np.float32), np.array([CY]), np.array([CX]), np.array([ang]))
    pools = CE.Pools(b, chi, sat, rmax=80)
    ell, npool = pools.ell(np.array([CY]), np.array([CX]), np.array([ang]), L["lo_c"], L["hi_c"], L["chi_ref"], Rp, delta, [P])
    return L, ell[:, 0], npool, CE.calls(L, ell[:, 0], m1, m2)


def base(level):
    return np.broadcast_to(level, (H, W, 3)).copy()


def test_bright_paint_band_on_lit_asphalt_is_material():
    m = base(ASPHALT)
    m[:, CX - 5:CX + 6] = PAINT
    L, ell, npool, c = run(render(m))
    assert L["cls"][0] == CE.CLS_BRIGHT_BAND
    assert npool[0] >= CE.MIN_POOL
    assert c[0] == CE.MATERIAL


def test_sunlit_gap_between_shadows_is_not_material():
    m = base(ASPHALT - 1.2 * N)                      # shadow everywhere
    m[:, CX - 5:CX + 6] = ASPHALT                    # a sunlit gap
    m[:, CX + 16:] = ASPHALT                         # lit asphalt elsewhere in the disc sets the ceiling
    L, ell, npool, c = run(render(m))
    assert L["cls"][0] == CE.CLS_BRIGHT_BAND
    assert L["ref"][0] < ell[0] - 0.1                # flanks below the ceiling
    assert c[0] == CE.NOT_MATERIAL


def test_dark_band_not_applicable():
    m = base(ASPHALT)
    m[:, CX - 3:CX + 4] = ASPHALT - 1.0 * N
    L, ell, npool, c = run(render(m))
    assert L["cls"][0] == CE.CLS_DARK_BAND
    assert c[0] == CE.NOT_APPLICABLE


def test_lit_asphalt_to_paint_step_is_material_and_shadow_step_is_not():
    m = base(ASPHALT)
    m[:, CX:] = PAINT
    L, ell, npool, c = run(render(m))
    assert L["cls"][0] == CE.CLS_STEP
    assert c[0] == CE.MATERIAL
    m = base(ASPHALT)
    m[:, CX:] = ASPHALT - 1.2 * N
    L, ell, npool, c = run(render(m))
    assert L["cls"][0] == CE.CLS_STEP
    assert not L["plus_bright"][0]                   # the lit side is on the minus side
    assert c[0] == CE.NOT_MATERIAL


def test_several_points_at_once_match_one_by_one():
    m = base(ASPHALT)
    m[:, CX:] = PAINT
    img = render(m)
    isd = np.broadcast_to(N, img.shape).copy()
    b, chi, sat = CE.maps(img, isd)
    logI = np.log(np.maximum(img.astype(np.float64), 1.0)).astype(np.float32)
    rows, cols, ang = np.array([CY, CY + 5]), np.array([CX, CX]), np.array([0.0, np.pi])   # opposite orientations
    L = CE.point_levels(logI, chi, sat.astype(np.float32), rows, cols, ang)
    for j in range(2):
        L1 = CE.point_levels(logI, chi, sat.astype(np.float32), rows[j:j + 1], cols[j:j + 1], ang[j:j + 1])
        for k in ("ref", "hi", "lo_c", "hi_c"):
            assert np.allclose(L[k][j], L1[k][0])
        assert np.allclose(L["chi_ref"][j], L1["chi_ref"][0])
    assert L["plus_bright"][0] and not L["plus_bright"][1]


def test_band_ends_match_descriptor_width():
    rng = np.random.default_rng(3)
    p = np.cumsum(rng.normal(size=(200, EP.NT)), 1)
    D = EP.descriptors(p)
    tl, tr = CE.band_ends(p, D)
    ok = np.isfinite(D["W"])
    assert np.allclose((tr - tl)[ok], D["W"][ok])


def test_saturated_pixels_leave_the_pool():
    m = base(ASPHALT)
    m[:, CX - 5:CX + 6] = PAINT
    img = render(m)
    img[:CY - 10] = 65535                            # a saturated upper part
    isd = np.broadcast_to(N, img.shape).copy()
    b, chi, sat = CE.maps(img, isd)
    assert sat[:CY - 10].all() and not sat[CY:].any()
    _, _, n_sat, _ = run(img)
    _, _, n_all, _ = run(render(m))
    assert n_sat[0] < n_all[0]
    pools = CE.Pools(b, chi, sat, rmax=80)
    rr, cc = pools.mask(CY, CX, 0.0, -8.0, 8.0, chi[CY, CX - 20], 40, 0.06)
    assert not sat[rr, cc].any()


def test_setting_grid():
    ids = CE.setting_ids()
    assert len(ids) == 48 and len(set(ids)) == 48
    assert CE.parse(ids[0]) == dict(Rp=40, P=75, delta=0.03, m1=0.1, m2=0.1)


def test_second_iteration_helpers():
    d = np.r_[np.tile([0.1, -0.05, 0.0], (60, 1)), np.tile([5.0, 5.0, 5.0], (10, 1))]
    e = CE.shift_estimate(d)
    assert not e["fallback"] and np.allclose(e["s"], [0.1, -0.05, 0.0])
    assert CE.shift_estimate(d[:40])["fallback"]
    C = np.zeros((40, 40), bool)
    C[5, 5:25] = True          # a 20 px ridge
    C[30, 30] = True           # a point
    C[20, 2:8] = True          # 6 px
    assert CE.ridge_filter(C, 10).sum() == 20 and CE.ridge_filter(C, 5).sum() == 26
    cls = np.array([CE.CLS_BRIGHT_BAND, CE.CLS_STEP, CE.CLS_DARK_BAND, CE.CLS_BRIGHT_BAND])
    ok = np.array([True, True, True, True])
    c = CE.calls2(cls, ok, np.array([8.0, 8.0, 8.0, 8.0]), np.array([8.05, 8.05, 8.05, 8.05]), np.array([9.0, 9.0, 9.0, 9.0]),
                  np.array([8.5, 8.5, 8.5, 8.5]), np.array([1.6, 1.6, 1.6, 1.1]), 0.1, 0.2, 1.3, "bb")
    assert list(c) == [CE.MATERIAL, CE.NOT_APPLICABLE, CE.NOT_APPLICABLE, CE.NOT_MATERIAL]


def test_shift_pooling_recovers_the_lit_counterpart():
    # shadow everywhere with a lit sunlit gap and lit asphalt beyond; the shadow is also chromatically shifted
    tilt = np.array([0.08, 0.0, -0.08])
    m = base(ASPHALT - 1.2 * N + tilt)
    m[:, CX - 5:CX + 6] = ASPHALT
    m[:, CX + 16:] = ASPHALT
    img = render(m)
    isd = np.broadcast_to(N, img.shape).copy()
    b, chi, sat = CE.maps(img, isd)
    logI = np.log(np.maximum(img.astype(np.float64), 1.0)).astype(np.float32)
    L = CE.point_levels(logI, chi, sat.astype(np.float32), np.array([CY]), np.array([CX]), np.array([0.0]))
    pools = CE.Pools(b, chi, sat, rmax=80)
    s = chi[CY, CX + 30] - chi[CY, CX - 30]            # lit minus shadow chi
    args = (np.array([CY]), np.array([CX]), np.array([0.0]), L["lo_c"], L["hi_c"], L["chi_ref"], 40, 0.06, [75])
    off, n_off = pools.ell(*args)
    on, n_on = pools.ell(*args, chi_alt=L["chi_ref"] + s[None, :])
    assert n_on[0] > n_off[0]
    assert on[0, 0] > off[0, 0] + 0.5                   # the lit level comes back with the shift
