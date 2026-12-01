import numpy as np

from edge_pipeline import colour_8p as CP


S = np.array([0.15, 0.25, 0.6])          # per-channel ambient / direct


def _img(sigma_n=0.02):
    N = np.log1p(1.0 / S)                # full-depth step lit − umbra
    n = CP.unit(N)
    a = CP.image_angles(n, S)
    return dict(n=n, S=S, sigma_n=sigma_n, phi_lit=a["phi_lit"], N=N) | a


def test_basis_orthonormal_and_signed():
    n = CP.unit(np.log1p(1.0 / S))
    g, e, c = CP.basis(n)
    M = np.stack([g, e, c])
    assert np.allclose(M @ M.T, np.eye(3), atol=1e-12)
    assert e @ n > 0
    assert abs(c @ n) < 1e-12


def test_s_inverse_and_angle_ordering():
    im = _img()
    assert np.allclose(1.0 / (np.exp(im["N"]) - 1.0), S)
    # lit tangent is closest to grey, umbra tangent farthest; the chord n lies between
    assert 0 < im["phi_lit"] < im["alpha"] < im["phi_umbra"]
    assert im["oop_lit"] >= 0 and im["oop_umbra"] >= 0


def test_shadow_step_on_curve_has_zero_chord_score():
    im = _img()
    for gm in (0.0, 0.3, 0.8, 0.99):
        delta = -CP.s_curve(gm, S)
        r = CP.contour_scores(delta, np.full(3, 1e-6), im)
        assert abs(r["gamma_star"] - gm) < 2e-4
        assert abs(r["phi_chord"] - r["psi"]) < 1e-3
        # in the {ĝ, n} plane only at full depth; partial steps leave it (first-order statement)
        assert abs(r["c"]) < (1e-12 if gm == 0.0 else 0.25 * np.linalg.norm(delta))
        assert im["phi_lit"] - 1e-6 <= r["psi"] <= im["alpha"] + 1e-6


def test_full_depth_step_is_n():
    im = _img()
    r = CP.contour_scores(im["N"], np.full(3, 1e-6), im)
    assert abs(r["psi"] - im["alpha"]) < 1e-12
    assert abs(r["depth_frac"] - 1.0) < 1e-12
    assert r["theta"] < 1e-6 and r["dperp"] < 1e-12


def test_neutral_and_chromatic_steps():
    im = _img()
    r = CP.contour_scores(0.4 * CP.G, np.full(3, 1e-6), im)
    assert abs(r["psi"]) < 1e-12 and abs(r["c"]) < 1e-12
    assert r["m_sector"] > 0 and r["combined"] == r["m_sector"]
    g, e, c = CP.basis(im["n"])
    r2 = CP.contour_scores(0.4 * CP.G + 0.1 * c, np.full(3, 1e-6), im)
    assert r2["abs_z_c"] > 2


def test_sigma_n_pairs_and_bootstrap():
    rng = np.random.default_rng(1)
    N = np.log1p(1.0 / S)
    pairs = [(rng.normal(N, 0.05, (81, 3)), rng.normal(0, 0.05, (81, 3))) for _ in range(5)]
    p = CP.image_params(pairs)
    assert p["sigma_n_kind"] == "pairs" and 0 < p["sigma_n"] < 0.1
    assert np.allclose(p["S"], S, rtol=0.2)
    p1 = CP.image_params(pairs[:1])
    assert p1["sigma_n_kind"] == "bootstrap" and 0 < p1["sigma_n"] < 0.05
    assert CP.image_params([])["n"] is None


def test_orient_pair():
    a, b = np.zeros((4, 3)), np.ones((4, 3))
    lit, dark = CP.orient_pair(a, b)
    assert lit is b and dark is a
