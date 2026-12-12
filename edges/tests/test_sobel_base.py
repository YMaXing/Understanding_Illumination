"""Tests for edges/sobel_base.py (metrics env: cv2 5.0.0, numpy 2.5.4, pytest; no scikit-image):

    env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 uv run --offline --frozen --project metrics \
        python -m pytest -q -p no:cacheprovider edges/tests/test_sobel_base.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edges import sobel_base as SB  # noqa: E402

GAIN = {3: 8.0, 7: 2048.0, 9: 32768.0}
N = 96
C0 = N // 2


def ramp(angle_deg=0.0, slope=1.0):
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
    a = np.deg2rad(angle_deg)
    return (slope * (xx * np.cos(a) + yy * np.sin(a))).astype(np.float32)


# ---------------------------------------------------------------- OpenCV ksize (fails loudly on a breaking version)
@pytest.mark.parametrize("k", [3, 7, 9])
def test_cv2_sobel_ksize_and_gain(k):
    f = ramp()
    try:
        gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=k)
        gy = cv2.Sobel(f.T.copy(), cv2.CV_32F, 0, 1, ksize=k)
    except cv2.error as e:  # pragma: no cover - the point of the test
        pytest.fail(f"OpenCV {cv2.__version__}: cv2.Sobel(ksize={k}) failed: {e}")
    assert gx.dtype == np.float32
    assert gx[C0, C0] == GAIN[k], f"OpenCV {cv2.__version__}: Sobel ksize={k} gain {gx[C0, C0]} != {GAIN[k]}"
    assert gy[C0, C0] == GAIN[k]


@pytest.mark.parametrize("k", [3, 7, 9])
def test_cv2_getderivkernels_sepfilter(k):
    f = ramp()
    try:
        kx, ky = cv2.getDerivKernels(1, 0, k, normalize=True, ktype=cv2.CV_32F)
        g = cv2.sepFilter2D(f, cv2.CV_32F, kx, ky, borderType=cv2.BORDER_REFLECT_101)
        ux, uy = cv2.getDerivKernels(1, 0, k, normalize=False, ktype=cv2.CV_32F)
        gu = cv2.sepFilter2D(f, cv2.CV_32F, ux, uy, borderType=cv2.BORDER_REFLECT_101)
    except cv2.error as e:  # pragma: no cover
        pytest.fail(f"OpenCV {cv2.__version__}: getDerivKernels / sepFilter2D ksize={k} failed: {e}")
    assert kx.dtype == np.float32 and kx.size == k and ky.size == k
    assert g.dtype == np.float32
    assert g[C0, C0] == 1.0, f"OpenCV {cv2.__version__}: normalised gain {g[C0, C0]} != 1 (k={k})"
    assert gu[C0, C0] == GAIN[k]
    # unnormalised sepFilter2D == cv2.Sobel in the interior
    s = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=k)
    assert np.array_equal(gu[k:-k, k:-k], s[k:-k, k:-k])
    # the module's own kernels: x and y gains 1, sign: positive on an increasing ramp
    gx, gy = SB.gradients(np.stack([ramp(0), ramp(90), ramp(0, 2.0)], -1), k)
    i = (C0, C0)
    assert np.allclose(gx[i], [1, 0, 2], atol=1e-5) and np.allclose(gy[i], [0, 1, 0], atol=1e-5)


# ---------------------------------------------------------------- loader channel order
def test_loader_bgr_to_rgb(tmp_path):
    rng = np.random.default_rng(0)
    rgb = rng.integers(1, 65535, (20, 30, 3), dtype=np.uint16)
    rgb[..., 0] = 1000
    rgb[..., 2] = 50000
    p = tmp_path / "x.tif"
    assert cv2.imwrite(str(p), np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_TIFF_COMPRESSION, 5])
    back = SB.load_rgb(p)
    assert back.dtype == np.uint16 and back.shape == rgb.shape and np.array_equal(back, rgb)
    assert np.array_equal(back, np.ascontiguousarray(cv2.imread(str(p), cv2.IMREAD_UNCHANGED)[..., ::-1]))


def test_log_image_matches_pipeline():
    img = np.array([[[0, 1, 2], [65535, 300, 7]]], np.uint16)
    want = np.log(np.maximum(img.astype(np.float64), 1.0)).astype(np.float32)
    got = SB.log_image(img)
    assert got.dtype == np.float32 and np.array_equal(got, want)


def test_isd_unit_matches_adapter():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "edge_pipeline"))
    from edge_pipeline.adapters import isd_field
    rng = np.random.default_rng(1)
    raw = (rng.normal(size=(7, 9, 3)) * 30000).astype(np.float32)
    assert np.array_equal(SB.isd_unit(raw), isd_field(raw))


# ---------------------------------------------------------------- synthetic detector tests
N_ISD = np.array([0.45, 0.6, 0.66])
N_ISD = N_ISD / np.linalg.norm(N_ISD)


def perp_to(n):
    u = np.cross(n, [1.0, 0.0, 0.0])
    return u / np.linalg.norm(u)


@pytest.mark.parametrize("k", [3, 7, 9])
@pytest.mark.parametrize("s", [0.01, 0.1, 0.5])
@pytest.mark.parametrize("angle", [0.0, 22.5, 45.0, 90.0])
def test_ramp_along_isd(k, s, angle):
    L = ramp(angle, s)[..., None] * N_ISD[None, None, :] + np.array([7.0, 8.0, 9.0])
    m = SB.detect(L.astype(np.float32), N_ISD, k)
    sl = (slice(k, -k), slice(k, -k))
    assert np.allclose(m["vmag"][sl], s, rtol=2e-4)
    assert np.allclose(m["cos"][sl], 1.0, atol=1e-4)
    assert np.all(m["dperp"][sl] < 2e-4 * s + 1e-6)
    assert np.allclose(m["dpar"][sl], s, rtol=2e-4)
    assert np.all(m["lam_min"][sl] < 1e-6 * s * s + 1e-10)
    e = np.array([np.cos(m["e_angle"][C0, C0]), np.sin(m["e_angle"][C0, C0])])
    assert abs(abs(e @ [np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))]) - 1) < 1e-4


@pytest.mark.parametrize("k", [3, 7, 9])
def test_step_perpendicular_to_isd(k):
    u = perp_to(N_ISD)
    step = (np.mgrid[0:N, 0:N][1] >= C0).astype(np.float32)
    L = step[..., None] * u[None, None, :] * 0.5 + 8.0
    m = SB.detect(L.astype(np.float32), N_ISD, k)
    edge = m["vmag"] > 0.5 * m["vmag"].max()
    assert edge.any()
    assert np.all(m["cos"][edge] < 1e-4)
    assert np.allclose(m["dperp"][edge], m["vmag"][edge], rtol=1e-4)
    # the sharp-step peak is the positive half-sum of the normalised derivative kernel: 1/2, 10/32, 35/128
    peak = {3: 0.5, 7: 10 / 32, 9: 35 / 128}[k] * 0.5
    assert abs(m["vmag"].max() - peak) < 1e-5


def test_vmag_equals_norm_v_and_eigen():
    rng = np.random.default_rng(2)
    L = rng.normal(size=(40, 50, 3)).astype(np.float32)
    isd = SB.isd_unit(rng.normal(size=(40, 50, 3)))
    for k in (3, 7, 9):
        m = SB.detect(L, isd, k)
        assert np.allclose(m["vmag"], np.linalg.norm(m["v"].astype(np.float64), axis=-1), rtol=1e-5)
        gx, gy = SB.gradients(L, k)
        J = np.stack([gx, gy], -1).astype(np.float64)               # (H, W, 3, 2)
        w = np.linalg.eigvalsh(np.einsum("hwci,hwcj->hwij", J, J))
        assert np.allclose(m["vmag"] ** 2, w[..., 1], rtol=1e-4)
        assert np.allclose(m["lam_min"], w[..., 0], rtol=1e-3, atol=1e-7 * w[..., 1].max())
        d2 = m["dpar"].astype(np.float64) ** 2 + m["dperp"].astype(np.float64) ** 2
        assert np.allclose(d2, m["vmag"].astype(np.float64) ** 2, rtol=1e-4)


def test_cache_roundtrip(tmp_path):
    rng = np.random.default_rng(3)
    L = rng.normal(size=(10, 12, 3)).astype(np.float32)
    m = SB.detect(L, N_ISD, 7)
    SB.write_cache(tmp_path, "x", 7, m, dict(inputs={}))
    a, side = SB.read_cache(tmp_path, "x", 7)
    assert side["k"] == 7 and set(a) == set(SB.FIELDS)
    for f in SB.FIELDS:
        assert a[f].dtype == np.float32 and np.array_equal(a[f], m[f], equal_nan=True)
