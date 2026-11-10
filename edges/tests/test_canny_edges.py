"""Tests for edges/: frame, dtype, log-domain, saturation and I/O invariants."""

from __future__ import annotations

import csv
import json

import imageio.v3 as iio
import numpy as np
import pytest
import tifffile

from edges.canny_edges import CannyConfig, detect, load_tiff, preprocess, smooth_and_gradient
from edges.io import coords_to_mask, load_edges, mask_to_coords, save_edges

SHAPES = [(1023, 768), (768, 1023)]
ABS = dict(threshold_mode="absolute", low=0.5, high=1.0)  # step of ln 4 peaks at ~2.2 (see README)


def rgb(plane: np.ndarray) -> np.ndarray:
    return np.repeat(plane[..., None], 3, axis=2)


def step_image(shape, axis, pos, lo=1000, hi=4000, dtype=np.uint16):
    """axis=1: vertical edge (columns < pos dark); axis=0: horizontal edge (rows < pos dark)."""
    H, W = shape
    img = np.full((H, W), lo, dtype=np.float64)
    if axis == 1:
        img[:, pos:] = hi
    else:
        img[pos:, :] = hi
    return rgb(img).astype(dtype)


def textured(shape, seed=0, lo=2000.0, hi=40000.0):
    """Smooth shading + blobs + mild noise, uint16 range, below the saturation level."""
    rng = np.random.default_rng(seed)
    H, W = shape
    r, c = np.mgrid[0:H, 0:W]
    base = lo + (hi - lo) * (0.5 + 0.5 * np.sin(r / 37.0) * np.cos(c / 53.0))
    for _ in range(12):
        cr, cc, rad = rng.integers(0, H), rng.integers(0, W), rng.integers(20, 120)
        base[(r - cr) ** 2 + (c - cc) ** 2 < rad**2] *= rng.uniform(0.3, 1.5)
    base = np.clip(base, lo, hi)
    img = np.stack([base * g for g in (0.9, 1.0, 0.8)], axis=-1)
    img += rng.normal(0.0, 30.0, img.shape)
    return np.clip(np.round(img), 0, 60000).astype(np.uint16)


# --------------------------------------------------------------------------------------------
# Frame: step edges on both orientations, no row/col swap
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("axis", [0, 1])
def test_step_edge_position_and_frame(shape, axis):
    H, W = shape
    pos = 301 if axis == 1 else 517  # asymmetric, so a swap could not land on the edge by accident
    res = detect(step_image(shape, axis, pos), CannyConfig(**ABS))
    assert res.shape == (H, W) and res.valid.shape == (H, W)
    assert res.n_edges > 0
    across = res.coords[:, axis]           # coordinate across the edge
    along = res.coords[:, 1 - axis]        # coordinate along the edge
    true_edge = pos - 0.5                  # boundary between pixel pos-1 and pos
    assert np.all(np.abs(across - true_edge) <= 1.0), np.unique(across)
    # spans the whole edge (minus canny's 1-px border and the corner rolloff of the constant pad)
    length = H if axis == 1 else W
    assert along.min() <= 10 and along.max() >= length - 11
    assert len(np.unique(along)) >= length - 20
    # orientation: bright side is +col (axis=1, theta=0) or +row (axis=0, theta=+pi/2)
    expect = 0.0 if axis == 1 else np.pi / 2
    assert np.allclose(res.orientation, expect, atol=0.05)
    # row-major sort
    order = np.lexsort((res.coords[:, 1], res.coords[:, 0]))
    assert np.array_equal(order, np.arange(res.n_edges))


@pytest.mark.parametrize("shape", SHAPES)
def test_step_found_with_default_config(shape):
    """Default (quantile) thresholds on a noisy step: the step is found along its whole length."""
    H, W = shape
    rng = np.random.default_rng(1)
    img = step_image(shape, 1, 400).astype(np.float64) + rng.normal(0, 20, (H, W, 3))
    res = detect(np.clip(img, 0, 65535).astype(np.uint16), CannyConfig())
    on_edge = res.coords[np.abs(res.coords[:, 1] - 399.5) <= 1.0]
    assert len(np.unique(on_edge[:, 0])) >= 0.95 * (H - 2)


# --------------------------------------------------------------------------------------------
# dtype equivalence
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("channels", ["luma", "union"])
def test_uint16_vs_float32_same_values(channels):
    u16 = textured((768, 1023))
    cfg = CannyConfig(channels=channels)
    a, b = detect(u16, cfg), detect(u16.astype(np.float32), cfg)
    assert np.array_equal(a.coords, b.coords)
    assert np.allclose(a.magnitude, b.magnitude) and np.allclose(a.orientation, b.orientation)


@pytest.mark.parametrize("domain", ["log", "linear"])
def test_uint16_vs_float32_normalised(domain):
    """float32 = u16 / 65535: scale-free preprocessing (log, or quantile thresholds) -> same edges."""
    u16 = textured((1023, 768), seed=3)
    cfg = CannyConfig(domain=domain)
    a = detect(u16, cfg)
    b = detect((u16 / 65535.0).astype(np.float32), cfg)
    ma, mb = a.mask, b.mask
    jaccard = (ma & mb).sum() / (ma | mb).sum()
    assert jaccard >= 0.999, jaccard


def test_float_saturation_needs_sat_value():
    img = textured((768, 1023)).astype(np.float32)
    img[100:200, 100:200] = 1e6
    assert detect(img, CannyConfig()).info["n_invalid"] == 0
    r = detect(img, CannyConfig(sat_value=5e5))
    assert r.info["n_invalid"] == 100 * 100 and not r.valid[100:200, 100:200].any()


# --------------------------------------------------------------------------------------------
# Log domain: contrast invariance
# --------------------------------------------------------------------------------------------


def _two_level_step(shape=(768, 1023), col=500, dim=1000.0, bright=10000.0):
    """Top half: dim -> 4*dim at `col`; bottom half: bright -> 4*bright at the same column."""
    H, W = shape
    img = np.empty((H, W))
    img[: H // 2] = dim
    img[H // 2 :] = bright
    img[:, col + 1 :] *= 4.0
    img[:, col] *= 2.0  # one transition pixel at the geometric mean: a unique peak at `col`
    return rgb(img).astype(np.uint16)


def test_log_contrast_invariance():
    H, W, col = 768, 1023, 500
    img = _two_level_step((H, W), col)
    away = 20  # rows far from the dim/bright boundary (> 4 sigma + 2)
    top, bot = slice(away, H // 2 - away), slice(H // 2 + away, H - away)

    res = detect(img, CannyConfig(**ABS))
    m = res.mask
    # same edge column in both halves, on every row
    assert np.array_equal(np.nonzero(m[top].any(0))[0], np.nonzero(m[bot].any(0))[0])
    assert np.array_equal(np.nonzero(m[top].any(0))[0], [col])
    assert m[top, col].all() and m[bot, col].all()
    # same gradient magnitude: ln 4 in both halves (eps = 1e-3 * p99 costs ~2% on the dim half)
    _, _, _, mag, _ = smooth_and_gradient(preprocess(img, CannyConfig())[0][0], res.valid, 2.0)
    m_top, m_bot = mag[top, col - 3 : col + 3].max(1), mag[bot, col - 3 : col + 3].max(1)
    assert np.allclose(m_top, m_bot, rtol=0.03)

    # control: in the linear domain the two halves differ by the brightness ratio (10x)
    _, _, _, mag_lin, _ = smooth_and_gradient(
        preprocess(img, CannyConfig(domain="linear"))[0][0], res.valid, 2.0)
    ratio = mag_lin[bot, col - 3 : col + 3].max(1) / mag_lin[top, col - 3 : col + 3].max(1)
    assert np.allclose(ratio, 10.0, rtol=0.02)


def test_log_global_scale_invariance():
    """The same scene at two exposures (x16) gives identical edges in the default config."""
    img = textured((768, 1023), seed=5, lo=100.0, hi=3000.0)
    a = detect(img, CannyConfig())
    b = detect(img * np.uint16(16), CannyConfig())
    jaccard = (a.mask & b.mask).sum() / (a.mask | b.mask).sum()
    assert jaccard >= 0.995, jaccard


# --------------------------------------------------------------------------------------------
# Saturation
# --------------------------------------------------------------------------------------------


def test_no_edges_in_saturated_region():
    H, W = 1023, 768
    img = textured((H, W), seed=7)
    r, c = np.mgrid[0:H, 0:W]
    disc = (r - 400) ** 2 + (c - 300) ** 2 < 150**2
    # clipped highlight with structure inside it (all >= 0.98 * 65535 = 64224.3)
    rng = np.random.default_rng(0)
    hl = np.where(((r // 25 + c // 25) % 2) == 0, 64300, 65535) + rng.integers(0, 50, (H, W))
    img[disc] = np.clip(hl[disc], 0, 65535)[:, None].astype(np.uint16)
    img[disc.nonzero()[0][:500], disc.nonzero()[1][:500], 1] = 64000  # one channel below: still invalid

    res = detect(img, CannyConfig())
    assert not res.valid[disc].any() and res.valid[~disc].all()
    assert res.info["n_invalid"] == int(disc.sum())
    from scipy import ndimage as ndi
    near = ndi.binary_dilation(disc, np.ones((3, 3), bool))  # canny's mask erosion: 1-px margin too
    assert not res.mask[near].any()

    # control: without the saturation check the clipped checkerboard does produce edges
    ctrl = detect(img, CannyConfig(sat_frac=2.0))
    assert ctrl.mask[disc].sum() > 100


# --------------------------------------------------------------------------------------------
# Implementation fidelity: our gradient == skimage's internal one; documented scaling
# --------------------------------------------------------------------------------------------


def test_smoothing_matches_skimage_internal():
    _canny = pytest.importorskip("skimage.feature._canny")
    img = textured((768, 1023), seed=9)
    img[50:90, 60:120] = 65535
    planes, valid, _ = preprocess(img, CannyConfig())
    sm, _, _, _, er = smooth_and_gradient(planes[0], valid, 2.0)
    sm_ref, er_ref = _canny._preprocess(planes[0], valid, 2.0, "constant", 0.0)
    assert np.array_equal(er, er_ref)
    assert np.allclose(sm[valid], sm_ref[valid], rtol=0, atol=1e-12)


def test_gradient_scaling_documented():
    """Peak Sobel magnitude of a step h between two pixels is 4 h [Phi(0.5/s) - Phi(-1.5/s)] (README);
    for sigma >> 1 this tends to 8 h / (sigma sqrt(2 pi))."""
    from math import erf, sqrt
    sigma, h = 2.0, np.log(4.0)
    plane = np.zeros((200, 300))
    plane[:, 150:] = h
    valid = np.ones_like(plane, bool)
    _, _, _, mag, _ = smooth_and_gradient(plane, valid, sigma)
    peak = mag[100, 140:160].max()
    Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
    assert peak == pytest.approx(4 * h * (Phi(0.5 / sigma) - Phi(-1.5 / sigma)), rel=0.02)
    assert peak == pytest.approx(8 * h / (sigma * np.sqrt(2 * np.pi)), rel=0.08)


# --------------------------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("shape", SHAPES)
def test_coords_mask_roundtrip(shape):
    rng = np.random.default_rng(2)
    mask = rng.random(shape) < 0.05
    mask[0, 0] = mask[-1, -1] = mask[0, -1] = mask[-1, 0] = True
    coords = mask_to_coords(mask)
    assert coords.dtype == np.int32 and coords.shape[1] == 2
    assert np.array_equal(coords_to_mask(coords, shape), mask)
    assert np.array_equal(mask_to_coords(coords_to_mask(coords, shape)), coords)
    assert mask[coords[:, 0], coords[:, 1]].all()  # (row, col) indexing
    with pytest.raises(ValueError):
        coords_to_mask(np.array([[shape[0], 0]]), shape)


@pytest.mark.parametrize("shape", SHAPES)
def test_save_load_roundtrip(tmp_path, shape):
    img = textured(shape, seed=11)
    img[10:40, 20:80] = 65535
    res = detect(img, CannyConfig())
    assert res.shape == shape
    save_edges(res, tmp_path / "sub", "img", meta={"source": "x.tif"})
    coords, mask, ex = load_edges(tmp_path / "sub" / "img.npz")
    assert np.array_equal(coords, res.coords) and coords.dtype == np.int32
    assert mask.shape == shape and ex["shape"] == shape
    assert np.array_equal(mask, res.mask)
    assert np.array_equal(ex["valid"], res.valid)
    assert np.array_equal(ex["magnitude"], res.magnitude) and ex["magnitude"].dtype == np.float32
    assert np.array_equal(ex["orientation"], res.orientation)
    assert ex["meta"]["source"] == "x.tif"
    png = iio.imread(tmp_path / "sub" / "img_edges.png")
    assert png.shape == shape and png.dtype == np.uint8
    assert set(np.unique(png)) <= {0, 255} and np.array_equal(png == 255, mask)
    load_edges(tmp_path / "sub" / "img")  # suffix optional


@pytest.mark.parametrize("shape", SHAPES)
def test_load_tiff_keeps_stored_frame(tmp_path, shape):
    img = textured(shape, seed=4)
    p = tmp_path / "a.tif"
    # Orientation tag 6 (rotate 90 cw) must NOT be applied
    tifffile.imwrite(p, img, photometric="rgb", compression="lzw", extratags=[(274, "H", 1, 6, False)])
    arr, meta = load_tiff(p)
    assert arr.shape == img.shape and np.array_equal(arr, img) and meta["orientation_tag"] == 6


def test_load_tiff_refuses_multipage(tmp_path):
    p = tmp_path / "m.tif"
    with tifffile.TiffWriter(p) as tw:
        tw.write(np.zeros((8, 8), np.uint16))
        tw.write(np.zeros((8, 8), np.uint16))
    with pytest.raises(ValueError, match="multi-page"):
        load_tiff(p)


# --------------------------------------------------------------------------------------------
# Batch CLI
# --------------------------------------------------------------------------------------------


def test_batch_cli(tmp_path):
    from edges.run_canny_batch import main

    inp, out = tmp_path / "in", tmp_path / "out"
    (inp / "a" / "b").mkdir(parents=True)
    tifffile.imwrite(inp / "top.tif", textured((768, 1023), seed=1), photometric="rgb")
    tifffile.imwrite(inp / "a" / "b" / "deep.TIFF", textured((1023, 768), seed=2), photometric="rgb")
    (inp / "a" / "broken.tif").write_bytes(b"not a tiff")
    (inp / "a" / "._junk.tif").write_bytes(b"x")
    (inp / "notes.txt").write_text("ignored")

    rc = main(["--in", str(inp), "--out", str(out), "--workers", "2", "--preview"])
    assert rc == 1  # one broken file
    rows = {r["path"]: r for r in csv.DictReader(open(out / "index.csv"))}
    assert set(rows) == {"top.tif", "a/b/deep.TIFF", "a/broken.tif"}
    assert rows["top.tif"]["status"] == "ok" and (rows["top.tif"]["H"], rows["top.tif"]["W"]) == ("768", "1023")
    assert rows["a/b/deep.TIFF"]["status"] == "ok" and rows["a/b/deep.TIFF"]["H"] == "1023"
    assert rows["a/broken.tif"]["status"] == "error" and rows["a/broken.tif"]["error"]
    for stem, d in (("top", out), ("deep", out / "a" / "b")):
        for suf in (".npz", "_edges.png", "_preview.png"):
            assert (d / f"{stem}{suf}").exists()
    coords, mask, ex = load_edges(out / "a" / "b" / "deep.npz")
    assert mask.shape == (1023, 768) and int(rows["a/b/deep.TIFF"]["n_edges"]) == len(coords)
    cfg = json.loads((out / "run_config.json").read_text())
    assert cfg["config"]["sigma"] == 2.0 and "skimage" in cfg["versions"]
    assert "a/broken.tif failed" in (out / "run.log").read_text()

    # rerun: finished files are skipped, the broken one retried
    mtime = (out / "top.npz").stat().st_mtime_ns
    main(["--in", str(inp), "--out", str(out), "--workers", "1", "--preview"])
    rows2 = {r["path"]: r for r in csv.DictReader(open(out / "index.csv"))}
    assert rows2["top.tif"]["status"] == "skipped" and rows2["top.tif"]["n_edges"] == rows["top.tif"]["n_edges"]
    assert (out / "top.npz").stat().st_mtime_ns == mtime

    # a different config into the same folder is refused unless --overwrite
    with pytest.raises(SystemExit):
        main(["--in", str(inp), "--out", str(out), "--sigma", "3"])
    main(["--in", str(inp), "--out", str(out), "--sigma", "3", "--overwrite", "--workers", "1"])
    rows3 = {r["path"]: r for r in csv.DictReader(open(out / "index.csv"))}
    assert rows3["top.tif"]["status"] == "ok"


def test_detectable_mask_matches_canny_support():
    from edges.io import detectable_mask

    img = textured((768, 1023), seed=13)
    img[300:340, 500:560] = 65535
    res = detect(img, CannyConfig(threshold_mode="absolute", low=0.0, high=0.0))  # everything that can fire
    det = detectable_mask(res.valid)
    assert not res.mask[~det].any()
    assert not det[0].any() and not det[-1].any() and not det[:, 0].any() and not det[:, -1].any()
