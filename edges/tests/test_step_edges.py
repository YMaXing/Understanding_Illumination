"""Tests for the step detector, the detector dispatch / backward compatibility, and the eval GT."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage as ndi

from edges.canny_edges import CannyConfig, detect, preprocess
from edges.io import load_edges, save_edges
from edges.step_edges import StepConfig, config_from_dict, detect_step, normalise_config_dict

DATA = Path(__file__).parent / "data" / "pre_step"
SHAPES = [(1023, 768), (768, 1023)]
CORE = ("coords", "shape", "magnitude", "orientation", "valid")


def rgb(p: np.ndarray) -> np.ndarray:
    return np.repeat(p[..., None], 3, axis=2)


def u16(img: np.ndarray) -> np.ndarray:
    return rgb(np.clip(np.round(img), 0, 65535)).astype(np.uint16)


# --------------------------------------------------------------------------------------------
# Detector behaviour
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("axis", [0, 1])
def test_soft_step_one_contour(shape, axis):
    """3x ratio, 30 px ramp linear in intensity -> one contour within 10 px of the ramp."""
    H, W = shape
    c0, width = 300, 30
    x = np.arange(W if axis == 1 else H, dtype=float)
    prof = 2000.0 * (1 + 2 * np.clip((x - c0) / width, 0, 1))
    img = np.broadcast_to(prof[None, :] if axis == 1 else prof[:, None], (H, W)).copy()
    img += np.random.default_rng(0).normal(0, 10, img.shape)
    r = detect_step(u16(img))
    assert r.shape == (H, W)
    across = r.coords[:, axis]
    assert across.min() >= c0 - 10 and across.max() <= c0 + width + 10
    _, n = ndi.label(r.mask, np.ones((3, 3)))
    assert n == 1
    along = np.unique(r.coords[:, 1 - axis])
    assert len(along) >= (H if axis == 1 else W) - 4  # the full length, minus canny's border
    assert np.all(r.extra["scale"] > 2)                # too soft for sigma 2
    # bright side is +col (axis 1, theta 0) or +row (axis 0, theta +pi/2)
    assert np.allclose(r.orientation, 0.0 if axis == 1 else np.pi / 2, atol=0.05)


def test_line_rejected_step_kept():
    H, W = 768, 1023
    img = np.full((H, W), 8000.0)
    img[:, 400:403] = 2000.0      # 3 px dark line (a seam / wire)
    img[:, 700:] = 24000.0        # 3x step
    img += np.random.default_rng(1).normal(0, 10, img.shape)
    im = u16(img)
    r, v = detect_step(im), detect(im)
    c = r.coords[:, 1]
    assert not np.any(np.abs(c - 401) <= 10)
    assert np.abs(v.coords[:, 1] - 401).min() <= 3          # vanilla does fire on the line
    on_step = r.coords[np.abs(c - 699.5) <= 1.5]
    assert len(np.unique(on_step[:, 0])) >= H - 4


def test_texture_blobs_suppressed():
    """Random 2-4 px blobs: step gives < 10% of vanilla's edges."""
    rng = np.random.default_rng(2)
    H, W = 768, 1023
    img = np.full((H, W), 8000.0)
    rr, cc = np.mgrid[0:7, 0:7] - 3
    for _ in range(3000):
        y, x, rad = rng.integers(3, H - 3), rng.integers(3, W - 3), rng.uniform(1.0, 2.0)
        disc = rr**2 + cc**2 <= rad**2
        img[y - 3 : y + 4, x - 3 : x + 4][disc] *= rng.choice([0.4, 2.5])
    img += rng.normal(0, 10, img.shape)
    im = u16(img)
    r, v = detect_step(im), detect(im)
    assert v.n_edges > 10000
    assert r.n_edges < 0.1 * v.n_edges


def test_step_outputs_and_meta(tmp_path):
    img = np.full((300, 400), 3000.0)
    img[:, 200:] *= 3
    res = detect_step(u16(img), StepConfig(persistence=True))
    assert set(res.extra) == {"scale", "step_contrast"}
    for k in ("scale", "step_contrast"):
        assert res.extra[k].dtype == np.float32 and res.extra[k].shape == (res.n_edges,)
    assert np.all(res.extra["step_contrast"] >= np.log(1.4))
    assert len(res.info["per_scale"]) == 4
    save_edges(res, tmp_path, "s", meta={"config": StepConfig(persistence=True).to_dict()})
    coords, mask, ex = load_edges(tmp_path / "s.npz")
    assert np.array_equal(coords, res.coords)
    assert np.array_equal(ex["scale"], res.extra["scale"]) and np.array_equal(ex["step_contrast"], res.extra["step_contrast"])
    assert ex["meta"]["config"]["persistence"] is True and ex["meta"]["config"]["detector"] == "step"


def test_config_validation_and_dispatch():
    with pytest.raises(ValueError, match="luma"):
        StepConfig(channels="union")
    with pytest.raises(ValueError, match="log"):
        StepConfig(domain="linear")
    with pytest.raises(ValueError):
        StepConfig(sigmas=(4, 2))
    assert CannyConfig().to_dict()["detector"] == "canny"
    assert StepConfig().to_dict()["detector"] == "step"
    assert isinstance(config_from_dict({"sigma": 3.0}), CannyConfig)  # old dict: canny
    assert config_from_dict(StepConfig(r_step=1.0).to_dict()) == StepConfig(r_step=1.0)
    assert normalise_config_dict({"sigma": 2.0})["detector"] == "canny"


# --------------------------------------------------------------------------------------------
# Backward compatibility (fixture written by the code before the step detector existed)
# --------------------------------------------------------------------------------------------


def test_canny_byte_identical_to_pre_step(tmp_path):
    from edges.run_canny_batch import process_one

    row, tb = process_one(str(DATA / "synthetic.tif"), "synthetic.tif", str(tmp_path), "synthetic",
                          CannyConfig().to_dict(), False)
    assert tb is None, tb
    with np.load(DATA / "synthetic.npz") as old, np.load(tmp_path / "synthetic.npz") as new:
        assert set(new.files) == set(old.files)
        for k in CORE:
            assert old[k].dtype == new[k].dtype and old[k].tobytes() == new[k].tobytes(), k
        mo, mn = json.loads(str(old["meta"])), json.loads(str(new["meta"]))
    assert (DATA / "synthetic_edges.png").read_bytes() == (tmp_path / "synthetic_edges.png").read_bytes()
    assert mn["config"] == {"detector": "canny", **mo["config"]}
    for k in ("eps", "thresholds", "n_edges", "n_invalid", "edge_fraction"):
        assert mn[k] == mo[k]


def test_load_pre_step_npz():
    coords, mask, ex = load_edges(DATA / "synthetic.npz")
    assert mask.shape == ex["shape"] == (120, 160)
    assert coords.dtype == np.int32 and len(coords) == len(ex["magnitude"]) == len(ex["orientation"])
    assert set(ex) == {"shape", "magnitude", "orientation", "valid", "meta"}  # no extra arrays
    assert "detector" not in ex["meta"]["config"]


def test_old_run_folder_resumes(tmp_path):
    """A run folder from before this change (config without "detector") still skips / resumes."""
    from edges.run_canny_batch import main

    inp, out = tmp_path / "in", tmp_path / "out"
    inp.mkdir()
    out.mkdir()
    shutil.copy(DATA / "synthetic.tif", inp / "synthetic.tif")
    shutil.copy(DATA / "synthetic.npz", out / "synthetic.npz")
    shutil.copy(DATA / "synthetic_edges.png", out / "synthetic_edges.png")
    old_cfg = {k: v for k, v in CannyConfig().to_dict().items() if k != "detector"}
    (out / "run_config.json").write_text(json.dumps({"config": old_cfg}))
    assert main(["--in", str(inp), "--out", str(out), "--workers", "1"]) == 0
    rows = list(csv.DictReader(open(out / "index.csv")))
    assert rows[0]["status"] == "skipped"
    # a different detector into the same folder is refused
    with pytest.raises(SystemExit):
        main(["--in", str(inp), "--out", str(out), "--detector", "step"])


def test_batch_step_detector(tmp_path):
    from edges.run_canny_batch import main

    inp, out = tmp_path / "in", tmp_path / "out"
    inp.mkdir()
    shutil.copy(DATA / "synthetic.tif", inp / "synthetic.tif")
    assert main(["--in", str(inp), "--out", str(out), "--detector", "step", "--persistence", "--workers", "1"]) == 0
    _, _, ex = load_edges(out / "synthetic.npz")
    assert "scale" in ex and "step_contrast" in ex
    cfg = json.loads((out / "run_config.json").read_text())["config"]
    assert cfg["detector"] == "step" and cfg["persistence"] is True and cfg["sigmas"] == [2.0, 4.0, 8.0, 16.0]
    for bad in (["--channels", "union"], ["--sigma", "3"]):  # union refused; canny-only flag refused
        with pytest.raises(SystemExit):
            main(["--in", str(inp), "--out", str(tmp_path / "o2"), "--detector", "step", *bad])
    with pytest.raises(SystemExit):  # step-only flag with canny
        main(["--in", str(inp), "--out", str(tmp_path / "o3"), "--r-step", "1.2"])


# --------------------------------------------------------------------------------------------
# Eval: GT construction and labels
# --------------------------------------------------------------------------------------------


def _shadow_scene(H=400, W=500):
    rng = np.random.default_rng(5)
    r, c = np.mgrid[0:H, 0:W]
    img = 6000.0 * (1 + 0.2 * np.sin(r / 7.0) * np.cos(c / 11.0))
    img[(r - 200) ** 2 + (c - 220) ** 2 < 90**2] /= 3.0         # 3x shadow disc
    img += rng.normal(0, 20, img.shape)
    return u16(img)


LAB = {"stem": "synthetic_shadow",
       "boundaries": [{"dark_seed": [220, 200], "lit_seed": [380, 200], "roi": [100, 80, 420, 320]}],
       "negatives": [[10, 10, 100, 60]]}


def test_gt_deterministic_and_on_boundary():
    from edges.eval.gt import build_gt

    im = _shadow_scene()
    planes, valid, _ = preprocess(im, CannyConfig())
    a, b = build_gt(planes[0], valid, LAB), build_gt(planes[0], valid, LAB)
    for k in ("GT", "GID", "NEG", "theta"):
        assert np.array_equal(a[k], b[k])
    assert a["info"] == b["info"] and a["info"][0]["status"] == "ok"
    # 3x disc on a +/-20% sinusoidal background: the seed medians see 3x times the local modulation
    assert 3.0 * 0.8 / 1.2 < a["info"][0]["ratio"] < 3.0 * 1.2 / 0.8
    rr, cc = np.nonzero(a["GT"])
    rad = np.hypot(rr - 200, cc - 220)
    assert len(rr) > 300 and np.all(np.abs(rad - 90) <= 2)
    assert a["NEG"].sum() == 90 * 50


def test_labels_json_roundtrip(tmp_path):
    from edges.eval.convert_prototype_specs import read_specs, to_label
    from edges.eval.gt import LABELS_ROOT, load_labels, save_labels

    lab = load_labels(LABELS_ROOT / "dev" / "taiwei_cui_079.json")
    save_labels(lab, tmp_path / "x.json")
    assert load_labels(tmp_path / "x.json") == lab
    # the committed dev labels are exactly the prototype's gt_specs
    spec = read_specs()["taiwei_cui_079"]
    assert lab == load_labels_from(to_label("taiwei_cui_079", spec), tmp_path)
    assert [b["roi"] for b in lab["boundaries"]] == [list(r) for _, _, r in spec["b"]]


def load_labels_from(d: dict, tmp: Path) -> dict:
    from edges.eval.gt import load_labels, save_labels

    save_labels(d, tmp / "y.json")
    return load_labels(tmp / "y.json")


def test_eval_metrics_on_perfect_and_empty_detection():
    from edges.eval.gt import build_gt
    from edges.eval.metrics import evaluate_image

    im = _shadow_scene()
    planes, valid, _ = preprocess(im, CannyConfig())
    gt = build_gt(planes[0], valid, LAB)
    m = evaluate_image(gt["GT"].copy(), gt, gt["theta"])
    assert m["r3"] == m["r6"] == m["r3o"] == 1.0 and m["fp"] == 0.0
    e = evaluate_image(np.zeros_like(gt["GT"]), gt, gt["theta"])
    assert e["r3"] == e["r6"] == e["r3o"] == 0.0


def test_fixture_hashes_unchanged():
    """Guard: the pre-step fixture is the frozen reference; it must never be regenerated."""
    h = hashlib.sha256((DATA / "synthetic_edges.png").read_bytes()).hexdigest()
    assert h.startswith("e7e1f7d96c0a81a7")
