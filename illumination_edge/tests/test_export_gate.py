"""Tests for export_fields' versioned detector-configuration gate (DECISIONS.md "Export gate: versioned detector
configuration"). Both branches on one real image (taiwei_cui_075, the canonical configuration-3 inputs). Metrics env:

    cd illumination_edge && env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 uv run --offline --frozen --project ../metrics \
        python -m pytest -q -p no:cacheprovider tests/test_export_gate.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import export_fields as EF  # noqa: E402

STEM = "taiwei_cui_075"
CANON = HERE.parents[1] / "codebase" / "training" / "outputs" / "phase7m" / "M" / "e2e_cfg3" / STEM
CFG2 = HERE / "detector_configs" / "cone_phi2.0.json"


def job(tmp, dcfg):
    return ("dev", STEM, CANON / "images" / f"{STEM}.tif", CANON / "isd" / f"{STEM}_isd.tiff", CANON / "det" / "step_raw" / f"{STEM}.npz",
            CANON / "geom" / "stage_b" / "geom_v1_1" / f"{STEM}.npz", str(tmp), str(CANON / "probe"), dcfg)


def test_config_loading(tmp_path):
    d = EF.load_detector_config(None)
    assert d["id"] == "frozen_h29_h35sb" and d["params"]["alpha"] == 0.06
    assert d["param_hash"] == EF.param_hash({"alpha": 0.06})
    c = json.loads(CFG2.read_text())
    assert EF.load_detector_config(CFG2)["param_hash"] == EF.param_hash(c["params"])
    bad = dict(c, params=dict(alpha=0.06))
    (tmp_path / "a.json").write_text(json.dumps(bad))
    with pytest.raises(SystemExit):
        EF.load_detector_config(tmp_path / "a.json")               # the frozen alpha must use the default gate
    bad = dict(c, reference=dict(c["reference"], manifest_sha256="0" * 64))
    (tmp_path / "b.json").write_text(json.dumps(bad))
    with pytest.raises(SystemExit):
        EF.load_detector_config(tmp_path / "b.json")               # an unregistered manifest is refused


def test_frozen_branch_bit_equal(tmp_path):
    stem, ok, bad = EF._one(job(tmp_path, None))
    assert ok, bad
    info = json.loads((tmp_path / f"{STEM}.json").read_text())
    assert info["detector_config"]["id"] == "frozen_h29_h35sb" and "illum_equals_run_image" in info["gate"]
    new, ref = np.load(tmp_path / f"{STEM}.npz"), np.load(CANON / "export" / f"{STEM}.npz")
    assert set(new.files) == set(ref.files)
    for k in ref.files:
        assert np.array_equal(new[k], ref[k], equal_nan=True), k


def test_registered_branch_pass_and_fail(tmp_path):
    d = EF.load_detector_config(CFG2)
    (tmp_path / "ok").mkdir()
    stem, ok, bad = EF._one(job(tmp_path / "ok", d))
    assert ok, bad
    info = json.loads((tmp_path / "ok" / f"{STEM}.json").read_text())
    assert info["detector_config"]["id"] == "cone_phi2.0_h1.0" and "material_equals_registered" in info["gate"]
    wrong = dict(d, params=dict(alpha=float(np.tan(np.deg2rad(1.5)))))   # a different detector against phi 2.0's masks
    (tmp_path / "bad").mkdir()
    stem, ok, bad = EF._one(job(tmp_path / "bad", wrong))
    assert not ok and any(k.endswith("_registered") for k in bad)


VAR = HERE / "detector_configs" / "variants"


def test_variant_branch(tmp_path):
    with pytest.raises(SystemExit):
        EF.load_detector_config(VAR / "tol4_cap.json")                # not the frozen 2 px subtraction: refused
    with pytest.raises(SystemExit):
        EF.load_detector_config(VAR / "tol2_now.json")                # identical to the frozen configuration: refused
    d = EF.load_detector_config(VAR / "tol2_cap.json")
    (tmp_path / "cap").mkdir()
    stem, ok, bad = EF._one(job(tmp_path / "cap", d))
    assert ok, bad
    d3 = EF.load_detector_config(VAR / "finetau3.json")
    wrong = dict(d3, params=dict(d3["params"], skip_tau=4))          # finetau4's detector against finetau3's masks
    (tmp_path / "bad").mkdir()
    stem, ok, bad = EF._one(job(tmp_path / "bad", wrong))
    assert not ok and any(k.endswith("_registered") for k in bad)
