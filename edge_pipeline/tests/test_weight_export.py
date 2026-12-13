"""Tests for the smoothness-weight export gate (edge_pipeline/weight_export.py; METRICS.md "Pipeline study, Stage 0").
One real image (taiwei_cui_075, the canonical configuration-3 inputs). Metrics env:

    edge_pipeline/run.sh -m pytest -q -p no:cacheprovider tests/test_weight_export.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from edge_pipeline import bundle as BU
from edge_pipeline import weight_export as WE

STEM = "taiwei_cui_075"
CFG = WE.CODEBASE / "edge_pipeline" / "configs" / "pipeline_study" / "weights"
IE = WE.CODEBASE / "illumination_edge"


@pytest.fixture(scope="module")
def PW():
    if str(IE) not in sys.path:
        sys.path.insert(0, str(IE))
    import pipeline_weights
    return pipeline_weights


def test_default_is_configuration_3_bit_for_bit():
    R, w, t_i, t_g, gate = WE.frozen_export(STEM)
    B = BU.read(WE.CANON / STEM / "bundle", STEM)
    assert gate["passed"], gate
    assert np.array_equal(w, B.w) and np.array_equal(t_i, B.w_illum_term) and np.array_equal(t_g, B.w_geom_term)
    w2, _, _ = WE.shape(R)                         # the registered shaping of R reproduces the default path
    assert np.array_equal(w2, B.w)
    rec = WE.record(WE.load_weight_config())
    assert rec["id"] == "a_cfg3" and rec["kind"] == "default" and rec["param_hash"] == WE.param_hash(WE.FROZEN_PARAMS)


@pytest.mark.parametrize("arm", ["b_disc_cand", "e_sobel_cont"])
def test_registered_configuration_passes_its_manifest(PW, arm):
    cfg = WE.load_weight_config(CFG / f"{arm}.json")
    R = (PW.R_b if arm == "b_disc_cand" else PW.R_e)(STEM, cfg["params"])[0]
    g = WE.registered_gate(cfg, STEM, R)
    assert g["passed"], g
    assert g["max_abs_dR"] <= 1e-7               # float-level only (OpenCV distanceTransform thread state)


def test_mismatched_configuration_fails(PW, tmp_path):
    b = WE.load_weight_config(CFG / "b_disc_cand.json")
    e = WE.load_weight_config(CFG / "e_sobel_cont.json")
    R_b = PW.R_b(STEM, b["params"])[0]
    g = WE.registered_gate(e, STEM, R_b)            # b's map against e's registered manifest
    assert not g["passed"] and not g["R_within_tol"] and not g["w_within_tol"] and g["max_abs_dR"] > 0.1
    # b's reference with altered params (band sigma 1.5): refused by param hash, and the map differs
    alt = json.loads((CFG / "b_disc_cand.json").read_text())
    alt["params"]["band"]["sigma"] = 1.5
    p = tmp_path / "b_alt.json"
    p.write_text(json.dumps(alt))
    c = WE.load_weight_config(p)
    g2 = WE.registered_gate(c, STEM, PW.R_b(STEM, c["params"])[0])
    assert not g2["passed"] and not g2["param_hash_equals_registered"] and not g2["R_within_tol"]


def test_refusals(tmp_path):
    fro = dict(id="x", arm="a", params=WE.FROZEN_PARAMS, reference=dict(manifest="none", manifest_sha256=""))
    p = tmp_path / "frozen.json"
    p.write_text(json.dumps(fro))
    with pytest.raises(WE.WeightGateError):
        WE.load_weight_config(p)                    # identical to the frozen configuration: use the default
    alt = json.loads((CFG / "b_disc_cand.json").read_text())
    alt["reference"]["manifest_sha256"] = "0" * 64
    q = tmp_path / "badpin.json"
    q.write_text(json.dumps(alt))
    with pytest.raises(WE.WeightGateError):
        WE.load_weight_config(q)                    # manifest not the pinned one
