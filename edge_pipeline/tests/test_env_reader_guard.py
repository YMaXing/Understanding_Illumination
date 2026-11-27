import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from edge_pipeline import provenance as PV
from edge_pipeline import sources as SRC
from edge_pipeline.bundle import Bundle

ROOT = Path(__file__).resolve().parents[1]


def test_lock_matches_installed_env():
    pins = PV.lock_pins()
    assert {"numpy", "scipy", "opencv-python-headless", "pyyaml", "pytest"} <= set(pins)
    assert pins["numpy"] == "2.5.4" and pins["scipy"] == "1.18.1" and pins["opencv-python-headless"] == "5.0.0.93"
    assert PV.installed_mismatches() == {}
    e = PV.env_info()
    assert e["installed_matches_lock"] and len(e["env_hash"]) == 64


def _bundle(graph):
    H, W = graph.shape
    w = np.random.default_rng(0).uniform(0.05, 1, (H, W)).astype(np.float32)
    prov = dict(config_name="t", config_hash="c" * 64, config={}, components={}, inputs={}, env=PV.env_info())
    st = {"unresolved": "disabled", "glossy_eval_exclusion": "n/a: no source", "thin_shadow_deferral": "disabled"}
    return Bundle("img", w, w.copy(), np.ones((H, W), np.float32), graph, prov, mask_status=st, created="x")


def test_reader_needs_only_numpy(tmp_path, graph):
    b = _bundle(graph)
    b.write(tmp_path)
    code = f"""
import sys, importlib.util
for m in ("scipy", "cv2", "yaml", "edge_pipeline"):
    sys.modules[m] = None                      # any import of these fails
spec = importlib.util.spec_from_file_location("bundle_reader", {str(ROOT / 'edge_pipeline' / 'bundle_reader.py')!r})
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
b = R.read_bundle({str(tmp_path)!r}, "img")
print(b["content_hash"], "x".join(map(str, b["w"].shape)), b["group_ids"] is None, b["meta"]["provenance"]["env"]["env_hash"][:8])
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out[0] == b.content_hash() and out[2] == "True" and out[3] == PV.env_info()["env_hash"][:8]


def test_reader_refuses_tampered_bundle(tmp_path, graph):
    from edge_pipeline import bundle_reader as R
    _bundle(graph).write(tmp_path)
    p = tmp_path / "img.json"
    m = json.loads(p.read_text())
    m["provenance"]["env"]["env_hash"] = "0" * 64
    p.write_text(json.dumps(m))
    with pytest.raises(R.BundleHashError):
        R.read_bundle(tmp_path, "img")


def test_bundle_requires_env_hash(graph):
    from edge_pipeline.bundle import BundleError
    b = _bundle(graph)
    b.provenance["env"] = {"numpy": "x"}
    with pytest.raises(BundleError):
        b.validate()


def test_split_guard_refuses_test_rows():
    rows = [dict(image="taiwei_cui_070", v=1), dict(image="adke_neel_006", v=2), dict(image="visaria_keval_042", v=3),
            dict(image="acharya_mrudula_048", v=4)]
    kept, refused = SRC.admit_rows(rows)
    assert [r["image"] for r in kept] == ["taiwei_cui_070", "acharya_mrudula_048"]
    assert refused == ["adke_neel_006", "visaria_keval_042"]
    with pytest.raises(KeyError):                      # an unknown stem is not silently admitted
        SRC.admit_rows([dict(image="no_such_image_000")])


def test_parity_targets_reader_goes_through_the_guard(tmp_path):
    sys.path.insert(0, str(ROOT / "tools"))
    import parity_targets as PT
    p = tmp_path / "pairs.csv"
    p.write_text("set,image,type,w4\nglossy_confirm,amir_adnan_044,m,1.0\ndev,taiwei_cui_070,i,2.0\n"
                 "glossy_confirm,adke_neel_007,i,0.5\n")
    kept, refused = PT.load_rows(p, {"set", "image", "type", "w4"})
    assert [r["image"] for r in kept] == ["taiwei_cui_070"] and refused == ["adke_neel_007", "amir_adnan_044"]
