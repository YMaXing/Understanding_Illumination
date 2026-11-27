import json

import numpy as np
import pytest

from edge_pipeline.cache import Cache, CacheKey


def key(**kw):
    base = dict(stem="img", image_sha256="a" * 64, component="adapter.step", version="1", config_hash="c" * 64,
                inputs={"raw": "r" * 64})
    base.update(kw)
    return CacheKey(**base)


def test_miss_put_hit(tmp_path):
    c = Cache(tmp_path)
    k = key()
    assert c.get(k) is None
    c.put(k, {"x": np.arange(4, dtype=np.float32)})
    got = c.get(k)
    assert np.array_equal(got["x"], np.arange(4, dtype=np.float32)) and got["x"].dtype == np.float32


@pytest.mark.parametrize("change", [dict(version="2"), dict(config_hash="d" * 64), dict(image_sha256="b" * 64),
                                    dict(inputs={"raw": "s" * 64}), dict(inputs={"raw": "r" * 64, "isd": "i" * 64}),
                                    dict(stem="img2"), dict(component="adapter.geom")])
def test_any_key_change_invalidates(tmp_path, change):
    c = Cache(tmp_path)
    c.put(key(), {"x": np.zeros(2)})
    assert c.get(key(**change)) is None
    assert c.get(key()) is not None


def test_input_order_does_not_matter():
    a = key(inputs={"raw": "r" * 64, "isd": "i" * 64})
    b = key(inputs={"isd": "i" * 64, "raw": "r" * 64})
    assert a.digest() == b.digest()


def test_sidecar_key_must_match(tmp_path):
    c = Cache(tmp_path)
    k = key()
    c.put(k, {"x": np.zeros(2)})
    meta = next(tmp_path.rglob("*.json"))
    m = json.loads(meta.read_text())
    m["key"]["config_hash"] = "e" * 64          # simulates a truncated-digest collision / tampered sidecar
    meta.write_text(json.dumps(m))
    assert c.get(k) is None


def test_versions_coexist(tmp_path):
    c = Cache(tmp_path)
    c.put(key(version="1"), {"x": np.zeros(1)})
    c.put(key(version="2"), {"x": np.ones(1)})
    assert c.get(key(version="1"))["x"][0] == 0 and c.get(key(version="2"))["x"][0] == 1
    assert len(c.entries("adapter.step")) == 2


def test_no_temp_files_left(tmp_path):
    c = Cache(tmp_path)
    c.put(key(), {"x": np.zeros(3)})
    assert not [p for p in tmp_path.rglob("*") if p.name.endswith(".tmp")]


def test_bad_key_parts_refused(tmp_path):
    with pytest.raises(ValueError):
        Cache(tmp_path).get(key(stem="../x"))
