import dataclasses

import numpy as np
import pytest

from edge_pipeline.hashing import array_sha256, canonical_json, file_sha256, obj_hash


def test_key_order_does_not_matter():
    assert obj_hash({"a": 1, "b": {"x": 2.5, "y": [1, 2]}}) == obj_hash({"b": {"y": [1, 2], "x": 2.5}, "a": 1})


def test_tuple_and_list_hash_the_same():
    assert obj_hash({"a": (1, 2)}) == obj_hash({"a": [1, 2]})


def test_numpy_scalars_are_plain():
    assert canonical_json({"a": np.float32(0.5), "b": np.int64(3), "c": np.bool_(True)}) == '{"a":0.5,"b":3,"c":true}'


def test_value_changes_change_the_hash():
    assert obj_hash({"a": 0.05}) != obj_hash({"a": 0.050000001})
    assert obj_hash({"a": 1}) != obj_hash({"a": 1.0})    # typed configs coerce before hashing (test_config)


def test_non_finite_refused():
    for v in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            obj_hash({"a": v})


def test_dataclass_canonical():
    @dataclasses.dataclass(frozen=True)
    class P:
        b: float = 2.0
        a: int = 1
    assert canonical_json(P()) == '{"a":1,"b":2.0}'


def test_array_hash_sensitive_to_dtype_and_shape():
    a = np.arange(6, dtype=np.float32)
    assert array_sha256(a) == array_sha256(a.copy())
    assert array_sha256(a) != array_sha256(a.astype(np.float64))
    assert array_sha256(a) != array_sha256(a.reshape(2, 3))
    assert array_sha256(a.reshape(2, 3).T) == array_sha256(np.ascontiguousarray(a.reshape(2, 3).T))


def test_file_hash(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"abc")
    assert file_sha256(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
