import numpy as np
import pytest

from edge_pipeline import sources as SRC
from edge_pipeline.evidence import EVIDENCE, EvidenceError, EvidenceStore


def test_store_validates_dtype_and_shape():
    ev = EvidenceStore((4, 5), 3, net_shape=(2, 3))
    ev.put("geom.w", np.ones((4, 5), np.float32), {"source": "t"})
    ev.put("step.abs_s4", np.ones((4, 5), np.float32), {"source": "t"})
    ev.put("geom.n_hat", np.zeros((2, 3, 3), np.float32), {"source": "t"})
    with pytest.raises(EvidenceError):
        ev.put("geom.w", np.ones((4, 5), np.float16), {})          # dtype
    with pytest.raises(EvidenceError):
        ev.put("geom.w", np.ones((5, 4), np.float32), {})          # shape
    with pytest.raises(EvidenceError):
        ev.put("step.dlogrgb4", np.ones((4, 5), np.float32), {})   # channels
    with pytest.raises(EvidenceError):
        ev.put("no.such", np.ones(1), {})
    with pytest.raises(ValueError):
        ev.get("geom.w")[0, 0] = 0                                 # read-only
    assert ev.provenance()["geom.w"]["array_sha256"]


def test_attribution_is_diagnostic_only():
    assert EVIDENCE["geom.attribution_net"].diagnostic_only
    assert not any(s.diagnostic_only for k, s in EVIDENCE.items() if k != "geom.attribution_net")
    assert EVIDENCE["geom.w"].resolution == "full" and EVIDENCE["geom.surfaces"].group == "geometry"


def test_split_guard():
    t = SRC.split_table()
    group_a_test = sorted(s for s, r in t.items() if r["annotator_group"] == "A" and r["split"] == "test")
    assert group_a_test == sorted(SRC.EXCLUDED_TEST_46)
    for s in SRC.EXCLUDED_TEST_46:
        with pytest.raises(SRC.SplitExcludedError):
            SRC.assert_allowed(s)
    fresh = [s for s, r in t.items() if r["set"] == "draw54" and r["split"] in ("train", "val")]
    assert len(fresh) == 38 and SRC.allowed(fresh) == fresh
    assert sum(r["annotator_group"] == "A" and r["split"] != "test" for r in t.values()) == 42
