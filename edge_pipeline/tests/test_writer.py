"""Bundle writer (Phase 4): a working_default bundle written from a real pipeline run round-trips through the standalone
bundle_reader with the content hash and env_hash checked."""

import json

import numpy as np
import pytest

from edge_pipeline import bundle as BU
from edge_pipeline import bundle_reader as BR
from edge_pipeline import config as CF
from edge_pipeline import pipeline as PL
from edge_pipeline import sources as SRC
from edge_pipeline import writer as WR
from edge_pipeline.hashing import file_sha256
from edge_pipeline.provenance import LOCK

STEM = ("dev", "taiwei_cui_070")


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    cfg = CF.load(SRC.ROOT / "configs" / "working_default.yaml")
    run = PL.run(cfg, *STEM)
    b = WR.bundle_from_run(run, cfg, created="2026-11-27T00:00:00")
    d = tmp_path_factory.mktemp("bundle")
    b.write(d)
    return cfg, run, b, d


def test_round_trip_standalone_reader(written):
    cfg, run, b, d = written
    r = BR.read_bundle(d, STEM[1], expect_env_hash=file_sha256(LOCK))
    assert r["content_hash"] == b.content_hash() == json.loads((d / f"{STEM[1]}.json").read_text())["content_hash"]
    assert np.array_equal(r["w"], run.out.w) and r["w"].dtype == np.float32
    assert np.array_equal(r["w_illum_term"], run.out.w_illum_term) and np.array_equal(r["w_geom_term"], run.out.w_geom_term)
    assert r["group_ids"] is None and r["meta"]["groups"]["status"] == "n/a: no region source"
    assert set(r["masks"]) == {"unresolved"} and np.array_equal(r["masks"]["unresolved"], run.out.masks["unresolved"])
    p = r["meta"]["provenance"]
    assert p["config_hash"] == run.config_hash and p["config_name"] == "working_default"
    assert p["env"]["env_hash"] == file_sha256(LOCK) and p["graph_hash"] == run.graph.content_hash()
    assert set(p["inputs"]) == {"image", "isd", "raw", "geom", "export", "export_info"}
    assert [x["tag"] for x in r["meta"]["deltas"]] == [d_.tag for d_ in run.deltas]
    assert r["meta"]["bundle_schema"] == "0.4" and r["isd"].dtype == np.float32 and r["isd"].shape == r["w"].shape + (3,)
    assert np.array_equal(r["isd"], run.isd) and (r["isd"].astype(np.float64).sum(-1) > 0).all()


def test_full_reader_agrees(written):
    _, run, b, d = written
    f = BU.read(d, STEM[1])
    assert f.content_hash() == b.content_hash() and f.graph.content_hash() == run.graph.content_hash()


def test_env_hash_mismatch_refused(written):
    _, _, _, d = written
    with pytest.raises(BR.BundleHashError):
        BR.read_bundle(d, STEM[1], expect_env_hash="0" * 64)


def test_tampered_array_refused(written, tmp_path):
    _, _, b, _ = written
    b.write(tmp_path)
    with np.load(tmp_path / f"{STEM[1]}.npz") as z:
        a = {k: z[k] for k in z.files}
    a["w"] = a["w"].copy()
    a["w"][0, 0] = np.float32(0.5) if a["w"][0, 0] != np.float32(0.5) else np.float32(0.6)
    np.savez_compressed(tmp_path / f"{STEM[1]}.npz", **a)
    with pytest.raises(BR.BundleHashError):
        BR.read_bundle(tmp_path, STEM[1])


def test_arms(written):
    cfg, run, _, _ = written
    A = WR.arms(run, cfg, ["h35sb:release", "h35sb:piece_drop"])
    assert set(A) == {"off", "all", "h35sb:release", "h35sb:piece_drop"}
    assert np.array_equal(A["all"]["w"], run.out.w)
    with pytest.raises(ValueError):
        WR.arms(run, cfg, ["h35sb:release"])           # an applied tag missing from the declared list
