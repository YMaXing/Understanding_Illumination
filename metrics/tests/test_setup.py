"""Checkpoint 5: fresh-clone setup pieces (local config, optional imports, split assignment, schema upgrade,
overlay archive, prepare's hash check)."""

import json
import sys
import tarfile
from pathlib import Path

import pytest

M = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(M / "tools"))
from core import config as K  # noqa: E402


def test_local_config_merges(tmp_path, monkeypatch):
    lp = tmp_path / "config.local.yaml"
    lp.write_text("dataset:\n  val_set: /somewhere/else\nmaps:\n  illum_edges:\n    dev_v2: {dir: x, key: illum}\n")
    monkeypatch.setattr(K, "LOCAL_CONFIG", lp)
    c = K.load_config()
    assert c["dataset"]["val_set"] == "/somewhere/else" and c["_local"] == str(lp)
    assert c["maps"]["illum_edges"]["dev_v2"]["key"] == "illum" and c["maps"]["geom_v1_1"]["key"] == "w"
    assert c["thresholds"]["tau"] == 0.10                                    # untouched keys survive
    monkeypatch.setattr(K, "LOCAL_CONFIG", tmp_path / "absent.yaml")
    assert K.load_config()["_local"] is None


def test_tracked_config_has_no_machine_paths():
    txt = (M / "config.yaml").read_text()
    assert "/mnt/" not in txt and ":\\" not in txt and "/home/" not in txt
    assert "loss/outputs" not in txt and "illumination_edge/outputs" not in txt


def test_optional_import_placeholder():
    m = K._stub("material_edges_test")
    with pytest.raises(ImportError, match="not in this clone"):
        m.detect


def test_split_allocation():
    import assign_splits as AS
    cnt = AS.allocate([21, 25, 54], [60, 20, 20])
    assert cnt == [[13, 4, 4], [15, 5, 5], [32, 11, 11]]
    assert [sum(c[k] for c in cnt) for k in range(3)] == [60, 20, 20]


def test_split_record_matches_files(cfg):
    rec = json.loads(K.repo_path(cfg["paths"]["split_assignment"]).read_text())
    assert rec["totals"] == {"train": 60, "val": 20, "test": 20}
    for x in rec["images"]:
        assert K.split_of(cfg, x["stem"]) == x["split"]
    glossy = {x["stem"] for x in rec["images"] if x["glossy_pool"]}
    assert len(glossy) == 21 and glossy <= K.glossy_pool(cfg)


def test_upgrade_1_0_to_1_1():
    import upgrade_schema_1_1 as UP
    old = dict(schema_version="1.0", image="x", set="dev_v2", seen_in_training="unknown", width=5, height=5,
               pairs=[dict(id="t=1", image="x", type="m", A=dict(x=1, y=1, r=1), B=dict(x=3, y=1, r=1), confidence="sure",
                           split="eval", overlay_seen="unknown", annotator="Y", created="2026-11-18T00:00:00Z", note="",
                           schema_version="1.0")], s_seed_log=[], legacy={})
    new = UP.upgrade(old, "val")
    assert new["schema_version"] == "1.1" and new["split"] == "val" and list(new)[:4] == ["schema_version", "image", "set", "split"]
    assert "split" not in new["pairs"][0] and new["pairs"][0]["used_in_loss"] is False and new["pairs"][0]["schema_version"] == "1.1"
    assert UP.upgrade(new, "val") is None                                    # idempotent


def test_overlay_archive_roundtrip(cfg, tmp_path, monkeypatch):
    import overlays as OV
    stem = "taiwei_cui_080"
    cache = K.repo_path(cfg["annotate"]["cache"])
    if not (cache / stem / "meta.json").exists():
        pytest.skip("annotation cache not built on this machine (metrics/run.sh annotate/prepare.py)")
    meta = json.loads((cache / stem / "meta.json").read_text())
    if not any("imported" not in o["source"] for o in meta["overlays"]):
        pytest.skip("no overlays built from local detector maps on this machine (export only ships those)")
    arc = tmp_path / "ov.tar.gz"
    OV.export(cfg, arc, stem)
    with tarfile.open(arc) as t:
        names = t.getnames()
    assert "manifest.json" in names and any(n.startswith(stem + "/") for n in names)
    fake = tmp_path / "cache"
    monkeypatch.setitem(cfg["annotate"], "cache", str(fake))
    OV.do_import(cfg, arc)
    imp = json.loads((fake / stem / "imported" / "imported.json").read_text())
    assert set(imp["files"]) <= {"illum", "material", "geom"} and imp["files"]
    bad = tmp_path / "bad.tar.gz"                                             # an archive for a different image file
    with tarfile.open(arc) as t:
        man = json.loads(t.extractfile("manifest.json").read())
        blobs = {n: t.extractfile(n).read() for n in names if n != "manifest.json"}
    man["images"][stem]["image_sha256"] = "0" * 64
    import io
    with tarfile.open(bad, "w:gz") as t:
        for n, b in [("manifest.json", json.dumps(man).encode())] + list(blobs.items()):
            ti = tarfile.TarInfo(n); ti.size = len(b); t.addfile(ti, io.BytesIO(b))
    fake2 = tmp_path / "cache2"
    monkeypatch.setitem(cfg["annotate"], "cache", str(fake2))
    OV.do_import(cfg, bad)
    assert not (fake2 / stem / "imported").exists()                           # refused


def test_prepare_refuses_hash_mismatch(cfg, tmp_path, monkeypatch):
    sys.path.insert(0, str(M / "annotate"))
    import prepare as PR
    from conftest import need_dataset
    stem = "taiwei_cui_080"
    need_dataset(cfg, [stem])
    ann = tmp_path / "ann"
    ann.mkdir()
    f = json.loads((K.repo_path(cfg["paths"]["annotations"]) / f"{stem}.json").read_text())
    f["image_sha256"] = "f" * 64
    (ann / f"{stem}.json").write_text(json.dumps(f))
    monkeypatch.setitem(cfg["paths"], "annotations", str(ann))
    with pytest.raises(SystemExit, match="Refusing"):
        PR.check_hash(cfg, stem)
