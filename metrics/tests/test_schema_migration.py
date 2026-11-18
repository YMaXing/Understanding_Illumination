"""Schema v1 (§3) and the lossless migration (C5, C6, the 070 ruling)."""

import copy
import json

import pytest

import migrate_v0 as MG
from core import config as K
from core import schema as SC


@pytest.fixture(scope="module")
def files(cfg):
    return MG.read_files(cfg)


def a_pair(**kw):
    p = dict(id="t=1", image="x", type="m", A=dict(x=1, y=2, r=2), B=dict(x=5, y=2, r=2), confidence="sure",
             split="eval", overlay_seen="unknown", annotator="Yueren", created="2026-11-18T00:00:00.000Z", note="",
             schema_version="1.0")
    p.update(kw)
    return p


def a_file(*pairs):
    return dict(schema_version="1.0", image="x", set="dev_v2", seen_in_training="unknown", width=10, height=10,
                pairs=list(pairs), s_seed_log=[], legacy={})


def test_validator_covers_schema():
    assert SC.unsupported_keywords(SC.load_schema()) == []


@pytest.mark.parametrize("pair,ok", [
    (a_pair(), True),
    (a_pair(type="i", lit_end="A"), True),
    (a_pair(type="i"), False),                                            # i needs lit_end
    (a_pair(lit_end="A"), False),                                         # lit_end only on i
    (a_pair(type="s", lighting="lit", pool="random"), True),
    (a_pair(type="s", lighting="lit", pool="random", gap_ref="g1"), False),  # gap_ref only for targeted
    (a_pair(type="s", lighting="shadow", pool="targeted"), False),        # targeted needs gap_ref
    (a_pair(type="s", lighting="shadow", pool="targeted", gap_ref="F10"), True),
    (a_pair(type="d", material="same", illumination="different"), True),
    (a_pair(type="d", material="same"), False),
    (a_pair(material="same", illumination="same"), False),                # d fields only on d
    (a_pair(overlay_seen=True), True),
    (a_pair(overlay_seen=1), False),                                      # True != 1
    (a_pair(confidence="maybe"), False),
    (a_pair(annotator=" Yueren"), False),                                 # trimmed names only
    (a_pair(annotator=""), False),
    (a_pair(id="1794"), False),
    (a_pair(A=dict(x=1, y=2, r=0)), False),
    (a_pair(A=dict(x=1, y=2)), False),
    (a_pair(extra=1), False),
    (a_pair(last_edited_by="Ana", edited="2026-11-18T01:02:03Z"), True),
])
def test_schema_cases(pair, ok):
    assert (SC.validate_file(a_file(pair)) == []) is ok


def test_cross_field_rules():
    assert SC.validate_file(a_file(a_pair(), a_pair()))                     # duplicate id
    assert SC.validate_file(a_file(a_pair(image="y")))                      # image mismatch


def test_all_files_valid(files):
    assert len(files) == 46
    for stem, f in files.items():
        assert SC.validate_file(f) == [], stem


def test_migration_lossless(cfg):
    assert MG.verify(cfg) == []


def test_migration_defaults_and_070(cfg, files):
    n = 0
    ids = set()
    for f in files.values():
        for p in f["pairs"]:
            n += 1
            assert p["id"] not in ids
            ids.add(p["id"])
            assert (p["annotator"], p["confidence"], p["split"], p["overlay_seen"]) == ("Yueren", "sure", "eval", "unknown")
        assert f["seen_in_training"] == "unknown"
    assert n == 871 + 1098 + 1428 + 1614
    p = next(p for p in files["taiwei_cui_070"]["pairs"] if p["id"] == "t=1794165897383")
    assert p["type"] == "b" and p["legacy"]["v0"]["type"] == "m" and p["legacy"]["relabel"]["to"] == "b"


def test_deleted_never_in_pairs(files):
    for f in files.values():
        live = {p["id"] for p in f["pairs"]}
        assert not live & {f"t={d['v0']['t']}" for d in f["legacy"]["deleted"]}


def test_annotators_file(cfg):
    a = json.loads((K.repo_path(cfg["paths"]["annotations"]) / "annotators.json").read_text())
    assert a["annotators"] == ["Yueren"]


def test_verify_detects_tampering(cfg, files, monkeypatch):
    f2 = copy.deepcopy(files)
    f2["taiwei_cui_075"]["pairs"][0]["legacy"]["v0"]["a_row"] += 1
    monkeypatch.setattr(MG, "read_files", lambda c: f2)
    assert MG.verify(cfg)
