"""Phase 4b: change dependencies and arm validity (Phase 4 review ruling 2), the draw54 set, fresh descriptors."""

from edge_pipeline import harness as HA
from edge_pipeline import labels as LB
from edge_pipeline import sources as SRC

R, P = ("h35sb", "release"), ("h35sb", "piece_drop")


def test_change_dependencies():
    assert HA.alone_allowed(*R) and not HA.alone_allowed(*P)
    assert HA.arm_valid(set()) and HA.arm_valid({R}) and HA.arm_valid({R, P})
    assert not HA.arm_valid({P})                         # piece_drop without release cannot exist


def test_draw54_set():
    st = SRC.fresh_stems()
    assert len(st) == 38 and sum(SRC.split_of(s) == "train" for s in st) == 28
    assert not set(st) & {s for _, s in SRC.jobs_42()}
    cfg = SRC.set_config(SRC.FRESH_SET)
    assert cfg["pairs"] == [] and cfg["stems"] == st
    assert SRC.export_dir(SRC.FRESH_SET) == SRC.FRESH / "export_fields"
    assert SRC.export_dir("dev") == SRC.IE_OUT / "export_fields"
    train = [s for _, s in SRC.jobs_42() + SRC.jobs_38() if SRC.split_of(s) == "train"]
    assert len(train) == 60


def test_fresh_descriptors_reproduce_walkthrough_on_one_image():
    v, info = LB.v11_pairs_fresh("dev", "taiwei_cui_070")
    sh = info["shared"]
    assert sh["n"] > 0 and sh["equal"] == sh["n"]
    assert set(sh["by_type"]) >= {"i", "m"}              # both the i / b and the m rule are exercised

