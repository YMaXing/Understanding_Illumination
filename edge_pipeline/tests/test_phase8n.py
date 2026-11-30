"""Phase 8n (parallel): the taiwei_cui_084 position-group rule and the hand-traced rail mask. No labels."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import phase8n_084 as N  # noqa: E402


def test_group_rule_order():
    assert N.group_of(35, 30) == "upper rail line"
    assert N.group_of(1000, 155) == "upper rail line"
    assert N.group_of(500, 220) == "lower rail band"
    assert N.group_of(820, 300) == "wall cast shadow"
    assert N.group_of(600, 414) == "steps"
    assert N.group_of(115, 694) == "steps"


def test_rail_mask_follows_trace():
    m = N.rail_mask((768, 1023))
    assert m[75, 530] and m[185, 530] and m[136, 950] and m[198, 950]
    assert not m[100, 530] and not m[215, 530] and not m[400, 500]
