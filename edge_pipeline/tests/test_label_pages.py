"""Labelling pages: embedded data round-trips; hidden columns never reach the visible markup."""

import html
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import label_pages as LP  # noqa: E402


def _page():
    header = ["rank", "stem", "tier", "p_material", "bbox", "crop_file", "label", "notes"]
    rows = [[str(i + 1), f"img_{i}", "1", "0.4321", "[1, 2, 3, 4]", f"crops/{i:03d}.png", "", ""] for i in range(3)]
    items = [dict(key=r[5], stem=r[1], crop="AAAA", thumb="BBBB", row=r) for r in rows]
    return header, rows, LP.page("T", "intro", LP.CONTOUR_DEFS, "", LP.CONTOUR_LABELS, header, items, "crop_file", "k", "x.csv")


def test_data_round_trip():
    header, rows, t = _page()
    D = json.loads(re.search(r'id="qdata">(.*?)</script>', t, re.S).group(1).replace("<\\/", "</"))
    assert D["header"] == header and [it["row"] for it in D["items"]] == rows and D["labels"] == LP.CONTOUR_LABELS
    assert not any(it["row"][header.index("label")] for it in D["items"])


def test_hidden_columns_not_visible():
    _, _, t = _page()
    visible = re.sub(r"<script.*?</script>", "", t, flags=re.S)
    for w in ("0.4321", "tier", "p_material", "rank"):
        assert w not in visible
    for l, d in LP.CONTOUR_DEFS:
        assert html.escape(l) in visible and html.escape(d) in visible
