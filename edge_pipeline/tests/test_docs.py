import re
from pathlib import Path

from edge_pipeline.evidence import EVIDENCE

DOCS = Path(__file__).resolve().parents[1] / "docs"


def test_schemas_page_lists_every_evidence_channel():
    text = (DOCS / "SCHEMAS.md").read_text()
    listed = {part.strip() for cell in re.findall(r"^\| ([^|]+?) \|", text, flags=re.M) for part in cell.split(",")}
    missing = sorted(set(EVIDENCE) - listed)
    assert not missing, missing
