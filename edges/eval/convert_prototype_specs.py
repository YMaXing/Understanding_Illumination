"""One-off: prototype_ref/gt_specs.py -> edges/eval/labels/dev/<stem>.json (provenance; rerunnable).

    env -u PYTHONPATH uv run --project edges python -m edges.eval.convert_prototype_specs
"""

from __future__ import annotations

import ast
from pathlib import Path

from .gt import LABELS_ROOT, save_labels

SPECS_PY = Path(__file__).resolve().parents[1] / "prototype_ref" / "gt_specs.py"
DEV_IMAGE_DIR = "depth_and_surface_normal_edges"  # the stems are also in val_set/ (byte-identical copies)


def read_specs(path: Path = SPECS_PY) -> dict:
    """Parse the SPECS literal without executing the file."""
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "SPECS" for t in node.targets):
            v = node.value
            if isinstance(v, ast.Dict):
                return {ast.literal_eval(k): _call_dict(c) for k, c in zip(v.keys, v.values)}
    raise ValueError(f"no SPECS in {path}")


def _call_dict(node) -> dict:
    """dict(b=[...], neg=[...]) -> {"b": ..., "neg": ...}."""
    if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "dict" and not node.args:
        return {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}
    return ast.literal_eval(node)


def to_label(stem: str, sp: dict) -> dict:
    return {
        "stem": stem,
        "image": f"{DEV_IMAGE_DIR}/{stem}.tif",
        "boundaries": [{"dark_seed": list(dk), "lit_seed": list(lt), "roi": list(roi)} for dk, lt, roi in sp["b"]],
        "negatives": [list(n) for n in sp["neg"]],
        "source": "prototype_ref/gt_specs.py",
    }


def main() -> None:
    out = LABELS_ROOT / "dev"
    for stem, sp in read_specs().items():
        save_labels(to_label(stem, sp), out / f"{stem}.json")
        print(out / f"{stem}.json")


if __name__ == "__main__":
    main()
