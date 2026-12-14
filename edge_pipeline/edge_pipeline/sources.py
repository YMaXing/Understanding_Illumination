"""Repository paths, the network-test-split guard, and access to illumination_edge (imported, never edited).

Ruling 5 (DECISIONS.md 2026-11-26): images in the network test split are excluded from every phase - no runs,
caches, metrics or reports. `assert_allowed` / `allowed` enforce it from metrics/splits/split100.json (any stem whose
split is "test"), not from a hard-coded list; EXCLUDED_TEST_46 is the four of the 46 it removes, kept as a cross-check.
"""

from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent                       # edge_pipeline/
CODEBASE = ROOT.parent                  # repository root
IE = CODEBASE / "illumination_edge"
IE_OUT = IE / "outputs"
METRICS = CODEBASE / "metrics"
SPLIT_FILE = METRICS / "splits" / "split100.json"
ANNOTATIONS = METRICS / "annotations"
ANNOTATIONS_TAG = "annotations-v1.1"
OUT = ROOT / "outputs"

IE_SETS = ("dev", "heldout", "glossy", "glossy_confirm")      # failure_review.set_config names (the 46)
GLOSSY_SETS = ("glossy", "glossy_confirm")
FRESH_SET = "draw54"                    # the 38 draw54 train / val images (Phase 4b; caches under outputs/fresh38/)
FRESH = OUT / "fresh38"
VAL_SET = CODEBASE / "image_data" / "val_set"
EXCLUDED_TEST_46 = ("adke_neel_006", "adke_neel_007", "amir_adnan_044", "visaria_keval_042")


class SplitExcludedError(RuntimeError):
    pass


@functools.lru_cache(maxsize=1)
def split_table() -> dict:
    d = json.loads(SPLIT_FILE.read_text())["images"]
    return {r["stem"]: r for r in d} if isinstance(d, list) else dict(d)


def split_of(stem: str) -> str:
    t = split_table()
    if stem not in t:
        raise KeyError(f"{stem} is not in {SPLIT_FILE.name}")
    return t[stem]["split"]


def assert_allowed(stem: str) -> None:
    if split_of(stem) == "test":
        from . import test_override as _TO      # owner-approved narrow override (DECISIONS 2026-12-13); image-only
        if _TO.admits(stem):
            return
        raise SplitExcludedError(f"{stem} is in the network test split; excluded from every phase (ruling 5)")


def allowed(stems) -> list[str]:
    return [s for s in stems if split_of(s) != "test"]


def admit_rows(rows, key: str = "image") -> tuple[list, list[str]]:
    """Split guard for row streams (ruling 8): (admitted rows, sorted stems refused). A row whose `key` names a
    network-test image is refused before any use; an unknown stem raises (KeyError) rather than passing."""
    kept, refused = [], set()
    for r in rows:
        s = r[key]
        if split_of(s) == "test":
            refused.add(s)
        else:
            kept.append(r)
    return kept, sorted(refused)


def ie_path() -> None:
    """Put illumination_edge/ on sys.path (its modules import each other by bare name)."""
    p = str(IE)
    if p not in sys.path:
        sys.path.insert(0, p)


def fresh_stems() -> list[str]:
    """The draw54 train / val stems of split100.json, in file order, through the split guard (38)."""
    d = json.loads(SPLIT_FILE.read_text())["images"]
    rows = d if isinstance(d, list) else [dict(stem=k, **v) for k, v in d.items()]
    stems = [r["stem"] for r in rows if r["set"] == FRESH_SET and r["split"] in ("train", "val")]
    for s in stems:
        assert_allowed(s)
    return stems


def fresh_config() -> dict:
    """set_config-shaped paths for the 38 (Phase 4b caches). No frozen labels exist for them: pairs is empty."""
    stems = fresh_stems()
    return dict(name=FRESH_SET, title="draw54 train / val (38; Phase 4b fresh caches)", stems=stems,
                img={s: VAL_SET / f"{s}.tif" for s in stems}, isd={s: FRESH / "isd" / f"{s}_isd.tiff" for s in stems},
                det=FRESH / "det" / "step_minus_material", raw=FRESH / "det" / "step_raw",
                geom=FRESH / "geom" / "stage_b" / "geom_v1_1", pairs=[], sky_n=0, excluded_test=[])


def export_dir(name: str) -> Path:
    """Where export_fields wrote a set's evidence: the 42 in illumination_edge/outputs/export_fields, the 38 in
    outputs/fresh38/export_fields."""
    return FRESH / "export_fields" if name == FRESH_SET else IE_OUT / "export_fields"


def set_config(name: str) -> dict:
    """failure_review.set_config(name) (the frozen-label set definitions every earlier study used), with the network
    test split removed from stems, pairs and every per-stem map. "draw54" gives the Phase 4b paths (fresh_config)."""
    if name == FRESH_SET:
        return fresh_config()
    ie_path()
    import failure_review as FR
    cfg = FR.set_config(name)
    keep = set(allowed(cfg["stems"]))
    out = dict(cfg)
    out["stems"] = [s for s in cfg["stems"] if s in keep]
    out["pairs"] = [q for q in cfg["pairs"] if q["image"] in keep]
    for k in ("img", "isd"):
        out[k] = {s: v for s, v in cfg[k].items() if s in keep}
    out["excluded_test"] = sorted(set(cfg["stems"]) - keep)
    return out


def jobs_42() -> list[tuple[str, str]]:
    """[(set, stem)] for the 42 (the 46 minus the network test split), in set order."""
    jobs = [(n, s) for n in IE_SETS for s in set_config(n)["stems"]]
    return jobs


def jobs_38() -> list[tuple[str, str]]:
    """[(draw54, stem)] for the 38 fresh train / val images."""
    return [(FRESH_SET, s) for s in fresh_stems()]
