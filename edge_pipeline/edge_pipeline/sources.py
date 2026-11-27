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


def set_config(name: str) -> dict:
    """failure_review.set_config(name) (the frozen-label set definitions every earlier study used), with the network
    test split removed from stems, pairs and every per-stem map."""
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
