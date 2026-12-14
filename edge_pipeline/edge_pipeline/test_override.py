"""Narrow, owner-approved override of the network-test split guard (ruling 5) for the pipeline study's test front end
(DECISIONS.md 2026-12-13, "owner decisions on the test front end"). Image-only steps; every annotation read refused.

The override is on only when the environment variable PIPELINE_TEST_FRONTEND equals the token of the exact test set:
SHA-256 of the sorted test stems of metrics/splits/split100.json joined by newlines (`token()`). Then, and only for
those stems, `admits(stem)` is True, and the first admission installs a process-wide audit hook that raises on any
open / listdir / scandir of a path under metrics/annotations, and on any subprocess whose arguments mention
"annotations" (git show annotations-v1.1:...). Audit hooks cannot be removed, so the refusal lasts for the process.

Self-contained (standard library only), so training/training/common.py and edge_pipeline/edge_pipeline/sources.py can
both use it.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ENV = "PIPELINE_TEST_FRONTEND"
CODEBASE = Path(__file__).resolve().parents[2]
SPLIT_FILE = CODEBASE / "metrics" / "splits" / "split100.json"
_INSTALLED = False


class AnnotationRefused(PermissionError):
    pass


def test_stems() -> list[str]:
    d = json.loads(SPLIT_FILE.read_text())["images"]
    rows = d if isinstance(d, list) else [dict(stem=k, **v) for k, v in d.items()]
    return sorted(r["stem"] for r in rows if r["split"] == "test")


def token() -> str:
    return hashlib.sha256("\n".join(test_stems()).encode()).hexdigest()


def active() -> bool:
    return os.environ.get(ENV, "") == token()


def _refuse(what):
    raise AnnotationRefused(f"test front-end override: annotation access refused ({what})")


def _hook(event, args):
    if event in ("open", "os.listdir", "os.scandir") and args:
        p = args[0]
        if isinstance(p, (str, bytes, os.PathLike)):
            s = os.fsdecode(p).replace("\\", "/")
            if "metrics/annotations" in s:
                _refuse(f"{event} {s}")
    elif event == "subprocess.Popen" and len(args) > 1:
        a = args[1]
        txt = " ".join(map(os.fsdecode, a)) if isinstance(a, (list, tuple)) else os.fsdecode(a) if a is not None else ""
        if "annotations" in txt:
            _refuse(f"subprocess {txt[:200]}")


def install_hook() -> None:
    global _INSTALLED
    if not _INSTALLED:
        sys.addaudithook(_hook)
        _INSTALLED = True


def admits(stem: str) -> bool:
    """True only with the override on and stem in the test set; installs the annotation refusal first."""
    if not active() or stem not in set(test_stems()):
        return False
    install_hook()
    return True
