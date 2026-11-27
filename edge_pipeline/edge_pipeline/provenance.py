"""Provenance records: environment, input-file hashes, component versions."""

from __future__ import annotations

import platform
from pathlib import Path

from .hashing import file_sha256


def env_info() -> dict:
    """Versions of the numeric stack (bit-exactness depends on them)."""
    import cv2
    import numpy
    import scipy
    return {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
            "cv2": cv2.__version__}


def input_hashes(paths: dict[str, str | Path]) -> dict[str, str]:
    """{name: SHA-256} for the input files a component read (sorted by name)."""
    return {k: file_sha256(paths[k]) for k in sorted(paths)}
