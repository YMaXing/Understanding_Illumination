"""Provenance records: environment (with the lock-file hash), input-file hashes, component versions."""

from __future__ import annotations

import platform
import re
import sys
from importlib import metadata
from pathlib import Path

from .hashing import file_sha256

LOCK = Path(__file__).resolve().parents[1] / "env.lock"


def lock_pins(path: Path = LOCK) -> dict[str, str]:
    """{package: version} for the packages env.lock pins for this platform (markers other than win32 kept)."""
    pins = {}
    for line in path.read_text().splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s;\\]+)\s*(;\s*(.*?))?\s*\\?$", line)
        if not m:
            continue
        marker = (m.group(4) or "").strip()
        if "win32" in marker and sys.platform != "win32":
            continue
        pins[m.group(1).lower().replace("_", "-")] = m.group(2)
    return pins


def installed_mismatches(path: Path = LOCK) -> dict[str, tuple[str, str | None]]:
    out = {}
    for name, ver in lock_pins(path).items():
        try:
            have = metadata.version(name)
        except metadata.PackageNotFoundError:
            have = None
        if have != ver:
            out[name] = (ver, have)
    return out


def env_info() -> dict:
    """Environment record for provenance. env_hash = SHA-256 of env.lock; installed_matches_lock checks the running env."""
    import cv2
    import numpy
    import scipy
    mism = installed_mismatches()
    return {"env_hash": file_sha256(LOCK), "lock_file": "edge_pipeline/env.lock", "installed_matches_lock": not mism,
            "mismatches": {k: list(v) for k, v in sorted(mism.items())}, "python": platform.python_version(),
            "numpy": numpy.__version__, "scipy": scipy.__version__, "cv2": cv2.__version__}


def input_hashes(paths: dict[str, str | Path]) -> dict[str, str]:
    """{name: SHA-256} for the input files a component read (sorted by name)."""
    return {k: file_sha256(paths[k]) for k in sorted(paths)}


def s1_env_info(lock_sha256: str) -> dict:
    """Environment record of the S1 stage (the ../edges uv project, which holds the frozen step functions and
    scikit-image; Phase 4c review ruling 2): its uv.lock SHA-256 (must equal the one recorded in the S1 cache key) and
    the pinned versions of the packages S1 uses, read from that lock file."""
    import tomllib
    lock = LOCK.parents[1] / "edges" / "uv.lock"
    if file_sha256(lock) != lock_sha256:
        raise ValueError("edges/uv.lock differs from the one the S1 cache was built with")
    pk = {p["name"]: p.get("version") for p in tomllib.loads(lock.read_text()).get("package", [])}
    return {"env_hash": lock_sha256, "lock_file": "edges/uv.lock",
            "versions": {k: pk.get(k) for k in ("numpy", "scipy", "scikit-image")}}
