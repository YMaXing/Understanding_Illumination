"""Content-addressed cache for per-image component outputs.

Key = (image stem, image SHA-256, component name, component version, config hash, input hashes). The input hashes
are the SHA-256s of the files the component read, plus the digests of upstream cache entries, so any upstream
change invalidates everything downstream. Nothing is ever overwritten under a key: a changed key is a new entry.

Layout: <root>/<component>/<version>/<stem>/<digest[:20]>.npz with a sidecar .json holding the full key. A hit
requires the sidecar key to equal the requested key exactly (a truncated-digest collision is a miss).
Writes go to a temporary file in the same directory and are moved into place with os.replace (atomic).
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import numpy as np

from . import SCHEMA_VERSIONS
from .hashing import canonical_json, obj_hash, to_plain


@dataclass(frozen=True)
class CacheKey:
    stem: str
    image_sha256: str
    component: str
    version: str
    config_hash: str
    inputs: Mapping[str, str] = field(default_factory=dict)

    def plain(self) -> dict:
        return dict(schema=SCHEMA_VERSIONS["cache"], stem=self.stem, image_sha256=self.image_sha256,
                    component=self.component, version=self.version, config_hash=self.config_hash,
                    inputs=dict(sorted(self.inputs.items())))

    def digest(self) -> str:
        return obj_hash(self.plain())


class Cache:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _paths(self, key: CacheKey) -> tuple[Path, Path]:
        for part in (key.component, key.version, key.stem):
            if not part or "/" in part or part.startswith("."):
                raise ValueError(f"invalid cache key part {part!r}")
        d = self.root / key.component / key.version / key.stem
        stem = key.digest()[:20]
        return d / f"{stem}.npz", d / f"{stem}.json"

    def get(self, key: CacheKey) -> dict[str, np.ndarray] | None:
        npz, meta = self._paths(key)
        if not (npz.exists() and meta.exists()):
            return None
        m = json.loads(meta.read_text())
        if m.get("key") != to_plain(key.plain()):
            return None
        with np.load(npz, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def put(self, key: CacheKey, arrays: Mapping[str, np.ndarray], info: Mapping | None = None) -> str:
        npz, meta = self._paths(key)
        npz.parent.mkdir(parents=True, exist_ok=True)
        _atomic(npz, lambda f: np.savez_compressed(f, **arrays))
        _atomic(meta, lambda f: f.write(canonical_json(dict(key=key.plain(), digest=key.digest(), info=info or {})).encode()))
        return key.digest()

    def entries(self, component: str | None = None) -> list[Path]:
        base = self.root / component if component else self.root
        return sorted(base.rglob("*.json")) if base.exists() else []


def _atomic(path: Path, write) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
