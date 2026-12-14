"""training/: paths, the split guard, bundle access (bundle_reader only), log I (the grader's own loader), provenance.

Rules (DECISIONS.md 2026-11-27, Phase 6 review rulings 4-5 and Phase 7 scope):
  - loss inputs come only from edge_pipeline bundles, read with the standalone edge_pipeline/edge_pipeline/bundle_reader.py
    (numpy only) and its content-hash + env_hash check;
  - log I comes only from the grader's loader (metrics/core/io.load_image: full resolution, stored frame, natural log of
    max(I, 1)); metrics/ is imported read-only and never modified;
  - every stem passes the split guard (metrics/splits/split100.json); test images are refused everywhere, and the grader
    is never called with test=True.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import platform
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent                                  # training/
CODEBASE = ROOT.parent
METRICS = CODEBASE / "metrics"
EDGE = CODEBASE / "edge_pipeline"
BUNDLES = EDGE / "outputs" / "bundles"
OUT = ROOT / "outputs"
SPLIT_FILE = METRICS / "splits" / "split100.json"
TORCH_ENV_LOCK = CODEBASE / "geometry" / "dedicated" / "uv.lock"
GRADER_ENV_LOCK = METRICS / "uv.lock"
EDGE_ENV_LOCK = EDGE / "env.lock"
ARMS = ("working_default_regions_v1", "working_default_nolap_regions_v1", "illum_only_regions_v1")


class SplitRefused(RuntimeError):
    pass


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


@lru_cache(maxsize=1)
def split_table() -> dict:
    d = json.loads(SPLIT_FILE.read_text())["images"]
    return {r["stem"]: r for r in d} if isinstance(d, list) else dict(d)


def assert_allowed(stem: str) -> None:
    r = split_table().get(stem)
    if r is None:
        raise KeyError(f"{stem} is not in split100.json")
    if r["split"] == "test":
        spec = importlib.util.spec_from_file_location("_test_override", EDGE / "edge_pipeline" / "test_override.py")
        _TO = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_TO)         # owner-approved narrow override (DECISIONS 2026-12-13); image-only
        if _TO.admits(stem):
            return
        raise SplitRefused(f"{stem} is in the test split: refused (training layer)")


def stems(split: str) -> list[str]:
    """train or val stems (split100.json order); 'test' is refused."""
    if split not in ("train", "val"):
        raise SplitRefused(f"split {split!r} refused: train and val only")
    return [s for s, r in split_table().items() if r["split"] == split]


def glossy(stem: str) -> bool:
    return bool(split_table()[stem].get("glossy_pool"))


@lru_cache(maxsize=1)
def bundle_reader():
    spec = importlib.util.spec_from_file_location("ep_bundle_reader", EDGE / "edge_pipeline" / "bundle_reader.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_bundle(arm: str, stem: str) -> dict:
    """The arm's bundle through bundle_reader (content hash checked; env_hash must be edge_pipeline's env.lock)."""
    assert_allowed(stem)
    b = bundle_reader().read_bundle(BUNDLES / arm, stem, expect_env_hash=sha256(EDGE_ENV_LOCK))
    if b["isd"] is None or b["region"] is None:
        raise ValueError(f"{arm}/{stem}: a schema-0.4 region bundle (isd + region slot) is required")
    return b


def loss_inputs(arm: str, stem: str) -> dict:
    """numpy arrays the loss needs: w (H, W), n (H, W, 3), region ids (H, W), eligible (H, W) bool, and the masks."""
    b = read_bundle(arm, stem)
    r = b["region"]
    band, sky, sat, small = (r[f"mask/{k}"].astype(bool) for k in ("band", "sky", "saturated", "small"))
    return dict(w=b["w"], n=b["isd"], regions=b["group_ids"].astype(np.int64), band=band, sky=sky, saturated=sat, small=small,
                eligible=~(band | sky | sat | small), content_hash=b["content_hash"],
                config_hash=b["meta"]["provenance"]["config_hash"])


@lru_cache(maxsize=1)
def grader_modules():
    if str(METRICS) not in sys.path:
        sys.path.insert(0, str(METRICS))
    from core import config as K
    from core import io as IO
    return K, IO, K.load_config()


def log_I(stem: str) -> np.ndarray:
    """ℓI exactly as the grader loads it (float64, full resolution, stored frame)."""
    assert_allowed(stem)
    K, IO, cfg = grader_modules()
    return IO.load_image(cfg, stem)["lI"]


def env_record(kind: str = "torch") -> dict:
    """Provenance of the running environment: the uv.lock SHA-256 of the env in use, and key versions."""
    rec = dict(python=platform.python_version(), numpy=np.__version__)
    if kind == "torch":
        import torch
        rec |= dict(env="geometry/dedicated", lock_sha256=sha256(TORCH_ENV_LOCK), torch=torch.__version__,
                    cuda=torch.version.cuda, device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    else:
        rec |= dict(env="metrics", lock_sha256=sha256(GRADER_ENV_LOCK))
    return rec
