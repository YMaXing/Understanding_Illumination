"""Config loading and path resolution for metrics/ (config.yaml; DESIGN.md "Deltas from Checkpoint 0")."""

import copy
import hashlib
import importlib.util
import sys
from pathlib import Path

import yaml

METRICS = Path(__file__).resolve().parent.parent
REPO = METRICS.parent
DEFAULT_CONFIG = METRICS / "config.yaml"


def load_config(path=None, overrides=None):
    """Parsed config.yaml, with `overrides` (a nested dict) merged in. Adds cfg['_path'] and cfg['_repo']."""
    path = Path(path) if path else DEFAULT_CONFIG
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if overrides:
        cfg = _merge(cfg, overrides)
    cfg["_path"] = str(path.resolve())
    cfg["_repo"] = str(REPO)
    return cfg


def _merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def repo_path(p):
    p = Path(p)
    return p if p.is_absolute() else REPO / p


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def image_set(cfg, stem):
    """The set an eval image belongs to (config splits.eval); KeyError if it is not listed."""
    hits = [s for s, stems in cfg["splits"]["eval"].items() if stem in stems]
    if len(hits) != 1:
        raise KeyError(f"{stem}: listed in {len(hits)} eval sets ({hits}); expected exactly 1")
    return hits[0]


def group_of(cfg, set_name):
    """The aggregate group (dev, confirmation, glossy_dev, glossy_confirm) an image set belongs to."""
    for g, d in cfg["aggregate"]["groups"].items():
        if set_name in d["sets"]:
            return g
    raise KeyError(f"set {set_name!r} is in no aggregate group")


def image_path(cfg, stem):
    p = repo_path(cfg["sets"][image_set(cfg, stem)]["images"]) / f"{stem}.tif"
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def eval_stems(cfg, sets=None):
    ev = cfg["splits"]["eval"]
    return [s for k in (sets or ev) for s in ev[k]]


_hooks = {}


def import_hook(spec):
    """'file.py:function' (relative to the repo root) -> the callable, imported from that file (never copied).
    The module is registered under its file stem if that name is free, so its own sibling imports keep working."""
    if spec in _hooks:
        return _hooks[spec]
    fname, func = spec.rsplit(":", 1)
    path = repo_path(fname).resolve()
    name = path.stem
    mod = sys.modules.get(name)
    if mod is None or Path(getattr(mod, "__file__", "")).resolve() != path:
        sys.dont_write_bytecode = True            # never write __pycache__ into folders outside metrics/
        modname = name if name not in sys.modules else f"_metrics_hook_{name}_{abs(hash(str(path)))}"
        ms = importlib.util.spec_from_file_location(modname, path)
        mod = importlib.util.module_from_spec(ms)
        sys.modules[modname] = mod
        ms.loader.exec_module(mod)
    fn = getattr(mod, func)
    _hooks[spec] = fn
    return fn
