#!/usr/bin/env python3
"""Data roots outside the repository: the single source of truth for every path that is not repository-relative.

Values, highest priority first:
  1. environment variables UI_PATH_<KEY> (key upper-cased, e.g. UI_PATH_PIPELINE_STUDY);
  2. paths.local.json next to this file (untracked; copy paths.example.json). Relative values are taken relative to
     this repository; "~" is expanded;
  3. the defaults below, all relative to this repository.

Keys
  project         folder holding the shared study folders            default: the repository's parent folder
  main            checkout holding the canonical local outputs        default: this repository
                  (training/outputs, edge_pipeline/outputs, illumination_edge/outputs, image_data, ...)
  pipeline_study  shared pipeline-study folder                        default: <project>/pipeline_study
  report_assets   shared report-assets folder                         default: <project>/report_assets
  artifacts       data relocated from removed worktrees               default: <project>/artifacts
  image_data      raw images (see DATA_MANIFEST.txt)                  default: <main>/image_data
  vit_weights     ISD ViT checkpoint vit_12_linear.pth               default: <main>/log_chromaticity/model/vit_12_linear.pth
  da3             Depth Anything 3 clone                              default: <main>/DA3
  scratch         scratch space for one-off scripts                   default: <artifacts>/scratch
  chrome, powershell, win_temp
                  Windows tools for the HTML pages' headless self-tests (WSL); no default

legacy(name): where a former worktree's untracked data lives. "codebase" (the old main checkout) maps to <main>;
"codebase-<x>" maps to <artifacts>/codebase-<x>. Override single entries with "legacy": {"codebase-<x>": path}.

CLI
  python3 project_paths.py                 print every root
  python3 project_paths.py KEY             print one root (shell scripts: P=$(python3 project_paths.py pipeline_study))
  python3 project_paths.py legacy NAME     print legacy(NAME)
  python3 project_paths.py check           report which roots exist
  python3 project_paths.py setup           in a fresh clone: link image_data, DA3 and the ViT weights from the
                                           configured roots, and restore edge_pipeline/outputs/phase8f from
                                           edge_pipeline/pinned/, and link the relocated folders listed in
                                           <artifacts>/RELOCATED.tsv (never overwrites an existing path)
  python3 project_paths.py link-artifacts  only the last step
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
LOCAL = REPO / "paths.local.json"
_DEFAULTS = {
    "project": lambda r: REPO.parent,
    "main": lambda r: REPO,
    "pipeline_study": lambda r: r("project") / "pipeline_study",
    "report_assets": lambda r: r("project") / "report_assets",
    "artifacts": lambda r: r("project") / "artifacts",
    "image_data": lambda r: r("main") / "image_data",
    "vit_weights": lambda r: r("main") / "log_chromaticity" / "model" / "vit_12_linear.pth",
    "da3": lambda r: r("main") / "DA3",
    "scratch": lambda r: r("artifacts") / "scratch",
}
_TOOLS = ("chrome", "powershell", "win_temp")
KEYS = tuple(_DEFAULTS) + _TOOLS
_cache: dict = {}


def _local() -> dict:
    if "local" not in _cache:
        _cache["local"] = json.loads(LOCAL.read_text()) if LOCAL.exists() else {}
    return _cache["local"]


def _resolve(v: str) -> Path:
    p = Path(os.path.expanduser(str(v)))
    return p if p.is_absolute() else (REPO / p).resolve()


def root(key: str) -> Path:
    """The configured location of a data root (see the module docstring for the keys)."""
    if key not in KEYS:
        raise KeyError(f"unknown path key {key!r}; known: {', '.join(KEYS)}")
    env = os.environ.get("UI_PATH_" + key.upper())
    if env:
        return _resolve(env)
    if key in _local():
        return _resolve(_local()[key])
    if key in _TOOLS:
        raise SystemExit(f"path {key!r} is not configured: set it in {LOCAL.name} or UI_PATH_{key.upper()}")
    return _DEFAULTS[key](root)


def tool(key: str) -> str:
    """A Windows tool path or a Windows-side folder (chrome, powershell, win_temp), returned as configured."""
    if key not in _TOOLS:
        raise KeyError(key)
    env = os.environ.get("UI_PATH_" + key.upper())
    v = env or _local().get(key)
    if not v:
        raise SystemExit(f"path {key!r} is not configured: set it in {LOCAL.name} or UI_PATH_{key.upper()}")
    return str(v)


def tool_or_none(key: str):
    try:
        return tool(key)
    except SystemExit:
        return None


def legacy(name: str) -> Path:
    """Where the untracked data of a former worktree lives: "codebase" -> root('main'); "codebase-x" -> artifacts."""
    over = _local().get("legacy", {})
    if name in over:
        return _resolve(over[name])
    env = os.environ.get("UI_PATH_LEGACY_" + name.upper().replace("-", "_"))
    if env:
        return _resolve(env)
    if name == "codebase":
        return root("main")
    if not name.startswith("codebase-"):
        raise KeyError(f"not a worktree name: {name!r}")
    return root("artifacts") / name


def resolve_ref(ref) -> Path:
    """A path as stored in a tracked config: "{key}/rest" (key = a root such as pipeline_study, or a former worktree such
    as codebase-sobel), an absolute path (older configs), or a path relative to this repository."""
    import re
    s = str(ref)
    m = re.match(r"^\{([\w-]+)\}(?:/(.*))?$", s)
    if m:
        key, rest = m.group(1), m.group(2) or ""
        base = root(key) if key in _DEFAULTS else legacy(key)
        return base / rest if rest else base
    p = Path(s)
    return p if p.is_absolute() else REPO / p


def portable(p) -> str:
    """The inverse of resolve_ref for writing configs: "{codebase-x}/rest" for a path under a former worktree (or its
    relocated copy in artifacts), "{codebase}/rest" under the main checkout, "{pipeline_study}/rest" etc.; a path inside
    this repository becomes repository-relative. Anything else is returned unchanged."""
    p = Path(p).resolve()
    for key in ("pipeline_study", "report_assets"):
        try:
            return "{%s}/%s" % (key, p.relative_to(root(key).resolve()).as_posix())
        except ValueError:
            pass
    art = root("artifacts").resolve()
    try:
        rel = p.relative_to(art).parts
        if rel and rel[0].startswith("codebase"):
            return "{%s}/%s" % (rel[0], "/".join(rel[1:]))
    except ValueError:
        pass
    try:
        return p.relative_to(REPO).as_posix()
    except ValueError:
        pass
    try:
        return "{codebase}/%s" % p.relative_to(root("main").resolve()).as_posix()
    except ValueError:
        pass
    try:
        rel = p.relative_to(root("project").resolve()).parts
        if rel and rel[0].startswith("codebase"):
            return "{%s}/%s" % (rel[0], "/".join(rel[1:]))
    except ValueError:
        pass
    return str(p)


def to_windows(p) -> str:
    """A WSL path as a Windows path (for opening pages in a Windows browser); unchanged if wslpath is unavailable."""
    import subprocess
    try:
        return subprocess.run(["wslpath", "-w", str(p)], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return str(p)


def _link_tree(src: Path, dst: Path, made: list) -> None:
    """Link src at dst; if dst is already a real folder, descend and link the children that are missing."""
    if dst.is_symlink() or not dst.exists():
        if not dst.is_symlink():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(src)
            made.append(dst)
        return
    if dst.is_dir() and src.is_dir():
        for c in sorted(src.iterdir()):
            _link_tree(c, dst / c.name, made)


def link_artifacts(verbose: bool = True) -> list:
    """Link every relocated folder listed in <artifacts>/RELOCATED.tsv (worktree <TAB> relative path) into this checkout
    at its original relative path, so code that reads repository-relative output folders finds the relocated data.
    Existing paths are never replaced; existing folders are descended into."""
    man = root("artifacts") / "RELOCATED.tsv"
    made: list = []
    if not man.exists():
        print(f"no {man}")
        return made
    for line in man.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        wt, rel = line.split("\t")[:2]
        src = root("artifacts") / wt / rel
        if src.exists():
            _link_tree(src, REPO / rel, made)
    if verbose:
        print(f"linked {len(made)} relocated paths from {man}")
    return made


def setup() -> None:
    links = {REPO / "image_data": root("image_data"), REPO / "DA3": root("da3"),
             REPO / "log_chromaticity" / "model" / "vit_12_linear.pth": root("vit_weights")}
    for dst, src in links.items():
        if dst.exists() or dst.is_symlink():
            print(f"exists, left as is: {dst.relative_to(REPO)}")
        elif not src.exists():
            print(f"MISSING source for {dst.relative_to(REPO)}: {src}")
        else:
            dst.symlink_to(src)
            print(f"linked {dst.relative_to(REPO)} -> {src}")
    pin, out = REPO / "edge_pipeline" / "pinned" / "configuration3" / "phase8f", REPO / "edge_pipeline" / "outputs" / "phase8f"
    for sub in ("score", "cscores"):
        if (out / sub).exists():
            print(f"exists, left as is: {(out / sub).relative_to(REPO)}")
        else:
            shutil.copytree(pin / sub, out / sub)
            print(f"restored {(out / sub).relative_to(REPO)} from edge_pipeline/pinned/")
    link_artifacts()


def _main(argv) -> None:
    if not argv:
        for k in KEYS:
            try:
                print(f"{k:15s} {root(k) if k not in _TOOLS else tool(k)}")
            except SystemExit:
                print(f"{k:15s} (not configured)")
    elif argv[0] == "legacy":
        print(legacy(argv[1]))
    elif argv[0] == "check":
        for k in KEYS:
            try:
                p = root(k) if k not in _TOOLS else Path(tool(k))
                print(f"{'ok     ' if p.exists() else 'MISSING'} {k:15s} {p}")
            except SystemExit:
                print(f"unset   {k}")
    elif argv[0] == "setup":
        setup()
    elif argv[0] == "link-artifacts":
        link_artifacts()
    else:
        print(root(argv[0]) if argv[0] not in _TOOLS else tool(argv[0]))


if __name__ == "__main__":
    _main(sys.argv[1:])
