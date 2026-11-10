"""Batch edge detection (Canny, or the multi-scale step detector) over a folder of TIFFs.
Run from the repo root:

    env -u PYTHONPATH uv run --project edges python -m edges.run_canny_batch --in image_data --out edges/runs/default
    env -u PYTHONPATH uv run --project edges python -m edges.run_canny_batch --detector step --in image_data --out edges/runs/step

Outputs mirror the input tree under --out (see README.md).
"""

from __future__ import annotations

if __package__ in (None, ""):
    raise SystemExit("run as a module from the repo root: python -m edges.run_canny_batch ...")

import argparse
import csv
import datetime as dt
import json
import logging
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from .canny_edges import REC709, CannyConfig, load_tiff
from .step_edges import StepConfig, config_from_dict, detect_any, normalise_config_dict
from .io import output_paths, save_edges, write_png

INDEX_COLUMNS = ["path", "H", "W", "dtype", "channels", "n_edges", "edge_fraction", "n_invalid",
                 "runtime_s", "status", "error"]
TIFF_SUFFIXES = {".tif", ".tiff"}
log = logging.getLogger("edges")


# --------------------------------------------------------------------------------------------
# Discovery
# --------------------------------------------------------------------------------------------


def find_tiffs(root: Path, exclude: Path | None = None) -> list[Path]:
    """Recursive, case-insensitive .tif/.tiff; hidden files (e.g. '._x.tif', partial copies) skipped."""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        d = Path(dirpath)
        if exclude is not None and (d == exclude or exclude in d.parents):
            dirnames[:] = []
            continue
        dirnames[:] = sorted(n for n in dirnames if not n.startswith("."))
        for n in filenames:
            if not n.startswith(".") and Path(n).suffix.lower() in TIFF_SUFFIXES:
                out.append(d / n)
    return sorted(out)


# --------------------------------------------------------------------------------------------
# Preview (visual inspection only; never read downstream)
# --------------------------------------------------------------------------------------------


def tonemap(image: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Linear raw -> uint8 RGB for display: exposure so that luma p99 (valid pixels) = 0.9, sRGB curve."""
    x = image.astype(np.float64)
    if x.ndim == 2:
        x = np.repeat(x[..., None], 3, axis=2)
    x = np.where(np.isfinite(x), np.maximum(x, 0.0), 0.0)
    luma = x @ REC709
    ref = luma[valid] if valid.any() else luma.ravel()
    p99 = float(np.percentile(ref, 99)) if ref.size else 0.0
    x = np.clip(x * (0.9 / p99 if p99 > 0 else 1.0), 0.0, 1.0)
    srgb = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return (srgb * 255.0 + 0.5).astype(np.uint8)


def render_preview(image: np.ndarray, mask: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Tone-mapped (exposure to luma p99 = 0.9, sRGB gamma) uint8 RGB; edges red, invalid blue."""
    rgb = tonemap(image, valid)
    inv = ~valid
    rgb[inv] = (0.5 * rgb[inv] + 0.5 * np.array([0, 90, 255])).astype(np.uint8)
    rgb[mask] = (255, 0, 0)
    return rgb


# --------------------------------------------------------------------------------------------
# Per-file work
# --------------------------------------------------------------------------------------------


def _row(rel: str, **kw: Any) -> dict[str, Any]:
    row = {k: "" for k in INDEX_COLUMNS}
    row["path"] = rel
    row.update(kw)
    return row


def is_done(out_dir: Path, stem: str, preview: bool) -> bool:
    p = output_paths(out_dir, stem)
    return p["npz"].exists() and p["png"].exists() and (not preview or p["preview"].exists())


def row_from_existing(rel: str, out_dir: Path, stem: str, cfg_json: str) -> dict[str, Any]:
    """index.csv row for a skipped file, read back from its npz (no image I/O)."""
    with np.load(output_paths(out_dir, stem)["npz"], allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
    if json.dumps(normalise_config_dict(meta.get("config")), sort_keys=True) != cfg_json:
        return _row(rel, status="error",
                    error="existing output was made with a different config; rerun with --overwrite")
    H, W = meta["H"], meta["W"]
    return _row(rel, H=H, W=W, dtype=meta["dtype"], channels=meta["channels"], n_edges=meta["n_edges"],
                edge_fraction=meta["edge_fraction"], n_invalid=meta["n_invalid"],
                runtime_s=meta["runtime_s"], status="skipped")


def process_one(src: str, rel: str, out_dir: str, stem: str, cfg_dict: dict[str, Any],
                preview: bool) -> tuple[dict[str, Any], str | None]:
    """Worker: load, detect, save. Never raises; returns (index row, traceback or None)."""
    t0 = time.perf_counter()
    try:
        cfg = config_from_dict(cfg_dict)
        image, tmeta = load_tiff(src)
        res = detect_any(image, cfg)
        H, W = res.shape
        if (H, W) != image.shape[:2]:  # invariant: output frame == input frame
            raise AssertionError(f"output shape {(H, W)} != input shape {image.shape[:2]}")
        runtime = time.perf_counter() - t0
        meta = {"source": rel, "H": H, "W": W, "dtype": tmeta["dtype"], "channels": tmeta["channels"],
                "tiff": tmeta, "config": cfg.to_dict(), "runtime_s": round(runtime, 4)}
        save_edges(res, out_dir, stem, meta=meta)
        if preview:
            write_png(output_paths(out_dir, stem)["preview"], render_preview(image, res.mask, res.valid))
        row = _row(rel, H=H, W=W, dtype=tmeta["dtype"], channels=tmeta["channels"], n_edges=res.n_edges,
                   edge_fraction=res.info["edge_fraction"], n_invalid=res.info["n_invalid"],
                   runtime_s=round(time.perf_counter() - t0, 4), status="ok")
        return row, None
    except Exception as e:  # noqa: BLE001 -- per-file isolation is the point
        return (_row(rel, runtime_s=round(time.perf_counter() - t0, 4), status="error",
                     error=f"{type(e).__name__}: {e}"), traceback.format_exc())


# --------------------------------------------------------------------------------------------
# Run metadata
# --------------------------------------------------------------------------------------------


def _git_commit() -> dict[str, Any]:
    here = Path(__file__).resolve().parent
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True,
                             check=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=here, capture_output=True,
                               text=True, timeout=30).stdout.strip() != ""
        return {"commit": sha, "edges_dir_dirty": dirty}
    except Exception:  # noqa: BLE001
        return {"commit": None, "edges_dir_dirty": None}


def _versions() -> dict[str, str]:
    import scipy
    import skimage
    import tifffile

    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "skimage": skimage.__version__, "tifffile": tifffile.__version__}


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------


CANNY_ONLY = ("sigma", "threshold_mode", "low", "high")
STEP_ONLY = ("sigmas", "r_hi", "r_lo", "r_step", "persistence")


def build_parser() -> argparse.ArgumentParser:
    d, ds = CannyConfig(), StepConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="inp", required=True, type=Path, help="input folder (searched recursively)")
    p.add_argument("--out", required=True, type=Path, help="output folder (mirrors the input tree)")
    p.add_argument("--detector", choices=["canny", "step"], default="canny",
                   help="canny: single-scale skimage Canny (default); step: multi-scale step detector")
    p.add_argument("--channels", choices=["luma", "union"], default=d.channels)
    p.add_argument("--domain", choices=["log", "linear"], default=d.domain)
    p.add_argument("--eps-rel", type=float, default=d.eps_rel, help="log domain: eps = eps_rel * p99(I)")
    p.add_argument("--sat-frac", type=float, default=d.sat_frac,
                   help="integer input: saturated if >= sat_frac * dtype max")
    p.add_argument("--sat-value", type=float, default=d.sat_value,
                   help="float input: saturated if >= this value (default: no check)")
    p.add_argument("--sigma", type=float, default=d.sigma)
    p.add_argument("--threshold-mode", choices=["quantile", "absolute"], default=d.threshold_mode)
    p.add_argument("--low", type=float, default=d.low)
    p.add_argument("--high", type=float, default=d.high)
    g = p.add_argument_group("step detector (--detector step only)")
    g.add_argument("--sigmas", type=float, nargs="+", default=list(ds.sigmas), help="scales, ascending")
    g.add_argument("--r-hi", type=float, default=ds.r_hi, help="Canny high threshold as a ratio: k*ln(r_hi)")
    g.add_argument("--r-lo", type=float, default=ds.r_lo, help="Canny low threshold as a ratio: k*ln(r_lo)")
    g.add_argument("--r-step", type=float, default=ds.r_step, help="minimum two-sided step ratio")
    g.add_argument("--persistence", action="store_true", help="require the edge at the next coarser scale (v3)")
    p.add_argument("--preview", action="store_true", help="also write <stem>_preview.png (inspection only)")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--overwrite", action="store_true", help="recompute files whose outputs already exist")
    return p


def config_from_args(a: argparse.Namespace) -> CannyConfig | StepConfig:
    """Raises ValueError on an invalid config, or on a flag that the chosen detector would ignore."""
    defaults = build_parser().parse_args(["--in", ".", "--out", "."])
    pre = dict(channels=a.channels, domain=a.domain, eps_rel=a.eps_rel, sat_frac=a.sat_frac, sat_value=a.sat_value)
    foreign = STEP_ONLY if a.detector == "canny" else CANNY_ONLY
    changed = [f"--{k.replace('_', '-')}" for k in foreign if getattr(a, k) != getattr(defaults, k)]
    if changed:
        raise ValueError(f"{', '.join(changed)} do(es) not apply to --detector {a.detector}")
    if a.detector == "step":
        return StepConfig(**pre, sigmas=tuple(a.sigmas), r_hi=a.r_hi, r_lo=a.r_lo, r_step=a.r_step,
                          persistence=a.persistence)
    return CannyConfig(**pre, sigma=a.sigma, threshold_mode=a.threshold_mode, low=a.low, high=a.high)


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        cfg = config_from_args(a)
    except ValueError as e:
        raise SystemExit(f"error: {e}")
    inp, out = a.inp.resolve(), a.out.resolve()
    if not inp.is_dir():
        raise SystemExit(f"error: --in {inp} is not a directory")
    out.mkdir(parents=True, exist_ok=True)

    log.setLevel(logging.INFO)
    log.handlers.clear()
    fh = logging.FileHandler(out / "run.log")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)

    cfg_dict = cfg.to_dict()
    cfg_json = json.dumps(cfg_dict, sort_keys=True)
    prev = out / "run_config.json"
    if prev.exists() and not a.overwrite:
        old = normalise_config_dict(json.loads(prev.read_text()).get("config"))
        if json.dumps(old, sort_keys=True) != cfg_json:
            raise SystemExit(f"error: {out} holds outputs made with a different config:\n  {old}\n"
                             f"  vs {cfg_dict}\nUse a new --out, or --overwrite to recompute everything.")

    run_cfg = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
        "config": cfg_dict,
        "input_root": str(inp),
        "output_root": str(out),
        "versions": _versions(),
        "git": _git_commit(),
        "timestamp": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "argv": sys.argv,
    }
    prev.write_text(json.dumps(run_cfg, indent=2) + "\n")

    files = find_tiffs(inp, exclude=out)
    log.info("run start: %d TIFFs under %s -> %s; config %s", len(files), inp, out, cfg_json)

    rows: dict[str, dict[str, Any]] = {}
    jobs = []
    seen: dict[Path, str] = {}
    for f in files:
        rel = f.relative_to(inp).as_posix()
        odir = out / f.parent.relative_to(inp)
        key = odir / f.stem
        if key in seen:  # e.g. a.tif next to a.tiff
            rows[rel] = _row(rel, status="error", error=f"output name collides with {seen[key]}")
            log.error("%s: output name collides with %s", rel, seen[key])
            continue
        seen[key] = rel
        if not a.overwrite and is_done(odir, f.stem, a.preview):
            try:
                rows[rel] = row_from_existing(rel, odir, f.stem, cfg_json)
            except Exception as e:  # noqa: BLE001 -- unreadable old output: recompute it
                log.warning("%s: existing output unreadable (%s); recomputing", rel, e)
                jobs.append((str(f), rel, str(odir), f.stem, cfg_dict, a.preview))
            continue
        jobs.append((str(f), rel, str(odir), f.stem, cfg_dict, a.preview))

    def record(row: dict[str, Any], tb: str | None) -> None:
        rows[row["path"]] = row
        if tb:
            log.error("%s failed: %s\n%s", row["path"], row["error"], tb)
            tqdm.write(f"ERROR {row['path']}: {row['error']}", file=sys.stderr)

    bar = tqdm(total=len(jobs), unit="img", desc="canny", disable=not jobs)
    if a.workers <= 1:
        for j in jobs:
            record(*process_one(*j))
            bar.update()
    else:
        # one BLAS/OpenMP thread per worker (inherited by the spawned children); avoids oversubscription
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(var, "1")
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn")) as ex:
            futs = {ex.submit(process_one, *j): j for j in jobs}
            for fut in as_completed(futs):
                try:
                    record(*fut.result())
                except Exception as e:  # noqa: BLE001 -- worker crash (e.g. OOM kill)
                    record(_row(futs[fut][1], status="error", error=f"{type(e).__name__}: {e}"),
                           traceback.format_exc())
                bar.update()
    bar.close()

    with open(out / "index.csv", "w", newline="") as fcsv:
        w = csv.DictWriter(fcsv, fieldnames=INDEX_COLUMNS)
        w.writeheader()
        for rel in sorted(rows):
            w.writerow(rows[rel])

    counts = {s: sum(r["status"] == s for r in rows.values()) for s in ("ok", "skipped", "error")}
    log.info("run end: %s", counts)
    print(json.dumps({"n_files": len(rows), **counts, "index": str(out / "index.csv")}))
    return 0 if counts["error"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
