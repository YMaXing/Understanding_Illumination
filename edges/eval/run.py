"""Evaluate edge detectors against the illumination-boundary labels.

    env -u PYTHONPATH uv run --project edges python -m edges.eval.run --split dev \\
        --reference edges/prototype_ref

Detectors are given as `name[:key=value,...]` over the StepConfig / CannyConfig fields, e.g.
`canny`, `canny:sigma=4`, `step`, `step:persistence=true`, `step:r_step=1.0`, `step:sigmas=2/4/8`.
The default list is the five compared in the README.

Writes edges/eval/results/<split>/ (or --out):
    summary.csv, per_image.csv, per_boundary.csv      metrics (edges/eval/metrics.py)
    compare/<stem>.png                                 vanilla (red) | step (green shades by scale)
    gt/<stem>_gt.png, gt/<stem>.npz                    GT overlay for checking labels; GT, GID, NEG
    eval_config.json                                   detectors, label hash, images, versions
    reference_check.csv                                with --reference: ours vs the prototype's numbers
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io as _io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from ..canny_edges import CannyConfig, load_tiff, preprocess, smooth_and_gradient
from ..io import _atomic_write, write_png
from ..run_canny_batch import _git_commit, _versions, find_tiffs, tonemap
from ..step_edges import config_from_dict, detect_any
from .gt import LABELS_ROOT, build_gt, gt_overlay, labels_hash, load_split
from .metrics import ORIENT_SIGMA_DET, evaluate_image, summarise

DEFAULT_DETECTORS = ["canny", "canny:sigma=4", "step", "step:persistence=true", "step:r_step=1.0"]
GT_PREPROCESS = CannyConfig()  # luma, log, eps_rel 1e-3, sat_frac 0.98: GT is detector-independent
RESULTS_ROOT = Path(__file__).resolve().parent / "results"

# prototype_ref/results*.json detector names -> configs (matched to ours by canonical config)
PROTOTYPE_NAMES = {
    "vanilla (σ=2, quantile)": {"detector": "canny"},
    "vanilla σ=4": {"detector": "canny", "sigma": 4.0},
    "ablation: multi-scale abs, no step test": {"detector": "step", "r_step": 1.0},
    "v1: + step test": {"detector": "step"},
    "v3: + scale persistence": {"detector": "step", "persistence": True},
    "v3, r_step=1.3": {"detector": "step", "persistence": True, "r_step": 1.3},
    "v3, r_step=1.6": {"detector": "step", "persistence": True, "r_step": 1.6},
}
TOL = {"r3": ("abs", 0.01), "r6": ("abs", 0.01), "r3o": ("abs", 0.01), "fp_per_1k_neg": ("rel", 0.10),
       "edge_pct": ("rel", 0.10)}
SCALE_COLOURS = {2.0: (0, 255, 0), 4.0: (190, 255, 0), 8.0: (0, 255, 190), 16.0: (0, 160, 110)}


# --------------------------------------------------------------------------------------------
# Detector specs
# --------------------------------------------------------------------------------------------


def _value(v: str) -> Any:
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    if "/" in v:
        return tuple(float(x) for x in v.split("/"))
    try:
        return float(v)  # every numeric config field is a float; "4" and "4.0" must canonicalise alike
    except ValueError:
        return v


def parse_detector(spec: str) -> dict[str, Any]:
    """'step:persistence=true,r_step=1.3' -> canonical config dict (raises on unknown fields)."""
    name, _, rest = spec.partition(":")
    kw = {"detector": name}
    for item in filter(None, rest.split(",")):
        k, eq, v = item.partition("=")
        if not eq:
            raise ValueError(f"detector {spec!r}: expected key=value, got {item!r}")
        kw[k.strip().replace("-", "_")] = _value(v.strip())
    try:
        return config_from_dict(kw).to_dict()
    except TypeError as e:
        raise ValueError(f"detector {spec!r}: {e}") from None


# --------------------------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------------------------


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locate_images(labs: list[dict[str, Any]], images: Path) -> dict[str, Path]:
    """stem -> TIFF path: the label's "image" (relative to `images`), else a unique match under it."""
    by_stem: dict[str, list[Path]] = {}
    out = {}
    for lab in labs:
        if "image" in lab:
            p = images / lab["image"]
            if not p.is_file():
                raise SystemExit(f"error: {lab['stem']}: image {p} not found")
            out[lab["stem"]] = p
            continue
        if not by_stem:
            for f in find_tiffs(images):
                by_stem.setdefault(f.stem, []).append(f)
        hits = by_stem.get(lab["stem"], [])
        if len(hits) != 1:
            raise SystemExit(f"error: {lab['stem']}: {len(hits)} TIFFs with this stem under {images}"
                             + (f" ({', '.join(str(h) for h in hits)})" if hits else "")
                             + "; set \"image\" in the label file")
        out[lab["stem"]] = hits[0]
    return out


def check_no_leak(split: str, paths: dict[str, Path], images: Path, labels_root: Path) -> None:
    """heldout must share no stem and no image content with dev."""
    if split != "heldout":
        return
    dev = load_split("dev", labels_root)
    dev_stems = {d["stem"] for d in dev}
    clash = sorted(set(paths) & dev_stems)
    if clash:
        raise SystemExit(f"error: heldout stems also in dev: {clash}")
    dev_paths = locate_images(dev, images)
    dev_hashes = {_sha(p): s for s, p in dev_paths.items()}
    dup = {s: dev_hashes[h] for s, p in paths.items() if (h := _sha(p)) in dev_hashes}
    if dup:
        raise SystemExit(f"error: heldout images byte-identical to dev images: {dup}")


# --------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------


def _panel(rgb: np.ndarray, GT: np.ndarray, coords: np.ndarray, colours: np.ndarray) -> np.ndarray:
    o = rgb.copy()
    o[GT] = (255, 0, 255)
    o[coords[:, 0], coords[:, 1]] = colours
    return o


def comparison_png(rgb: np.ndarray, GT: np.ndarray, van, step, van_name: str, step_name: str,
                   van_m: dict, step_m: dict) -> np.ndarray:
    from PIL import Image, ImageDraw

    red = np.tile(np.array([255, 0, 0], np.uint8), (van.n_edges, 1))
    sc = step.extra.get("scale", np.full(step.n_edges, 2.0, np.float32))
    green = np.array([SCALE_COLOURS.get(float(s), (0, 255, 0)) for s in sc], np.uint8).reshape(-1, 3)
    a, b = _panel(rgb, GT, van.coords, red), _panel(rgb, GT, step.coords, green)
    H, W = rgb.shape[:2]
    gap, head = 8, 40
    canvas = np.full((H + head, 2 * W + gap, 3), 255, np.uint8)
    canvas[head:, :W], canvas[head:, W + gap:] = a, b
    im = Image.fromarray(canvas)
    dr = ImageDraw.Draw(im)

    def line(m):
        return f"R@3 {m['r3']:.2f}  R@6 {m['r6']:.2f}  R@3o {m['r3o']:.2f}  FP/1k {m['fp']:.1f}  edge {m['edge_pct']:.2f}%"

    dr.text((4, 3), f"{van_name}  (red; GT magenta)", fill=(0, 0, 0))
    dr.text((4, 20), line(van_m), fill=(0, 0, 0))
    x = W + gap + 4
    head_txt = f"{step_name}  (GT magenta; green by scale:"
    dr.text((x, 3), head_txt, fill=(0, 0, 0))
    xx = x + int(dr.textlength(head_txt)) + 8
    for s, col in SCALE_COLOURS.items():
        dr.rectangle([xx, 4, xx + 10, 14], fill=col, outline=(0, 0, 0))
        dr.text((xx + 14, 3), f"s{s:g}", fill=(0, 0, 0))
        xx += 44
    dr.text((xx, 3), ")", fill=(0, 0, 0))
    dr.text((x, 20), line(step_m), fill=(0, 0, 0))
    return np.asarray(im)


# --------------------------------------------------------------------------------------------
# Reference (prototype) check
# --------------------------------------------------------------------------------------------


def reference_summary(ref_dir: Path) -> dict[str, dict[str, Any]]:
    """Prototype numbers recomputed from results.json / results2.json, keyed by canonical config JSON."""
    R1 = json.loads((ref_dir / "results.json").read_text())
    R2 = json.loads((ref_dir / "results2.json").read_text())
    out = {}
    for name, cfg in PROTOTYPE_NAMES.items():
        if name not in R1 or name not in R2:
            continue
        a, b = R1[name], R2[name]
        n = {s: b[s]["n"] for s in a}
        tot = sum(n.values())
        pb6 = [x for s in a for x in a[s]["per_b"]]
        pb3o = [x for s in a for x in b[s]["per_b"]]
        out[json.dumps(config_from_dict(cfg).to_dict(), sort_keys=True)] = {
            "prototype_name": name,
            "r3": sum(a[s]["r3"] * n[s] for s in a) / tot, "r6": sum(a[s]["r6"] * n[s] for s in a) / tot,
            "r3o": sum(b[s]["r3o"] * n[s] for s in a) / tot,
            "n_boundaries_r6_lt_0.5": sum(x < 0.5 for x in pb6), "n_boundaries_r3o_lt_0.8": sum(x < 0.8 for x in pb3o),
            "fp_per_1k_neg": float(np.mean([a[s]["fp"] for s in a])),
            "edge_pct": 100 * float(np.mean([a[s]["frac"] for s in a])),
            "per_image_r6": {s: a[s]["r6"] for s in a}, "per_image_fp": {s: a[s]["fp"] for s in a},
            "n_gt": n,
        }
    return out


# --------------------------------------------------------------------------------------------
# CSV helpers
# --------------------------------------------------------------------------------------------


def _fmt(v: Any) -> Any:
    if isinstance(v, float):
        return f"{v:.6g}"
    return v


def write_csv(path: Path, rows: list[dict[str, Any]], cols: list[str]) -> None:
    buf = _io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: _fmt(r.get(k, "")) for k in cols})
    data = buf.getvalue().encode()
    _atomic_write(path, lambda f: f.write(data))


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", required=True, choices=["dev", "heldout"])
    p.add_argument("--detectors", nargs="+", default=DEFAULT_DETECTORS)
    p.add_argument("--compare", nargs=2, default=["canny", "step"], metavar=("VANILLA", "STEP"),
                   help="the two detectors drawn in compare/<stem>.png (must be in --detectors)")
    p.add_argument("--images", type=Path, default=Path("image_data"), help="root the label 'image' paths are relative to")
    p.add_argument("--labels", type=Path, default=LABELS_ROOT, help="labels root (holding dev/, heldout/)")
    p.add_argument("--out", type=Path, default=None, help="default: edges/eval/results/<split>")
    p.add_argument("--reference", type=Path, default=None,
                   help="folder with the prototype's results.json / results2.json: write reference_check.csv")
    p.add_argument("--overwrite", action="store_true", help="replace results made with a different eval config")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        specs = {s: parse_detector(s) for s in a.detectors}
    except ValueError as e:
        raise SystemExit(f"error: {e}")
    for c in a.compare:
        if c not in specs:
            raise SystemExit(f"error: --compare {c!r} is not in --detectors")
    if len({json.dumps(v, sort_keys=True) for v in specs.values()}) != len(specs):
        raise SystemExit("error: two --detectors specs resolve to the same config")

    labs = load_split(a.split, a.labels)
    if not labs:
        raise SystemExit(f"error: no label files in {a.labels / a.split}")
    images = a.images.resolve()
    paths = locate_images(labs, images)
    check_no_leak(a.split, paths, images, a.labels)

    out = (a.out or RESULTS_ROOT / a.split).resolve()
    out.mkdir(parents=True, exist_ok=True)
    eval_cfg = {
        "split": a.split,
        "detectors": specs,
        "compare": a.compare,
        "gt": {"preprocess": GT_PREPROCESS.to_dict(), "labels_sha256": labels_hash(labs),
               "stems": [l["stem"] for l in labs]},
        "images": {s: str(p.relative_to(images)) if p.is_relative_to(images) else str(p) for s, p in paths.items()},
        "orientation_sigma_detections": ORIENT_SIGMA_DET,
    }
    prev = out / "eval_config.json"
    if prev.exists() and not a.overwrite:
        old = json.loads(prev.read_text())
        old_core = {k: old.get(k) for k in eval_cfg}
        if json.dumps(old_core, sort_keys=True) != json.dumps(eval_cfg, sort_keys=True):
            raise SystemExit(f"error: {out} holds results of a different eval config (detectors, labels or images); "
                             "use a new --out or --overwrite")
    full_cfg = {**eval_cfg, "versions": _versions(), "git": _git_commit(), "argv": sys.argv,
                "timestamp": dt.datetime.now().astimezone().isoformat(timespec="seconds")}
    data = (json.dumps(full_cfg, indent=2) + "\n").encode()
    _atomic_write(prev, lambda f: f.write(data))

    per_image: dict[str, list[dict[str, Any]]] = {s: [] for s in specs}
    compat_diff: dict[str, float] = {s: 0.0 for s in specs}
    img_rows, bnd_rows = [], []
    for lab in labs:
        stem = lab["stem"]
        img, _ = load_tiff(paths[stem])
        planes, valid, _ = preprocess(img, GT_PREPROCESS)
        L = planes[0]
        gt = build_gt(L, valid, lab)
        theta_det = np.arctan2(*smooth_and_gradient(L, valid, ORIENT_SIGMA_DET)[1:3])
        rgb = tonemap(img, valid)
        _atomic_write(out / "gt" / f"{stem}.npz",
                      lambda f: np.savez_compressed(f, GT=gt["GT"], GID=gt["GID"], NEG=gt["NEG"]))
        write_png(out / "gt" / f"{stem}_gt.png", gt_overlay(rgb, gt, lab))
        results = {}
        for spec, cfgd in specs.items():
            res = detect_any(img, config_from_dict(cfgd))
            if res.shape != L.shape:
                raise AssertionError("detector output frame differs from input frame")
            E = res.mask
            m = evaluate_image(E, gt, theta_det)
            mc = evaluate_image(E, gt, theta_det, prototype_compat=True)
            compat_diff[spec] = max(compat_diff[spec], *(abs(m[k] - mc[k]) for k in ("r3", "r6", "r3o")))
            per_image[spec].append(m)
            results[spec] = (res, m)
            img_rows.append({"detector": spec, "stem": stem, **{k: v for k, v in m.items() if k != "per_boundary"}})
            info_by_id = {i["boundary"]: i for i in gt["info"]}
            for b in m["per_boundary"]:
                bnd_rows.append({"detector": spec, "stem": stem, **b, "ratio": info_by_id[b["boundary"]]["ratio"]})
        (vn, (van, vm)), (sn, (stp, sm)) = [(c, results[c]) for c in a.compare]
        write_png(out / "compare" / f"{stem}.png", comparison_png(rgb, gt["GT"], van, stp, vn, sn, vm, sm))
        bad = [i for i in gt["info"] if i["status"] != "ok"]
        print(f"{stem}: GT {int(gt['GT'].sum())} px in {len(lab['boundaries']) - len(bad)} boundaries"
              + (f"; BAD SEED in {[i['boundary'] for i in bad]}" if bad else ""), file=sys.stderr)

    summary = [{"detector": s, **summarise(per_image[s]), "max_recall_change_if_prototype_edt": compat_diff[s]}
               for s in specs]
    scols = ["detector", "n_images", "n_gt", "r3", "r6", "r3o", "n_boundaries", "worst_boundary_r6",
             "worst_boundary_r3o", "n_boundaries_r6_lt_0.5", "n_boundaries_r3o_lt_0.8", "fp_per_1k_neg", "edge_pct",
             "max_recall_change_if_prototype_edt"]
    write_csv(out / "summary.csv", summary, scols)
    write_csv(out / "per_image.csv", img_rows, ["detector", "stem", "n_gt", "r3", "r6", "r3o", "n_neg", "fp",
                                                 "edge_pct", "n_edges"])
    write_csv(out / "per_boundary.csv", bnd_rows, ["detector", "stem", "boundary", "ratio", "n_gt", "r3", "r6", "r3o"])

    status = 0
    if a.reference:
        ref = reference_summary(a.reference)
        rows = []
        for s, row in zip(specs, summary):
            r = ref.get(json.dumps(specs[s], sort_keys=True))
            if r is None:
                continue
            stems = [l["stem"] for l in labs]
            mine_r6 = {m_stem: m["r6"] for m_stem, m in zip(stems, per_image[s])}
            n_gt_diff = {st: int(m["n_gt"]) - int(r["n_gt"].get(st, -1)) for st, m in zip(stems, per_image[s])}
            for k, (kind, tol) in TOL.items():
                ours, theirs = row[k], r[k]
                diff = ours - theirs
                ok = abs(diff) <= tol if kind == "abs" else abs(diff) <= tol * abs(theirs)
                rows.append({"detector": s, "prototype_name": r["prototype_name"], "metric": k, "ours": ours,
                             "prototype": theirs, "diff": diff, "tolerance": f"{kind} {tol:g}",
                             "pass": "yes" if ok else "NO"})
                status |= 0 if ok else 2
            for k in ("n_boundaries_r6_lt_0.5", "n_boundaries_r3o_lt_0.8"):
                rows.append({"detector": s, "prototype_name": r["prototype_name"], "metric": k, "ours": row[k],
                             "prototype": r[k], "diff": row[k] - r[k], "tolerance": "info",
                             "pass": "yes" if row[k] == r[k] else "differs"})
            rows.append({"detector": s, "prototype_name": r["prototype_name"], "metric": "max_per_image_r6_diff",
                         "ours": "", "prototype": "", "diff": max(abs(mine_r6[t] - r["per_image_r6"][t]) for t in stems),
                         "tolerance": "info", "pass": ""})
            rows.append({"detector": s, "prototype_name": r["prototype_name"], "metric": "max_per_image_gt_px_diff",
                         "ours": "", "prototype": "", "diff": max(abs(v) for v in n_gt_diff.values()),
                         "tolerance": "info", "pass": ""})
        write_csv(out / "reference_check.csv", rows,
                  ["detector", "prototype_name", "metric", "ours", "prototype", "diff", "tolerance", "pass"])

    w = max(len(s) for s in specs)
    print(f"{'detector':{w}s}  {'R@3':>6s} {'R@6':>6s} {'R@3o':>6s} {'worst6':>6s} {'<.5':>4s} {'<.8o':>4s} "
          f"{'FP/1k':>6s} {'edge%':>6s}")
    for r in summary:
        print(f"{r['detector']:{w}s}  {r['r3']:6.3f} {r['r6']:6.3f} {r['r3o']:6.3f} {r['worst_boundary_r6']:6.2f} "
              f"{r['n_boundaries_r6_lt_0.5']:4d} {r['n_boundaries_r3o_lt_0.8']:4d} {r['fp_per_1k_neg']:6.1f} "
              f"{r['edge_pct']:6.2f}")
    print(f"results: {out}")
    if status:
        print("REFERENCE CHECK FAILED: see reference_check.csv", file=sys.stderr)
    return status


if __name__ == "__main__":
    sys.exit(main())
