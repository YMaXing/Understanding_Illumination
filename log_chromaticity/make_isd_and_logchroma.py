#!/usr/bin/env python3
"""Linear RGB TIFFs -> ISD map (ViT or precomputed) -> per-pixel log-chroma image.

Place at the repo root, next to log_chroma_utils.py and the model/ folder:
    repo/
      model/map_ViT_models.py, model/model_utils.py, model/vit_12_linear.pth
      log_chroma_utils.py
      isd_viz.py
      make_isd_and_logchroma.py

Outputs per image <stem>:
    <stem>_isd.tiff          float32, unit ISD * 65535, array order R,G,B under
                             cv2 I/O (same convention as generate_isd_map.py;
                             reload with LogChromaUtils.load_tiff(as_rgb=False))
    <stem>_chroma16.tiff     uint16 log-chroma (sum-normalized linear chroma)
    <stem>_chroma8.png       8-bit preview
    <stem>_isd_preview.png   per-channel-stretched ISD (visualization only; see
                             isd_viz.py; skip with --no-preview)

Examples:
    python make_isd_and_logchroma.py data/images out/                  # ViT ISDs
    python make_isd_and_logchroma.py data/images out/ --isd-dir data/isd_maps   # GT ISDs
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from log_chroma_utils import LogChromaUtils as LCU  # noqa: E402
from isd_viz import write_preview  # noqa: E402


def unit(v):
    n = np.linalg.norm(v, axis=2, keepdims=True)
    n[n == 0] = 1.0
    return (v / n).astype(np.float32)


def load_vit(device):
    import torch
    from model.model_utils import ISDMapEstimator, load_model

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model, weights = load_model("vit")
    return ISDMapEstimator(model=model, model_path=str(weights), device=device)


def predict_isd(est, img_bgr01, full_res):
    """img_bgr01: float32 BGR in [0,1] (ISDMapEstimator converts BGR->RGB itself)."""
    if full_res:
        pred, _ = est.predict(img_bgr01)  # ver3 pads to /16 and interpolates pos-embed
        return unit(pred)
    h, w = img_bgr01.shape[:2]
    small = cv2.resize(img_bgr01, (512, 512), interpolation=cv2.INTER_AREA)
    pred, _ = est.predict(small)  # same convention as lcp2d_shared.estimate_isd
    return unit(cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR))


def orient_nonneg(isd):
    """Projection is invariant to n -> -n, so flip to positive sum. LogChromaUtils
    rejects any negative component; residual negatives are clipped (this does
    change direction) and reported."""
    isd = isd * np.where(isd.sum(axis=2, keepdims=True) < 0, -1.0, 1.0)
    neg = (isd < 0).any(axis=2)
    if neg.any():
        print(f"  warning: {neg.mean():.3%} px with mixed-sign ISD, clipped to 0")
        isd = unit(np.clip(isd, 0.0, None))
    return isd.astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help=".tif/.tiff file or folder")
    ap.add_argument("output_dir", type=Path)
    ap.add_argument("--isd-dir", type=Path,
                    help="Use precomputed <stem>_isd.tiff maps instead of the ViT")
    ap.add_argument("--full-res", action="store_true",
                    help="ViT at native size instead of resize-to-512-and-back")
    ap.add_argument("--anchor", type=float, default=10.4)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--no-preview", action="store_true",
                    help="Skip the rescaled <stem>_isd_preview.png")
    args = ap.parse_args()

    paths = [args.input] if args.input.is_file() else sorted(
        p for p in args.input.iterdir() if p.suffix.lower() in (".tif", ".tiff"))
    if not paths:
        sys.exit(f"No TIFFs found in {args.input}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    est = None if args.isd_dir else load_vit(args.device)

    for p in paths:
        img_rgb = LCU.load_tiff(p, as_float=False, as_rgb=True)  # uint16 (or float) RGB
        hw = img_rgb.shape[:2]
        if args.isd_dir:
            isd = LCU.load_tiff(args.isd_dir / f"{p.stem}_isd.tiff",
                                expected_shape_hw=hw, as_float=True, as_rgb=False)
            isd = unit(isd)
        else:
            img_bgr01 = LCU.to_float01(img_rgb)[..., ::-1].copy()
            isd = predict_isd(est, img_bgr01, args.full_res)
            cv2.imwrite(str(args.output_dir / f"{p.stem}_isd.tiff"),
                        (isd * 65535.0).astype(np.float32),
                        [cv2.IMWRITE_TIFF_COMPRESSION, 1])

        if not args.no_preview:
            stats = write_preview(isd, args.output_dir / f"{p.stem}_isd_preview.png")
            print(f"  {stats}")

        res = LCU.get_log_chroma(img_rgb, orient_nonneg(isd), anchor=args.anchor)
        cv2.imwrite(str(args.output_dir / f"{p.stem}_chroma16.tiff"),
                    LCU.rgb_to_bgr(res["chroma_uint16"]))
        cv2.imwrite(str(args.output_dir / f"{p.stem}_chroma8.png"),
                    LCU.rgb_to_bgr(res["chroma_8bit"]))
        print(f"{p.name}: done")


if __name__ == "__main__":
    main()
