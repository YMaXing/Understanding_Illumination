#!/usr/bin/env python3
"""Report-only screen C (owner, 2026-12-14; not registered; no solves): DINO dense patch features as material-edge
evidence. Per image, the last layer's patch tokens (after the model's final layer norm; CLS and register tokens left out)
on the same tone-mapped sRGB PNGs the SAM 2.1 and semantic screens used
(codebase-prep-8a edge_pipeline/outputs/phase8i/sam/png/<stem>.png).

Run in the isolated transformers env (read only; nothing installed):
    env -u PYTHONPATH <repo>/segmodel/.venv/bin/python training/tools/dino_feats.py --model dinov2|dinov3_7b|dinov3_hplus

Models (the largest ViT checkpoint of each family that fits the 16 GB GPU):
  dinov2        facebook/dinov2-with-registers-giant   (ViT-g/14, 4 registers, Apache-2.0), float32
  dinov3_7b     facebook/dinov3-vit7b16-pretrain-lvd1689m (ViT-7B/16, 4 registers, DINOv3 License), bfloat16
  dinov3_hplus  facebook/dinov3-vith16plus-pretrain-lvd1689m (ViT-H+/16, 0.84 B, 4 registers, DINOv3 License), float32;
                the owner's choice for screen C's DINOv3 run (closest in size to the DINOv2 giant)
Resolution: --scale x the image's native resolution (768 x 1019..1365 here), each side rounded to the nearest multiple of
the patch size (DINOv2: scale 1, a change of at most 0.4%; DINOv3: scale 2 by the owner, effective patch ~8 px). Image handling with OpenCV + numpy:
cv2.imread -> RGB -> /255 (or /65535) -> cv2.resize (INTER_LINEAR) -> the checkpoint's own mean / std normalisation.
The checkpoint's Hugging Face processor (resize 256 / centre crop 224) is not used: it would crop the image.
Stored: feat (h, w, D) float16 grid, row-major in image order, beside the bundles in
<Project>/pipeline_study/semseg/<tag>/<stem>.npz, with <stem>.json (input hashes, sizes, feature SHA-256, seconds) and
model.json (id, snapshot, weight SHA-256, licence file SHA-256, dtype, versions).
Images: the 60 train images and acharya_mrudula_039 (val, diagnostic). Any other stem is refused; no annotation is read.
--val (owner's go, 2026-12-14 20:43, pipeline-study 5ea46b5): also the other 19 val images, for the fusion refit's
val inputs; the run's model record goes to model_val.json beside the train run's model.json. Test stays refused.
--test (owner's go in the GPU session's chat, 2026-12-14 ~21:25; split-guard override of pipeline-study c13f3b7 / the
test front end): the 20 test images, image-only, admitted only by edge_pipeline/test_override.py with
PIPELINE_TEST_FRONTEND set to the exact-set token (which also installs its annotation-refusal audit hook). Input: the
test PNGs of pipeline_study/test20_sam/png (each checked against its png_sha256.json); output beside the test bundles
in pipeline_study/test20_semseg/<tag>/ with its own model.json. No annotation, solve or result is read.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import hashlib
import json
import time
from pathlib import Path

import sys

import numpy as np
import torch

PROJECT = PP.root("project")  # project folder (project_paths.py)
try:
    import cv2
except ImportError:
    # The transformers env has no OpenCV; the training env's opencv-python 4.11 (same Python 3.12) is appended read only,
    # at the end of sys.path so that nothing else is shadowed. Checked: identical read + resize output in both envs.
    sys.path.append(str(PP.REPO / "geometry" / "dedicated" / ".venv" / "lib" / "python3.12" / "site-packages"))
    import cv2
CODEBASE = PP.legacy("codebase")
PNG = PP.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs" / "phase8i" / "sam" / "png"
ROOT = PP.root("pipeline_study") / "semseg"
DEV_VAL = "acharya_mrudula_039"
MODELS = {"dinov2": ("facebook/dinov2-with-registers-giant", "dinov2_giant_reg", torch.float32, "Apache-2.0"),
          "dinov3_7b": ("facebook/dinov3-vit7b16-pretrain-lvd1689m", "dinov3_vit7b16", torch.bfloat16, "DINOv3 License"),
          "dinov3_hplus": ("facebook/dinov3-vith16plus-pretrain-lvd1689m", "dinov3_vith16plus", torch.float32, "DINOv3 License")}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def split_table():
    d = json.loads((CODEBASE / "metrics" / "splits" / "split100.json").read_text())["images"]
    return {r["stem"]: r["split"] for r in d} if isinstance(d, list) else {k: v["split"] for k, v in d.items()}


def load(kind):
    mid, _, dtype, _ = MODELS[kind]
    if kind == "dinov2":
        from transformers import Dinov2WithRegistersModel as M
    else:
        from transformers import DINOv3ViTModel as M
    model = M.from_pretrained(mid, dtype=dtype)
    return mid, model


def prep(path, patch, mean, std, scale=1.0):
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im.ndim == 2:
        im = np.repeat(im[..., None], 3, -1)
    im = im[..., :3][..., ::-1]                                                  # BGR -> RGB
    x = im.astype(np.float32) / (65535.0 if im.dtype == np.uint16 else 255.0)
    H, W = x.shape[:2]
    Hp, Wp = max(patch, int(round(H * scale / patch)) * patch), max(patch, int(round(W * scale / patch)) * patch)
    if (Hp, Wp) != (H, W):
        x = cv2.resize(x, (Wp, Hp), interpolation=cv2.INTER_LINEAR)
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None], (H, W), (Hp, Wp), str(im.dtype)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--stems", nargs="+")
    ap.add_argument("--test", action="store_true", help="the 20 test images under the split-guard override (image-only)")
    ap.add_argument("--val", action="store_true", help="also allow the val stems (owner's go 5ea46b5); writes model_val.json")
    ap.add_argument("--scale", type=float, default=1.0, help="input size = scale x native, each side rounded to a patch multiple")
    a = ap.parse_args()
    global PNG, ROOT
    tab = split_table()
    if a.test:
        import importlib.util
        spec = importlib.util.spec_from_file_location("_to", PP.REPO / "edge_pipeline" / "edge_pipeline" / "test_override.py")
        TO = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(TO)
        if a.val or a.stems or not TO.active():
            raise SystemExit("--test: needs PIPELINE_TEST_FRONTEND = the exact-set token, and no --val / --stems")
        stems = TO.test_stems()
        assert len(stems) == 20 and all(TO.admits(s) for s in stems)
        PNG = PP.root("pipeline_study") / "test20_sam" / "png"
        ROOT = PP.root("pipeline_study") / "test20_semseg"
        want = json.loads((PNG.parent / "png_sha256.json").read_text())
        assert sorted(want) == stems and all(sha_file(PNG / f"{s}.png") == want[s] for s in stems), "test PNG hashes differ"
        a.stems = stems
    stems = a.stems or sorted(s for s, v in tab.items() if v == "train") + [DEV_VAL]
    ok = {"train", "val"} if a.val else {"test"} if a.test else {"train"}
    bad = [s for s in stems if tab.get(s) not in ok and s != DEV_VAL]
    if bad:
        raise SystemExit(f"refused (only the 60 train images, {DEV_VAL}{', and val with --val' if a.val else ''}): {bad}")
    if a.val and not a.stems and not a.test:
        raise SystemExit("--val needs explicit --stems")
    record = "model_val.json" if a.val else "model.json"
    mid, tag, dtype, lic = MODELS[a.model]
    if a.scale != 1.0:
        tag = f"{tag}_s{a.scale:g}"
    out_dir = ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    _, model = load(a.model)
    model = model.to("cuda").eval()
    load_s = time.time() - t0
    from huggingface_hub import snapshot_download
    import transformers
    snap = Path(snapshot_download(mid, local_files_only=True))
    pre = json.loads((snap / "preprocessor_config.json").read_text())
    mean, std = pre["image_mean"], pre["image_std"]
    cfg = model.config
    patch = int(cfg.patch_size)
    n_reg = int(getattr(cfg, "num_register_tokens", 0))
    weights = {f.name: sha_file(f) for f in sorted(snap.iterdir()) if f.suffix in (".safetensors", ".bin")}
    licfiles = {f.name: sha_file(f) for f in sorted(snap.iterdir()) if f.name.upper().startswith(("LICENSE", "README"))}
    (out_dir / record).write_text(json.dumps(dict(
        model=mid, snapshot=snap.name, licence=lic, licence_files_sha256=licfiles, weights_sha256=weights, dtype=str(dtype),
        patch_size=patch, num_register_tokens=n_reg, hidden_size=int(cfg.hidden_size), num_layers=int(cfg.num_hidden_layers),
        n_params=int(sum(p.numel() for p in model.parameters())), image_mean=mean, image_std=std,
        features="last_hidden_state (final layer norm), patch tokens only (CLS and registers dropped)",
        resolution=f"{a.scale:g} x native, each side rounded to the nearest multiple of the patch size", scale=a.scale,
        effective_patch_px=patch / a.scale, input_root=str(PNG),
        transformers=transformers.__version__, torch=torch.__version__, cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(0), load_seconds=load_s), indent=1, default=str))
    print("loaded", mid, f"{load_s:.0f}s", f"{torch.cuda.memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
    for k, s in enumerate(stems):
        f = out_dir / f"{s}.npz"
        if f.exists() and (out_dir / f"{s}.json").exists():
            continue
        p = PNG / f"{s}.png"
        raw = p.read_bytes()
        torch.cuda.synchronize()
        t = time.time()
        x, (H, W), (Hp, Wp), idt = prep(p, patch, mean, std, a.scale)
        with torch.inference_mode():
            hs = model(pixel_values=x.to("cuda", dtype)).last_hidden_state[0]
        h, w = Hp // patch, Wp // patch
        if hs.shape[0] != 1 + n_reg + h * w:
            raise SystemExit(f"{s}: {hs.shape[0]} tokens, expected 1 + {n_reg} + {h}x{w}")
        feat = hs[1 + n_reg:].reshape(h, w, -1).to(torch.float16).cpu().numpy()
        torch.cuda.synchronize()
        secs = time.time() - t
        if not np.isfinite(feat).all():
            raise SystemExit(f"{s}: non-finite features")
        np.savez(f, feat=feat)
        (out_dir / f"{s}.json").write_text(json.dumps(dict(
            stem=s, split=tab[s], png=str(p), png_sha256=sha(raw), png_dtype=idt, H=H, W=W, input_size=[Hp, Wp], grid=[h, w],
            effective_patch_px=[H / h, W / w],
            dim=int(feat.shape[-1]), feat_sha256=sha(np.ascontiguousarray(feat).tobytes()), npz_sha256=sha_file(f), seconds=secs,
            gpu_max_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20), indent=1))
        print(k + 1, len(stems), s, f"{secs:.2f}s", [Hp, Wp], [h, w], f"{torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
        torch.cuda.reset_peak_memory_stats()
    print("done", f"{time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
