#!/usr/bin/env python3
"""Report-only screen (owner, 2026-12-14; not registered; no solves): ADE20K semantic segmentation as material-edge
evidence, two models. Per-pixel class map, top-1 probability and top-two margin at full resolution, on the same
tone-mapped sRGB PNGs the SAM 2.1 run used (codebase-prep-8a edge_pipeline/outputs/phase8i/sam/png/<stem>.png).

Run in the isolated transformers env (read only; nothing installed):
    env -u PYTHONPATH <repo>/segmodel/.venv/bin/python training/tools/semseg_maps.py --model m2f|oneformer

Models (the largest ADE20K semantic checkpoint that runs here):
  m2f        facebook/mask2former-swin-large-ade-semantic
  oneformer  shi-labs/oneformer_ade20k_swin_large (oneformer_ade20k_dinat_large is larger but needs NATTEN, which is
             not installed in this env; installing it was not done)
Inference at the models' recommended ADE20K test resolution, shortest edge 640 with the aspect ratio kept (longest edge
at most 2560), as both papers evaluate ADE20K Swin-L; the Hugging Face processors' default (a fixed square for
Mask2Former) would distort the aspect ratio, and is recorded beside it. Semantic scores as the models' own semantic inference: per query the
class softmax without the no-object class times the sigmoid of its mask logits; the mask logits are cropped to the
unpadded image area and upsampled bilinearly to the full image size before the sigmoid. p_c = score_c / sum of scores;
stored: cls (argmax, uint8 ADE20K id 0..149), top1 = p of cls (float16), margin = top1 - second (float16).
Images: the 60 train images and acharya_mrudula_039 (val, diagnostic). Any other stem is refused; no annotation is read.
--val (owner's go, 2026-12-14 20:43, pipeline-study 5ea46b5): also the other 19 val images, for the fusion refit's
val inputs; the run's model record goes to model_val.json beside the train run's model.json. Test stays refused.
--test (owner's go in the GPU session's chat, 2026-12-14 ~21:25; split-guard override of pipeline-study c13f3b7 / the
test front end): the 20 test images, image-only, admitted only by edge_pipeline/test_override.py with
PIPELINE_TEST_FRONTEND set to the exact-set token (which also installs its annotation-refusal audit hook). Input: the
test PNGs of pipeline_study/test20_sam/png (each checked against its png_sha256.json); output beside the test bundles
in pipeline_study/test20_semseg/<tag>/ with its own model.json. No annotation, solve or result is read.
Writes <Project>/pipeline_study/semseg/<tag>/<stem>.npz and .json, and model.json (id, snapshot, versions, weight SHA-256,
id2label). The pipeline-study bundles themselves are not modified (manifests pin their content hashes).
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

import numpy as np
import torch
import torch.nn.functional as Fn
from PIL import Image

PROJECT = PP.root("project")  # project folder (project_paths.py)
CODEBASE = PP.legacy("codebase")
PNG = PP.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs" / "phase8i" / "sam" / "png"
ROOT = PP.root("pipeline_study") / "semseg"
DEV_VAL = "acharya_mrudula_039"
SIZE = {"shortest_edge": 640, "longest_edge": 2560}
# Mapillary Vistas (Mask2Former's Mapillary config: MIN_SIZE_TEST 2048, MAX_SIZE_TEST 2048 -> longest edge 2048);
# the only Vistas Mask2Former / OneFormer checkpoint on the Hub is v1.2 (65 classes), no v2.0 (124) is published.
SIZES = {"m2f": SIZE, "oneformer": SIZE, "vistas": {"shortest_edge": 2048, "longest_edge": 2048}}
MODELS = {"m2f": ("facebook/mask2former-swin-large-ade-semantic", "m2f_swinL_ade"),
          "oneformer": ("shi-labs/oneformer_ade20k_swin_large", "oneformer_swinL_ade"),
          "vistas": ("facebook/mask2former-swin-large-mapillary-vistas-semantic", "m2f_swinL_vistas")}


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
    mid = MODELS[kind][0]
    if kind in ("m2f", "vistas"):
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        return mid, AutoImageProcessor.from_pretrained(mid), Mask2FormerForUniversalSegmentation.from_pretrained(mid)
    from transformers import OneFormerForUniversalSegmentation, OneFormerProcessor
    return mid, OneFormerProcessor.from_pretrained(mid), OneFormerForUniversalSegmentation.from_pretrained(mid)


def infer(kind, proc, model, img):
    W, H = img.size
    if kind in ("m2f", "vistas"):
        inp = proc(images=img, size=SIZES[kind], return_tensors="pt")
    else:
        inp = proc(images=img, task_inputs=["semantic"], size=SIZES[kind], return_tensors="pt")
    inp = {k: v.to("cuda") for k, v in inp.items()}
    out = model(**inp)
    cls_p = out.class_queries_logits[0].softmax(-1)[:, :-1]                      # (Q, C)
    ml = out.masks_queries_logits[0]                                             # (Q, h4, w4)
    Hp, Wp = inp["pixel_values"].shape[-2:]
    ml = Fn.interpolate(ml[None], size=(Hp, Wp), mode="bilinear", align_corners=False)[0]
    pm = inp.get("pixel_mask")
    if pm is not None:                                                           # crop the padding
        rows, cols = torch.nonzero(pm[0].any(1)).squeeze(1), torch.nonzero(pm[0].any(0)).squeeze(1)
        ml = ml[:, : int(rows.max()) + 1, : int(cols.max()) + 1]
    ml = Fn.interpolate(ml[None], size=(H, W), mode="bilinear", align_corners=False)[0]
    score = torch.einsum("qc,qhw->chw", cls_p, ml.sigmoid())                     # (C, H, W)
    p = score / score.sum(0, keepdim=True).clamp_min(1e-12)
    top2 = p.topk(2, dim=0)
    cls = top2.indices[0].to(torch.uint8).cpu().numpy()             # < 256 classes for every model here
    top1 = top2.values[0].to(torch.float16).cpu().numpy()
    margin = (top2.values[0] - top2.values[1]).to(torch.float16).cpu().numpy()
    return cls, top1, margin, list(inp["pixel_values"].shape[-2:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--stems", nargs="+")
    ap.add_argument("--test", action="store_true", help="the 20 test images under the split-guard override (image-only)")
    ap.add_argument("--val", action="store_true", help="also allow the val stems (owner's go 5ea46b5); writes model_val.json")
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
    out_dir = ROOT / MODELS[a.model][1]
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    mid, proc, model = load(a.model)
    model = model.to("cuda").eval()
    load_s = time.time() - t0
    from huggingface_hub import snapshot_download
    import transformers
    snap = Path(snapshot_download(mid, local_files_only=True))
    weights = {f.name: sha_file(f) for f in sorted(snap.iterdir()) if f.suffix in (".safetensors", ".bin")}
    (out_dir / record).write_text(json.dumps(dict(
        model=mid, snapshot=snap.name, weights_sha256=weights, id2label=model.config.id2label, num_labels=model.config.num_labels,
        transformers=transformers.__version__, torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(0),
        processor=json.loads(proc.to_json_string()) if hasattr(proc, "to_json_string") else str(type(proc)),
        input_root=str(PNG), inference_size=SIZES[a.model], load_seconds=load_s), indent=1, default=str))
    for k, s in enumerate(stems):
        f = out_dir / f"{s}.npz"
        if f.exists() and (out_dir / f"{s}.json").exists():
            continue
        p = PNG / f"{s}.png"
        raw = p.read_bytes()
        torch.cuda.synchronize()
        t = time.time()
        img = Image.open(p).convert("RGB")
        with torch.no_grad():
            cls, top1, margin, insize = infer(a.model, proc, model, img)
        torch.cuda.synchronize()
        secs = time.time() - t
        np.savez_compressed(f, cls=cls, top1=top1, margin=margin)
        (out_dir / f"{s}.json").write_text(json.dumps(dict(
            stem=s, split=tab[s], png=str(p), png_sha256=sha(raw), H=int(cls.shape[0]), W=int(cls.shape[1]), input_size=insize,
            cls_sha256=sha(np.ascontiguousarray(cls).tobytes()), n_classes=int(len(np.unique(cls))), seconds=secs,
            gpu_max_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20), indent=1))
        print(k + 1, len(stems), s, f"{secs:.2f}s", insize, int(len(np.unique(cls))), "classes", flush=True)
        torch.cuda.reset_peak_memory_stats()
    print("done", f"{time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
