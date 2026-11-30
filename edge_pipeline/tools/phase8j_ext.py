#!/usr/bin/env python3
"""Phase 8j Part 10: off-the-shelf models run on the 80 tone-mapped images (8-bit PNGs from Phase 8i, the segmentation
model's input), one handler per model, in an environment with that model's dependencies (none installed into an
existing environment). Writes <out>/<stem>.npz (and <stem>.json with the seconds).

    <env>/bin/python edge_pipeline/tools/phase8j_ext.py MODEL JOBS.json THREADS
JOBS.json: [{"stem", "png", "out"}].
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MODELS = Path.home() / ".cache" / "phase8j_models"


class PiDiNet:
    """PiDiNet tiny-l (carv4, no CSAM / CDCM); ImageNet normalisation as the authors' loader; the fused sigmoid map."""

    def __init__(self):
        import types
        root = MODELS / "pidinet"
        sys.path.insert(0, str(root))
        from models import pidinet_tiny
        self.m = pidinet_tiny(types.SimpleNamespace(config="carv4", sa=False, dil=False))
        ck = torch.load(root / "trained_models" / "table5_pidinet-tiny-l.pth", map_location="cpu")
        sd = {k.replace("module.", "", 1): v for k, v in ck.get("state_dict", ck).items()}
        self.m.load_state_dict(sd, strict=True)
        self.m.eval()

    def __call__(self, img):
        x = torch.from_numpy(np.asarray(img, np.float32) / 255.0).permute(2, 0, 1)
        mean, std = torch.tensor([0.485, 0.456, 0.406])[:, None, None], torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        with torch.no_grad():
            out = self.m(((x - mean) / std)[None])
        return dict(prob=out[-1][0, 0].numpy().astype(np.float16))


class SegFormer:
    """SegFormer-B0 on ADE20K (transformers): the model's own processor (resize to 512 × 512, ImageNet normalisation);
    logits upsampled bilinearly to the image size; argmax class per pixel (uint8, ADE20K ids 0–149)."""

    def __init__(self):
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
        rec = json.loads((MODELS / "segformer" / "model_record.json").read_text())
        self.proc = SegformerImageProcessor.from_pretrained(rec["path"])
        self.m = SegformerForSemanticSegmentation.from_pretrained(rec["path"]).eval()

    def __call__(self, img):
        W, H = img.size
        x = self.proc(images=img, return_tensors="pt")
        with torch.no_grad():
            lg = self.m(**x).logits
        up = torch.nn.functional.interpolate(lg, size=(H, W), mode="bilinear", align_corners=False)
        return dict(label=up.argmax(1)[0].numpy().astype(np.uint8))


class MaskFormerVistas:
    """MaskFormer (ResNet-50) on Mapillary Vistas (transformers): the model's own processor; the semantic map from
    post_process_semantic_segmentation at the image size (uint8 class ids 0–64)."""

    def __init__(self):
        from transformers import MaskFormerForInstanceSegmentation, MaskFormerImageProcessor
        rec = json.loads((MODELS / "maskformer_vistas" / "model_record.json").read_text())
        self.proc = MaskFormerImageProcessor.from_pretrained(rec["path"])
        self.m = MaskFormerForInstanceSegmentation.from_pretrained(rec["path"]).eval()

    def __call__(self, img):
        W, H = img.size
        x = self.proc(images=img, return_tensors="pt")
        with torch.no_grad():
            out = self.m(**x)
        sem = self.proc.post_process_semantic_segmentation(out, target_sizes=[(H, W)])[0]
        return dict(label=sem.numpy().astype(np.uint8))


class DMS46:
    """Apple DMS46 (TorchScript), the authors' inference.py preprocessing: the longer side resized to 512 (Lanczos),
    ImageNet mean / std on the 0–255 scale; model(image)[0][0, 0] is the label map, nearest-upsampled to the image size."""

    def __init__(self):
        import math
        self.math = math
        self.m = torch.jit.load(str(MODELS / "dms46" / "DMS46_v1.pt"), map_location="cpu").eval()

    def __call__(self, img):
        W, H = img.size
        s = min(512.0 / H, 512.0 / W)
        nh, nw = self.math.ceil(s * H), self.math.ceil(s * W)
        x = torch.from_numpy(np.asarray(img.resize((nw, nh), Image.LANCZOS), np.float32).transpose(2, 0, 1).copy())
        mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None] * 255
        std = torch.tensor([0.229, 0.224, 0.225])[:, None, None] * 255
        with torch.no_grad():
            pred = self.m(((x - mean) / std)[None])[0][0, 0].numpy()
        ys, xs = (np.arange(H) * pred.shape[0] // H), (np.arange(W) * pred.shape[1] // W)
        return dict(label=pred[ys][:, xs].astype(np.uint8))


class SynShadow:
    """SynShadow DSDNet++ fine-tuned SynShadow -> ISTD (owner-approved patch: the ResNeXt101 constructor skips the separate
    backbone file). Input resized to 480 x 640 (bicubic), ToTensor only; output sigmoid(attn) upsampled bilinearly."""

    def __init__(self):
        import types
        root = MODELS / "synshadow"
        sys.path.insert(0, str(root / "src"))
        for name, sub in (("models", "models"), ("models.networks", "models/networks")):   # namespace stubs: skip the packages'
            mod = types.ModuleType(name)                                                    # training-only __init__ imports
            mod.__path__ = [str(root / "src" / sub)]
            sys.modules[name] = mod
        from models.networks.detection.zheng_cvpr2019_dsdnet import DSDGenerator
        self.m = DSDGenerator(types.SimpleNamespace(det_loss_type="wbc"))
        sd = torch.load(root / "ckpt" / "det_dsd_istd_finetune_from_synshadow" / "latest_net_G.pth", map_location="cpu", weights_only=True)
        self.m.load_state_dict(sd, strict=True)
        self.m.eval()

    def __call__(self, img):
        W, H = img.size
        x = torch.from_numpy(np.asarray(img.resize((640, 480), Image.BICUBIC), np.float32) / 255.0).permute(2, 0, 1)[None]
        with torch.no_grad():
            a = self.m(x)["attn"]
        up = torch.nn.functional.interpolate(a, size=(H, W), mode="bilinear", align_corners=False)
        return dict(prob=up[0, 0].numpy().astype(np.float16))


HANDLERS = dict(pidinet=PiDiNet, segformer=SegFormer, maskformer_vistas=MaskFormerVistas, dms46=DMS46, synshadow=SynShadow)


def main():
    name, jobs, threads = sys.argv[1], json.loads(Path(sys.argv[2]).read_text()), int(sys.argv[3])
    torch.set_num_threads(threads)
    h = HANDLERS[name]()
    for job in jobs:
        if Path(job["out"]).exists():
            continue
        t0 = time.time()
        img = Image.open(job["png"]).convert("RGB")
        res = h(img)
        np.savez_compressed(job["out"], **res)
        Path(job["out"] + ".json").write_text(json.dumps(dict(stem=job["stem"], seconds=time.time() - t0, shape=list(next(iter(res.values())).shape))))
        print(job["stem"], round(time.time() - t0, 2), flush=True)


if __name__ == "__main__":
    main()
