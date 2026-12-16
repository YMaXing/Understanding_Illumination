"""Object masks, step 1 (owner 2026-12-15; information only; val only; separate env ~/.venvs/objmask, nothing installed
in any pipeline env):

    env -u PYTHONPATH ~/.venvs/objmask/bin/python <abs path of this file> [gdino_sam2|sam3]

SAM 3 (facebook/sam3) is gated with manual approval and was not authorized for this token within the 30-minute window,
so the default backend is the owner's fallback: Grounding DINO boxes (IDEA-Research/grounding-dino-base, Apache-2.0)
+ SAM 2.1 masks (facebook/sam2.1-hiera-large, Apache-2.0), both through transformers 5.5.4. "sam3" (transformers
Sam3Model, text-prompted) is kept for when access is granted.

Images: the 19 decision-scope val images (stage6 scope val_without_084), every stem through the split guard; input =
the linear image / its own 99.5th percentile, clipped, gamma 1/2.2, 8-bit sRGB-like (the val page's input mapping), at
full resolution. Prompts (owner): car, truck, van, trash can, fire hydrant, person, bicycle, motorcycle, bench.
- gdino_sam2: Grounding DINO on all prompts at once ("car. truck. ... bench."), box and text thresholds 0.25 (below the
  grid's 0.3 so the grid can be applied afterwards); per label, NMS at IoU 0.5; each box -> SAM 2.1 (one box prompt,
  multimask off) -> the mask at full resolution, mask > 0. Score = the detection score; SAM's predicted IoU is kept too.
- sam3: Sam3Model per prompt; instances with score >= 0.25; score = the model's instance score.
Writes OUT/objmask/masks/<backend>/<stem>.npz (masks (K, H, W) bool, scores, sam_iou, labels, boxes) and
OUT/objmask/masks/<backend>/record.json (models, revisions, settings, per-image counts). Waits while any other process
holds the GPU (the owner's rule: the pipeline-study session goes first).
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

PROMPTS = ["car", "truck", "van", "trash can", "fire hydrant", "person", "bicycle", "motorcycle", "bench"]
LOW = 0.25
NMS_IOU = 0.5
GDINO = "IDEA-Research/grounding-dino-base"
SAM2 = "facebook/sam2.1-hiera-large"
SAM3 = "facebook/sam3"


def stems():
    r = json.loads((MT.PS / "eval" / "stage6" / "results.json").read_text())
    out = r["scopes"]["val_without_084"]["images"]
    for s in out:
        MT.split_guard(s)
    return out


def tone(stem):
    lin = MT.load_linear(stem)
    x = np.clip(lin / np.percentile(lin, 99.5), 0, 1) ** (1 / 2.2)
    return (x * 255 + 0.5).astype(np.uint8)


def wait_gpu():
    while True:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True)
        import os
        other = [p for p in r.stdout.split() if p.strip().isdigit() and int(p) != os.getpid()]
        if not other:
            return
        print("waiting: GPU busy", other, time.strftime("%H:%M:%S"), flush=True)
        time.sleep(60)


def run_gdino_sam2(od, S):
    import torch
    from PIL import Image
    from torchvision.ops import nms
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor
    dev = "cuda"
    gp = AutoProcessor.from_pretrained(GDINO)
    gm = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO).to(dev).eval()
    sp = Sam2Processor.from_pretrained(SAM2)
    sm = Sam2Model.from_pretrained(SAM2).to(dev).eval()
    text = ". ".join(PROMPTS) + "."
    counts = {}
    for stem in S:
        if (od / f"{stem}.npz").exists():
            continue
        img = Image.fromarray(tone(stem))
        W, H = img.size
        with torch.no_grad():
            gi = gp(images=img, text=text, return_tensors="pt").to(dev)
            go = gm(**gi)
            det = gp.post_process_grounded_object_detection(go, gi["input_ids"], threshold=LOW, text_threshold=LOW,
                                                            target_sizes=[(H, W)])[0]
        boxes, scores = det["boxes"].float().cpu(), det["scores"].float().cpu()
        labels = [str(x) for x in det.get("text_labels", det.get("labels"))][:len(scores)]   # transformers returns [''] when nothing is found
        keep = []
        for lab in sorted(set(labels)):
            idx = torch.tensor([i for i, l in enumerate(labels) if l == lab])
            k = nms(boxes[idx], scores[idx], NMS_IOU)
            keep += idx[k].tolist()
        keep = sorted(keep, key=lambda i: -float(scores[i]))
        masks, iou = np.zeros((len(keep), H, W), bool), np.zeros(len(keep), np.float32)
        if keep:
            with torch.no_grad():
                si = sp(images=img, input_boxes=[[boxes[i].tolist() for i in keep]], return_tensors="pt").to(dev)
                so = sm(**si, multimask_output=False)
                m = sp.post_process_masks(so.pred_masks.cpu(), si["original_sizes"].cpu())[0]
            masks = (m[:, 0].numpy() > 0) if m.ndim == 4 else (m.numpy() > 0)
            iou = so.iou_scores.cpu().numpy().reshape(len(keep), -1)[:, 0].astype(np.float32)
        np.savez_compressed(od / f"{stem}.npz", masks=masks, scores=scores[keep].numpy().astype(np.float32), sam_iou=iou,
                            labels=np.array([labels[i] for i in keep]), boxes=boxes[keep].numpy().astype(np.float32))
        counts[stem] = dict(n=len(keep), n_ge_0_3=int((scores[keep] >= 0.3).sum()), n_ge_0_5=int((scores[keep] >= 0.5).sum()),
                            labels=sorted({labels[i] for i in keep}))
        print(stem, counts[stem], flush=True)
    return dict(detector=GDINO, segmenter=SAM2, prompt_text=text, box_threshold=LOW, text_threshold=LOW, nms_iou=NMS_IOU), counts


def run_sam3(od, S):
    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor
    dev = "cuda"
    pr = Sam3Processor.from_pretrained(SAM3)
    m3 = Sam3Model.from_pretrained(SAM3).to(dev).eval()
    counts = {}
    for stem in S:
        if (od / f"{stem}.npz").exists():
            continue
        img = Image.fromarray(tone(stem))
        W, H = img.size
        M, SC, LB, BX = [], [], [], []
        for p in PROMPTS:
            with torch.no_grad():
                inp = pr(images=img, text=p, return_tensors="pt").to(dev)
                out = m3(**inp)
                res = pr.post_process_instance_segmentation(out, threshold=LOW, mask_threshold=0.5,
                                                            target_sizes=inp.get("original_sizes").tolist())[0]
            for k in range(len(res["scores"])):
                M.append(res["masks"][k].cpu().numpy().astype(bool))
                SC.append(float(res["scores"][k]))
                LB.append(p)
                BX.append(res["boxes"][k].cpu().numpy().tolist())
        order = np.argsort(-np.array(SC)) if SC else np.array([], int)
        masks = np.array([M[i] for i in order]) if SC else np.zeros((0, H, W), bool)
        np.savez_compressed(od / f"{stem}.npz", masks=masks, scores=np.array([SC[i] for i in order], np.float32),
                            sam_iou=np.full(len(order), np.nan, np.float32), labels=np.array([LB[i] for i in order]),
                            boxes=np.array([BX[i] for i in order], np.float32).reshape(-1, 4))
        counts[stem] = dict(n=len(order), n_ge_0_3=int(sum(SC[i] >= 0.3 for i in order)), n_ge_0_5=int(sum(SC[i] >= 0.5 for i in order)))
        print(stem, counts[stem], flush=True)
    return dict(model=SAM3, prompts=PROMPTS, threshold=LOW), counts


def main():
    backend = sys.argv[1] if len(sys.argv) > 1 else "gdino_sam2"
    od = MT.OUT / "objmask" / "masks" / backend
    od.mkdir(parents=True, exist_ok=True)
    S = stems()
    wait_gpu()
    t0 = time.time()
    settings, counts = (run_gdino_sam2 if backend == "gdino_sam2" else run_sam3)(od, S)
    from huggingface_hub import HfApi
    revs = {}
    for repo in ([GDINO, SAM2] if backend == "gdino_sam2" else [SAM3]):
        try:
            revs[repo] = HfApi().model_info(repo).sha
        except Exception as e:  # noqa: BLE001
            revs[repo] = f"unavailable: {type(e).__name__}"
    rec = dict(backend=backend, settings=settings, prompts=PROMPTS, revisions=revs, stems=S, counts=counts,
               seconds=time.time() - t0, input_mapping="linear / p99.5, clip [0, 1], gamma 1/2.2, uint8")
    old = od / "record.json"
    if old.exists():
        prev = json.loads(old.read_text())
        prev["counts"].update(counts)
        rec["counts"] = prev["counts"]
    old.write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
