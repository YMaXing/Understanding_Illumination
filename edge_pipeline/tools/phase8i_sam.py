#!/usr/bin/env python3
"""Phase 8i Part D: automatic mask generation with SAM 2.1 (transformers), run in the isolated env segmodel/.venv.

Registered settings (METRICS.md "Phase 8i (parallel)" Part D): a 32 × 32 point grid over the image, one positive point
per prompt, three masks per prompt; keep masks with predicted IoU ≥ 0.8 and stability ≥ 0.92 (the IoU of the mask
logits thresholded at +1 and at −1, at the decoder's resolution); upsample to full resolution; greedy box NMS at IoU 0.7
in order of predicted IoU; drop masks under 100 px. Label map: masks painted from largest to smallest area (each pixel
carries the smallest mask covering it), 0 = none.

    segmodel/.venv/bin/python edge_pipeline/tools/phase8i_sam.py JOBS.json MODEL_DIR DEVICE THREADS
JOBS.json: [{"stem", "png", "out"}]; writes <out> (npz: label int32) and <out>.json (counts, timings).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import Sam2Model, Sam2Processor

GRID, IOU_T, STAB_T, NMS_T, MIN_AREA, CHUNK = 32, 0.8, 0.92, 0.7, 100, 64


def box_nms(boxes, scores, thr):
    order = np.argsort(-scores, kind="stable")
    keep = []
    area = (boxes[:, 2] - boxes[:, 0] + 1) * (boxes[:, 3] - boxes[:, 1] + 1)
    alive = np.ones(len(boxes), bool)
    for i in order:
        if not alive[i]:
            continue
        keep.append(i)
        xx1, yy1 = np.maximum(boxes[i, 0], boxes[:, 0]), np.maximum(boxes[i, 1], boxes[:, 1])
        xx2, yy2 = np.minimum(boxes[i, 2], boxes[:, 2]), np.minimum(boxes[i, 3], boxes[:, 3])
        inter = np.clip(xx2 - xx1 + 1, 0, None) * np.clip(yy2 - yy1 + 1, 0, None)
        iou = inter / (area[i] + area - inter)
        alive &= iou <= thr
        alive[i] = False
    return keep


def run(job, model, proc, device):
    t0 = time.time()
    img = Image.open(job["png"]).convert("RGB")
    W, H = img.size
    base = proc(images=img, return_tensors="pt").to(device)
    with torch.no_grad():
        emb = model.get_image_embeddings(base["pixel_values"])
    xs = (np.arange(GRID) + 0.5) / GRID * W
    ys = (np.arange(GRID) + 0.5) / GRID * H
    pts = [(float(x), float(y)) for y in ys for x in xs]
    lows, scores = [], []
    for i in range(0, len(pts), CHUNK):
        ch = pts[i:i + CHUNK]
        ip = proc(images=img, input_points=[[[[x, y]] for x, y in ch]], input_labels=[[[1] for _ in ch]], return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(input_points=ip["input_points"], input_labels=ip["input_labels"], image_embeddings=emb, multimask_output=True)
        m = out.pred_masks[0]                                   # (n, 3, h, w) logits
        s = out.iou_scores[0]                                   # (n, 3)
        hi, lo = (m > 1.0).flatten(2).sum(-1).float(), (m > -1.0).flatten(2).sum(-1).float()
        stab = torch.where(lo > 0, hi / lo.clamp_min(1), torch.zeros_like(hi))
        ok = (s >= IOU_T) & (stab >= STAB_T)
        if ok.any():
            lows.append(m[ok].cpu())
            scores.append(s[ok].cpu())
    if not lows:
        label = np.zeros((H, W), np.int32)
        return label, dict(n_kept=0, n_after_nms=0, seconds=time.time() - t0)
    L = torch.cat(lows)
    S = torch.cat(scores).numpy()
    masks, boxes, areas = [], [], []
    for i in range(0, len(L), 32):
        up = proc.post_process_masks([L[i:i + 32][:, None]], original_sizes=[[H, W]], binarize=True)[0][:, 0].numpy().astype(bool)
        for mk in up:
            a = int(mk.sum())
            areas.append(a)
            if a:
                r, c = np.nonzero(mk.any(1))[0], np.nonzero(mk.any(0))[0]
                boxes.append([c[0], r[0], c[-1], r[-1]])
            else:
                boxes.append([0, 0, 0, 0])
            masks.append(np.packbits(mk))
    boxes, areas = np.array(boxes, float), np.array(areas)
    keep = [i for i in box_nms(boxes, S, NMS_T) if areas[i] >= MIN_AREA]
    label = np.zeros((H, W), np.int32)
    for j, i in enumerate(sorted(keep, key=lambda i: -areas[i])):
        mk = np.unpackbits(masks[i])[:H * W].reshape(H, W).astype(bool)
        label[mk] = j + 1
    return label, dict(n_kept=int(len(L)), n_after_nms=int(len(keep)), seconds=time.time() - t0)


def main():
    jobs = json.loads(Path(sys.argv[1]).read_text())
    device = sys.argv[3]
    torch.set_num_threads(int(sys.argv[4]))
    model = Sam2Model.from_pretrained(sys.argv[2]).to(device).eval()
    proc = Sam2Processor.from_pretrained(sys.argv[2])
    for job in jobs:
        if Path(job["out"]).exists():
            continue
        label, info = run(job, model, proc, device)
        np.savez_compressed(job["out"], label=label)
        Path(job["out"] + ".json").write_text(json.dumps(dict(info, stem=job["stem"], device=device)))
        print(job["stem"], info, flush=True)


if __name__ == "__main__":
    main()
