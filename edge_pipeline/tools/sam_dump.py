#!/usr/bin/env python3
"""SAM object regions (METRICS.md "SAM object regions"): re-dump of the Phase 8j base-plus masks with every kept mask
saved. Runs in the prep worktree's isolated segmentation env (read only); writes edge_pipeline/outputs/sam_regions/dump/.

    ../codebase-prep-8a/segmodel/.venv/bin/python edge_pipeline/tools/sam_dump.py JOBS.json MODEL_DIR cpu THREADS

run() is tools/phase8i_sam.py's run (prep-8a), line for line, except that it also returns the kept masks (packed bits,
in painting order: largest area first), their areas, predicted IoU and stability. The painted label map is computed
exactly as there, so the gate (label equal to the cached prep label map, byte for byte) checks the re-dump.
JOBS.json: [{"stem", "png", "out"}]; writes <out> (npz: label, masks, areas, iou, stab, order) and <out>.json.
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
    lows, scores, stabs = [], [], []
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
            stabs.append(stab[ok].cpu())
    if not lows:
        label = np.zeros((H, W), np.int32)
        return label, dict(masks=np.zeros((0, (H * W + 7) // 8), np.uint8), areas=np.zeros(0, np.int64), iou=np.zeros(0), stab=np.zeros(0)), \
            dict(n_kept=0, n_after_nms=0, seconds=time.time() - t0)
    L = torch.cat(lows)
    S = torch.cat(scores).numpy()
    ST = torch.cat(stabs).numpy()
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
    order = sorted(keep, key=lambda i: -areas[i])
    for j, i in enumerate(order):
        mk = np.unpackbits(masks[i])[:H * W].reshape(H, W).astype(bool)
        label[mk] = j + 1
    kept = dict(masks=np.stack([masks[i] for i in order]) if order else np.zeros((0, (H * W + 7) // 8), np.uint8),
                areas=np.array([areas[i] for i in order], np.int64), iou=np.array([S[i] for i in order]), stab=np.array([ST[i] for i in order]))
    return label, kept, dict(n_kept=int(len(L)), n_after_nms=int(len(keep)), seconds=time.time() - t0)


def main():
    jobs = json.loads(Path(sys.argv[1]).read_text())
    device = sys.argv[3]
    torch.set_num_threads(int(sys.argv[4]))
    model = Sam2Model.from_pretrained(sys.argv[2]).to(device).eval()
    proc = Sam2Processor.from_pretrained(sys.argv[2])
    for job in jobs:
        if Path(job["out"]).exists():
            continue
        label, kept, info = run(job, model, proc, device)
        np.savez_compressed(job["out"], label=label, **kept)
        Path(job["out"] + ".json").write_text(json.dumps(dict(info, stem=job["stem"], device=device, shape=list(label.shape))))
        print(job["stem"], info, flush=True)


if __name__ == "__main__":
    main()
