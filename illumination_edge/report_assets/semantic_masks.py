"""Semantic class boundaries as material edges, step 1: SAM 3 masks (owner 2026-12-15; information only; val only;
separate env ~/.venvs/objmask, nothing installed in any pipeline env):

    env -u PYTHONPATH ~/.venvs/objmask/bin/python <abs path of this file>

Images: the 19 decision-scope val images (stage6 scope val_without_084), every stem through the split guard; input and
model exactly as objmask_masks.py (sam3 backend: facebook/sam3 through transformers Sam3Model, the val page's input
mapping, full resolution, one text prompt at a time, instances with score >= 0.25 kept so that the grid {0.3, 0.5} can
be applied afterwards).
Prompts (owner, fixed before the run): car, truck, van, trash can, fire hydrant, bench, sign, railing, window, door, wall,
road, sidewalk, road marking, curb, grass (the class-change variant; no "person"), plus tile, paving stone, brick (the
piece-like variant, amendment 1). All 19 are run in one pass; each variant reads only its own prompts.
"Keep mask 094 #2 excluded": instance 2 of the earlier SAM 3 run on acharya_mrudula_094 (objmask masks/sam3, prompt
"person", the photographer's cast shadow) is not in this run (no "person" prompt); any instance here whose mask has
IoU >= 0.5 with it is flagged excluded (record.json lists the IoU of the best match either way).
Writes OUT/semantic/masks/sam3/<stem>.npz (masks (K, H, W) bool, scores, labels, boxes; sorted by score) and record.json.
Waits while a pipeline-study worker runs (the owner's rule: the pipeline session goes first); shares the GPU with the
report-side solves of other diagnostics (about 4 GB of 16), so a queue of those cannot starve this 4-minute run.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402
import objmask_masks as OM  # noqa: E402  (stems, tone, wait_gpu, SAM3, LOW: the earlier run's exact settings)

CLASS_PROMPTS = ["car", "truck", "van", "trash can", "fire hydrant", "bench", "sign", "railing", "window", "door", "wall",
                 "road", "sidewalk", "road marking", "curb", "grass"]
PIECE_PROMPTS = ["tile", "paving stone", "brick"]
PROMPTS = CLASS_PROMPTS + PIECE_PROMPTS
OLD_EXCL = ("acharya_mrudula_094", 2)
EXCL_IOU = 0.5
OD = MT.OUT / "semantic" / "masks" / "sam3"


def main():
    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor
    OD.mkdir(parents=True, exist_ok=True)
    S = OM.stems()
    while MT.gpu_busy_by_pipeline():
        print("waiting: pipeline-study worker", MT.gpu_busy_by_pipeline(), time.strftime("%H:%M:%S"), flush=True)
        time.sleep(30)
    t0 = time.time()
    dev = "cuda"
    pr = Sam3Processor.from_pretrained(OM.SAM3)
    m3 = Sam3Model.from_pretrained(OM.SAM3).to(dev).eval()
    counts = {}
    for stem in S:
        if (OD / f"{stem}.npz").exists():
            continue
        img = Image.fromarray(OM.tone(stem))
        W, H = img.size
        M, SC, LB, BX = [], [], [], []
        for p in PROMPTS:
            with torch.no_grad():
                inp = pr(images=img, text=p, return_tensors="pt").to(dev)
                out = m3(**inp)
                res = pr.post_process_instance_segmentation(out, threshold=OM.LOW, mask_threshold=0.5,
                                                            target_sizes=inp.get("original_sizes").tolist())[0]
            for k in range(len(res["scores"])):
                M.append(res["masks"][k].cpu().numpy().astype(bool))
                SC.append(float(res["scores"][k]))
                LB.append(p)
                BX.append(res["boxes"][k].cpu().numpy().tolist())
        order = np.argsort(-np.array(SC), kind="stable") if SC else np.array([], int)
        masks = np.array([M[i] for i in order]) if SC else np.zeros((0, H, W), bool)
        labels = [LB[i] for i in order]
        np.savez_compressed(OD / f"{stem}.npz", masks=masks, scores=np.array([SC[i] for i in order], np.float32),
                            labels=np.array(labels), boxes=np.array([BX[i] for i in order], np.float32).reshape(-1, 4))
        counts[stem] = dict(n=len(order), n_ge_0_3=int(sum(SC[i] >= 0.3 for i in order)),
                            n_ge_0_5=int(sum(SC[i] >= 0.5 for i in order)),
                            per_prompt={p: int(sum(lb == p for lb in labels)) for p in PROMPTS})
        print(stem, counts[stem]["n"], counts[stem]["n_ge_0_3"], counts[stem]["n_ge_0_5"], f"{time.time() - t0:.0f}s", flush=True)
    secs = time.time() - t0
    # the earlier 094 #2 exclusion carried over by mask overlap
    old = np.load(MT.OUT / "objmask" / "masks" / "sam3" / f"{OLD_EXCL[0]}.npz")["masks"][OLD_EXCL[1]]
    z = np.load(OD / f"{OLD_EXCL[0]}.npz")
    ious = [float((m & old).sum() / max(1, (m | old).sum())) for m in z["masks"]]
    excl = [int(k) for k, v in enumerate(ious) if v >= EXCL_IOU]
    best = int(np.argmax(ious)) if ious else None
    from huggingface_hub import HfApi
    try:
        rev = HfApi().model_info(OM.SAM3).sha
    except Exception as e:  # noqa: BLE001
        rev = f"unavailable: {type(e).__name__}"
    rec = dict(model=OM.SAM3, revision=rev, prompts=PROMPTS, class_prompts=CLASS_PROMPTS, piece_prompts=PIECE_PROMPTS,
               low_threshold=OM.LOW, mask_threshold=0.5, stems=S, counts=counts, seconds=secs,
               input_mapping="linear / p99.5, clip [0, 1], gamma 1/2.2, uint8 (objmask_masks.tone)",
               exclusion=dict(rule=f"IoU >= {EXCL_IOU} with objmask masks/sam3 {OLD_EXCL[0]} instance {OLD_EXCL[1]}",
                              stem=OLD_EXCL[0], excluded=excl, best_match=best,
                              best_iou=(ious[best] if best is not None else None),
                              best_label=(str(z["labels"][best]) if best is not None else None),
                              best_score=(float(z["scores"][best]) if best is not None else None)))
    p = OD / "record.json"
    if p.exists():
        prev = json.loads(p.read_text())
        prev["counts"].update(counts)
        rec["counts"] = prev["counts"]
        rec["seconds"] = prev.get("seconds", 0) + secs
    p.write_text(json.dumps(rec, indent=1))
    print("exclusion", rec["exclusion"])


if __name__ == "__main__":
    main()
