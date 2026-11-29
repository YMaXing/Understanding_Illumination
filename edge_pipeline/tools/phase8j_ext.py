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


HANDLERS = dict(pidinet=PiDiNet)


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
