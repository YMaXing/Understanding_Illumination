#!/usr/bin/env python3
"""ready/objmask_masks.json (99c90f39..., pipeline-study c00e37b): SAM 3 masks for the 60 train images of the 79, made
exactly as the 19 val images' (codebase-report 2b49f74 objmask_masks.run_sam3, unchanged: nine prompts, processor
threshold 0.25, mask_threshold 0.5, input = image / p99.5, clip, gamma 1/2.2, uint8; descending score).

Two substitutions only, both because the committed helpers are val-only:
  - mt_common.split_guard -> train only (and only the 60 listed stems); no test image, no annotation read;
  - mt_common.image_path -> the canonical copy training/outputs/phase7m/M/e2e_cfg3/<stem>/images/<stem>.tif (for val
    images it is byte-identical to the batch_cfg3 copy run_sam3 read: checked on 3 images).
HF offline, so facebook/sam3 loads from the cache at revision 3c879f39 (refs/main checked before the run).

    env -u PYTHONPATH HF_HUB_OFFLINE=1 ~/.venvs/objmask/bin/python <this file>
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

P = PP.root("project")
RA = PP.REPO / "illumination_edge" / "report_assets"
READY = PP.root("pipeline_study") / "ready" / "objmask_masks.json"
H_READY = "99c90f39edcf55a13ababdc7220140d4b5d8b92401fc2f4b4de614b659d2a209"
REV = "3c879f39826c281e95690f02c7821c4de09afae7"
OD = PP.root("pipeline_study") / "objmask" / "masks" / "sam3"
CANON = PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M" / "e2e_cfg3"
SHA_PREFIX = "304931598879477c"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    if sha(READY) != H_READY:
        raise SystemExit("objmask_masks.json changed")
    q = json.loads(READY.read_text())
    S = list(q["stems"])
    ref = Path.home() / ".cache/huggingface/hub/models--facebook--sam3/refs/main"
    if ref.read_text().strip() != REV or os.environ.get("HF_HUB_OFFLINE") != "1":
        raise SystemExit("SAM 3 cache is not at revision 3c879f39, or HF_HUB_OFFLINE is not set")
    f = RA / "objmask_masks.py"
    if not sha(f).startswith(SHA_PREFIX):
        raise SystemExit("objmask_masks.py is not 2b49f74's")
    sys.path.insert(0, str(RA))
    import mt_common as MT
    split = {r["stem"]: r["split"] for r in json.loads((MT.CB / "metrics" / "splits" / "split100.json").read_text())["images"]}
    allowed = set(S)
    if len(S) != 60 or any(split[s] != "train" for s in S):
        raise SystemExit("the file's stems are not 60 train images")

    def guard(stem):
        if stem not in allowed or split[stem] != "train":
            raise SystemExit(f"{stem}: refused (train-only guard for objmask_masks.json)")
        return stem

    MT.split_guard = guard
    MT.image_path = lambda stem: CANON / guard(stem) / "images" / f"{stem}.tif"
    spec = importlib.util.spec_from_file_location("objmask_masks", f)
    OM = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(OM)
    if OM.PROMPTS != q["settings"]["prompts"] or OM.LOW != q["settings"]["processor_threshold"]:
        raise SystemExit("prompts / threshold differ from the ready file")
    OD.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    settings, counts = OM.run_sam3(OD, S)
    rec = dict(ready_file=dict(path=str(READY.relative_to(P)), sha256=H_READY), backend="sam3", settings=settings,
               mask_threshold=0.5, prompts=OM.PROMPTS, revisions={OM.SAM3: REV}, stems=S, counts=counts,
               seconds=time.time() - t0, input_mapping="linear / p99.5, clip [0, 1], gamma 1/2.2, uint8",
               code=dict(repo="codebase-report", commit="2b49f74", objmask_masks_sha256=sha(f), wrapper_sha256=sha(Path(__file__))),
               images={s: dict(path=str(MT.image_path(s)), sha256=sha(MT.image_path(s))) for s in S},
               substitutions="split_guard -> train-only for the 60 listed stems; image_path -> e2e_cfg3/<stem>/images (the val copies are byte-identical)")
    (OD / "record.json").write_text(json.dumps(rec, indent=1))
    print("done", len(counts), "new images,", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
