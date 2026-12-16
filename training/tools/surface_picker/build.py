#!/usr/bin/env python3
"""Build the surface picker's assets for the 13 glossy train images (METRICS.md "Glossy-surface masks on the 13 glossy
train images"). Grader env:  training/grade.sh tools/surface_picker/build.py

Writes training/outputs/surface_picker/assets/: img_NN.png (the Phase 8i tone-mapped PNG, copied), seg_NN.png (the SAM
2.1 label map encoded as RGB: id = R + 256 G), images.json. Also `finalize`: regenerate every mask from its selection
and the SAM map, check it against the saved PNG, and write manifest.json.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import hashlib
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training import common as CM  # noqa: E402

PROJ = PP.root("project")  # project folder (project_paths.py)
P8I = PP.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs" / "phase8i" / "sam"
OUT = CM.OUT / "surface_picker"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def stems():
    st = CM.split_table()
    return sorted(s for s, r in st.items() if r["split"] == "train" and r.get("glossy_pool"))


def build():
    A = OUT / "assets"
    A.mkdir(parents=True, exist_ok=True)
    (OUT / "masks").mkdir(exist_ok=True)
    (OUT / "selections").mkdir(exist_ok=True)
    meta = []
    for n, s in enumerate(stems(), 1):
        CM.assert_allowed(s)
        with np.load(P8I / "masks" / f"{s}.npz") as z:
            lab = z["label"].astype(np.int64)
        png = P8I / "png" / f"{s}.png"
        im = cv2.imread(str(png))
        if im.shape[:2] != lab.shape or lab.max() >= 65536 or lab.min() < 0:
            raise SystemExit(f"{s}: shape or label range")
        shutil.copyfile(png, A / f"img_{n:02d}.png")
        enc = np.zeros(lab.shape + (3,), np.uint8)
        enc[..., 2] = lab & 255          # R (cv2 writes BGR)
        enc[..., 1] = lab >> 8           # G
        cv2.imwrite(str(A / f"seg_{n:02d}.png"), enc)
        back = cv2.imread(str(A / f"seg_{n:02d}.png"))
        if not np.array_equal(back[..., 2].astype(np.int64) + 256 * back[..., 1].astype(np.int64), lab):
            raise SystemExit(f"{s}: segment encoding does not round-trip")
        meta.append(dict(n=n, stem=s, w=int(lab.shape[1]), h=int(lab.shape[0]), n_segments=int(len(np.unique(lab[lab > 0]))),
                         unsegmented_share=float((lab == 0).mean()), sam_sha256=sha(P8I / "masks" / f"{s}.npz"), png_sha256=sha(png)))
    (A / "images.json").write_text(json.dumps(meta, indent=1))
    for m in meta:
        print(m["n"], m["stem"], m["n_segments"], f"{100 * m['unsegmented_share']:.0f}% unsegmented")


def finalize():
    meta = json.loads((OUT / "assets" / "images.json").read_text())
    files, bad = {}, []
    for m in meta:
        s = m["stem"]
        selp, mp = OUT / "selections" / f"{s}.json", OUT / "masks" / f"{s}.png"
        if not selp.exists() or not mp.exists():
            bad.append((s, "missing"))
            continue
        sel = json.loads(selp.read_text())
        with np.load(P8I / "masks" / f"{s}.npz") as z:
            lab = z["label"]
        want = np.where(np.isin(lab, sel["ids"]) & (lab > 0), 255, 0).astype(np.uint8)
        got = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
        if got is None or got.ndim != 2 or got.dtype != np.uint8 or not np.array_equal(got, want):
            bad.append((s, "mask differs from its selection"))
        files[f"selections/{s}.json"] = sha(selp)
        files[f"masks/{s}.png"] = sha(mp)
        m["selected"] = len(sel["ids"])
        m["done"] = sel.get("done", False)
        m["mask_share"] = float((want > 0).mean())
    man = dict(images=meta, files=files, problems=bad)
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True))
    print(json.dumps(dict(problems=bad, manifest_sha256=sha(OUT / "manifest.json"),
                          per_image=[(m["stem"], m.get("selected"), m.get("done"), round(100 * m.get("mask_share", 0), 1)) for m in meta]), indent=1))


if __name__ == "__main__":
    finalize() if sys.argv[1:] == ["finalize"] else build()
