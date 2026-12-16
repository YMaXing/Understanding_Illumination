"""Pixel dimensions of the 100 study images (train / val / test of split100.json at tag annotations-v1.1).

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

Owner request (2026-12-15): read the pixel dimensions of the 100 raw images directly from the files. Only the TIFF
header is read (PIL opens lazily; no pixel data is decoded), so nothing of a test image's content is read. The image
folder is the one metrics/config.yaml names (image_data/val_set, in the codebase checkout). Prints counts per
(width, height) and bit depth / band count per split, and writes report/derived/image_dims/image_dims.json.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import json
import subprocess
from collections import Counter
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[2]
PROJECT = PP.root("project")  # project folder (project_paths.py)
CB = PP.legacy("codebase")
TAG = "annotations-v1.1"


def main():
    sp = json.loads(subprocess.run(["git", "-C", str(CB), "show", f"{TAG}:metrics/splits/split100.json"],
                                   capture_output=True, text=True, check=True).stdout)
    rows = sp["images"]
    rows = rows if isinstance(rows, list) else [dict(stem=k, **v) for k, v in rows.items()]
    assert len(rows) == 100, len(rows)
    out, by = [], {}
    for r in sorted(rows, key=lambda r: r["stem"]):
        p = CB / "image_data" / "val_set" / f"{r['stem']}.tif"
        with Image.open(p) as im:          # header only
            w, h = im.size
            mode, bands = im.mode, len(im.getbands())
            bps = im.tag_v2.get(258)       # BitsPerSample
        out.append(dict(stem=r["stem"], split=r["split"], width=w, height=h, mode=mode, bands=bands,
                        bits_per_sample=list(bps) if isinstance(bps, tuple) else bps))
        by.setdefault(r["split"], Counter())[(w, h)] += 1
    tot = Counter((x["width"], x["height"]) for x in out)
    bits = Counter((str(x["bits_per_sample"]), x["bands"]) for x in out)
    print("all 100:", {f"{w}x{h}": n for (w, h), n in sorted(tot.items())})
    for s in ("train", "val", "test"):
        print(s, {f"{w}x{h}": n for (w, h), n in sorted(by[s].items())})
    print("bits per sample, bands:", dict(bits))
    od = REPO / "report" / "derived" / "image_dims"
    od.mkdir(parents=True, exist_ok=True)
    (od / "image_dims.json").write_text(json.dumps(dict(
        source=f"split100.json @ tag {TAG}; TIFF headers in codebase/image_data/val_set (no pixel data decoded)",
        counts_all={f"{w}x{h}": n for (w, h), n in sorted(tot.items())},
        counts_by_split={s: {f"{w}x{h}": n for (w, h), n in sorted(c.items())} for s, c in by.items()},
        bits_bands={f"{k[0]} bits, {k[1]} bands": n for k, n in bits.items()}, images=out), indent=1))


if __name__ == "__main__":
    main()
