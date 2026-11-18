#!/usr/bin/env python3
"""Create empty schema-1.1 annotation files for listed images that have none (e.g. the 54 drawn images).

    metrics/run.sh tools/init_images.py [--images LIST]        # default: every config image_sets image without a file

The data split comes from paths.split_assignment (tools/assign_splits.py).

Never touches an existing file. Then run metrics/run.sh annotate/prepare.py --images LIST for the tool's cache.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import config as K  # noqa: E402
from core import io as IO  # noqa: E402
from core import schema as SC  # noqa: E402
import migrate_v0 as MG  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images")
    a = ap.parse_args()
    cfg = K.load_config()
    ann = K.repo_path(cfg["paths"]["annotations"])
    stems = K.all_stems(cfg) if not a.images else [x.strip() for x in a.images.split(",")]
    split = {x["stem"]: x["split"] for x in json.loads(K.repo_path(cfg["paths"]["split_assignment"]).read_text())["images"]}
    for s in stems:
        p = ann / f"{s}.json"
        if p.exists():
            continue
        img = IO.load_image(cfg, s)
        obj = dict(schema_version=cfg["schema_version"], image=s, set=K.image_set(cfg, s), split=split[s],
                   seen_in_training=cfg["seen_in_training_default"], width=img["W"], height=img["H"],
                   image_sha256=K.sha256(img["path"]), pairs=[], s_seed_log=[], legacy={}, deleted_pairs=[])
        errs = SC.validate_file(obj)
        if errs:
            raise SystemExit(f"{s}: {errs}")
        MG.atomic_write_json(p, obj)
        print(f"created {p}")


if __name__ == "__main__":
    main()
