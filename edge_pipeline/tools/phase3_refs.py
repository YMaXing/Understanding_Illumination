#!/usr/bin/env python3
"""Phase 3 references for the w gate (DECISIONS.md 2026-11-27, Phase 2 review rulings).

    edge_pipeline/run.sh tools/phase3_refs.py [--workers 6] [--skip-run]

  dev, the 15   existing illumination_edge/outputs/export_verify_default/{dev,heldout}/export/default/ (export_weights.py
                verify-default, 2026-11-15). Not regenerated. Recorded: exporter SHA-256 at the time vs now, detector
                manifests then vs now, stems and input folders vs edge_pipeline's set_config.
  the 17        glossy (12) + glossy_confirm train/val (5): illumination_edge/run.sh export_weights.py run --arms default,
                stems through the split guard, out illumination_edge/outputs/export_weights_glossy17/<set>/.
Writes edge_pipeline/outputs/phase3/refs.json.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

OUT = SRC.OUT / "phase3"
EXISTING = SRC.IE_OUT / "export_verify_default"
GLOSSY17 = SRC.IE_OUT / "export_weights_glossy17"
MANIFESTS = ("candidate1", "c1_h35", "sm_h35sb", "h29_h35sb")


def current_manifests():
    return {v: file_sha256(SRC.IE / "frozen" / v / "MANIFEST.json") for v in MANIFESTS}


def existing(setname):
    """The dev / heldout reference: what produced it, compared with now."""
    SRC.ie_path()
    import validation as V
    meta = json.loads((EXISTING / setname / "export" / "meta.json").read_text())
    ours = SRC.set_config(setname)
    vc = V.config(setname)
    man_then = dict(meta["manifests"]) | dict(meta["h35sb_manifests"] or {})
    stems_ok, _ = SRC.admit_rows([{"image": s} for s in meta["stems"]])
    return dict(
        dir=str(EXISTING / setname / "export" / "default"), written=meta["at"], arms=meta["arms"],
        default_arm=meta["default_arm"], soft_width=meta["soft_width"]["default"],
        exporter_sha256_then=meta["exporter_sha256"], exporter_sha256_now=file_sha256(SRC.IE / "export_weights.py"),
        manifests_then=man_then, manifests_now=current_manifests(),
        manifests_equal=all(man_then.get(k) == v for k, v in current_manifests().items()),
        stems_equal_set_config=sorted(r["image"] for r in stems_ok) == sorted(ours["stems"]) and len(stems_ok) == len(meta["stems"]),
        inputs_equal_set_config={k: str(Path(vc[k])) == str(Path(ours[k])) for k in ("raw", "geom")}
        | dict(img=all(str(vc["img"][s]) == str(ours["img"][s]) for s in ours["stems"]),
               isd=all(str(vc["isd"][s]) == str(ours["isd"][s]) for s in ours["stems"])),
        files={s: file_sha256(EXISTING / setname / "export" / "default" / f"{s}.npz") for s in ours["stems"]})


def generate(setname, workers, skip):
    cfg = SRC.set_config(setname)                          # network-test stems already removed
    stems = cfg["stems"]
    for s in stems:
        SRC.assert_allowed(s)
    idir = {str(Path(cfg["img"][s]).parent) for s in stems}
    sdir = {str(Path(cfg["isd"][s]).parent) for s in stems}
    if len(idir) != 1 or len(sdir) != 1:
        raise SystemExit(f"{setname}: one image / ISD folder expected")
    out = GLOSSY17 / setname
    cmd = [str(SRC.IE / "run.sh"), "export_weights.py", "run", "--stems", *stems, "--img-dir", idir.pop(), "--isd-dir", sdir.pop(),
           "--raw-dir", str(cfg["raw"]), "--geom-dir", str(cfg["geom"]), "--out", str(out), "--arms", "default", "--workers", str(workers)]
    if not skip:
        subprocess.run(cmd, check=True)
    meta = json.loads((out / "meta.json").read_text())
    return dict(dir=str(out / "default"), written=meta["at"], stems=meta["stems"], arms=meta["arms"],
                default_arm=meta["default_arm"], soft_width=meta["soft_width"]["default"],
                exporter_sha256=meta["exporter_sha256"], manifests=dict(meta["manifests"]) | dict(meta["h35sb_manifests"] or {}),
                manifests_equal_now=all((dict(meta["manifests"]) | dict(meta["h35sb_manifests"] or {})).get(k) == v
                                        for k, v in current_manifests().items()),
                command=" ".join(cmd[1:4]) + " ...", files={s: file_sha256(out / "default" / f"{s}.npz") for s in stems},
                meta_sha256=file_sha256(out / "meta.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-run", action="store_true", help="only re-read existing outputs")
    a = ap.parse_args()
    R = dict(existing={s: existing(s) for s in ("dev", "heldout")},
             generated={s: generate(s, a.workers, a.skip_run) for s in SRC.GLOSSY_SETS})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "refs.json").write_text(json.dumps(R, indent=1, sort_keys=True))
    for k, v in R["existing"].items():
        print(k, "exporter then/now", v["exporter_sha256_then"][:12], v["exporter_sha256_now"][:12], "manifests equal", v["manifests_equal"],
              "stems", v["stems_equal_set_config"], "inputs", v["inputs_equal_set_config"])
    for k, v in R["generated"].items():
        print(k, len(v["stems"]), "exporter", v["exporter_sha256"][:12], "manifests equal", v["manifests_equal_now"])


if __name__ == "__main__":
    main()
