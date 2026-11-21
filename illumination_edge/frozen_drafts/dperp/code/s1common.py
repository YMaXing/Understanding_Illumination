"""Study 1 material upgrade (study1_material_upgrade_prompt.md): shared paths, inputs and the frozen-file check.

Everything here is read-only with respect to the frozen detector: frozen modules are imported, never edited.
Scripts in study1/ run through the wrapper like every other illumination_edge script:
    illumination_edge/run.sh study1/<script>.py ...
"""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
IE = HERE.parent                                          # illumination_edge/
if str(IE) not in sys.path:
    sys.path.insert(0, str(IE))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import common as C  # noqa: E402

OUT = C.OUT / "study1"
RAW_DIR = C.OUT / "det" / "step_raw"                     # frozen raw step detections (the runner's --raw-dir)
DEFAULT_DET = C.OUT / "failure_review" / "dev_default" / "det"   # frozen runner output behind records.json
RECORDS = C.OUT / "failure_review" / "dev_default" / "dev_default_data" / "records.json"
DEV_STEMS = ["taiwei_cui_070", "taiwei_cui_075", "taiwei_cui_076", "taiwei_cui_079", "taiwei_cui_080", "taiwei_cui_082",
             "taiwei_cui_083", "taiwei_cui_084", "taiwei_cui_088", "taiwei_cui_090"]
SOFT = dict(r0=2.0, sigma=1.0, w_min=0.05)                # frozen h29_h35sb soft map
REMOVE_PX = 2.0


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_frozen():
    """Refuse to run if any frozen file of the default changed (glossy_h35sb.check_frozen, imported unchanged)."""
    import glossy_h35sb as GS
    GS.check_frozen()
    return {v: sha(C.ROOT / "frozen" / v / "MANIFEST.json") for v in GS.NAMES}


def load_inputs(stem):
    """Exactly what glossy_h35sb._run_one reads: img (uint16 RGB), raw ISD map as stored, raw step illum, geom w."""
    img = C.load_rgb(C.IMAGE_DIR / f"{stem}.tif")
    isd = cv2.imread(str(C.ISD_DIR / f"{stem}_isd.tiff"), cv2.IMREAD_UNCHANGED)
    raw = np.load(RAW_DIR / f"{stem}.npz")["illum"].astype(bool)
    gw = np.load(C.GEOM_DIR / f"{stem}.npz")["w"].astype(np.float32)
    return img, isd, raw, gw


def records():
    return json.loads(RECORDS.read_text())


def assert_dev(stems):
    bad = [s for s in stems if s not in DEV_STEMS]
    if bad:
        raise SystemExit(f"not a dev image (held-out images are off limits until the owner says so): {bad}")
