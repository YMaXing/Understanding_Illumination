"""d-perp study (Maxwell, weekly meeting 2026-11-20): shared sets, paths and blinding helpers.

Scripts in dperp/ run through the wrapper like every other illumination_edge script:
    illumination_edge/run.sh dperp/<script>.py ...
Frozen modules are imported, never edited. ../log_chromaticity and ../image_data are read-only.

Data: the 46 annotated images with their current frozen labels, through the same set configurations every earlier study
used (failure_review.set_config, via walkthrough.set_config):
    dev             dev v2 (10 images; v2 frozen snapshot, sky rule on)
    heldout         the 15 former held-out images (frozen snapshot; development data since 2026-11-18)
    glossy          glossy dev subset (12; glossy_dev/frozen)
    glossy_confirm  glossy confirmation set (9; glossy_confirm/frozen; already scored once, 2026-11-15)
Glossy = the 21 images of the two glossy sets. The teammate's new annotations (confirmation 15, ranks 26-40) are not read.

Blinding (owner's precision review in progress): printed output and reports carry aggregates only - no pair ids, per-pair
rows or per-item flips. Per-pair values go to outputs/dperp/pairs.csv only.
"""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
IE = HERE.parent                                          # illumination_edge/
if str(IE) not in sys.path:
    sys.path.insert(0, str(IE))

import common as C  # noqa: E402

OUT = C.OUT / "dperp"
DOC = IE / "walkthrough"
SETS = ("dev", "heldout", "glossy", "glossy_confirm")
GLOSSY_SETS = ("glossy", "glossy_confirm")
SOFT = dict(r0=2.0, sigma=1.0, w_min=0.05)                # frozen h29_h35sb soft map
SIGMA = 4.0                                               # the s(4) scale


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def set_config(name):
    import walkthrough as W
    return W.set_config(name)


def desc(name):
    """Per-pair descriptors (|s(4)| = w4, edge_pos, ...) as every earlier evaluation read them."""
    return json.loads((C.OUT / "walkthrough" / f"desc_{name}.json").read_text())["recs"]


def all_jobs():
    """[(set, stem)] for the 46 images, in set order."""
    return [(s, st) for s in SETS for st in set_config(s)["stems"]]


def check_frozen():
    import glossy_h35sb as GS
    GS.check_frozen()
