#!/usr/bin/env python3
"""Glossy confirmation set (owner, 2026-11-15; GLOSSY_PROTOCOL.md, draft): blind annotation session for the 9 independent
category-A images. The 5 category-B metal images need no annotation (misfire check from crops only).

    illumination_edge/run.sh glossy_confirm_annot.py prepare           # root outputs/glossy_confirm_annot/: manifest, ISD copies, tool
    illumination_edge/run.sh glossy_confirm_annot.py selftest          # headless Chrome self-tests + Python patch-stat parity + sidecar check
    illumination_edge/run.sh glossy_confirm_annot.py check  JSON       # QC (heldout.check rules) + session + G / L counts
    illumination_edge/run.sh glossy_confirm_annot.py export JSON [...] # -> glossy_confirm/annotation/pairs.csv (glossy + lightness columns)
    illumination_edge/run.sh glossy_confirm_annot.py freeze JSON       # once: glossy_confirm/frozen/ (read-only JSON + CSV, SHA-256)

Tool: annotate_pairs_v5.py build --session glossy_confirm_9 --glossy-tag --lightness-tag --no-candidates --targets 15 15,
images in the owner's listed order. Own browser storage key "pair_annot_v1__glossy_confirm_9"; files from another
session, or with pairs on other images, are refused. Same tool and addendum as the glossy dev subset
(GLOSSY_ANNOTATION.md; guide spacing, about 1 pair per 50 px along an edge), plus the L tag. No detector output or
overlay is in the tool (the bad-pixel overlay shows saturated / near-black pixels only).
Exposure note: the frozen step - material detector was run on these images for the Study 2 gloss-gate calibration
(numbers only, never shown; walkthrough/study2/gate.md), and the image-only gloss score was computed on them
(gloss_prevalence.md). No H35 / H35-SB output and no annotation exists for them. `freeze` refuses if a detector output
folder exists under the session root.
Save the downloaded pairs_*.json files into illumination_edge/glossy_confirm/annotation/.
"""

import argparse
import contextlib
import datetime as dt
import io
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import common as C
import glossy_annot as GA

HERE = Path(__file__).resolve().parent
ROOT = C.OUT / "glossy_confirm_annot"
EXPORT = HERE / "glossy_confirm" / "annotation"
FROZEN = HERE / "glossy_confirm" / "frozen"
GLOSSY = GA.GLOSSY
ISD_SRC = GA.ISD_SRC
SESSION = "glossy_confirm_9"
STEMS = ["acharya_mrudula_048", "acharya_mrudula_076", "adke_neel_006", "adke_neel_007", "amir_adnan_044", "taiwei_cui_089",
         "visaria_keval_042", "visaria_keval_069", "visaria_keval_094"]
B_METAL = ["acharya_mrudula_111", "baskar_akilan_045", "baskar_akilan_057", "taiwei_cui_104", "visaria_keval_016"]
TOOL = ROOT / "annotate" / "annotate_glossy_confirm.html"
L_TARGET = 10


def build_tool(out, stems):
    subprocess.run([sys.executable, str(HERE / "annotate_pairs_v5.py"), "build", "--images", str(GLOSSY), "--out", str(out), "--no-candidates",
                    "--targets", "15", "15", "--session", SESSION, "--glossy-tag", "--lightness-tag", "--stems", *stems], check=True)


def cmd_prepare(a):
    (ROOT / "isd").mkdir(parents=True, exist_ok=True)
    EXPORT.mkdir(parents=True, exist_ok=True)
    imgs = []
    for s in STEMS:
        p = GLOSSY / f"{s}.tif"
        img = C.load_rgb(p)
        if img.ndim != 3 or img.dtype != np.uint16:
            raise SystemExit(f"{p}: not a 3-channel uint16 TIFF")
        shutil.copyfile(ISD_SRC / f"{s}_isd.tiff", ROOT / "isd" / f"{s}_isd.tiff")
        m = cv2.imread(str(ROOT / "isd" / f"{s}_isd.tiff"), cv2.IMREAD_UNCHANGED)
        if m is None or m.shape[:2] != img.shape[:2]:
            raise SystemExit(f"{s}: ISD map missing or wrong size")
        imgs.append(dict(stem=s, path=str(p), sha256=GA.sha(p), shape=list(img.shape[:2]), isd_sha256=GA.sha(ROOT / "isd" / f"{s}_isd.tiff")))
    build_tool(TOOL, STEMS)
    M = dict(purpose="glossy confirmation set: the 9 independent category-A images (blind; GLOSSY_PROTOCOL.md, draft)", image_dir=str(GLOSSY),
             draw_order=STEMS, n_target=None, images=imgs, b_metal_images_no_annotation=B_METAL, session=SESSION,
             storage_key="pair_annot_v1__" + SESSION, tool=str(TOOL), annotate_pairs_v5_sha256=GA.sha(HERE / "annotate_pairs_v5.py"),
             export_dir=str(EXPORT), isd=dict(kind="copied", from_dir=str(ISD_SRC), note="resize-512 ViT maps made for the Study 2 calibration"),
             note="no detector output is in the tool; the frozen step - material detector ran on these images for the Study 2 gate calibration "
                  "(numbers only, never shown); no H35 / H35-SB output exists for them")
    (ROOT / "manifest.json").write_text(json.dumps(M, indent=1) + "\n")
    (EXPORT / "README.md").write_text(
        "# Glossy confirmation set: annotation exports\n\nSave the tool's downloaded `pairs_*.json` files here (session `glossy_confirm_9`). "
        "`glossy_confirm_annot.py check <json>` runs QC; `glossy_confirm_annot.py export <json>` writes `pairs.csv`. "
        "Guide: `GLOSSY_ANNOTATION.md` (addendum to guide v3; §7: the confirmation set and the L tag).\n")
    print(f"prepared {ROOT}: {len(imgs)} images; tool {TOOL}; exports to {EXPORT}")


def cmd_selftest(a):
    txt = GA.run_selftest(TOOL)
    par = GA.parity(txt)
    side = GA.sidecar_check(TOOL)
    ok = txt.startswith("SELFTEST PASS") and all(x.startswith("ok") for x in par + side)
    L = [f"# Glossy confirmation tool self-test: {'PASS' if ok else 'FAIL'}", "", "```", "\n".join(l for l in txt.splitlines() if not l.startswith("STATS")),
         *par, *side, "```", ""]
    (ROOT / "selftest.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    if not ok:
        raise SystemExit(1)


def cmd_check(a):
    import heldout as HO
    rep = HO.check(a.json, ROOT)
    d = json.loads(Path(a.json).read_text())
    if d.get("session") != SESSION:
        print(f"HARD: file session {d.get('session')!r} is not {SESSION!r}")
    g = Counter((q["image"], q["type"]) for q in d["pairs"] if q.get("glossy"))
    lt = Counter(q["image"] for q in d["pairs"] if q.get("lightness") and q.get("type") == "m")
    bad_l = [q for q in d["pairs"] if q.get("lightness") and (q.get("type") != "m" or not q.get("glossy"))]
    print("glossy-tagged pairs per image (targets where available: >= 8 G i pairs, >= 5 G m pairs); L = lightness-only m pairs:")
    for s in STEMS:
        short = [f"G i {g[(s, 'i')]} < 8" for _ in [0] if g[(s, 'i')] < 8] + [f"G m {g[(s, 'm')]} < 5" for _ in [0] if g[(s, 'm')] < 5]
        print(f"  {s}: G i {g[(s, 'i')]}, G m {g[(s, 'm')]}, G b {g[(s, 'b')]}, L {lt[s]}" + (f"  (below target: {'; '.join(short)})" if short else ""))
    nl = sum(1 for q in d["pairs"] if q.get("lightness") and q.get("type") == "m" and q.get("glossy"))
    print(f"L m pairs tagged G (count toward the L check): {nl} (target >= {L_TARGET} in the set, counted after the 30 px thinning at scoring)")
    if bad_l:
        print(f"SOFT: {len(bad_l)} L-tagged pairs that are not G m pairs (not counted): " + ", ".join(f"{q['image']} t={q['t']} {q['type']}" for q in bad_l[:10]))
    return rep


def cmd_export(a):
    subprocess.run([sys.executable, str(HERE / "annotate_pairs_v5.py"), "export", *map(str, a.json), "--images", str(GLOSSY),
                    "--isd-dir", str(ROOT / "isd"), "--out", str(EXPORT / "pairs.csv"), "--glossy-tag", "--lightness-tag"], check=True)


def cmd_freeze(a):
    """Freeze the confirmation labels and strata once, blind: no detector output under the session root, 0 hard
    violations, session glossy_confirm_9, strata decided on this same labels file; read-only JSON + CSV (glossy and
    lightness columns) + strata snapshot (glossy_confirm/frozen/strata/), SHA-256 of each in frozen.json."""
    import heldout as HO
    if (FROZEN / "frozen.json").exists():
        raise SystemExit(f"{FROZEN / 'frozen.json'} exists: the confirmation labels are frozen. Never edit them.")
    if (ROOT / "det").exists():
        raise SystemExit(f"{ROOT / 'det'} exists: a detector has run on these images, so labels can no longer be frozen blind")
    src = Path(a.json).resolve()
    d = json.loads(src.read_text())
    if d.get("session") != SESSION:
        raise SystemExit(f"session {d.get('session')!r} is not {SESSION!r}")
    with contextlib.redirect_stdout(io.StringIO()):
        rep = HO.check(src, ROOT)
    if rep["hard"]:
        raise SystemExit(f"{len(rep['hard'])} hard violations: fix them first")
    SD = HERE / "glossy_confirm" / "strata"
    SF = ["glass_side.json", "glass_over_backing.json", "bare_metal.json", "thinning_kept.json", "counts.md"]
    for f in SF[:4]:
        if json.loads((SD / f).read_text())["source"] != src.name:
            raise SystemExit(f"strata file {f} was made from another labels file")
    if (SD / "pending.json").exists():
        raise SystemExit("pending strata decisions remain")
    FROZEN.mkdir(parents=True, exist_ok=True)
    (FROZEN / "strata").mkdir(exist_ok=True)
    for f in SF:
        shutil.copyfile(SD / f, FROZEN / "strata" / f)
    js = FROZEN / src.name
    shutil.copyfile(src, js)
    csv_path = FROZEN / "glossy_confirm_pairs.csv"
    subprocess.run([sys.executable, str(HERE / "annotate_pairs_v5.py"), "export", str(js), "--images", str(GLOSSY), "--isd-dir", str(ROOT / "isd"),
                    "--out", str(csv_path), "--glossy-tag", "--lightness-tag"], check=True)
    F = dict(frozen_at=dt.datetime.now().isoformat(timespec="seconds"), session=SESSION, input_json=str(src), json=str(js.relative_to(HERE)),
             json_sha256=GA.sha(js), csv=str(csv_path.relative_to(HERE)), csv_sha256=GA.sha(csv_path), n_pairs=len(d["pairs"]),
             n_deleted=len(d.get("deleted", [])), check=dict(hard=rep["hard"], n_soft=len(rep["soft"])),
             annotate_pairs_v5_sha256=GA.sha(HERE / "annotate_pairs_v5.py"), manifest_sha256=GA.sha(ROOT / "manifest.json"), blind=True,
             strata_sha256={f: GA.sha(FROZEN / "strata" / f) for f in SF},
             strata_sizes={f[:-5]: len(json.loads((FROZEN / "strata" / f).read_text())["pairs"]) for f in SF[:3]},
             note="blind to detections (none shown); the frozen step - material detector ran earlier for the Study 2 gate calibration (numbers only)")
    for p in [js, csv_path] + [FROZEN / "strata" / f for f in SF]:
        os.chmod(p, 0o444)
    (FROZEN / "frozen.json").write_text(json.dumps(F, indent=1) + "\n")
    os.chmod(FROZEN / "frozen.json", 0o444)
    print(json.dumps({k: F[k] for k in ("json", "json_sha256", "csv", "csv_sha256", "n_pairs")}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    sub.add_parser("selftest")
    for n in ("check", "freeze"):
        sub.add_parser(n).add_argument("json", type=Path)
    sub.add_parser("export").add_argument("json", nargs="+", type=Path)
    a = ap.parse_args()
    {"prepare": cmd_prepare, "selftest": cmd_selftest, "check": cmd_check, "export": cmd_export, "freeze": cmd_freeze}[a.cmd](a)


if __name__ == "__main__":
    main()
