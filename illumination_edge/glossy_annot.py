#!/usr/bin/env python3
"""Glossy dev subset (12 images; DEVELOPMENT data, not a test set): annotation session with the held-out annotator.

    illumination_edge/run.sh glossy_annot.py prepare            # root outputs/glossy_dev_annot/: manifest, ISD copies, tool
    illumination_edge/run.sh glossy_annot.py selftest           # headless Chrome self-tests + Python patch-stat parity
    illumination_edge/run.sh glossy_annot.py check  JSON        # QC (heldout.check rules) + glossy counts
    illumination_edge/run.sh glossy_annot.py export JSON [...]  # -> glossy_dev/annotation/pairs.csv (with the glossy column)

Tool: annotate_pairs_v5.py build --session glossy_dev_12 --glossy-tag --no-candidates --targets 15 15, images in the
owner's order. Own browser storage key "pair_annot_v1__glossy_dev_12"; files from another session (or with pairs on
other images) are refused. No detector output or overlay is in the tool (the bad-pixel overlay shows saturated /
near-black pixels only). Save the downloaded pairs_*.json files into illumination_edge/glossy_dev/annotation/.
Note: the frozen detector was run on these images earlier for the Study 2 calibration (numbers only, never shown).
"""

import argparse
import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

import common as C

HERE = Path(__file__).resolve().parent
ROOT = C.OUT / "glossy_dev_annot"
EXPORT = HERE / "glossy_dev" / "annotation"
GLOSSY = C.CODEBASE / "image_data" / "glossy"
ISD_SRC = C.OUT / "glossy_dev" / "isd"
SESSION = "glossy_dev_12"
STEMS = ["acharya_mrudula_072", "baskar_akilan_005", "adke_neel_037", "taiwei_cui_105", "baskar_akilan_030",
         "gade_surabhi_013", "acharya_mrudula_113", "taiwei_cui_100", "visaria_keval_025", "baskar_akilan_013",
         "taiwei_cui_097", "visaria_keval_036"]
CHROME = "/mnt/c/Program Files/Google/Chrome/Application/chrome.exe"
TOOL = ROOT / "annotate" / "annotate_glossy_dev.html"


def sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build_tool(out, stems):
    subprocess.run([sys.executable, str(HERE / "annotate_pairs_v5.py"), "build", "--images", str(GLOSSY), "--out", str(out),
                    "--no-candidates", "--targets", "15", "15", "--session", SESSION, "--glossy-tag", "--stems", *stems], check=True)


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
        imgs.append(dict(stem=s, path=str(p), sha256=sha(p), shape=list(img.shape[:2]), isd_sha256=sha(ROOT / "isd" / f"{s}_isd.tiff")))
    build_tool(TOOL, STEMS)
    M = dict(purpose="glossy dev subset, 12 images (development data, not a test set)", image_dir=str(GLOSSY), draw_order=STEMS,
             n_target=None, images=imgs, session=SESSION, storage_key="pair_annot_v1__" + SESSION, tool=str(TOOL),
             annotate_pairs_v5_sha256=sha(HERE / "annotate_pairs_v5.py"), export_dir=str(EXPORT),
             isd=dict(kind="copied", from_dir=str(ISD_SRC), note="resize-512 ViT maps made for the Study 2 calibration"),
             note="no detector output is in the tool; the frozen detector was run on these images for the Study 2 calibration (numbers only)")
    (ROOT / "manifest.json").write_text(json.dumps(M, indent=1) + "\n")
    (EXPORT / "README.md").write_text(
        "# Glossy dev subset: annotation exports\n\nSave the tool's downloaded `pairs_*.json` files here. "
        "`glossy_annot.py check <json>` runs QC; `glossy_annot.py export <json>` writes `pairs.csv`. Development data (not a test set). "
        "Guide: `GLOSSY_ANNOTATION.md` (addendum to guide v3).\n")
    print(f"prepared {ROOT}: {len(imgs)} images; tool {TOOL}; exports to {EXPORT}")


def chrome(url, extra):
    return subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-first-run",
                           "--user-data-dir=C:\\Temp\\glossy_annot_chrome_test", *extra, url], capture_output=True, text=True, timeout=900)


def winurl(p):
    win = subprocess.run(["wslpath", "-w", str(p)], capture_output=True, text=True).stdout.strip()
    return "file:///" + win.replace("\\", "/").replace(" ", "%20")


def run_selftest(tool):
    dom = chrome(winurl(tool) + "#selftest", ["--window-size=1600,1000", "--virtual-time-budget=120000", "--dump-dom"]).stdout
    m = re.search(r'<pre id="selftest"[^>]*>(.*?)</pre>', dom, re.S)
    return html.unescape(m.group(1)) if m else "no self-test output"


def parity(txt):
    """The tool's STATS line (JS patch medians / valid / bad counts) against Python on the same pixels."""
    import annotate_pairs_v5 as AP
    m = re.search(r"^STATS (.*)$", txt, re.M)
    if not m:
        return ["FAIL no STATS line"]
    out = []
    cache = {}
    for st in json.loads(m.group(1)):
        s = st["stem"]
        if s not in cache:
            img = C.load_rgb(GLOSSY / f"{s}.tif")
            sat, dark = AP.bad_masks(img, C.estimate_noise_robust(img))
            cache[s] = (C.log_rgb(img), C.valid_mask(img), sat | dark)
        p, valid, bad = cache[s]
        med, nv, nb = AP.patch_stats(p, valid, bad, st["r"], st["c"], st["h"])
        okm = st["med"] is not None and np.allclose(np.array(st["med"], float), med, atol=2e-3)
        out.append(("ok   " if okm and nv == st["nValid"] and nb == st["nBad"] else "FAIL ") +
                   f"parity {s} r{st['r']} c{st['c']} h{st['h']}: JS valid {st['nValid']} bad {st['nBad']} / Python {nv} {nb}")
    return out


def sidecar_check(tool):
    """Every image: the tool's embedded H, W equal the TIFF's, and the pixel-data sidecar decodes (as the tool does:
    hi/lo byte planes, cumulative sum of horizontal differences mod 2^16, row-major H x W x 3) to the TIFF exactly."""
    import base64
    import zlib
    txt = tool.read_text(encoding="utf-8")
    data = json.loads(txt.split("const DATA = ", 1)[1].split(";</script>", 1)[0])
    out = []
    for d in data["images"]:
        img = C.load_rgb(GLOSSY / f"{d['stem']}.tif")
        js = (tool.with_name(tool.stem + "_data") / f"{d['stem']}.js").read_text()
        blob = zlib.decompress(base64.b64decode(js.split('= "', 1)[1].rsplit('"', 1)[0]))
        n = img.size
        hi = np.frombuffer(blob[:n], np.uint8).astype(np.int64)
        lo = np.frombuffer(blob[n:], np.uint8).astype(np.int64)
        dif = ((hi << 8) | lo).reshape(d["H"], d["W"], 3)
        dec = (np.cumsum(dif, axis=1) & 0xFFFF).astype(np.uint16)
        ok = (d["H"], d["W"]) == img.shape[:2] and np.array_equal(dec, img)
        out.append(("ok   " if ok else "FAIL ") + f"sidecar {d['stem']} {d['W']}x{d['H']}: decodes to the TIFF exactly")
    return out


def cmd_selftest(a):
    res = {}
    res["session tool (owner order: 768x1023 first)"] = run_selftest(TOOL)
    # same build, portrait 768x1365 and 768x1020 images first (the self-test drives images 0 and 1)
    scratch = C.OUT / "glossy_dev_annot_selftest" / "annotate_portrait.html"
    order = ["visaria_keval_025", "gade_surabhi_013"] + [s for s in STEMS if s not in ("visaria_keval_025", "gade_surabhi_013")]
    build_tool(scratch, order)
    res["portrait 768x1365 / 768x1020 first"] = run_selftest(scratch)
    shot = scratch.with_name("screenshot_portrait.png")
    chrome(winurl(scratch), ["--window-size=1600,1000", "--virtual-time-budget=20000",
                             f"--screenshot={subprocess.run(['wslpath', '-w', str(shot)], capture_output=True, text=True).stdout.strip()}"])
    side = sidecar_check(TOOL)
    L, allok = ["## pixel-data sidecar (all 12 images, incl. 768x1365 / 768x1020 / 1023x768)", "", "```", *side, "```", ""], all(x.startswith("ok") for x in side)
    for k, txt in res.items():
        par = parity(txt)
        ok = txt.startswith("SELFTEST PASS") and all(x.startswith("ok") for x in par)
        allok &= ok
        L += [f"## {k}: {'PASS' if ok else 'FAIL'}", "", "```", "\n".join(l for l in txt.splitlines() if not l.startswith("STATS")), *par, "```", ""]
    (ROOT / "selftest.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print("screenshot:", shot)
    if not allok:
        raise SystemExit(1)


def cmd_check(a):
    import heldout as HO
    rep = HO.check(a.json, ROOT)
    d = json.loads(Path(a.json).read_text())
    if d.get("session") != SESSION:
        print(f"HARD: file session {d.get('session')!r} is not {SESSION!r}")
    from collections import Counter
    g = Counter((q["image"], q["type"]) for q in d["pairs"] if q.get("glossy"))
    print("glossy-tagged pairs per image (targets where available: >= 8 G i pairs, >= 5 G m pairs):")
    for s in STEMS:
        short = [f"G i {g[(s, 'i')]} < 8" for _ in [0] if g[(s, 'i')] < 8] + [f"G m {g[(s, 'm')]} < 5" for _ in [0] if g[(s, 'm')] < 5]
        print(f"  {s}: G i {g[(s, 'i')]}, G m {g[(s, 'm')]}, G b {g[(s, 'b')]}" + (f"  (below target: {'; '.join(short)})" if short else ""))
    print("sky rule: needs geom_v1_1 sky masks for these images (none computed yet); applied at scoring once they exist.")
    return rep


def cmd_export(a):
    subprocess.run([sys.executable, str(HERE / "annotate_pairs_v5.py"), "export", *map(str, a.json), "--images", str(GLOSSY),
                    "--isd-dir", str(ROOT / "isd"), "--out", str(EXPORT / "pairs.csv"), "--glossy-tag"], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    sub.add_parser("selftest")
    c = sub.add_parser("check")
    c.add_argument("json", type=Path)
    e = sub.add_parser("export")
    e.add_argument("json", nargs="+", type=Path)
    a = ap.parse_args()
    {"prepare": cmd_prepare, "selftest": cmd_selftest, "check": cmd_check, "export": cmd_export}[a.cmd](a)


if __name__ == "__main__":
    main()
