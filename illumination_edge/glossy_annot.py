#!/usr/bin/env python3
"""Glossy dev subset (12 images; DEVELOPMENT data, not a test set): annotation session with the held-out annotator.

    illumination_edge/run.sh glossy_annot.py prepare            # root outputs/glossy_dev_annot/: manifest, ISD copies, tool
    illumination_edge/run.sh glossy_annot.py selftest           # headless Chrome self-tests + Python patch-stat parity
    illumination_edge/run.sh glossy_annot.py check  JSON        # QC (heldout.check rules) + glossy counts
    illumination_edge/run.sh glossy_annot.py export JSON [...]  # -> glossy_dev/annotation/pairs.csv (with the glossy column)
    illumination_edge/run.sh glossy_annot.py hardlist JSON      # -> glossy_dev/annotation/qc/: hard-violation CSV + half-size-1 band check
    illumination_edge/run.sh glossy_annot.py freeze JSON        # once: glossy_dev/frozen/ (read-only JSON + CSV, SHA-256 in frozen.json)

Tool: annotate_pairs_v5.py build --session glossy_dev_12 --glossy-tag --no-candidates --targets 15 15, images in the
owner's order. Own browser storage key "pair_annot_v1__glossy_dev_12"; files from another session (or with pairs on
other images) are refused. No detector output or overlay is in the tool (the bad-pixel overlay shows saturated /
near-black pixels only). Save the downloaded pairs_*.json files into illumination_edge/glossy_dev/annotation/.
Note: the frozen detector was run on these images earlier for the Study 2 calibration (numbers only, never shown).
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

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
CHROME = PP.tool_or_none("chrome") or ""  # paths.local.json: chrome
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
                           f"--user-data-dir={PP.tool('win_temp')}\\glossy_annot_chrome_test", *extra, url], capture_output=True, text=True, timeout=900)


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


def band_fit(L, q, which, half_new=2):
    """Item 3 (owner, 2026-11-14): would a half-size-`half_new` patch centred at the same point stay inside its band?
    Profile: log luminance (mean of log RGB) along the A-B line through the patch centre, 0.25 px steps, extended
    20 px beyond the patch away from the other patch. Band = the contiguous run around the centre on the patch's side
    of the midpoint level (L_A + L_B) / 2, with L_A / L_B the 3 x 3 medians at the centres. Fits if both band edges are
    >= half_new + 0.5 px from the centre. Returns (fits, distance towards the other patch, distance away)."""
    a = np.array([float(q["a_row"]), float(q["a_col"])])
    b = np.array([float(q["b_row"]), float(q["b_col"])])
    c, o = (a, b) if which == "A" else (b, a)
    u = (o - c) / max(np.linalg.norm(o - c), 1e-9)
    Lseg = float(np.linalg.norm(o - c))
    med = lambda p: float(np.median(L[max(int(p[0]) - 1, 0):int(p[0]) + 2, max(int(p[1]) - 1, 0):int(p[1]) + 2]))
    lc, lo_ = med(c), med(o)
    mid = (lc + lo_) / 2
    ts = np.arange(-20, Lseg + 1e-9, 0.25)
    from scipy import ndimage as ndi
    prof = ndi.map_coordinates(L, [c[0] + ts * u[0], c[1] + ts * u[1]], order=1, mode="nearest")
    inside = prof < mid if lc < lo_ else prof > mid
    j0 = int(np.argmin(np.abs(ts)))
    if not inside[j0]:
        return False, 0.0, 0.0
    k = j0
    while k + 1 < len(ts) and inside[k + 1]:
        k += 1
    m_ = j0
    while m_ - 1 >= 0 and inside[m_ - 1]:
        m_ -= 1
    d_to, d_away = float(ts[k] - 0) + 0.25, float(0 - ts[m_]) + 0.25
    if m_ == 0:
        d_away = float("inf")                                   # band continues past the profile's 20 px extension
    need = half_new + 0.5
    return bool(d_to >= need and d_away >= need), d_to, d_away


def cmd_hardlist(a):
    """Items 2-3 (owner, 2026-11-14): hard-violation CSV sorted by image, and the half-size-1 band check."""
    import csv
    import heldout as HO
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        rep = HO.check(a.json, ROOT)
    d = json.loads(Path(a.json).read_text())
    P = {str(q["t"]): q for q in d["pairs"]}
    stats = {}
    ex = ROOT / "_check_export.csv"
    if ex.exists():
        stats = {r["t"]: r for r in csv.DictReader(open(ex))}
    out_dir = EXPORT / "qc"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = Path(a.json).stem.replace("pairs_", "")
    rows = []
    rx = re.compile(r"^(\S+) t=(\d+) \(([ibm])\): (.*)$")
    for h in rep["hard"]:
        m = rx.match(h)
        if not m:
            rows.append(dict(image="", t="", type="", violation=h, patch="", details=""))
            continue
        img, t, ty, msg = m.groups()
        q = P.get(t, {})
        ha, hb = q.get("half_a", q.get("half")), q.get("half_b", q.get("half"))
        if msg.startswith("half-size"):
            viol, patch = "half-size < 2", "+".join(x for x, h_ in (("A", ha), ("B", hb)) if h_ is not None and int(h_) < 2)
        elif "leaves the image" in msg:
            viol, patch = "patch leaves the image", msg.split("patch ")[1].split(" ")[0]
        elif msg.startswith("bad pixels"):
            nA, nB = re.findall(r"A (\d+), B (\d+)", msg)[0]
            viol, patch = "bad pixels in a patch", "+".join(x for x, n_ in (("A", nA), ("B", nB)) if int(n_))
        else:
            viol, patch = msg, ""
        det = f"{msg}; A ({q.get('a_row')}, {q.get('a_col')}) half {ha}; B ({q.get('b_row')}, {q.get('b_col')}) half {hb}"
        rows.append(dict(image=img, t=t, type=ty, violation=viol, patch=patch, details=det))
    rows.sort(key=lambda r: (r["image"], r["violation"], r["t"]))
    f1 = out_dir / f"hard_violations_{stamp}.csv"
    with open(f1, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "t", "type", "violation", "patch", "details"])
        w.writeheader()
        w.writerows(rows)
    # half-size-1 check
    cache, out = {}, []
    for r in rows:
        if r["violation"] != "half-size < 2":
            continue
        q = P[r["t"]]
        if r["image"] not in cache:
            cache[r["image"]] = C.log_rgb(C.load_rgb(GLOSSY / f"{r['image']}.tif")).astype(np.float64).mean(-1)
        L = cache[r["image"]]
        la = float(np.median(L[int(q["a_row"]) - 1:int(q["a_row"]) + 2, int(q["a_col"]) - 1:int(q["a_col"]) + 2]))
        lb = float(np.median(L[int(q["b_row"]) - 1:int(q["b_row"]) + 2, int(q["b_col"]) - 1:int(q["b_col"]) + 2]))
        dk = "A" if la < lb else "B"
        res = {w_: band_fit(L, q, w_) for w_ in ("A", "B")}
        fd, br = res[dk], res["B" if dk == "A" else "A"]
        rec = "enlarge to 2" if fd[0] and br[0] else ("enlarge the brighter patch only, delete or move the darker" if br[0] and not fd[0]
              else "delete or move (darker band too narrow)" if not fd[0] else "enlarge the darker patch; check the brighter one")
        out.append(dict(image=r["image"], t=r["t"], type=r["type"], darker=dk, dark_fits_half2=fd[0], dark_band_to_edge_px=round(fd[1], 2),
                        dark_band_away_px=round(fd[2], 2) if np.isfinite(fd[2]) else "> 20", bright_fits_half2=br[0],
                        step_log=round(abs(la - lb), 3), suggestion=rec))
    f2 = out_dir / f"half1_check_{stamp}.csv"
    if out:
        with open(f2, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
    from collections import Counter
    print(f"{f1}: {len(rows)} hard violations")
    print(Counter((r["image"], r["violation"]) for r in rows))
    print(f"{f2}: {len(out)} half-size-1 pairs")
    print("darker patch fits half 2:", Counter((o["image"], o["type"], o["dark_fits_half2"]) for o in out))
    print("suggestions:", Counter(o["suggestion"] for o in out))


FROZEN = HERE / "glossy_dev" / "frozen"


def cmd_freeze(a):
    """Freeze the glossy dev labels once (GLOSSY_ANNOTATION.md §6): hard check (0 hard violations, session must be
    glossy_dev_12), copy the JSON to glossy_dev/frozen/ (read-only), export the CSV with the glossy column, and record
    SHA-256 of the JSON, the CSV, the strata files and the thinning list in glossy_dev/frozen/frozen.json. Later label
    changes only through an owner-verdict overlay. Note: unlike the held-out set this is not a blind freeze; the frozen
    detector ran on these images for the Study 2 calibration (numbers only, never shown)."""
    import datetime as dt
    import os
    import contextlib
    import io
    import heldout as HO
    if (FROZEN / "frozen.json").exists():
        raise SystemExit(f"{FROZEN / 'frozen.json'} exists: the glossy dev labels are frozen. Never edit them.")
    src = Path(a.json).resolve()
    d = json.loads(src.read_text())
    if d.get("session") != SESSION:
        raise SystemExit(f"session {d.get('session')!r} is not {SESSION!r}")
    with contextlib.redirect_stdout(io.StringIO()):
        rep = HO.check(src, ROOT)
    if rep["hard"]:
        raise SystemExit(f"{len(rep['hard'])} hard violations: fix them first")
    FROZEN.mkdir(parents=True, exist_ok=True)
    js = FROZEN / src.name
    shutil.copyfile(src, js)
    csv_path = FROZEN / "glossy_dev_pairs.csv"
    subprocess.run([sys.executable, str(HERE / "annotate_pairs_v5.py"), "export", str(js), "--images", str(GLOSSY),
                    "--isd-dir", str(ROOT / "isd"), "--out", str(csv_path), "--glossy-tag"], check=True)
    strata = {p.name: sha(p) for p in sorted((HERE / "glossy_dev" / "strata").glob("*.json"))}
    F = dict(frozen_at=dt.datetime.now().isoformat(timespec="seconds"), session=SESSION, input_json=str(src), json=str(js.relative_to(HERE)),
             json_sha256=sha(js), csv=str(csv_path.relative_to(HERE)), csv_sha256=sha(csv_path), n_pairs=len(d["pairs"]),
             n_deleted=len(d.get("deleted", [])), check=dict(hard=rep["hard"], n_soft=len(rep["soft"])), strata_sha256=strata,
             annotate_pairs_v5_sha256=sha(HERE / "annotate_pairs_v5.py"), manifest_sha256=sha(ROOT / "manifest.json"),
             blind=False, note="development data; the frozen detector ran on these images for the Study 2 calibration (numbers only)")
    for p in (js, csv_path):
        os.chmod(p, 0o444)
    (FROZEN / "frozen.json").write_text(json.dumps(F, indent=1) + "\n")
    os.chmod(FROZEN / "frozen.json", 0o444)
    print(json.dumps({k: F[k] for k in ("json", "json_sha256", "csv", "csv_sha256", "n_pairs")}, indent=1))


def cmd_export(a):
    subprocess.run([sys.executable, str(HERE / "annotate_pairs_v5.py"), "export", *map(str, a.json), "--images", str(GLOSSY),
                    "--isd-dir", str(ROOT / "isd"), "--out", str(EXPORT / "pairs.csv"), "--glossy-tag"], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    fz = sub.add_parser("freeze")
    fz.add_argument("json", type=Path)
    h = sub.add_parser("hardlist")
    h.add_argument("json", type=Path)
    sub.add_parser("selftest")
    c = sub.add_parser("check")
    c.add_argument("json", type=Path)
    e = sub.add_parser("export")
    e.add_argument("json", nargs="+", type=Path)
    a = ap.parse_args()
    {"prepare": cmd_prepare, "selftest": cmd_selftest, "check": cmd_check, "export": cmd_export, "hardlist": cmd_hardlist, "freeze": cmd_freeze}[a.cmd](a)


if __name__ == "__main__":
    main()
