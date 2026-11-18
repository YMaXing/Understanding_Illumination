#!/usr/bin/env python3
"""Headless-browser self-test of the annotation tool (Windows Chrome from WSL, as illumination_edge/failure_review.py).

    metrics/run.sh annotate/selftest.py [--image taiwei_cui_080]

Copies one image's annotation file and annotators.json into metrics/runs/annotate_selftest/annotations/ (the real
files are never touched), serves that copy on a free port, opens /?selftest&image=STEM in headless Chrome (profile
under metrics/runs/), and reads the in-page results (app.js runSelftest: name-tag blocking, every pair type and its
prompts, undo, confidence / edits / history, overlay_seen, targeted-s rule, random-s seed log incl. nudge clamp and
rejection reason, tombstones, drag edits, filters, 409 / 400 responses, no request outside the tool's API). Then
checks on disk: the copy validates, backups exist, the real annotation file is unchanged. Writes selftest.txt and
screenshot.png next to the copy.
"""

import argparse
import hashlib
import html
import json
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
M = HERE.parent
sys.path.insert(0, str(M))
sys.path.insert(0, str(HERE))
from core import schema as SC  # noqa: E402
import server as SV  # noqa: E402

CHROME = "/mnt/c/Program Files/Google/Chrome/Application/chrome.exe"


def winpath(p):
    return subprocess.run(["wslpath", "-w", str(p)], capture_output=True, text=True).stdout.strip()


def chrome(url, profile, extra, timeout=300):
    return subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
                           f"--user-data-dir={winpath(profile)}", *extra, url], capture_output=True, text=True, timeout=timeout)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", default="taiwei_cui_080")
    a = ap.parse_args()
    out = M / "runs" / "annotate_selftest"
    ann = out / "annotations"
    if out.exists():
        shutil.rmtree(out)
    ann.mkdir(parents=True)
    real = M / "annotations" / f"{a.image}.json"
    real_sha = hashlib.sha256(real.read_bytes()).hexdigest()
    shutil.copy2(real, ann / real.name)
    shutil.copy2(M / "annotations" / "annotators.json", ann / "annotators.json")
    srv = SV.make_server(HERE / "cache" / "manifest.json", "127.0.0.1", 0, annotations=str(ann))
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    url = f"http://localhost:{port}/?selftest&image={a.image}"
    try:
        r = chrome(url, out / "chrome", ["--window-size=1600,1000", "--virtual-time-budget=120000", "--dump-dom"])
        m = re.search(r'<pre id="selftest"[^>]*>(.*?)</pre>', r.stdout, re.S)
        txt = html.unescape(m.group(1)).strip() if m else "no self-test output\n" + r.stderr[-2000:]
        chrome(f"http://localhost:{port}/?image={a.image}", out / "chrome",
               ["--window-size=1600,1000", "--virtual-time-budget=20000", f"--screenshot={winpath(out / 'screenshot.png')}"])
    finally:
        srv.shutdown()
    obj = json.loads((ann / real.name).read_text())
    disk = [f"{'ok  ' if not SC.validate_file(obj) else 'FAIL'} the self-test's file validates on disk",
            f"{'ok  ' if any((ann / '.backups' / a.image).glob('*.json')) else 'FAIL'} timestamped backups written "
            f"({len(list((ann / '.backups' / a.image).glob('*.json')))})",
            f"{'ok  ' if hashlib.sha256(real.read_bytes()).hexdigest() == real_sha else 'FAIL'} the real annotation file is unchanged"]
    full = txt + "\n" + "\n".join(disk)
    (out / "selftest.txt").write_text(full + "\n")
    print(full)
    passed = "SELFTEST PASS" in txt and all(l.startswith("ok") for l in disk)
    print("\nANNOTATE SELFTEST", "PASS" if passed else "FAIL", f"(screenshot: {out / 'screenshot.png'})")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
