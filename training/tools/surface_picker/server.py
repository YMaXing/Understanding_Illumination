#!/usr/bin/env python3
"""Surface picker server (stdlib only). Serves picker.html and the assets built by build.py; saves each image's selected
SAM segment ids and its binary mask (8-bit grayscale PNG, 0 / 255, full resolution) on every change.

    python3 -I training/tools/surface_picker/server.py --out <training/outputs/surface_picker> [--port 8766]
"""

import argparse
import base64
import json
import os
import re
import struct
import threading
import zlib
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = threading.Lock()
CFG = {}


def png_gray(w, h, data: bytes) -> bytes:
    """8-bit grayscale PNG from w*h bytes."""
    raw = b"".join(b"\x00" + data[y * w:(y + 1) * w] for y in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def atomic(path: Path, data: bytes):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype, cache=False):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, o, code=200):
        self._send(code, json.dumps(o).encode(), "application/json")

    def do_GET(self):
        out, meta = CFG["out"], CFG["meta"]
        if self.path in ("/", "/picker.html"):
            return self._send(200, (HERE / "picker.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/state":
            sel = {}
            for m in meta:
                p = out / "selections" / f"{m['stem']}.json"
                if p.exists():
                    sel[str(m["n"])] = json.loads(p.read_text())
            return self._json(dict(images=meta, selections=sel))
        mt = re.fullmatch(r"/(img|seg)/(\d{1,2})\.png", self.path)
        if mt and 1 <= int(mt.group(2)) <= len(meta):
            return self._send(200, (out / "assets" / f"{mt.group(1)}_{int(mt.group(2)):02d}.png").read_bytes(), "image/png", cache=True)
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/api/save":
            return self._send(404, b"not found", "text/plain")
        out, meta = CFG["out"], CFG["meta"]
        try:
            d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            n = int(d["n"])
            ids = sorted({int(x) for x in d["ids"]})
            done = bool(d.get("done", False))
            mask = base64.b64decode(d["mask"], validate=True)
        except (ValueError, KeyError, TypeError):
            return self._json(dict(error="bad request"), 400)
        if not 1 <= n <= len(meta):
            return self._json(dict(error="bad image"), 400)
        m = meta[n - 1]
        if len(mask) != m["w"] * m["h"] or any(x <= 0 for x in ids) or set(mask) - {0, 255}:
            return self._json(dict(error="mask size, values or ids invalid"), 400)
        t = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with LOCK:
            atomic(out / "masks" / f"{m['stem']}.png", png_gray(m["w"], m["h"], mask))
            atomic(out / "selections" / f"{m['stem']}.json", json.dumps(dict(stem=m["stem"], ids=ids, done=done, time=t)).encode())
            with open(out / "log.jsonl", "a") as f:
                f.write(json.dumps(dict(n=n, stem=m["stem"], ids=ids, done=done, time=t)) + "\n")
        self._json(dict(ok=True, n=n, selected=len(ids), done=done))

    def log_message(self, fmt, *args):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args()
    CFG["out"] = a.out.resolve()
    CFG["meta"] = json.loads((CFG["out"] / "assets" / "images.json").read_text())
    print(f"serving {len(CFG['meta'])} images on http://{a.host}:{a.port}/", flush=True)
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()


if __name__ == "__main__":
    main()
