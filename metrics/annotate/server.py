#!/usr/bin/env python3
"""Annotation tool server (Python standard library only). Serves the tool, the prepared image cache and the
per-image annotation files; every write is schema-validated, atomic, and backed up first.

    python3 metrics/annotate/server.py [--port 8765] [--host 127.0.0.1] [--annotations DIR] [--cache DIR]
    (or: metrics/annotate/run.sh, which prepares missing images first and then starts this)

Reads only <cache>/manifest.json (written by prepare.py), the annotation files and annotators.json. It has no route
to predictions or metric runs: the annotation tool never loads model output.

API (JSON):
  GET  /api/manifest                        images, constants
  GET  /api/images                          per image: set, split, pair counts by type and annotator
  GET  /api/img/<stem>/<file>               raw.u16.gz | lI.f32.gz | valid.u8.gz | meta.json | illum.png | material.png | geom.png
  GET  /api/ann/<stem>                      the annotation file; ETag = SHA-256 of its bytes
  PUT  /api/ann/<stem>   (If-Match: etag)   replace the file: 409 if it changed meanwhile, 400 with the errors if invalid
  GET  /api/annotators | POST {"name"}      names (trimmed, de-duplicated case-insensitively); returns the canonical name
  POST /api/seed/<stem>  {"annotator"} (If-Match)   propose a random-s seed: a uniform valid pixel from
                                            random.Random(f"{seed_base}:{stem}:{index}"), appended to s_seed_log
Integrity rules on PUT (besides the schema): image / set / schema_version / size fixed; s_seed_log append-only (its
index, seed, x, y, proposed_* never change); an existing pair id keeps its annotator and created; ids unique across
pairs and deleted_pairs.
"""

import argparse
import datetime as dt
import gzip
import hashlib
import json
import mimetypes
import os
import random
import re
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from core import schema as SC  # noqa: E402  (stdlib only)

STATIC = {"/": "index.html", "/index.html": "index.html", "/app.js": "app.js", "/lib.js": "lib.js",
          "/style.css": "style.css"}
IMG_FILES = {"raw.u16.gz", "lI.f32.gz", "valid.u8.gz", "meta.json", "illum.png", "material.png", "geom.png"}
NAME_RE = re.compile(r"^\S(.*\S)?$")
SEED_IMMUTABLE = ("index", "seed", "x", "y", "proposed_at", "proposed_by")
LOCK = threading.Lock()


def now_iso():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def etag_of(b):
    return hashlib.sha256(b).hexdigest()


class Store:
    def __init__(self, manifest_path, annotations=None):
        self.manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        self.cache = Path(manifest_path).parent
        self.ann = Path(annotations or self.manifest["annotations"])
        self.backups = Path(self.manifest["backups"]) if annotations is None else self.ann / ".backups"
        self.images = {m["stem"]: m for m in self.manifest["images"]}

    # ---------------------------------------------------------------- files
    def path(self, stem):
        return self.ann / f"{stem}.json"

    def read(self, stem):
        b = self.path(stem).read_bytes()
        return json.loads(b), etag_of(b)

    def write(self, stem, obj):
        """Backup the current file, then write atomically. Caller holds LOCK."""
        p = self.path(stem)
        data = (json.dumps(obj, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
        if p.exists():
            bdir = self.backups / stem
            bdir.mkdir(parents=True, exist_ok=True)
            stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            (bdir / f"{stem}.{stamp}.json").write_bytes(p.read_bytes())
        tmp = p.with_name(f".{p.name}.tmp{os.getpid()}.{threading.get_ident()}")
        tmp.write_bytes(data)
        os.replace(tmp, p)
        return etag_of(data)

    # ---------------------------------------------------------------- checks
    def check(self, stem, new, old):
        errs = SC.validate_file(new)
        if errs:
            return errs
        m = self.images[stem]
        for k, want in (("image", stem), ("set", old["set"]), ("schema_version", old["schema_version"]),
                        ("width", m["W"]), ("height", m["H"])):
            if new.get(k) != want:
                errs.append(f"$.{k}: must stay {want!r}")
        olog, nlog = old.get("s_seed_log", []), new.get("s_seed_log", [])
        if len(nlog) < len(olog):
            errs.append("$.s_seed_log: entries may not be removed (append-only)")
        for a, b in zip(olog, nlog):
            if any(a.get(k) != b.get(k) for k in SEED_IMMUTABLE):
                errs.append(f"$.s_seed_log[{a.get('index')}]: index / seed / x / y / proposed_* are immutable")
        if len(nlog) > len(olog):
            errs.append("$.s_seed_log: new seeds come only from POST /api/seed")
        oldp = {p["id"]: p for p in old["pairs"]} | {t["id"]: t["pair"] for t in old.get("deleted_pairs", [])}
        for p in new["pairs"]:
            o = oldp.get(p["id"])
            if o and (o.get("annotator") != p["annotator"] or o.get("created") != p["created"]):
                errs.append(f"pair {p['id']}: annotator and created never change")
        known = set(self.annotators())
        for p in new["pairs"]:
            if p["id"] not in oldp and p["annotator"] not in known:
                errs.append(f"pair {p['id']}: annotator {p['annotator']!r} is not in annotators.json (choose or add a name tag)")
            if p.get("last_edited_by") and p.get("last_edited_by") != (oldp.get(p["id"]) or {}).get("last_edited_by") \
                    and p["last_edited_by"] not in known:
                errs.append(f"pair {p['id']}: last_edited_by {p['last_edited_by']!r} is not a known name tag")
        ids = [p["id"] for p in new["pairs"]] + [t["id"] for t in new.get("deleted_pairs", [])]
        if len(ids) != len(set(ids)):
            errs.append("ids must be unique across pairs and deleted_pairs")
        return errs

    # ---------------------------------------------------------------- annotators
    def annotators_path(self):
        return self.ann / "annotators.json"

    def annotators(self):
        p = self.annotators_path()
        return json.loads(p.read_text(encoding="utf-8"))["annotators"] if p.exists() else []

    def add_annotator(self, name):
        if any(ord(c) < 32 or ord(c) == 127 for c in str(name)):
            raise ValueError("a name tag cannot contain control characters")
        name = " ".join(str(name).split())
        if not name or not NAME_RE.match(name):
            raise ValueError("a name tag needs at least one visible character")
        if len(name) > 64:
            raise ValueError(f"name tag too long ({len(name)} characters; at most 64)")
        with LOCK:
            names = self.annotators()
            for n in names:
                if n.casefold() == name.casefold():
                    return n, names
            names = names + [name]
            p = self.annotators_path()
            tmp = p.with_name(f".{p.name}.tmp{os.getpid()}")
            tmp.write_text(json.dumps(dict(schema_version=self.manifest["schema_version"], annotators=names), indent=1) + "\n")
            os.replace(tmp, p)
            return name, names

    # ---------------------------------------------------------------- random s pool
    def propose_seed(self, stem, annotator, if_match):
        C = self.manifest["constants"]
        r = int(C["patch"]["default_r"])
        with LOCK:
            obj, et = self.read(stem)
            if if_match != et:
                return None, et, obj
            log = obj.setdefault("s_seed_log", [])
            idx = len(log)
            seed = f"{self.manifest['seed_base']}:{stem}:{idx}"
            rng = random.Random(seed)
            with gzip.open(self.cache / stem / "valid.u8.gz", "rb") as f:
                valid = f.read()
            W, H = obj["width"], obj["height"]
            for _ in range(200000):
                x, y = rng.randrange(r, W - r), rng.randrange(r, H - r)
                if valid[y * W + x]:
                    break
            else:
                raise RuntimeError("no valid pixel found")
            log.append(dict(index=idx, seed=seed, x=x, y=y, proposed_at=now_iso(), proposed_by=annotator, outcome="pending"))
            errs = SC.validate_file(obj)
            if errs:
                raise ValueError(errs)
            return log[-1], self.write(stem, obj), obj

    def summary(self):
        out = []
        for stem, m in self.images.items():
            d = dict(stem=stem, set=m["set"], split=m["split"], counts={}, by_annotator={})
            if self.path(stem).exists():
                obj = json.loads(self.path(stem).read_text(encoding="utf-8"))
                for p in obj["pairs"]:
                    d["counts"][p["type"]] = d["counts"].get(p["type"], 0) + 1
                    a = d["by_annotator"].setdefault(p["annotator"], {})
                    a[p["type"]] = a.get(p["type"], 0) + 1
            out.append(d)
        return out


class Handler(BaseHTTPRequestHandler):
    store = None
    server_version = "metrics-annotate/1.0"

    def log_message(self, fmt, *args):
        if os.environ.get("ANNOTATE_LOG"):
            super().log_message(fmt, *args)

    def send(self, code, body=b"", ctype="application/json", headers=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def stem_ok(self, stem):
        if stem not in self.store.images:
            self.send(404, dict(error=f"unknown image {stem!r}"))
            return False
        return True

    def do_GET(self):
        u = urlparse(self.path).path
        S = self.store
        if u in STATIC:
            f = HERE / STATIC[u]
            return self.send(200, f.read_bytes(), mimetypes.guess_type(f.name)[0] or "text/plain")
        if u == "/api/manifest":
            return self.send(200, S.manifest)
        if u == "/api/images":
            return self.send(200, S.summary())
        if u == "/api/annotators":
            return self.send(200, dict(annotators=S.annotators()))
        m = re.fullmatch(r"/api/img/([^/]+)/([^/]+)", u)
        if m:
            stem, name = m.groups()
            if not self.stem_ok(stem):
                return
            if name not in IMG_FILES or not (S.cache / stem / name).exists():
                return self.send(404, dict(error=f"no {name} for {stem}"))
            b = (S.cache / stem / name).read_bytes()
            if name.endswith(".gz"):
                return self.send(200, b, "application/octet-stream", {"Content-Encoding": "gzip"})
            return self.send(200, b, "image/png" if name.endswith(".png") else "application/json")
        m = re.fullmatch(r"/api/ann/([^/]+)", u)
        if m:
            stem = m.group(1)
            if not self.stem_ok(stem):
                return
            obj, et = S.read(stem)
            return self.send(200, obj, headers={"ETag": et})
        return self.send(404, dict(error="not found"))

    def do_PUT(self):
        u = urlparse(self.path).path
        m = re.fullmatch(r"/api/ann/([^/]+)", u)
        if not m:
            return self.send(404, dict(error="not found"))
        stem = m.group(1)
        if not self.stem_ok(stem):
            return
        try:
            new = self.body()
        except json.JSONDecodeError as e:
            return self.send(400, dict(errors=[f"invalid JSON: {e}"]))
        S = self.store
        with LOCK:
            old, et = S.read(stem)
            if self.headers.get("If-Match") != et:
                return self.send(409, dict(error="the file changed since you loaded it", current=old, etag=et),
                                 headers={"ETag": et})
            errs = S.check(stem, new, old)
            if errs:
                return self.send(400, dict(errors=errs[:50]))
            et2 = S.write(stem, new)
        return self.send(200, dict(ok=True, etag=et2), headers={"ETag": et2})

    def do_POST(self):
        u = urlparse(self.path).path
        S = self.store
        if u == "/api/annotators":
            try:
                name, names = S.add_annotator(self.body().get("name", ""))
            except ValueError as e:
                return self.send(400, dict(errors=[str(e)]))
            return self.send(200, dict(name=name, annotators=names))
        m = re.fullmatch(r"/api/seed/([^/]+)", u)
        if m:
            stem = m.group(1)
            if not self.stem_ok(stem):
                return
            who = " ".join(str(self.body().get("annotator", "")).split())
            if who not in S.annotators():
                return self.send(400, dict(errors=["choose a name tag first"]))
            entry, et, obj = S.propose_seed(stem, who, self.headers.get("If-Match"))
            if entry is None:
                return self.send(409, dict(error="the file changed since you loaded it", current=obj, etag=et),
                                 headers={"ETag": et})
            return self.send(200, dict(seed=entry, etag=et, file=obj), headers={"ETag": et})
        return self.send(404, dict(error="not found"))


def make_server(manifest_path, host, port, annotations=None):
    Handler.store = Store(manifest_path, annotations)
    return ThreadingHTTPServer((host, port), Handler)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=str(HERE / "cache"), help="folder holding manifest.json (prepare.py)")
    ap.add_argument("--annotations", help="annotation folder (default: the manifest's; tests use a copy)")
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    a = ap.parse_args()
    mp = Path(a.cache) / "manifest.json"
    if not mp.exists():
        sys.exit(f"{mp} missing: run metrics/run.sh annotate/prepare.py first")
    man = json.loads(mp.read_text())
    host, port = a.host or man["host"], a.port if a.port is not None else man["port"]
    srv = make_server(mp, host, port, a.annotations)
    print(f"annotation tool: http://{host if host != '0.0.0.0' else 'localhost'}:{srv.server_address[1]}/   "
          f"(annotations: {Handler.store.ann}; Ctrl+C stops)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
