#!/usr/bin/env python3
"""Freeze the annotations as a local git tag on metrics-v1, behind a gate (owner, 2026-11-23). Dry run unless --apply.

    metrics/run.sh tools/freeze.py TAG [--apply]

Gate (any failure refuses; nothing is tagged):
  1. the annotation folder on disk equals metrics-v1's metrics/annotations/ exactly (commit first; no stray files);
  2. every image file passes the schema;
  3. coverage: no val or test image has a zero count in i, m, random s or d without an exhausted mark for that type
     (b is exempt; tools/coverage.py --zeros lists them);
  4. random-s provenance, reported (owner 2026-11-23: freeze as is): random-pool s pairs not linked from a seed-log
     entry (pair_id) or with no end within annotate.nudge_max_px of their seed (moved after acceptance, so no longer
     a uniform draw) are counted per split and written into the tag message; --refuse-seed-drift refuses instead;
  5. TAG does not exist yet.
With --apply: an annotated tag TAG on the metrics-v1 commit (message: the gate summary). Local only: annotation tags
point into metrics-v1, which is never pushed; never push them.
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import config as K  # noqa: E402
from core import provenance as PV  # noqa: E402
from core import schema as SC  # noqa: E402
import coverage as CV  # noqa: E402

GATE_TYPES = ("i", "m", "s_random", "d")


def git(*a, ok=False):
    r = subprocess.run(["git", "-C", str(K.REPO), *a], capture_output=True, text=True)
    if r.returncode and not ok:
        raise SystemExit(f"git {' '.join(a)}: {r.stderr.strip()}")
    return r.stdout.strip() if r.returncode == 0 else None


def seed_drift(f, nudge):
    out = []
    link = {e["pair_id"]: e for e in f.get("s_seed_log", []) if e.get("pair_id")}
    for p in f["pairs"]:
        if p["type"] != "s" or p.get("pool") != "random":
            continue
        e = link.get(p["id"])
        if e is None:
            out.append((p["id"], None))
            continue
        d = min(math.hypot(e["x"] - p[k]["x"], e["y"] - p[k]["y"]) for k in "AB")
        if d > nudge + 0.5:
            out.append((p["id"], round(d, 1)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tag")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--refuse-seed-drift", action="store_true")
    a = ap.parse_args()
    cfg = K.load_config()
    ann = K.repo_path(cfg["paths"]["annotations"])
    prefix = (cfg.get("annotations_freeze") or {}).get("path", "metrics/annotations").rstrip("/")
    errors, notes = [], []
    commit = git("rev-parse", "--verify", "metrics-v1^{commit}")
    tree = {}
    for ln in (git("ls-tree", "-r", commit, "--", prefix) or "").splitlines():
        meta, path = ln.split("\t", 1)
        tree[path] = meta.split()[2]
    ignored = set((git("ls-files", "--others", "--ignored", "--exclude-standard", "--", str(ann)) or "").splitlines())
    disk = {}
    for p in sorted(ann.rglob("*")):
        if p.is_file():
            rel = f"{prefix}/{p.relative_to(ann).as_posix()}"
            if (K.REPO / rel).exists() and str(Path(rel)) in ignored or "/.backups/" in rel:
                continue
            disk[rel] = PV.git_blob_id(p.read_bytes())
    diff = sorted(k for k in set(tree) | set(disk) if tree.get(k) != disk.get(k))
    if diff:
        errors.append(f"1. annotations on disk differ from metrics-v1 {commit[:10]} ({len(diff)}): {diff[:10]} — commit first")
    files = {}
    for st in K.all_stems(cfg):
        f = json.loads((ann / f"{st}.json").read_text(encoding="utf-8"))
        files[st] = f
        e = SC.validate_file(f)
        if e:
            errors.append(f"2. {st}: schema {e[:2]}")
    zero = []
    for st, f in files.items():
        if f["split"] not in ("val", "test"):
            continue
        c, ex = CV.counts(f), set(f.get("exhausted") or {})
        zero += [f"{f['split']} {st}: {k} 0" for k in GATE_TYPES if c[k] == 0 and k not in ex]
    if zero:
        errors.append("3. zero counts without an exhausted mark: " + "; ".join(zero))
    nudge = cfg["annotate"]["nudge_max_px"]
    drift = {st: seed_drift(f, nudge) for st, f in files.items()}
    nd = {sp: sum(len(v) for st, v in drift.items() if files[st]["split"] == sp) for sp in ("train", "val", "test")}
    n_rand = sum(1 for f in files.values() for p in f["pairs"] if p["type"] == "s" and p.get("pool") == "random")
    if any(nd.values()):
        msg = (f"4. random s pairs whose seed end is > {nudge} px from their seed (or unlinked): train {nd['train']}, val "
               f"{nd['val']}, test {nd['test']} of {n_rand}")
        (errors if a.refuse_seed_drift else notes).append(msg)
    if git("rev-parse", "--verify", "-q", f"refs/tags/{a.tag}", ok=True):
        errors.append(f"5. tag {a.tag} exists")
    n_pairs = sum(len(f["pairs"]) for f in files.values())
    print(f"metrics-v1 {commit[:10]}; {len(files)} image files, {n_pairs} pairs")
    for n in notes:
        print("NOTE", n)
    if errors:
        print("REFUSED:\n  " + "\n  ".join(errors))
        return 1
    print("gate passed")
    if not a.apply:
        print(f"dry run: would tag {a.tag} -> {commit[:10]} (add --apply)")
        return 0
    msg = (f"{a.tag}: the definitive pair annotations (local tag; never pushed)\n\n{len(files)} image files, {n_pairs} pairs; "
           f"gate passed (tools/freeze.py): annotations committed, schema, no zero-count i / m / random s / d on val or test "
           f"without an exhausted mark" + ("".join(f"; {n}" for n in notes)) + f".\nCommit on metrics-v1: {commit}\n")
    git("tag", "-a", a.tag, "-m", msg, commit)
    print(f"tagged {a.tag} -> {commit[:10]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
