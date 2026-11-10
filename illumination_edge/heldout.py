#!/usr/bin/env python3
"""Held-out protocol (HELDOUT_PROTOCOL.md): about 10 new images, annotated blind, scored once with the frozen candidates.

    illumination_edge/run.sh heldout.py prepare --images DIR [--root R]      # ISD maps + annotation tool; NO detectors
    illumination_edge/run.sh heldout.py check PAIRS.json [--root R] [--before OLD.json --review-csv LIST.csv]
    illumination_edge/run.sh heldout.py freeze PAIRS.json [--root R] [--no-autosize] [--accept-violations]
    illumination_edge/run.sh heldout.py score [--root R] [--geom-dir G] [--workers 4]   # only after freeze
    illumination_edge/run.sh heldout.py selftest      # the whole chain on 2 dev images under new names (scratch root)

Root R (default outputs/heldout): manifest.json, isd/, annotate/, snapshot/ (read-only after freeze), frozen.json,
det/ (created by score only), report.md / report.json, score_log.jsonl.

prepare  validates the TIFFs (3-channel uint16; stems and SHA-256 distinct from the 10 dev images), records their
         SHA-256, generates resize-512 ViT ISD maps with log_chromaticity/make_isd_and_logchroma.py (local weights;
         --isd-from copies existing maps instead, self-test only), builds the annotation tool with --no-candidates.
         It runs no detector and refuses if R/det exists.
check    report only, never modifies anything. Hard: pairs on images outside the manifest, half_a / half_b < 2, patches
         leaving the image, bad (saturated / near-black) patch pixels. Soft: half < 3, per-image counts below the
         guide's targets, m pairs whose A-B segment is > 30 px. With --before / --review-csv: every pair added, deleted
         or changed between the two files that is not on the review list. The ISD is never consulted.
freeze   once. Refuses if R/det exists (labels must be frozen before any detection exists) or R/frozen.json exists.
         Runs tool A (optimize_patches.py; pixels and noise model only) for parity with the dev labels unless
         --no-autosize, then copies the snapshot to R/snapshot/ (read-only), exports the CSV and records SHA-256 of both
         in R/frozen.json. Hard check violations block the freeze unless --accept-violations (recorded).
score    verifies frozen.json and frozen/MANIFEST.json, runs candidates.py (three candidates, step_raw, and ref_w0.5 when
         geom_v1_1 is given) with --sweep, and scores exactly as on the dev set: i+b recall (centre rule), split
         confusions (a) / (b) / (c), any-m confusion, rule 3 at m 0.1 / 0.2 / 0.3, (a) 0.05 / 0.10 / 0.15, (c) 0.001 /
         0.002 / 0.003 with image-bootstrap CIs and paired differences vs phase4 and vs step_minus_material. The sky
         rule needs geom_v1_1 (--geom-dir); without it, it is not applied and the report says so. Every run is
         appended to score_log.jsonl; a second run is allowed (it is deterministic) but reported as such.
"""

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import common as C

ROOT_DEFAULT = C.OUT / "heldout"
SCRATCH_ENV = "HELDOUT_SELFTEST_ROOT"
MIN_HALF, PREF_HALF = 2, 3
TARGETS = dict(i=15, m=15)                       # guide v3: at least 15 of each where possible
POOL_DEFAULT = C.CODEBASE / "image_data" / "val_set"
SAMPLE_SEED, SAMPLE_N, RESERVE = 20261109, 15, 10
EXTRA_EXCLUDE = ("acharya_mrudula_068",)
SPACING_PX = 40.0
LEVELS = {"m_any": (0.1, 0.2, 0.3), "m_boundary": (0.05, 0.10, 0.15), "patch": (0.001, 0.002, 0.003)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pixel_sha(img):
    return hashlib.sha256(np.ascontiguousarray(img).tobytes()).hexdigest()


def env():
    e = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
    e["PYTHONDONTWRITEBYTECODE"] = "1"
    return e


def run_tool(script, *a):
    subprocess.run([str(C.ROOT / "run.sh"), script, *map(str, a)], check=True, env=env())


def manifest(root):
    p = Path(root) / "manifest.json"
    if not p.exists():
        raise SystemExit(f"{p} missing: run prepare first")
    return json.loads(p.read_text())


# ---------------------------------------------------------------- prepare
def cmd_sample(args):
    """Random held-out draw from the pool (once): eligibility, seeded permutation, the full ordered sequence."""
    root = Path(args.root)
    out = root / "sample.json"
    if out.exists():
        raise SystemExit(f"{out} exists: the draw is fixed. Never redraw.")
    pool = C.list_images(args.pool)
    dev = C.list_images()
    dev_stems = {p.stem for p in dev}
    dev_sha = {sha256(p): p.stem for p in dev}
    dev_img = {p.stem: C.load_rgb(p) for p in dev}
    dev_px = {pixel_sha(v): k for k, v in dev_img.items()}
    thumb = lambda im_: cv2.resize(np.log(np.maximum(im_.astype(np.float32).mean(-1), 1)), (64, 48), interpolation=cv2.INTER_AREA).ravel()
    dev_th = {k: thumb(v) for k, v in dev_img.items() if v.shape[0] < v.shape[1]}
    dev_th.update({k: thumb(np.transpose(v, (1, 0, 2))) for k, v in dev_img.items() if v.shape[0] >= v.shape[1]})
    eligible, excluded, near = [], [], {}
    for p in pool:
        reason = None
        if p.stem in dev_stems:
            reason = "dev stem"
        elif p.stem in EXTRA_EXCLUDE:
            reason = "excluded by the protocol (acharya_mrudula_068)"
        else:
            h = sha256(p)
            if h in dev_sha:
                reason = f"byte-identical to dev {dev_sha[h]}"
            else:
                try:
                    img = C.load_rgb(p)
                except Exception as e:
                    reason = f"unreadable / not 3-channel uint16 ({e})"
                else:
                    if pixel_sha(img) in dev_px:
                        reason = f"re-encoded copy of dev {dev_px[pixel_sha(img)]}"
                    else:
                        t = thumb(img if img.shape[0] < img.shape[1] else np.transpose(img, (1, 0, 2)))
                        cors = {k: float(np.corrcoef(t, v)[0, 1]) for k, v in dev_th.items()}
                        k = max(cors, key=cors.get)
                        near[p.stem] = (k, round(cors[k], 3))
        if reason:
            excluded.append(dict(stem=p.stem, reason=reason))
        else:
            eligible.append(p)
    rng = np.random.default_rng(args.seed)
    order = [eligible[i] for i in rng.permutation(len(eligible))]
    seq = [dict(rank=k + 1, stem=p.stem, path=str(p.resolve()), sha256=sha256(p), closest_dev=near[p.stem][0],
                closest_dev_corr=near[p.stem][1]) for k, p in enumerate(order)]
    rec = dict(drawn_at=dt.datetime.now().isoformat(timespec="seconds"), pool=str(Path(args.pool).resolve()),
               pool_tiffs=len(pool), n_eligible=len(eligible), seed=args.seed, n=args.n,
               method="numpy default_rng(seed).permutation over the eligible stems sorted by file name",
               excluded=excluded, sequence=seq,
               note="annotation order = draw order; an image excluded in the tool (X, logged) is replaced by the next in the sequence")
    root.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n")
    os.chmod(out, 0o444)
    print(f"pool {len(pool)} TIFFs, {len(eligible)} eligible, {len(excluded)} excluded "
          f"({Counter(e['reason'].split(' (')[0].split(' of ')[0].split(' to ')[0] for e in excluded)}); seed {args.seed}")
    print("first draws: " + ", ".join(f"{x['rank']}. {x['stem']}" for x in seq[:args.n + RESERVE]))
    hi = [x for x in seq[:args.n + RESERVE] if x["closest_dev_corr"] >= 0.9]
    if hi:
        print("NOTE (no effect on the draw): look-alikes of dev images among them (thumbnail correlation >= 0.9): " +
              ", ".join(f"{x['stem']} ~ {x['closest_dev']} {x['closest_dev_corr']}" for x in hi))


def draw_order(M):
    return M.get("draw_order") or sorted(i["stem"] for i in M["images"])


def excluded_from(d):
    st = {}
    for e in d.get("image_log", []):
        st[e["image"]] = e["action"] == "exclude"
    return {k for k, v in st.items() if v}


def included_stems(M, d):
    """First n non-excluded images in draw order (n = the sample size; all images when not sampled)."""
    ex = excluded_from(d)
    n = M.get("n_target") or len(M["images"])
    inc = [s for s in draw_order(M) if s not in ex][:n]
    return inc, sorted(ex)


def cmd_prepare(args):
    root = Path(args.root)
    if args.sample:
        S_ = json.loads((root / "sample.json").read_text())
        take = S_["sequence"][:S_["n"] + args.reserve]
        idir = root / "images"
        idir.mkdir(parents=True, exist_ok=True)
        for f in idir.iterdir():
            if f.is_symlink():
                f.unlink()
        for x in take:
            (idir / Path(x["path"]).name).symlink_to(x["path"])
        args.images = idir
        args.draw = [x["stem"] for x in take]
        args.n_target = S_["n"]
    if args.images is None:
        raise SystemExit("give --sample (held-out) or --images DIR (self-test)")
    if (root / "det").exists():
        raise SystemExit(f"{root / 'det'} exists: detections were produced; this root can no longer be prepared")
    if (root / "manifest.json").exists() and not args.force:
        raise SystemExit(f"{root / 'manifest.json'} exists (--force to rebuild the ISD maps and the tool)")
    paths = C.list_images(args.images)
    if not paths:
        raise SystemExit(f"no .tif / .tiff in {args.images}")
    dev = {p.stem: p for p in C.list_images()}
    dev_sha = {sha256(p): p.stem for p in dev.values()}
    dev_px = {pixel_sha(C.load_rgb(p)): p.stem for p in dev.values()}
    imgs = []
    for p in paths:
        img = C.load_rgb(p)                                  # raises unless 3-channel uint16
        h = sha256(p)
        if p.stem in dev:
            raise SystemExit(f"{p.name}: stem collides with a dev image")
        if h in dev_sha:
            raise SystemExit(f"{p.name}: identical to dev image {dev_sha[h]}")
        if pixel_sha(img) in dev_px and not args.selftest_allow_dev:
            raise SystemExit(f"{p.name}: same pixels as dev image {dev_px[pixel_sha(img)]} (re-encoded copy)")
        imgs.append(dict(stem=p.stem, path=str(p.resolve()), sha256=h, shape=list(img.shape[:2]),
                         valid_frac=round(float(C.valid_mask(img).mean()), 4)))
    if len({i["sha256"] for i in imgs}) != len(imgs):
        raise SystemExit("duplicate images in the held-out folder")
    isd = root / "isd"
    isd.mkdir(parents=True, exist_ok=True)
    if args.isd_from:
        for i in imgs:
            shutil.copyfile(Path(args.isd_from) / f"{i['stem']}_isd.tiff", isd / f"{i['stem']}_isd.tiff")
        isd_src = dict(kind="copied", from_dir=str(args.isd_from))
    else:
        cmd = ["uv", "run", "--project", str(C.LOGCHROMA), "python", str(C.LOGCHROMA / "make_isd_and_logchroma.py"),
               str(Path(args.images).resolve()), str(isd.resolve()), "--no-preview", "--device", args.device]
        subprocess.run(cmd, check=True, env=env(), cwd=C.LOGCHROMA)
        isd_src = dict(kind="vit_resize512", script="log_chromaticity/make_isd_and_logchroma.py",
                       script_sha256=sha256(C.LOGCHROMA / "make_isd_and_logchroma.py"),
                       weights_sha256=sha256(C.LOGCHROMA / "model" / "vit_12_linear.pth"), device=args.device)
    for i in imgs:
        f = isd / f"{i['stem']}_isd.tiff"
        m = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if m is None or list(m.shape[:2]) != i["shape"]:
            raise SystemExit(f"{f}: missing or wrong size")
        i["isd_sha256"] = sha256(f)
    html = root / "annotate" / "annotate_heldout.html"
    order = getattr(args, "draw", None) or sorted(i["stem"] for i in imgs)
    run_tool("annotate_pairs.py", "build", "--images", Path(args.images).resolve(), "--out", html, "--no-candidates",
             "--targets", TARGETS["i"], TARGETS["m"], "--stems", *order)
    M = dict(prepared_at=dt.datetime.now().isoformat(timespec="seconds"), image_dir=str(Path(args.images).resolve()),
             draw_order=order, n_target=getattr(args, "n_target", None),
             sample_sha256=sha256(root / "sample.json") if getattr(args, "sample", False) else None,
             images=imgs, isd=isd_src, selftest_allow_dev=bool(args.selftest_allow_dev), tool=str(html), annotate_pairs_sha256=sha256(C.ROOT / "annotate_pairs.py"),
             note="no detector has been run on these images")
    (root / "manifest.json").write_text(json.dumps(M, indent=1) + "\n")
    print(f"prepared {len(imgs)} images in {root}: ISD maps ({isd_src['kind']}), annotation tool {html}. No detections.")


# ---------------------------------------------------------------- check
def load_pairs_json(path):
    d = json.loads(Path(path).read_text())
    if "pairs" not in d:
        raise SystemExit(f"{path}: not a pairs JSON")
    return d


def halves(q):
    h = int(q["half"])
    return int(q.get("half_a") or h), int(q.get("half_b") or h)


def check(path, root, before=None, review_csv=None, quiet=False):
    M = manifest(root)
    d = load_pairs_json(path)
    stems = {i["stem"]: i for i in M["images"]}
    hard, soft = [], []
    by = Counter()
    csv_path = Path(root) / "_check_export.csv"
    run_tool("annotate_pairs.py", "export", Path(path).resolve(), "--images", M["image_dir"], "--isd-dir",
             Path(root) / "isd", "--out", csv_path)
    with open(csv_path) as f:
        rows = {r["t"]: r for r in csv.DictReader(f)}
    csv_path.unlink()
    inc, ex = included_stems(M, d)
    if ex:
        soft.append(f"excluded images (logged in the tool): {', '.join(ex)}; replaced by the next in the draw order")
    soft.append(f"scored set ({len(inc)}): {', '.join(inc)}")
    for q in d["pairs"]:
        tag = f"{q.get('image')} t={q.get('t')} ({q.get('type')})"
        if q.get("image") not in stems:
            hard.append(f"{tag}: image not in the held-out manifest")
            continue
        if q["image"] not in inc:
            hard.append(f"{tag}: image is {'excluded' if q['image'] in ex else 'beyond the scored set (draw order)'}")
        H, W = stems[q["image"]]["shape"]
        by[(q["image"], q["type"])] += 1
        ha, hb = halves(q)
        if min(ha, hb) < MIN_HALF:
            hard.append(f"{tag}: half-size {ha}/{hb} < {MIN_HALF}")
        elif min(ha, hb) < PREF_HALF:
            soft.append(f"{tag}: half-size {ha}/{hb} < {PREF_HALF} (allowed; prefer {PREF_HALF}+)")
        for e, (r, c, h) in (("A", (int(q["a_row"]), int(q["a_col"]), ha)), ("B", (int(q["b_row"]), int(q["b_col"]), hb))):
            if r - h < 0 or c - h < 0 or r + h >= H or c + h >= W:
                hard.append(f"{tag}: patch {e} leaves the image")
        row = rows.get(str(q["t"]))
        if row and (int(row["a_n_bad"]) or int(row["b_n_bad"])):
            hard.append(f"{tag}: bad pixels in the patches (A {row['a_n_bad']}, B {row['b_n_bad']})")
        if q["type"] == "m" and np.hypot(int(q["a_row"]) - int(q["b_row"]), int(q["a_col"]) - int(q["b_col"])) > 60:
            soft.append(f"{tag}: A-B segment > 60 px (each patch should be within ~30 px of the boundary)")
    for s in inc:
        ni, nm, nb = by[(s, "i")], by[(s, "m")], by[(s, "b")]
        flag = [f"{t} {by[(s, t)]} < {n}" for t, n in TARGETS.items() if by[(s, t)] < n]
        soft.append(f"{s}: i {ni}, m {nm}, b {nb} (targets i >= {TARGETS['i']}, m >= {TARGETS['m']}, m about as many as i)"
                    + (f" - below target: {'; '.join(flag)}" if flag else ""))
    # spacing: same-type pairs closer than 40 px along the same edge (segments roughly parallel, offset along the edge)
    P = [q for q in d["pairs"] if q.get("image") in inc]
    for a_ in range(len(P)):
        for b_ in range(a_ + 1, len(P)):
            q1, q2 = P[a_], P[b_]
            if q1["image"] != q2["image"] or q1["type"] != q2["type"]:
                continue
            m1 = np.array([(q1["a_row"] + q1["b_row"]) / 2, (q1["a_col"] + q1["b_col"]) / 2])
            m2 = np.array([(q2["a_row"] + q2["b_row"]) / 2, (q2["a_col"] + q2["b_col"]) / 2])
            u1 = np.array([q1["b_row"] - q1["a_row"], q1["b_col"] - q1["a_col"]], float)
            u2 = np.array([q2["b_row"] - q2["a_row"], q2["b_col"] - q2["a_col"]], float)
            u1 /= max(np.linalg.norm(u1), 1e-9); u2 /= max(np.linalg.norm(u2), 1e-9)
            dvec = m2 - m1
            across = abs(dvec @ u1)                      # offset along the segment = across the edge
            along = np.sqrt(max(dvec @ dvec - across ** 2, 0))
            if abs(u1 @ u2) >= np.cos(np.radians(30)) and across <= 10 and along < SPACING_PX:
                soft.append(f"{q1['image']} t={q1['t']} / t={q2['t']} ({q1['type']}): {along:.0f} px apart along the same edge "
                            f"(guide: about one pair per 50 px)")
    out_of_list = []
    if before:
        b = load_pairs_json(before)
        listed = set()
        if review_csv:
            with open(review_csv) as f:
                listed = {r["t"] for r in csv.DictReader(f)}
        key = lambda q: json.dumps({k: q.get(k) for k in ("image", "type", "a_row", "a_col", "b_row", "b_col", "half",
                                                          "half_a", "half_b")}, sort_keys=True)
        old, new = {str(q["t"]): q for q in b["pairs"]}, {str(q["t"]): q for q in d["pairs"]}
        for t in sorted(set(old) | set(new)):
            if t in listed:
                continue
            if t not in new:
                out_of_list.append(f"t={t}: deleted, not on the review list")
            elif t not in old:
                out_of_list.append(f"t={t}: added during the review")
            elif key(old[t]) != key(new[t]):
                out_of_list.append(f"t={t}: changed, not on the review list")
        hard += out_of_list
    rep = dict(file=str(path), sha256=sha256(path), n_pairs=len(d["pairs"]), n_deleted=len(d.get("deleted", [])),
               counts={f"{s}/{t}": n for (s, t), n in sorted(by.items())}, hard=hard, soft=soft)
    if not quiet:
        print(f"{path}: {len(d['pairs'])} pairs; {len(hard)} hard violations, {len(soft)} notes")
        for x in hard:
            print("  HARD", x)
        for x in soft:
            print("  note", x)
    return rep


def cmd_check(args):
    check(args.json, args.root, args.before, args.review_csv)


# ---------------------------------------------------------------- freeze
SCORER_V2 = C.ROOT / "frozen" / "SCORER_v4.json"      # v4 (graded lambda rule) supersedes v3 (and v3 superseded v2)
SCORER_FILES = ["illumination_edge/heldout.py", "illumination_edge/importance.py", "illumination_edge/major_edges.py",
                "illumination_edge/major_sweep.py",
                "illumination_edge/split_metrics.py", "illumination_edge/m_confusion.py", "illumination_edge/pairs_score.py",
                "illumination_edge/phase45_diag.py", "illumination_edge/annotate_pairs.py", "illumination_edge/optimize_patches.py",
                "illumination_edge/pairs_common.py", "illumination_edge/run.sh"]


def check_scorer_v2(allow=False):
    """Scorer v4 (frozen/SCORER_v4.json: the amended graded decision rule) supersedes SCORER_v3.json, which superseded
    SCORER_v2.json, which superseded frozen/MANIFEST.json's scorer entry; all before any held-out image was sampled."""
    M = json.loads(SCORER_V2.read_text())
    bad = [rel for rel, h in M["files"].items() if sha256(C.CODEBASE / rel) != h]
    if bad and not allow:
        raise SystemExit("held-out scorer files changed since frozen/SCORER_v4.json: " + ", ".join(bad))
    return bad


def cmd_freeze_scorer(args):
    if SCORER_V2.exists():
        raise SystemExit(f"{SCORER_V2} exists. Never edit it.")
    M = dict(frozen_at=dt.datetime.now().isoformat(timespec="seconds"), supersedes="frozen/SCORER_v3.json",
             files={rel: sha256(C.CODEBASE / rel) for rel in SCORER_FILES})
    SCORER_V2.write_text(json.dumps(M, indent=1) + "\n")
    os.chmod(SCORER_V2, 0o444)
    print(f"froze scorer v4 -> {SCORER_V2}")


def cmd_freeze(args):
    root = Path(args.root)
    if (root / "det").exists():
        raise SystemExit(f"{root / 'det'} exists: a detector has run on these images, so labels can no longer be frozen blind")
    if (root / "frozen.json").exists():
        raise SystemExit(f"{root / 'frozen.json'} exists: the held-out snapshot is frozen. Never edit it.")
    M = manifest(root)
    import candidates as CA
    scorer_mod = check_scorer_v2(args.allow_modified)
    rep = check(args.json, root)
    if rep["hard"] and not args.accept_violations:
        raise SystemExit(f"{len(rep['hard'])} hard violations: fix them in the tool (new snapshot) or pass --accept-violations")
    snap = root / "snapshot"
    snap.mkdir(parents=True, exist_ok=True)
    src = Path(args.json)
    if not args.no_autosize:
        before = set(snap.glob("pairs_*_autosized.json"))
        run_tool("optimize_patches.py", src.resolve(), "--images", M["image_dir"], "--out-dir", snap, "--no-isd-diagnostic")
        new = sorted(set(snap.glob("pairs_*_autosized.json")) - before)
        if len(new) != 1:
            raise SystemExit(f"tool A wrote {len(new)} snapshots")
        frozen_json = new[0]
    else:
        frozen_json = snap / src.name
        shutil.copyfile(src, frozen_json)
    csv_path = snap / "heldout_pairs.csv"
    run_tool("annotate_pairs.py", "export", frozen_json, "--images", M["image_dir"], "--isd-dir", root / "isd", "--out", csv_path)
    for p in snap.iterdir():
        os.chmod(p, 0o444)
    F = dict(frozen_at=dt.datetime.now().isoformat(timespec="seconds"), input_json=str(src.resolve()), input_sha256=sha256(src),
             autosize=not args.no_autosize, json=str(frozen_json), json_sha256=sha256(frozen_json), csv=str(csv_path),
             csv_sha256=sha256(csv_path), check=dict(hard=rep["hard"], soft=rep["soft"]), accepted_violations=bool(rep["hard"]),
             manifest_sha256=sha256(root / "manifest.json"), frozen_manifest_sha256=sha256(CA.FROZEN / "MANIFEST.json"),
             modified_scorer_files=scorer_mod)
    inc, ex = included_stems(M, load_pairs_json(frozen_json))
    F.update(included=inc, excluded=ex, image_log=load_pairs_json(frozen_json).get("image_log", []))
    (root / "frozen.json").write_text(json.dumps(F, indent=1) + "\n")
    os.chmod(root / "frozen.json", 0o444)
    print(f"frozen: {frozen_json.name} (SHA-256 {F['json_sha256']}), CSV {csv_path.name}. Record it in FROZEN_SNAPSHOT.md.")


# ---------------------------------------------------------------- score
def sky_of(geom_dir, stem, shape):
    if not geom_dir:
        return None
    import candidates as CA
    return CA.load_geom(geom_dir, stem, shape)[1]


def image_rows(job):
    """Counts for one image: default points (illum; illum OR amb for recall) and every sweep point."""
    stem, img_path, isd_path, det_dir, csv_path, geom_dir, names, major_names = job
    cv2.setNumThreads(1)
    import candidates as CA
    import m_confusion as MC
    import pairs_score as PS
    import split_metrics as SM
    img = C.load_rgb(img_path)
    H, W = img.shape[:2]
    pairs = [q for q in PS.read_pairs(csv_path, exclude_sky=False) if q["image"] == stem]
    sky = sky_of(geom_dir, stem, (H, W))
    dropped = []
    if sky is not None:
        keep = []
        for q in pairs:
            on = any(sky[max(r - h, 0):min(r + h + 1, H), max(c - h, 0):min(c + h + 1, W)].any()
                     for r, c, h in ((int(q["a_row"]), int(q["a_col"]), int(q["half_a"])),
                                     (int(q["b_row"]), int(q["b_col"]), int(q["half_b"]))))
            (dropped if on else keep).append(q)
        pairs = keep
    p = C.log_rgb(img)
    isd = C.unit(cv2.imread(str(isd_path), cv2.IMREAD_UNCHANGED).astype(np.float64))
    patch = np.zeros((H, W), bool)
    for q in pairs:
        for r, c, h in ((int(q["a_row"]), int(q["a_col"]), int(q["half_a"])), (int(q["b_row"]), int(q["b_col"]), int(q["half_b"]))):
            patch[max(r - h, 0):r + h + 1, max(c - h, 0):c + h + 1] = True
    mb = []
    for q in pairs:
        if q["type"] == "m":
            mr = int(round((int(q["a_row"]) + int(q["b_row"])) / 2))
            mc = int(round((int(q["a_col"]) + int(q["b_col"])) / 2))
            s, u, L, sb, _ = MC.seg_profile(p, isd[mr, mc], q)
            mb.append((q, u, sb))
    ms = [q for q in pairs if q["type"] == "m"]

    def cnt(det):
        c = SM.counts(det, pairs, patch, mb)
        c["m_any"] = (sum(PS.near_segment(q, det) for q in ms), len(ms))
        return c
    out = []
    for n in names:
        z = np.load(Path(det_dir) / n / f"{stem}.npz")
        il, am = z["illum"].astype(bool), z["ambiguous"].astype(bool)
        for k, (h, nn) in cnt(il).items():
            out.append(dict(kind="default", method=n, set=k, stem=stem, hit=h, n=nn))
        h, nn = cnt(il | am)["ib"]
        out.append(dict(kind="default", method=n, set="ib_cand", stem=stem, hit=h, n=nn))
        sp = Path(det_dir) / n / "sweep" / f"{stem}.npz"
        if sp.exists():
            zs = np.load(sp)
            for x, m in zip(zs["x"], CA.unpack(zs["masks"], (H, W))):
                for k, (h, nn) in cnt(m).items():
                    out.append(dict(kind="curve", fam=n, x=float(x), set=k, stem=stem, hit=h, n=nn))
    # importance weights (image only) and per-pair hits, for the weighted primary metrics
    import importance as IM
    noise = C.estimate_noise_robust(img)
    L = IM.lum(img)
    mbt = {q["t"]: (u, sb) for q, u, sb in mb}
    for sg in IM.SIGMAS:
        Ls = IM.smooth(L, sg)
        img_s = cv2.GaussianBlur(img.astype(np.float32), (0, 0), sg)
        for q in pairs:
            s_, _, se = IM.pair_s(Ls, q, sg, img_s, noise)
            out.append(dict(kind="pair_s", stem=stem, t=q["t"], type=q["type"], sigma=sg, s=s_, se=se,
                            major=str(q.get("major", "")).strip() in ("1", "True", "true")))
    import major_edges as MJ
    for n in list(names) + list(major_names):
        z = np.load(Path(det_dir) / n / f"{stem}.npz")
        il = z["illum"].astype(bool)
        il_long = MJ.long_only(il, LONG_PX)
        for q in pairs:
            bnd = None
            if q["type"] == "m" and q["t"] in mbt:
                u, sb = mbt[q["t"]]
                pts = MC.seg_hits(q, il)
                bnd = bool(len(pts) and (np.abs((pts[:, 0] - int(q["a_row"])) * u[0] + (pts[:, 1] - int(q["a_col"])) * u[1] - sb) <= 2).any())
            out.append(dict(kind="pairhit", stem=stem, method=n, t=q["t"], type=q["type"], hit=bool(PS.near_segment(q, il)), bnd=bnd,
                            hit_long=bool(PS.near_segment(q, il_long))))
    out.append(dict(kind="sky", stem=stem, dropped=[q["t"] for q in dropped], n_pairs=len(pairs)))
    return out


PRIMARY_SIGMA, CHALLENGER, BASELINE = 4.0, "challenger_bc_s4", "step_minus_material"
LAMBDA, LAMBDA_ROBUST, LONG_PX = 0.25, 0.5, 16          # amendment of 2026-11-09 (HELDOUT_PROTOCOL.md 5a)


def decision(dr_full, dr_bs, dcl_full, dcl_bs):
    """Graded outcome of the amended rule: D(lambda) = delta_recall - lambda delta_confusion_long; passes if the
    bootstrap CI of D excludes 0 (lower bound > 0). lambda = 0.25 decides; 0.5 is a robustness check."""
    out = {}
    for lam in (LAMBDA, LAMBDA_ROBUST):
        D, Db = dr_full - lam * dcl_full, dr_bs - lam * dcl_bs
        lo, hi = np.percentile(Db, [2.5, 97.5])
        out[lam] = dict(D=float(D), ci=[round(float(lo), 4), round(float(hi), 4)], passes=bool(lo > 0))
    grade = ("adopted (robust)" if out[LAMBDA]["passes"] and out[LAMBDA_ROBUST]["passes"] else
             "adopted (recall-first only)" if out[LAMBDA]["passes"] else "not adopted")
    return grade, out


def weighted_tables(rows, methods, stems):
    """PRIMARY (pre-registered, HELDOUT_PROTOCOL.md 5a as amended 2026-11-09): the single challenger (b)+(c) at
    sigma* = 4 with |s| weights vs step - material; graded outcome from D(lambda) = delta_recall - lambda
    delta_confusion_long (m confusion counting only detections on contours >= 16 px), CI of D excluding 0, lambda 0.25
    decides, 0.5 robustness. Everything else is SECONDARY and cannot change the decision: the former two-condition rule,
    s^2 weights, sigma* 2 / 8, the other variants, the 80%-|s| subsets, the human major tags."""
    import importance as IM
    S = {(r["t"], r["sigma"]): r for r in rows if r["kind"] == "pair_s"}
    H = [r for r in rows if r["kind"] == "pairhit"]
    L, data = [], {"secondary": {}}
    idx = np.random.default_rng(0).integers(0, len(stems), (2000, len(stems)))

    def per_image(R, sg, key, wfn):
        a = np.zeros((len(stems), 2))
        for r in R:
            if r[key] is None:
                continue
            w = wfn(S[(r["t"], sg)]["s"])
            a[stems.index(r["stem"])] += (w * bool(r[key]), w)
        return a

    def stat(a):
        v = a[:, 0].sum() / max(a[:, 1].sum(), 1e-12)
        bs = a[idx, 0].sum(1) / np.maximum(a[idx, 1].sum(1), 1e-12)
        return v, bs

    ci = lambda x: [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]
    W1, W2 = (lambda s_: abs(s_)), (lambda s_: s_ * s_)
    sel = lambda m, types: [r for r in H if r["method"] == m and r["type"] in types]
    # ---- primary
    L += [f"## PRIMARY: {CHALLENGER} vs {BASELINE} (sigma* = 4, w = |s|, image bootstrap 2000, seed 0)", ""]
    if CHALLENGER in methods and BASELINE in methods:
        res = {}
        for m in (BASELINE, CHALLENGER):
            res[m] = dict(rec=stat(per_image(sel(m, ("i", "b")), PRIMARY_SIGMA, "hit", W1)),
                          conf=stat(per_image(sel(m, ("m",)), PRIMARY_SIGMA, "hit", W1)),
                          conf_long=stat(per_image(sel(m, ("m",)), PRIMARY_SIGMA, "hit_long", W1)))
        dr = res[CHALLENGER]["rec"][1] - res[BASELINE]["rec"][1]
        dc = res[CHALLENGER]["conf"][1] - res[BASELINE]["conf"][1]
        dcl = res[CHALLENGER]["conf_long"][1] - res[BASELINE]["conf_long"][1]
        d_rec = res[CHALLENGER]["rec"][0] - res[BASELINE]["rec"][0]
        d_conf = res[CHALLENGER]["conf"][0] - res[BASELINE]["conf"][0]
        d_cl = res[CHALLENGER]["conf_long"][0] - res[BASELINE]["conf_long"][0]
        grade, dec = decision(d_rec, dr, d_cl, dcl)
        old = bool(np.percentile(dr, 2.5) > 0 and np.percentile(dc, 2.5) <= 0)
        L += ["| method | weighted i+b recall [CI] | weighted any-m confusion [CI] | weighted any-m confusion, contours >= 16 px [CI] |",
              "|---|---|---|---|"]
        for m in (BASELINE, CHALLENGER):
            L.append(f"| {m} | {res[m]['rec'][0]:.3f} {ci(res[m]['rec'][1])} | {res[m]['conf'][0]:.3f} {ci(res[m]['conf'][1])} | "
                     f"{res[m]['conf_long'][0]:.3f} {ci(res[m]['conf_long'][1])} |")
        L += ["", f"delta_recall {d_rec:+.3f} {ci(dr)}; delta_confusion_long {d_cl:+.3f} {ci(dcl)}.",
              f"D(0.25) = delta_recall - 0.25 delta_confusion_long = {dec[LAMBDA]['D']:+.4f} {dec[LAMBDA]['ci']} "
              f"({'passes' if dec[LAMBDA]['passes'] else 'fails'}; decides).",
              f"D(0.5) = {dec[LAMBDA_ROBUST]['D']:+.4f} {dec[LAMBDA_ROBUST]['ci']} ({'passes' if dec[LAMBDA_ROBUST]['passes'] else 'fails'}; "
              "robustness check, no decision role).",
              f"**OUTCOME: {grade}**", "",
              f"Secondary (the superseded two-condition rule, no decision role): recall gain {d_rec:+.3f} {ci(dr)}; any-m "
              f"confusion change {d_conf:+.3f} {ci(dc)}; both conditions {'met' if old else 'not met'}.", ""]
        data["primary"] = dict(outcome=grade, D=dec, recall_gain=d_rec, recall_gain_ci=ci(dr), conf_long_change=d_cl,
                               conf_long_change_ci=ci(dcl), conf_change=d_conf, conf_change_ci=ci(dc), two_condition_rule_met=old)
    else:
        L += ["primary methods missing: not scored", ""]
    # ---- secondary
    L += ["## SECONDARY (cannot change the decision)", ""]
    for sg in IM.SIGMAS:
        for wname, wfn in (("|s|", W1), ("s^2", W2)):
            L += [f"### sigma* = {sg:g}, w = {wname}", "",
                  "| method | weighted i+b recall [CI] | weighted any-m confusion [CI] | weighted (a) boundary confusion | vs step_minus_material: recall diff [CI]; confusion diff [CI] |",
                  "|---|---|---|---|---|"]
            base = None
            for m in methods:
                ib, mm = sel(m, ("i", "b")), sel(m, ("m",))
                if not ib:
                    continue
                rv, rbs = stat(per_image(ib, sg, "hit", wfn))
                cv, cbs = stat(per_image(mm, sg, "hit", wfn))
                bv, _ = stat(per_image(mm, sg, "bnd", wfn))
                if m == BASELINE:
                    base = (rv, rbs, cv, cbs)
                dd = "-" if base is None or m == BASELINE else f"{rv - base[0]:+.3f} {ci(rbs - base[1])}; {cv - base[2]:+.3f} {ci(cbs - base[3])}"
                data["secondary"][f"{sg:g}|{wname}|{m}"] = dict(wrecall=rv, wconf=cv, wbound=bv)
                L.append(f"| {m} | {rv:.3f} {ci(rbs)} | {cv:.3f} {ci(cbs)} | {bv:.3f} | {dd} |")
            L.append("")
    # 80%-|s| subsets (sigma* = 4): per image, the pairs carrying 80% of the image's total |s|, i/b and m separately
    keep = set()
    for st in stems:
        for types in (("i", "b"), ("m",)):
            R = sorted([S[k] for k in S if k[1] == PRIMARY_SIGMA and S[k]["stem"] == st and S[k]["type"] in types], key=lambda r: -abs(r["s"]))
            tot, acc = sum(abs(r["s"]) for r in R), 0.0
            for r in R:
                if acc >= 0.8 * tot:
                    break
                keep.add(r["t"]); acc += abs(r["s"])
    L += ["### 80%-|s| subsets (sigma* = 4; unweighted rates on the pairs carrying 80% of each image's |s|)", "",
          "| method | i+b recall on the subset | any-m confusion on the subset |", "|---|---|---|"]
    for m in methods:
        ib = [r for r in sel(m, ("i", "b")) if r["t"] in keep]
        mm = [r for r in sel(m, ("m",)) if r["t"] in keep]
        if ib:
            L.append(f"| {m} | {np.mean([r['hit'] for r in ib]):.3f} ({len(ib)}) | {np.mean([r['hit'] for r in mm]) if mm else float('nan'):.3f} ({len(mm)}) |")
    # human major tags
    maj = [S[k] for k in S if k[1] == PRIMARY_SIGMA and S[k]["major"]]
    L += ["", "### Human 'major' tags (sigma* = 4)", ""]
    if maj:
        non = [S[k] for k in S if k[1] == PRIMARY_SIGMA and not S[k]["major"] and S[k]["type"] in ("i", "b")]
        a = np.array([abs(r["s"]) for r in maj]); b = np.array([abs(r["s"]) for r in non])
        auc = float((a[:, None] > b[None]).mean() + 0.5 * (a[:, None] == b[None]).mean()) if len(b) else float("nan")
        inset = np.mean([r["t"] in keep for r in maj])
        L.append(f"{len(maj)} tagged pairs; AUC of |s| (tagged vs untagged i/b) = {auc:.3f}; share of tagged pairs inside the 80%-|s| subset = {inset:.2f}.")
        for m in methods:
            R = [r for r in sel(m, ("i", "b")) if any(r["t"] == x["t"] for x in maj)]
            if R:
                L.append(f"- {m}: recall on tagged pairs {np.mean([r['hit'] for r in R]):.3f} ({len(R)})")
    else:
        L.append("no pairs tagged")
    return L, data


def score_tables(rows, names, stems):
    import split_metrics as SM
    L, data = [], dict(default={}, rule3={})
    nm = {"step_minus_material": "step_minus_material", "phase4": "phase4", "variant_c": "variant_c",
          "step_raw": "step_raw (baseline)", "ref_w0.5": "ref_w0.5 (baseline)"}
    loo = len(stems) > 2
    L += ["## Default points (image-bootstrap CIs)" + ("; [min, max] when one image is left out" if loo else ""), "",
          "| method | i+b recall illum | i+b recall illum+amb | any-m confusion | (a) boundary confusion | (b) off-boundary FA | (c) patch FA |",
          "|---|---|---|---|---|---|---|"]
    for n in names:
        cells, data["default"][n] = [], {}
        for k in ("ib", "ib_cand", "m_any", "m_boundary", "m_off", "patch"):
            R = [r for r in rows if r["kind"] == "default" and r["method"] == n and r["set"] == k]
            v, ci = SM.pooled_ci(R)
            lo = [sum(r["hit"] for r in R if r["stem"] != s) / max(sum(r["n"] for r in R if r["stem"] != s), 1) for s in stems] if loo else []
            data["default"][n][k] = dict(value=float(v), ci=ci, loo=[min(lo), max(lo)] if lo else None)
            f = ".4f" if k == "patch" else ".3f"
            cells.append(f"{v:{f}} {ci}" + (f" [{min(lo):{f}}, {max(lo):{f}}]" if lo else ""))
        L.append(f"| {nm[n]} | " + " | ".join(cells) + " |")
    curve_names = [n for n in names if any(r["kind"] == "curve" and r["fam"] == n for r in rows)]
    crow = [dict(r, fam=r["fam"]) for r in rows if r["kind"] == "curve"]
    for key, title in (("m_any", "any-m confusion"), ("m_boundary", "(a) boundary confusion"), ("patch", "(c) patch FA")):
        lv = LEVELS[key]
        L += ["", f"## Rule 3, {title} axis (recall at {' / '.join(str(x) for x in lv)})", "",
              "| method | curve range | " + " | ".join(f"@ {x} [CI] (reach)" for x in lv) + " | vs phase4 | vs step_minus_material |",
              "|---|---|" + "---|" * len(lv) + "---|---|"]
        boots, rngs = {}, {}
        for n in curve_names:
            boots[n], rngs[n] = SM.read_curve(crow, n, key, lv, set(stems))
        data["rule3"][key] = {}
        for n in curve_names:
            rd = boots[n]
            cells = ["not reached" if rd[x]["recall"] is None else f"{rd[x]['recall']:.3f} {rd[x]['ci']} ({rd[x]['reach']:.2f})" for x in lv]
            dcells, dd = [], {}
            for other in ("phase4", "step_minus_material"):
                if other == n or other not in boots:
                    dcells.append("-")
                    continue
                parts = []
                for x in lv:
                    d = rd[x]["boot"] - boots[other][x]["boot"]
                    ok = np.isfinite(d)
                    fa, fo = rd[x]["recall"], boots[other][x]["recall"]
                    ci = [round(float(v), 4) for v in np.percentile(d[ok], [2.5, 97.5])] if ok.any() else None
                    parts.append("n/r" if fa is None or fo is None else f"{fa - fo:+.3f} {ci}")
                    dd[f"{other}@{x}"] = None if fa is None or fo is None else dict(diff=fa - fo, ci=ci)
                dcells.append("; ".join(parts))
            data["rule3"][key][n] = dict(range=rngs[n], levels={str(x): {k: v for k, v in rd[x].items() if k != "boot"} for x in lv}, diffs=dd)
            L.append(f"| {nm[n]} | {rngs[n]} | " + " | ".join(cells) + " | " + " | ".join(dcells) + " |")
    return L, data


def cmd_score(args):
    import candidates as CA
    root = Path(args.root)
    if not (root / "frozen.json").exists():
        raise SystemExit("not frozen: run freeze first (scoring before the labels are frozen is not allowed)")
    F = json.loads((root / "frozen.json").read_text())
    for k in ("json", "csv"):
        if sha256(F[k]) != F[f"{k}_sha256"]:
            raise SystemExit(f"{F[k]} changed since it was frozen")
    scorer_mod = check_scorer_v2(args.allow_modified)
    M = manifest(root)
    if sha256(root / "manifest.json") != F["manifest_sha256"]:
        raise SystemExit("manifest.json changed since the freeze")
    if "included" in F:
        M["images"] = [i for s_ in F["included"] for i in M["images"] if i["stem"] == s_]
    for i in M["images"]:
        if sha256(i["path"]) != i["sha256"] or sha256(root / "isd" / f"{i['stem']}_isd.tiff") != i["isd_sha256"]:
            raise SystemExit(f"{i['stem']}: image or ISD map changed since prepare")
    log = root / "score_log.jsonl"
    prior = log.read_text().splitlines() if log.exists() else []
    if prior:
        print(f"NOTE: {len(prior)} earlier score run(s) on this snapshot; the results have been seen before.")
    names = list(CA.CANDIDATES) + ["step_raw"] + (["ref_w0.5"] if args.geom_dir else [])
    paths = [Path(i["path"]) for i in M["images"]]
    rec = CA.run(paths, root / "isd", args.geom_dir, root / "det", names, True, args.workers, args.allow_modified,
                 note=f"heldout score, snapshot {F['json_sha256'][:12]}; modified scorer files: {scorer_mod}")
    import major_edges as MJ
    major_names = list(json.loads((MJ.FROZEN / "MANIFEST.json").read_text())["variants"])
    MJ.run(paths, root / "isd", root / "det", major_names, args.workers, args.allow_modified,
           step_dir=root / "det" / "_step", mat_dir=root / "det" / "step_minus_material")
    import major_sweep as MS
    chal, _ = MS.run(paths, root / "isd", root / "det", args.workers, root / "det" / "_step",
                     root / "det" / "step_minus_material", args.allow_modified)
    major_names = [chal] + major_names
    stems = [i["stem"] for i in M["images"]]
    jobs = [(i["stem"], i["path"], str(root / "isd" / f"{i['stem']}_isd.tiff"), str(root / "det"), F["csv"],
             str(args.geom_dir) if args.geom_dir else None, tuple(names), tuple(major_names)) for i in M["images"]]
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        rows = [r for res in ex.map(image_rows, jobs) for r in res]
    sky = [r for r in rows if r["kind"] == "sky"]
    rows = [r for r in rows if r["kind"] != "sky"]
    n_drop = sum(len(r["dropped"]) for r in sky)
    L = ["# Held-out results", "",
         f"Snapshot {Path(F['json']).name} (SHA-256 {F['json_sha256']}), frozen {F['frozen_at']}; {len(stems)} images; "
         f"candidates frozen/MANIFEST.json SHA-256 {CA.sha256(CA.FROZEN / 'MANIFEST.json')[:16]}...; run {rec['ran_at']}.",
         "", ("Sky rule applied (geom_v1_1): " + f"{n_drop} pairs excluded." if args.geom_dir else
              "Sky rule NOT applied (no --geom-dir); ref_w0.5 not run; no w_union."),
         f"Earlier score runs on this snapshot: {len(prior)}.", "",
         "Pairs per image: " + ", ".join(f"{r['stem']} {r['n_pairs']}" for r in sky), ""]
    T, data = score_tables([r for r in rows if r["kind"] in ("default", "curve")], names, stems)
    W, wdata = weighted_tables(rows, list(names) + major_names, stems)
    L += ["# Weighted metrics (primary decision first)", ""] + W + ["", "# Secondary: unweighted metrics (as on the dev set)", ""] + T
    data["weighted"] = wdata
    (root / "report.md").write_text("\n".join(L) + "\n")
    (root / "report.json").write_text(json.dumps(dict(rows=rows, tables=data, sky=sky, run=rec), indent=1, default=float))
    with open(log, "a") as f:
        f.write(json.dumps(dict(at=dt.datetime.now().isoformat(timespec="seconds"), snapshot_sha256=F["json_sha256"],
                                geom=bool(args.geom_dir), report_sha256=sha256(root / "report.md"))) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- self-test
def cmd_selftest(args):
    """Two dev images under new names, their dev ISD maps (copied) and v2 pairs: the held-out chain must reproduce the
    dev per-image counts exactly. Also regenerates one ViT ISD map and reports its angle to the dev map."""
    os.environ["PAIRS_SNAPSHOT"] = "v2"          # before split_metrics / m_confusion read it at import
    import split_metrics as SM
    import pairs_score as PS
    scratch = Path(args.scratch)
    if scratch.exists():
        shutil.rmtree(scratch)
    imgs, geom = scratch / "images", scratch / "geom"
    imgs.mkdir(parents=True)
    geom.mkdir()
    src = {"taiwei_cui_070": "selftest_a", "taiwei_cui_090": "selftest_b"}
    isd_from = scratch / "isd_from"
    isd_from.mkdir()
    for s, n in src.items():
        # re-encoded without compression: same pixels, different bytes (tests the pixel-level duplicate guard)
        cv2.imwrite(str(imgs / f"{n}.tif"), cv2.imread(str(C.IMAGE_DIR / f"{s}.tif"), cv2.IMREAD_UNCHANGED),
                    [cv2.IMWRITE_TIFF_COMPRESSION, 1])
        shutil.copyfile(C.ISD_DIR / f"{s}_isd.tiff", isd_from / f"{n}_isd.tiff")
        os.symlink(C.GEOM_DIR / f"{s}.npz", geom / f"{n}.npz")
    if any(sha256(imgs / f"{n}.tif") == sha256(C.IMAGE_DIR / f"{s}.tif") for s, n in src.items()):
        raise SystemExit("self-test copies are byte-identical to the dev images; cannot test the duplicate guard")
    root = scratch / "root"
    sub = lambda *a: subprocess.run([str(C.ROOT / "run.sh"), "heldout.py", *map(str, a), "--root", str(root)], check=True, env=env())
    try:
        sub("prepare", "--images", imgs, "--isd-from", isd_from)
        raise SystemExit("FAIL: a re-encoded dev image was accepted")
    except subprocess.CalledProcessError:
        print("ok: re-encoded dev images refused")
    sub("prepare", "--images", imgs, "--isd-from", isd_from, "--selftest-allow-dev")
    d = json.loads(PS.SNAPSHOTS["v2"]["json"].read_text())
    d["pairs"] = [dict(q, image=src[q["image"]]) for q in d["pairs"] if q["image"] in src]
    d["deleted"] = []
    pj = scratch / "pairs_selftest.json"
    pj.write_text(json.dumps(d))
    sub("check", pj)
    sub("freeze", pj, "--accept-violations", "--no-autosize")        # as frozen on dev (tool A ran before the review)
    try:
        sub("freeze", pj)
        raise SystemExit("FAIL: a second freeze was allowed")
    except subprocess.CalledProcessError:
        print("ok: second freeze refused")
    sub("score", "--geom-dir", geom, "--workers", "2")
    R = json.loads((root / "report.json").read_text())["rows"]
    bad = 0
    for s, n in src.items():
        for m, dev in (("step_minus_material", "ref_nogeom"), ("phase4", "p4"), ("variant_c", "ablC"), ("step_raw", "step_raw"),
                       ("ref_w0.5", "ref_w0.5")):
            ref = {r["set"]: (r["hit"], r["n"]) for r in SM.eval_default((s, dev))}
            got = {r["set"]: (r["hit"], r["n"]) for r in R if r["kind"] == "default" and r["method"] == m and r["stem"] == n}
            for k, v in ref.items():
                if got.get(k) != v:
                    bad += 1
                    print(f"FAIL {s} {m} {k}: held-out {got.get(k)} vs dev {v}")
    print("selftest: default points identical to the dev scorer" if not bad else f"selftest: {bad} mismatches")
    # ViT reproduction of one dev ISD map
    vit = scratch / "vit"
    one = scratch / "one"
    one.mkdir()
    os.symlink(C.IMAGE_DIR / "taiwei_cui_070.tif", one / "taiwei_cui_070.tif")
    subprocess.run(["uv", "run", "--project", str(C.LOGCHROMA), "python", str(C.LOGCHROMA / "make_isd_and_logchroma.py"),
                    str(one), str(vit), "--no-preview"], check=True, env=env(), cwd=C.LOGCHROMA, stdout=subprocess.DEVNULL)
    a = C.load_isd("taiwei_cui_070").astype(np.float64)
    b = C.load_isd("taiwei_cui_070", vit).astype(np.float64)
    ang = np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))
    print(f"ViT ISD regenerated for taiwei_cui_070 vs the dev map: median {np.median(ang):.3f} deg, p99 {np.percentile(ang, 99):.3f}, "
          f"max {ang.max():.3f}")
    if bad:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sm = sub.add_parser("sample", help="once: the seeded random draw from the pool (sample.json)")
    sm.add_argument("--pool", type=Path, default=POOL_DEFAULT)
    sm.add_argument("--n", type=int, default=SAMPLE_N)
    sm.add_argument("--seed", type=int, default=SAMPLE_SEED)
    p = sub.add_parser("prepare")
    p.add_argument("--images", type=Path, help="a folder of TIFFs (self-test); held-out uses --sample")
    p.add_argument("--sample", action="store_true", help="the first n + reserve images of sample.json, in draw order")
    p.add_argument("--reserve", type=int, default=RESERVE, help=f"replacement images prepared beyond n (default {RESERVE})")
    p.add_argument("--isd-from", type=Path, help="copy existing <stem>_isd.tiff maps instead of running the ViT (self-test)")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--force", action="store_true")
    p.add_argument("--selftest-allow-dev", action="store_true", help=argparse.SUPPRESS)
    c = sub.add_parser("check")
    c.add_argument("json", type=Path)
    c.add_argument("--before", type=Path, help="the snapshot the review started from")
    c.add_argument("--review-csv", type=Path, help="the review list (t column)")
    f = sub.add_parser("freeze")
    f.add_argument("json", type=Path)
    f.add_argument("--no-autosize", action="store_true", help="freeze as annotated, without tool A")
    f.add_argument("--accept-violations", action="store_true")
    f.add_argument("--allow-modified", action="store_true", help="freeze even if frozen scorer files changed (recorded)")
    s = sub.add_parser("score")
    s.add_argument("--geom-dir", type=Path, help="geom_v1_1 npz for the held-out images (sky rule, ref_w0.5, w_union)")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--allow-modified", action="store_true", help="score even if frozen files changed (recorded)")
    sub.add_parser("freeze-scorer", help="once: frozen/SCORER_v4.json")
    t = sub.add_parser("selftest")
    t.add_argument("--scratch", type=Path, default=Path(os.environ.get(SCRATCH_ENV, "/tmp/heldout_selftest")))
    for sp in (sm, p, c, f, s):
        sp.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    args = ap.parse_args()
    dict(sample=cmd_sample, prepare=cmd_prepare, check=cmd_check, freeze=cmd_freeze, score=cmd_score, selftest=cmd_selftest,
         **{"freeze-scorer": cmd_freeze_scorer})[args.cmd](args)


if __name__ == "__main__":
    main()
