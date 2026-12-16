#!/usr/bin/env python3
"""Real-image pair annotation, v5: annotate_pairs.py (frozen in frozen/SCORER_v4.json) plus the opt-in glossy-session
options below (--session, --glossy-tag, --lightness-tag). Future test sets name a SCORER_v5 manifest covering this file.

    illumination_edge/run.sh annotate_pairs_v5.py build  [--out ...html] [--no-candidates] [--session NAME] [--glossy-tag] [--lightness-tag]
    illumination_edge/run.sh annotate_pairs_v5.py export <Downloads>/pairs_*.json [--out ...csv] [--glossy-tag] [--lightness-tag]
    (run.sh works from any directory: it resolves ../log_chromaticity and this script from its own location)

OpenCV here is headless and matplotlib is not installed, so the tool is an HTML file with no dependencies (open it in
any browser, e.g. <this repository, as a Windows path>\\illumination_edge\\outputs\\annotate\\annotate_pairs.html from Windows). It embeds, per
image, the tonemapped view (99.5th-percentile scaling, gamma 2.2), a x4-exposure view, an overlay of saturated /
near-black pixels and, unless --no-candidates, the 26 prototype boundaries from ../edges/eval/labels/dev as an
optional candidate overlay (hidden until you press c; never used for scoring). The raw uint16 pixels go to a sidecar
folder <out stem>_data/ (one lazily loaded .js per image; keep it next to the HTML): edit mode uses them for the
per-patch valid/bad counts, the plateau check and the half-size suggestion. No ISD data is put in the tool.
Work autosaves in the browser; press s to download a new pairs_<time>.json. See ANNOTATION_GUIDE.md.

export reads one or more saved JSON files and writes one CSV row per current pair:
  image, type, a_row, a_col, b_row, b_col, half,
  a_logR, a_logG, a_logB, b_logR, b_logG, b_logB     patch medians of log RGB, p = log(max(I, 1)), valid px only
  dp_R, dp_G, dp_B                                    dp = A - B
  dpar, dperp, angle_deg                              QC ONLY: ISD n at the segment midpoint; dpar = n.dp,
                                                      dperp = |dp - dpar n|, angle(dp, n) in [0, 180]
  a_n_valid, b_n_valid, a_n_bad, b_n_bad, isd_map     QC: valid / saturated-or-near-black pixels per patch
  t, half_a, half_b, n_edits                          stable pair id; per-patch half-sizes (= half unless edited
                                                      apart; then half = min); number of audit-log edits
  patch_ok, patch_flags                               optimize_patches.py QC (empty if not run)
  redundancy_group, weight, eval_subset               balance_pairs.py (empty if not run)
  review_verdict                                      the pair's last review verdict (keep / fixed / delete / relabel)
  major                                               1 if the annotator tagged the pair "major" (key M), else 0
  image_excluded                                      1 if the pair's image is excluded in the tool's image log (key X)
  glossy                                              (export --glossy-tag only) 1 if tagged "glossy surface" (key G)
  lightness                                           (export --lightness-tag only) 1 if tagged "lightness-only" (key L;
                                                      m pairs only; the tag is exported as stored)
Opt-in build options (added 2026-11-12; without them the tool behaves exactly as before):
  --session NAME  own browser storage key "pair_annot_v1__NAME" (the default key is never read); saved files carry
                  "session": NAME, and the tool refuses to restore or load pairs whose session differs or that lie on
                  images outside its list
  --glossy-tag    per-pair "G" toggle (patch pair on a glossy surface; Shift+g), saved as "glossy": true
  --lightness-tag (added 2026-11-15) per-m-pair "L" toggle (the two sides differ in lightness only, same hue; Shift+l),
                  saved as "lightness": true; refused on i / b pairs; like G otherwise (tags the pair just placed;
                  edit mode toggles the selected pair as a logged edit; shown on the overlay and in the m review)
Several JSON files may be snapshots of the same session: records are merged by t and the newest file (saved_at) wins,
so a pair edited or deleted in a later file is exported in its latest state or not at all. Deleted pairs are never
exported; their count is reported. Pairs are never rejected or filtered by ISD agreement. Candidate verdicts go to
<out stem>_candidates.csv. The exporter only writes CSV files and refuses to write over an input file.
"""

import argparse
import base64
import csv
import datetime as dt
import json
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

import common as C

CAND_LABELS = C.CODEBASE / "edges" / "eval" / "labels" / "dev"
CAND_GT = C.CODEBASE / "edges" / "eval" / "results" / "dev" / "gt"


def dark_floor(noise):
    """Per-channel near-black threshold: 5 sigma_read, at least 64 DN."""
    return [max(64.0, 5 * float(np.sqrt(r2))) for _, r2 in noise]


def bad_masks(img, noise):
    """Saturated (any channel >= 65000) and near-black (any channel below its dark_floor)."""
    sat = np.any(img >= C.SAT, -1)
    dark = np.any(img.astype(np.float64) < np.array(dark_floor(noise)), -1) & ~sat
    return sat, dark


def b64png(arr, ext=".png", params=()):
    ok, buf = cv2.imencode(ext, arr, list(params))
    if not ok:
        raise RuntimeError("encode failed")
    mime = "image/png" if ext == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.tobytes()).decode()


def rgba(mask, color):
    out = np.zeros(mask.shape + (4,), np.uint8)
    out[mask] = (color[2], color[1], color[0], 255)        # cv2 writes BGRA
    return out


def raw_js(stem, img):
    """Sidecar script holding the raw uint16 RGB image, losslessly packed: horizontal differences (mod 2^16) per
    channel, split into a high-byte plane and a low-byte plane, zlib-compressed, base64. Decoded in the tool."""
    d = np.diff(img.astype(np.int32), axis=1, prepend=0) & 0xFFFF
    blob = zlib.compress((d >> 8).astype(np.uint8).tobytes() + (d & 255).astype(np.uint8).tobytes(), 6)
    return f'(window.RAW_B64 = window.RAW_B64 || {{}})[{json.dumps(stem)}] = "{base64.b64encode(blob).decode()}";\n'


def load_candidates(stem, shape):
    p = CAND_LABELS / f"{stem}.json"
    if not p.exists():
        return [], None
    lab = json.loads(p.read_text())
    cands = [dict(idx=i + 1, dark_seed=b["dark_seed"], lit_seed=b["lit_seed"], roi=b["roi"])
             for i, b in enumerate(lab.get("boundaries", []))]
    overlay = None
    g = CAND_GT / f"{stem}.npz"
    if g.exists():
        gt = np.load(g)["GT"].astype(bool)
        if gt.shape == tuple(shape[:2]):
            overlay = b64png(rgba(cv2.dilate(gt.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0, (255, 0, 255)))
    return cands, overlay


def build(args):
    paths = C.list_images(args.images)
    if args.stems:                       # in the order given (held-out: the seeded draw order)
        by = {p.stem: p for p in paths}
        missing = [s for s in args.stems if s not in by]
        if missing:
            sys.exit(f"--stems not found in {args.images}: {missing}")
        paths = [by[s] for s in args.stems]
    raw_dir = args.out.with_name(args.out.stem + "_data")
    raw_dir.mkdir(parents=True, exist_ok=True)
    images = []
    for p in paths:
        img = C.load_rgb(p)
        noise = C.estimate_noise_robust(img)
        sat, dark = bad_masks(img, noise)
        bad = np.zeros(img.shape[:2] + (4,), np.uint8)
        bad[sat] = (0, 0, 255, 255)            # red (BGRA)
        bad[dark] = (255, 128, 0, 255)         # blue
        entry = dict(stem=p.stem, H=img.shape[0], W=img.shape[1],
                     base=b64png(C.tone(img)[..., ::-1]), x4=b64png(C.tone(img, gain=4.0)[..., ::-1]),
                     bad=b64png(bad), sat_frac=round(float(sat.mean()), 5), dark_frac=round(float(dark.mean()), 5),
                     floor=[round(f, 3) for f in dark_floor(noise)], cands=[], cand=None)
        if not args.no_candidates:
            entry["cands"], entry["cand"] = load_candidates(p.stem, img.shape)
        (raw_dir / f"{p.stem}.js").write_text(raw_js(p.stem, img))
        images.append(entry)
        print(f"{p.stem}: saturated {sat.mean():.2%}, near-black {dark.mean():.2%}, {len(entry['cands'])} candidates")
    build_id = dt.datetime.now().strftime("%Y%m%d%H%M%S")
    data = dict(images=images, build_id=build_id, has_candidates=not args.no_candidates,
                image_dir=str(args.images), raw_dir=raw_dir.name, session=args.session or "", glossy_tag=bool(args.glossy_tag),
                lightness_tag=bool(args.lightness_tag),
                defaults=dict(half=4, hit_px=6, plateau_shift=args.plateau_shift, plateau_tol=args.plateau_tol,
                              suggest_max=4, targets=dict(i=args.targets[0], m=args.targets[1])))
    html = HTML.replace("__DATA__", json.dumps(data)).replace("__TITLE__", "Pair annotator")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    side = sum(f.stat().st_size for f in raw_dir.glob("*.js")) / 1e6
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB) + {raw_dir.name}/ ({side:.1f} MB), "
          f"build {build_id}")


def patch_stats(p, valid, bad, r, c, h):
    H, W = valid.shape
    r0, r1, c0, c1 = max(r - h, 0), min(r + h + 1, H), max(c - h, 0), min(c + h + 1, W)
    v = valid[r0:r1, c0:c1]
    med = np.median(p[r0:r1, c0:c1][v], axis=0) if v.any() else np.full(3, np.nan)
    return med, int(v.sum()), int(bad[r0:r1, c0:c1].sum())


EXCLUDED = {}


def merge_sessions(files):
    """Merge saved JSON files by pair id t; the newest file (saved_at, then command-line order) wins per t.
    Returns current pairs, deleted pairs, candidate verdicts and the number of superseded records."""
    docs = []
    for order, f in enumerate(files):
        d = json.loads(Path(f).read_text())
        docs.append((d.get("saved_at", ""), order, str(f), d))
    docs.sort(key=lambda x: (x[0], x[1]))
    latest, keys, superseded, verdicts = {}, [], 0, {}
    for _, _, f, d in docs:
        for kind in ("pairs", "deleted"):
            for j, q in enumerate(d.get(kind, [])):
                key = q.get("t") or f"{f}#{kind}{j}"
                if key in latest:
                    superseded += 1
                else:
                    keys.append(key)
                latest[key] = (kind, q)
        for v in d.get("candidates", []):
            verdicts[(v.get("image"), v.get("idx"))] = v
        for e in d.get("image_log", []):
            EXCLUDED[e["image"]] = e["action"] == "exclude"           # newest file last: its actions win
    pairs = [latest[k][1] for k in keys if latest[k][0] == "pairs"]
    deleted = [latest[k][1] for k in keys if latest[k][0] == "deleted"]
    return pairs, deleted, list(verdicts.values()), superseded


def export(args):
    ins = {Path(f).resolve() for f in args.json}
    for out in (args.out, args.out.with_name(args.out.stem + "_candidates.csv")):
        if out.resolve() in ins or out.suffix.lower() == ".json":
            sys.exit(f"refusing to write {out}: it is an input JSON file (or has a .json suffix)")
    pairs, deleted, verdicts, superseded = merge_sessions(args.json)
    cache = {}
    rows = []
    for q in pairs:
        stem = q["image"]
        if stem not in cache:
            src = next((p for p in C.list_images(args.images) if p.stem == stem), None)
            if src is None:
                sys.exit(f"image {stem} not found in {args.images}")
            img = C.load_rgb(src)
            sat, dark = bad_masks(img, C.estimate_noise_robust(img))
            cache[stem] = (C.log_rgb(img), C.valid_mask(img), sat | dark,
                           C.load_isd(stem, args.isd_dir, img.shape).astype(np.float64))
        p, valid, bad, isd = cache[stem]
        ha, hb = int(q.get("half_a", q["half"])), int(q.get("half_b", q["half"]))
        ma, na, ba = patch_stats(p, valid, bad, int(q["a_row"]), int(q["a_col"]), ha)
        mb, nb, bb = patch_stats(p, valid, bad, int(q["b_row"]), int(q["b_col"]), hb)
        dp = ma - mb
        mr, mc = int(round((q["a_row"] + q["b_row"]) / 2)), int(round((q["a_col"] + q["b_col"]) / 2))
        n = isd[mr, mc] / np.linalg.norm(isd[mr, mc])
        dpar = float(n @ dp)
        dperp = float(np.sqrt(max(dp @ dp - dpar ** 2, 0.0)))
        ang = float(np.degrees(np.arctan2(dperp, dpar)))
        rows.append(dict(image=stem, type=q["type"], a_row=q["a_row"], a_col=q["a_col"], b_row=q["b_row"],
                         b_col=q["b_col"], half=min(ha, hb),
                         **{f"a_log{c}": round(float(ma[i]), 5) for i, c in enumerate("RGB")},
                         **{f"b_log{c}": round(float(mb[i]), 5) for i, c in enumerate("RGB")},
                         **{f"dp_{c}": round(float(dp[i]), 5) for i, c in enumerate("RGB")},
                         dpar=round(dpar, 5), dperp=round(dperp, 5), angle_deg=round(ang, 3),
                         a_n_valid=na, b_n_valid=nb, a_n_bad=ba, b_n_bad=bb, isd_map=Path(args.isd_dir).name,
                         t=q.get("t", ""), half_a=ha, half_b=hb, n_edits=len(q.get("edits", [])),
                         patch_ok=q.get("patch_ok", ""), patch_flags=" | ".join(q.get("patch_flags") or []),
                         redundancy_group=q.get("redundancy_group", ""),
                         weight=round(float(q["weight"]), 6) if q.get("weight") is not None else "",
                         eval_subset=q.get("eval_subset", ""),
                         review_verdict=(q.get("review_verdicts") or [{}])[-1].get("verdict", ""),
                         major=int(bool(q.get("major"))), image_excluded=int(bool(EXCLUDED.get(stem))),
                         **({"glossy": int(bool(q.get("glossy")))} if args.glossy_tag else {}),
                         **({"lightness": int(bool(q.get("lightness")))} if args.lightness_tag else {})))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(args.out, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    vpath = args.out.with_name(args.out.stem + "_candidates.csv")
    if verdicts:
        with open(vpath, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=["image", "idx", "verdict", "dark_seed", "lit_seed", "roi"])
            wr.writeheader()
            for v in verdicts:
                wr.writerow({k: (json.dumps(v[k]) if isinstance(v.get(k), list) else v.get(k)) for k in wr.fieldnames})
    by = {}
    for r in rows:
        by.setdefault(r["image"], {}).setdefault(r["type"], 0)
        by[r["image"]][r["type"]] += 1
    n_edited = sum(1 for q in pairs if q.get("edits"))
    print(f"{len(rows)} pairs from {len(args.json)} file(s) -> {args.out}"
          + (f"; {len(verdicts)} candidate verdicts -> {vpath}" if verdicts else ""))
    ex = sorted(k for k, v in EXCLUDED.items() if v)
    if ex:
        print(f"  excluded images (logged in the tool): {', '.join(ex)}; their pairs are exported with image_excluded=1")
    print(f"  edited: {n_edited} of the exported pairs; deleted: {len(deleted)} (not exported)"
          + (f"; {superseded} older records superseded by a newer file (merged by t)" if superseded else ""))
    for stem, cnt in sorted(by.items()):
        print(f"  {stem}: " + " ".join(f"{k}={v}" for k, v in sorted(cnt.items())))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the HTML tool and its pixel-data sidecar folder")
    b.add_argument("--images", type=Path, default=C.IMAGE_DIR)
    b.add_argument("--out", type=Path, default=C.OUT / "annotate" / "annotate_pairs.html")
    b.add_argument("--no-candidates", action="store_true",
                   help="don't embed the 26 prototype boundaries (../edges/eval/labels/dev) at all")
    b.add_argument("--plateau-shift", type=int, default=3,
                   help="edit mode: px a patch is moved away from the edge for the plateau check (default 3)")
    b.add_argument("--plateau-tol", type=float, default=0.10,
                   help="edit mode: plateau change / |step| above this is flagged and fails the g suggestion "
                        "(default 0.10)")
    b.add_argument("--stems", nargs="*", help="only these images, in this order")
    b.add_argument("--targets", nargs=2, type=int, default=[10, 5], metavar=("I", "M"),
                   help="per-image minimum i and m pair counts shown in the top bar (default 10 5; held-out 15 15)")
    b.add_argument("--session", default="", help="own storage key and load guard (see the docstring); default: the shared key")
    b.add_argument("--glossy-tag", action="store_true", help="enable the per-pair G (glossy surface) toggle")
    b.add_argument("--lightness-tag", action="store_true", help="enable the per-m-pair L (lightness-only) toggle")
    e = sub.add_parser("export", help="saved JSON -> CSV")
    e.add_argument("json", nargs="+", type=Path)
    e.add_argument("--images", type=Path, default=C.IMAGE_DIR)
    e.add_argument("--isd-dir", type=Path, default=C.ISD_DIR,
                   help="ISD maps for the QC columns (default resize-512; outputs/isd_fullres for full-res)")
    e.add_argument("--out", type=Path, default=C.OUT / "annotate" / "pairs.csv")
    e.add_argument("--glossy-tag", action="store_true", help="add the glossy column (tools built with --glossy-tag)")
    e.add_argument("--lightness-tag", action="store_true", help="add the lightness column (tools built with --lightness-tag)")
    args = ap.parse_args()
    build(args) if args.cmd == "build" else export(args)


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#111;--panel:#222;--fg:#ddd;--dim:#999;--acc:#ffcc00}
html,body{margin:0;height:100%;background:var(--bg);color:var(--fg);font:13px system-ui,sans-serif;overflow:hidden}
#bar{position:fixed;top:0;left:0;right:0;height:28px;background:var(--panel);display:flex;gap:14px;align-items:center;
 padding:0 8px;white-space:nowrap;overflow:hidden;z-index:2}
#bar button,#bar label{font:inherit;color:var(--fg);background:#333;border:1px solid #555;border-radius:3px;padding:1px 6px;cursor:pointer}
#bar input[type=file]{display:none}
#cv{position:fixed;top:28px;left:0;cursor:crosshair}
#status{position:fixed;bottom:0;left:0;right:0;height:22px;line-height:22px;background:var(--panel);padding:0 8px;
 white-space:nowrap;overflow:hidden;z-index:2}
#help{position:fixed;top:36px;right:10px;background:rgba(20,20,20,.94);border:1px solid #555;padding:10px 14px;
 max-width:520px;display:none;z-index:3;line-height:1.5}
#info{position:fixed;left:8px;bottom:30px;background:rgba(20,20,20,.92);border:1px solid #555;padding:6px 10px;
 max-width:620px;display:none;z-index:3;line-height:1.45}
.k{color:var(--acc);font-family:ui-monospace,monospace}
.warn{color:#ff7a59}.ok{color:#7dd87d}.dim{color:var(--dim)}.acc{color:var(--acc)}
.editon{background:#a0522d;color:#fff;padding:1px 6px;border-radius:3px;font-weight:bold}
#toast{position:fixed;left:50%;top:40px;transform:translateX(-50%);background:#333;border:1px solid #666;padding:6px 12px;
 border-radius:4px;display:none;z-index:4}
</style></head><body>
<div id="bar"><b id="title"></b><span id="counts"></span><span id="mode"></span>
 <button id="editbtn">edit (E)</button>
 <label>load JSON<input type="file" id="load" accept=".json,application/json"></label>
 <label>load review CSV<input type="file" id="loadcsv" accept=".csv,text/csv"></label>
 <button id="revclose" style="display:none">close review</button>
 <input id="goto" type="text" placeholder="go to pair t (Enter)" size="20" title="type a pair id t and press Enter">
 <button id="savebtn">save (s)</button><button id="helpbtn">help (h)</button></div>
<canvas id="cv"></canvas>
<div id="status"></div><div id="toast"></div><div id="info"></div>
<div id="help">
<b>Pairs</b>: click side <b>A</b>, then side <b>B</b>, then label the pair:<br>
<span class="k">i</span> illumination (A lit, B shadow, same material) &nbsp;
<span class="k">m</span> material (same illumination, different materials) &nbsp; <span class="k">b</span> both<br>
<span class="k">[</span> / <span class="k">]</span> patch half-size (default 4 px) &nbsp;
<span class="k">u</span> undo &nbsp; <span class="k">Esc</span> clear A/B &nbsp; <span class="k">s</span> save JSON &nbsp;
<span class="k">X</span> (Shift+x) exclude / include this image (held-out inclusion check; logged) &nbsp;
<span class="k">M</span> (Shift+m) tag the pair just placed as <b>major</b> (optional; edit mode: toggles the selected pair, logged)<br>
<span class="k">G</span> (Shift+g; glossy-tag builds only) tag the pair just placed as on a <b>glossy surface</b> (edit mode: toggles, logged)<br>
<span class="k">L</span> (Shift+l; lightness-tag builds only) tag the <b>m</b> pair just placed as <b>lightness-only</b> (the two sides differ in
lightness only, same hue; m pairs only; edit mode and m review: toggles, logged)<br>
<b>View</b>: wheel zoom &nbsp; right-, middle- or shift-drag pan &nbsp; <span class="k">f</span> fit
&nbsp; <span class="k">e</span> x4 exposure &nbsp; <span class="k">x</span> bad pixels (red saturated, blue near-black)
&nbsp; <span class="k">n</span>/<span class="k">p</span> next/previous image (with a review list loaded: next/previous
listed pair; <span class="k">N</span>/<span class="k">P</span> = image)<br>
<b>Candidates</b> (prototype boundaries, unverified): <span class="k">c</span> show/hide; with the cursor in a candidate
box: <span class="k">1</span> true illumination edge, <span class="k">2</span> partly, <span class="k">3</span> not illumination,
<span class="k">0</span> clear.<br>
<b>Edit mode</b> (<span class="k">E</span> = Shift+e toggles): click within 6 px of a pair, or
<span class="k">Tab</span>/<span class="k">Shift+Tab</span>; <span class="k">Esc</span> deselects.
On the selected pair: <span class="k">i m b</span> set type, <span class="k">t</span> cycle type,
<span class="k">w</span> swap A/B, <span class="k">[ ]</span> half (both), <span class="k">Alt+[ ]</span> half (active end),
<span class="k">a</span>/<span class="k">z</span> active end A/B, arrows nudge 1 px (Shift 5), drag a patch,
<span class="k">Del</span> delete, <span class="k">g</span> suggest a half-size (<span class="k">Enter</span> applies),
<span class="k">u</span> undo any edit, <span class="k">r</span> restore the last deleted pair here (or the listed one).<br>
<b>QC navigation</b>: <span class="k">v</span> / <span class="k">V</span> next / previous pair with a <b>hard violation</b>
(half-size &lt; 2, a patch leaving the image, bad pixels in a patch: the same rules as glossy_annot.py check), selected and zoomed,
with the violation shown in a banner; the <b>go to pair t</b> box (top bar) jumps to any pair id. A hard_violations_*.csv can also be
loaded as a review list (load review CSV; <span class="k">n</span>/<span class="k">p</span>).<br>
<b>m-pair review</b>: <span class="k">j</span> / <span class="k">J</span> next / previous <b>m</b> pair (per image, in order), selected and
zoomed in edit mode, with large <b>A</b> / <b>B</b> labels and a <b>G</b> badge when tagged glossy (<b>L</b> badge: lightness-only); <span class="k">G</span> toggles the glossy
tag, <span class="k">L</span> the lightness-only tag (lightness-tag builds) and <span class="k">w</span> swaps A and B (both logged; the swap exchanges both patches and their sizes).<br>
<b>Review verdicts</b> (review list loaded, listed pair selected): <span class="k">k</span> keep, <span class="k">f</span> fixed
(after an edit), <span class="k">d</span> delete; relabelling with <span class="k">i m b t</span> is logged as a verdict too.
In review mode <span class="k">F</span> (Shift+f) fits the view.
Plateau = change of the patch median when moved 3 px away from the edge, as a fraction of the step |&Delta;p|.<br>
Targets per image: 10-20 <b>i</b>, 5-10 <b>m</b>. Work autosaves in this browser; <b>s</b> downloads a new JSON.
Drop a .json or .csv file on the window to load it. See ANNOTATION_GUIDE.md.</div>
<pre id="selftest" style="display:none;position:fixed;top:30px;left:10px;background:#000;color:#0f0;z-index:9;max-height:90%;overflow:auto"></pre>
<script>const DATA = __DATA__;</script>
<script>
"use strict";
const cv = document.getElementById("cv"), ctx = cv.getContext("2d");
const SESSION = DATA.session || "";
const KEY = SESSION ? "pair_annot_v1__" + SESSION : "pair_annot_v1", RKEY = KEY + "_review", DEF = DATA.defaults;
const TGT = DEF.targets || {i: 10, m: 5};
const S = {i: 0, half: DEF.half, x4: false, bad: false, cand: false, a: null, b: null,
           pairs: [], deleted: [], verdicts: {}, views: {}, mouse: null, test: location.hash === "#selftest",
           rt: location.hash === "#roundtrip",
           edit: false, selT: null, active: "a", undo: [], co: null, suggest: null, review: null, revDel: null,
           loadedFrom: [], lastSave: "", lastBlob: null, session: Date.now(), imgLog: []};
const TYPE_COL = {i: "#ffd400", m: "#00e5ff", b: "#ff4dff"};
const VER_COL = {0: "#ffffff", 1: "#46e846", 2: "#ffd400", 3: "#ff4d4d"};
const TYPES = ["i", "m", "b"];
const FIELDS = ["type", "a_row", "a_col", "b_row", "b_col", "half", "half_a", "half_b", "major", "glossy", "lightness"];
const imgs = DATA.images.map(() => ({}));
const RAW = {};
const esc = s => String(s).replace(/[&<>"]/g, ch => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[ch]));

function im() { return DATA.images[S.i]; }
function imgOf(stem) { return DATA.images.find(d => d.stem === stem); }
function getImg(kind) {
  const slot = imgs[S.i];
  if (!slot[kind] && im()[kind]) { const o = new Image(); o.onload = draw; o.src = im()[kind]; slot[kind] = o; }
  return slot[kind] && slot[kind].complete ? slot[kind] : null;
}
function view() {
  if (!S.views[S.i]) fit();
  return S.views[S.i];
}
function fit() {
  const d = im(), s = Math.min(cv.width / d.W, cv.height / d.H);
  S.views[S.i] = {s: s, ox: (cv.width - d.W * s) / 2, oy: (cv.height - d.H * s) / 2};
}
function resize() { cv.width = innerWidth; cv.height = innerHeight - 50; draw(); }
function toImg(ex, ey) {
  const r = cv.getBoundingClientRect(), v = view();
  return {x: (ex - r.left - v.ox) / v.s, y: (ey - r.top - v.oy) / v.s};
}
function scr(x, y) { const v = view(); return [v.ox + x * v.s, v.oy + y * v.s]; }

// ---- raw pixels (sidecar <raw_dir>/<stem>.js, loaded on demand) for patch statistics
function ensureRaw(stem) {
  if (RAW[stem]) return RAW[stem].p;
  const slot = RAW[stem] = {state: "loading", data: null};
  slot.p = new Promise(res => {
    const done = st => { slot.state = st; res(slot); draw(); };
    const el = document.createElement("script");
    el.src = DATA.raw_dir + "/" + encodeURIComponent(stem) + ".js";
    el.onerror = () => done("missing (" + DATA.raw_dir + "/ not next to the HTML?)");
    el.onload = async () => {
      try {
        const b64 = window.RAW_B64[stem]; delete window.RAW_B64[stem];
        const bin = atob(b64), u8 = new Uint8Array(bin.length);
        for (let k = 0; k < bin.length; k++) u8[k] = bin.charCodeAt(k);
        const ds = new Blob([u8]).stream().pipeThrough(new DecompressionStream("deflate"));
        const buf = new Uint8Array(await new Response(ds).arrayBuffer());
        const d = imgOf(stem), n = d.H * d.W * 3, v = new Uint16Array(n);
        if (buf.length !== 2 * n) throw new Error("size mismatch");
        for (let r = 0; r < d.H; r++) for (let ch = 0; ch < 3; ch++) {
          let acc = 0;
          for (let c = 0; c < d.W; c++) { const k = (r * d.W + c) * 3 + ch; acc = (acc + ((buf[k] << 8) | buf[n + k])) & 0xFFFF; v[k] = acc; }
        }
        slot.data = v; done("ready");
      } catch (err) { done("error: " + err); }
    };
    document.head.appendChild(el);
  });
  return slot.p;
}
function raw(stem) { if (!RAW[stem]) ensureRaw(stem); return RAW[stem].state === "ready" ? RAW[stem].data : null; }
function median(a) { if (!a.length) return NaN; a.sort((x, y) => x - y); const m = a.length >> 1; return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2; }
// same definitions as the exporter: valid = all channels in (0, 65000); bad = saturated (any >= 65000) or
// near-black (any below the per-channel floor); median of log(max(I, 1)) over valid pixels
function patchStats(stem, r, c, h) {
  const v = raw(stem), d = imgOf(stem);
  if (!v) return null;
  const r0 = Math.max(r - h, 0), r1 = Math.min(r + h + 1, d.H), c0 = Math.max(c - h, 0), c1 = Math.min(c + h + 1, d.W);
  const L = [[], [], []]; let nValid = 0, nBad = 0;
  for (let rr = r0; rr < r1; rr++) for (let cc = c0; cc < c1; cc++) {
    const k = (rr * d.W + cc) * 3, x = [v[k], v[k + 1], v[k + 2]];
    const sat = x.some(y => y >= 65000), dark = !sat && x.some((y, ch) => y < d.floor[ch]);
    if (sat || dark) nBad++;
    if (x.every(y => y > 0 && y < 65000)) { nValid++; for (let ch = 0; ch < 3; ch++) L[ch].push(Math.log(Math.max(x[ch], 1))); }
  }
  return {med: nValid ? L.map(median) : null, nValid, nBad, full: (2 * h + 1) ** 2};
}
const dist3 = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
// plateau: move each patch plateau_shift px further from the edge (along the A-B line) and compare medians
function plateau(q, ha, hb) {
  ha = ha ?? hA(q); hb = hb ?? hB(q);
  const d = imgOf(q.image), sh = DEF.plateau_shift;
  const sA = patchStats(q.image, q.a_row, q.a_col, ha), sB = patchStats(q.image, q.b_row, q.b_col, hb);
  if (!sA || !sB) return null;
  const dr = q.a_row - q.b_row, dc = q.a_col - q.b_col, len = Math.hypot(dr, dc) || 1;
  const cl = (x, n) => Math.min(Math.max(x, 0), n - 1);
  const sA2 = patchStats(q.image, cl(Math.round(q.a_row + sh * dr / len), d.H), cl(Math.round(q.a_col + sh * dc / len), d.W), ha);
  const sB2 = patchStats(q.image, cl(Math.round(q.b_row - sh * dr / len), d.H), cl(Math.round(q.b_col - sh * dc / len), d.W), hb);
  const step = sA.med && sB.med ? dist3(sA.med, sB.med) : NaN;
  const pA = sA.med && sA2.med ? dist3(sA2.med, sA.med) / step : NaN;
  const pB = sB.med && sB2.med ? dist3(sB2.med, sB.med) / step : NaN;
  return {sA, sB, sA2, sB2, step, pA, pB};
}
function patchOk(s) { return s && s.nBad === 0 && s.nValid === s.full; }
function suggestHalf(q) {   // largest h <= suggest_max with both patches fully valid and on a plateau
  for (let h = DEF.suggest_max; h >= 1; h--) {
    const p = plateau(q, h, h);
    if (p && patchOk(p.sA) && patchOk(p.sB) && p.pA <= DEF.plateau_tol && p.pB <= DEF.plateau_tol) return h;
  }
  return null;
}

// ---- pairs, selection and the edit log
const hA = q => q.half_a ?? q.half, hB = q => q.half_b ?? q.half;
const clampH = h => Math.min(25, Math.max(1, h));
function setHalves(q, a, b) {
  a = clampH(a); b = clampH(b);
  if (a === b) { q.half = a; delete q.half_a; delete q.half_b; } else { q.half = Math.min(a, b); q.half_a = a; q.half_b = b; }
}
function maxT() { let m = 0; for (const q of S.pairs) m = Math.max(m, q.t || 0); for (const q of S.deleted) m = Math.max(m, q.t || 0); return m; }
function newT() { return Math.max(Date.now(), maxT() + 1); }
function selPair() { return S.selT == null ? null : S.pairs.find(q => q.t === S.selT) || null; }
function imgPairs() { const st = im().stem; return S.pairs.filter(q => q.image === st); }
function select(q, end) { S.selT = q ? q.t : null; S.active = end || "a"; S.suggest = null; S.revDel = null; S.co = null; draw(); }
function snap() { return JSON.stringify({pairs: S.pairs, deleted: S.deleted, selT: S.selT, active: S.active}); }
function pushUndo(label) { S.undo.push({s: snap(), label}); if (S.undo.length > 1000) S.undo.shift(); }
function undoEdit() {
  const u = S.undo.pop();
  if (!u) { toast("nothing to undo"); return; }
  const o = JSON.parse(u.s);
  S.pairs = o.pairs; S.deleted = o.deleted; S.selT = o.selT; S.active = o.active;
  S.co = null; S.suggest = null; S.revDel = null; autosave(); toast("undid " + u.label); draw();
}
const pick = q => Object.fromEntries(FIELDS.map(f => [f, q[f] ?? null]));
function logEdit(q, op, before, at) {   // append {op, at, before, after} with only the changed fields; false if none
  const after = pick(q), ch = FIELDS.filter(f => before[f] !== after[f]);
  if (!ch.length) return false;
  (q.edits = q.edits || []).push({op, at, before: Object.fromEntries(ch.map(f => [f, before[f]])),
                                  after: Object.fromEntries(ch.map(f => [f, after[f]]))});
  return true;
}
// one edit = one undo step and one audit entry; consecutive nudges of the same endpoint within 1.5 s are merged
function edit(op, fn, coKey) {
  const q = selPair();
  if (!q) { toast("select a pair first: click it or press Tab"); return false; }
  const now = Date.now(), at = new Date(now).toISOString(), before = pick(q), last = q.edits && q.edits[q.edits.length - 1];
  const co = coKey && S.co && S.co.t === q.t && S.co.key === coKey && now - S.co.time < 1500 &&
             S.undo.length === S.co.depth && last && last.op === op;
  if (!co) pushUndo(op);
  fn(q);
  const after = pick(q);
  if (FIELDS.every(f => before[f] === after[f])) { if (!co) S.undo.pop(); draw(); return false; }
  if (co) {
    for (const f of FIELDS) if (before[f] !== after[f] && !(f in last.before)) last.before[f] = before[f];
    last.after = Object.fromEntries(Object.keys(last.before).map(f => [f, after[f]]));
    last.at = at; last.n = (last.n || 1) + 1;
    if (Object.keys(last.before).every(f => last.before[f] === last.after[f])) q.edits.pop();
  } else logEdit(q, op, before, at);
  if (q.edits && !q.edits.length) delete q.edits;
  S.co = coKey ? {t: q.t, key: coKey, time: now, depth: S.undo.length} : null;
  S.suggest = null; autosave(); draw(); return true;
}
function setEnd(q, end, r, c) {
  const d = imgOf(q.image);
  r = Math.min(Math.max(r, 0), d.H - 1); c = Math.min(Math.max(c, 0), d.W - 1);
  if (end === "a") { q.a_row = r; q.a_col = c; } else { q.b_row = r; q.b_col = c; }
}
function nudge(dr, dc) {
  edit("move", q => setEnd(q, S.active, q[S.active + "_row"] + dr, q[S.active + "_col"] + dc), "nudge-" + S.active);
}
function swapAB() {
  edit("swap", q => { [q.a_row, q.b_row] = [q.b_row, q.a_row]; [q.a_col, q.b_col] = [q.b_col, q.a_col]; setHalves(q, hB(q), hA(q)); });
}
function delPair(q, op) {   // move to S.deleted (never dropped); caller has pushed the undo snapshot
  const k = S.pairs.indexOf(q), at = new Date().toISOString();
  S.pairs.splice(k, 1);
  (q.edits = q.edits || []).push({op, at});
  q.deleted_at = at; q.deleted_index = k;
  S.deleted.push(q);
  if (S.selT === q.t) S.selT = null;
}
function restoreDeleted() {
  let k = -1;
  if (S.revDel != null) k = S.deleted.findIndex(q => q.t === S.revDel);
  else for (let j = S.deleted.length - 1; j >= 0; j--) if (S.deleted[j].image === im().stem) { k = j; break; }
  if (k < 0) { toast("no deleted pair on this image"); return; }
  pushUndo("restore");
  const q = S.deleted.splice(k, 1)[0], at = new Date().toISOString();
  q.edits.push({op: "restore", at, before: {deleted_at: q.deleted_at}});
  const idx = Math.min(q.deleted_index ?? S.pairs.length, S.pairs.length);
  delete q.deleted_at; delete q.deleted_index;
  S.pairs.splice(idx, 0, q);
  if (!S.edit) setEdit(true);
  if (q.image !== im().stem) S.i = DATA.images.findIndex(d => d.stem === q.image);
  select(q); autosave(); toast(`restored ${q.type} pair t=${q.t}`);
}
function cycle(dir) {
  const L = imgPairs();
  if (!L.length) { toast("no pairs on this image"); return; }
  const k = L.findIndex(q => q.t === S.selT);
  const q = L[k < 0 ? (dir > 0 ? 0 : L.length - 1) : (k + dir + L.length) % L.length];
  select(q); ensureVisible(q);
}
// ---- QC navigation (2026-11-14): hard violations as glossy_annot.py check / heldout.check (MIN_HALF 2), go to pair t
const MIN_HALF = 2;
function hardOf(q) {   // list of violation texts; null if the bad-pixel check needs pixel data that is still loading
  const d = imgOf(q.image), ha = hA(q), hb = hB(q), out = [];
  if (Math.min(ha, hb) < MIN_HALF) out.push(`half-size ${ha}/${hb} < ${MIN_HALF}`);
  for (const [e, r, c, h] of [["A", q.a_row, q.a_col, ha], ["B", q.b_row, q.b_col, hb]])
    if (r - h < 0 || c - h < 0 || r + h >= d.H || c + h >= d.W) out.push(`patch ${e} leaves the image`);
  if (!raw(q.image)) return out.length ? out : null;
  const sa = patchStats(q.image, q.a_row, q.a_col, ha), sb = patchStats(q.image, q.b_row, q.b_col, hb);
  if (sa.nBad || sb.nBad) out.push(`bad pixels in the patches (A ${sa.nBad}, B ${sb.nBad})`);
  return out;
}
function orderedPairs(filter) {   // images in build order, pairs in list order within an image
  const L = [];
  for (const d of DATA.images) for (const q of S.pairs) if (q.image === d.stem && (!filter || filter(q))) L.push(q);
  return L;
}
function goPair(q, del) {
  const ii = DATA.images.findIndex(d => d.stem === q.image);
  if (ii < 0) { toast(`image ${q.image} is not in this build`); return false; }
  if (!S.edit) setEdit(true);
  if (ii !== S.i) { S.i = ii; S.a = S.b = null; }
  zoomTo(q); ensureRaw(q.image);
  if (del) { S.selT = null; S.suggest = null; S.revDel = q.t; draw(); } else select(q);
  return true;
}
function nextViolation(dir) {
  const L = orderedPairs();
  if (!L.length) { toast("no pairs"); return; }
  const cur = selPair();
  let k = cur ? L.findIndex(q => q.t === cur.t) : -1;
  if (k < 0) { const j = L.findIndex(q => DATA.images.findIndex(d => d.stem === q.image) >= S.i); k = dir > 0 ? (j < 0 ? L.length : j) - 1 : (j < 0 ? L.length : j); }
  for (let n = 0; n < L.length; n++) {
    k += dir;
    if (k < 0 || k >= L.length) { toast(dir > 0 ? "no further pair with a hard violation" : "no earlier pair with a hard violation"); S.viol = null; draw(); return; }
    const v = hardOf(L[k]);
    if (v === null) { ensureRaw(L[k].image); toast(`loading pixel data for ${L[k].image} (bad-pixel check); press ${dir > 0 ? "v" : "V"} again`); return; }
    if (v.length) { S.mrev = false; S.viol = {t: L[k].t, text: v.join("; ")}; goPair(L[k]); toast(`${L[k].type} pair t=${L[k].t}: ${S.viol.text}`); return; }
  }
}
function gotoT(t) {
  let q = S.pairs.find(x => x.t === t), del = false;
  if (!q) { q = S.deleted.find(x => x.t === t); del = !!q; }
  if (!q) { toast(`t=${t} is not among the loaded pairs`); return false; }
  S.mrev = false; const v = del ? null : hardOf(q);
  S.viol = v && v.length ? {t: q.t, text: v.join("; ")} : null;
  goPair(q, del); toast(`${del ? "deleted " : ""}${q.type} pair t=${q.t}` + (S.viol ? `: ${S.viol.text}` : ""));
  return true;
}
// ---- m-pair review (2026-11-14): step through m pairs only, per image, in order
function mStep(dir) {
  const L = orderedPairs(q => q.type === "m");
  if (!L.length) { toast("no m pairs"); return; }
  const cur = selPair();
  let k = cur && cur.type === "m" ? L.findIndex(q => q.t === cur.t) : -1;
  if (k < 0) { const j = L.findIndex(q => DATA.images.findIndex(d => d.stem === q.image) >= S.i); k = dir > 0 ? (j < 0 ? L.length : j) - 1 : (j < 0 ? L.length : j); }
  k += dir;
  if (k < 0 || k >= L.length) { toast(dir > 0 ? "last m pair" : "first m pair"); return; }
  S.mrev = true; S.viol = null; goPair(L[k]);
}
function bigLabel(r, c, h, txt, col) {
  const [x0, y0] = scr(c - h, r - h);
  ctx.font = "bold 22px system-ui"; ctx.lineWidth = 4; ctx.strokeStyle = "#000";
  ctx.strokeText(txt, x0 - 20, y0 - 4); ctx.fillStyle = col; ctx.fillText(txt, x0 - 20, y0 - 4);
}
function banner(txt, col) {
  ctx.font = "bold 15px system-ui"; const w = ctx.measureText(txt).width + 20;
  ctx.fillStyle = "rgba(0,0,0,.75)"; ctx.fillRect(8, 6, w, 26); ctx.fillStyle = col; ctx.fillText(txt, 18, 24);
}
function ensureVisible(q) {
  const v = view(), pts = [scr(q.a_col, q.a_row), scr(q.b_col, q.b_row)];
  if (pts.every(([x, y]) => x > 20 && y > 20 && x < cv.width - 20 && y < cv.height - 20)) return;
  v.ox = cv.width / 2 - (q.a_col + q.b_col) / 2 * v.s; v.oy = cv.height / 2 - (q.a_row + q.b_row) / 2 * v.s; draw();
}
function zoomTo(q) {
  const m = Math.max(hA(q), hB(q)) + 12;
  const r0 = Math.min(q.a_row, q.b_row) - m, r1 = Math.max(q.a_row, q.b_row) + m + 1;
  const c0 = Math.min(q.a_col, q.b_col) - m, c1 = Math.max(q.a_col, q.b_col) + m + 1;
  const s = Math.max(0.5, Math.min(12, 0.5 * Math.min(cv.width / (c1 - c0), cv.height / (r1 - r0))));
  S.views[S.i] = {s, ox: cv.width / 2 - (c0 + c1) / 2 * s, oy: cv.height / 2 - (r0 + r1) / 2 * s};
}
function setEdit(on) {
  S.edit = on; S.a = S.b = null;
  if (!on) { S.selT = null; S.suggest = null; S.revDel = null; }
  cv.style.cursor = on ? "default" : "crosshair";
  if (on) ensureRaw(im().stem);
  draw();
}
function distSeg(x, y, ax, ay, bx, by) {
  const dx = bx - ax, dy = by - ay, L2 = dx * dx + dy * dy;
  const u = L2 ? Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / L2)) : 0;
  return Math.hypot(x - ax - u * dx, y - ay - u * dy);
}
function hit(ex, ey) {   // nearest pair part within hit_px screen px; patches win ties against segments
  const r = cv.getBoundingClientRect(), x = ex - r.left, y = ey - r.top;
  let best = null;
  for (const q of imgPairs()) {
    for (const [end, rr, cc, h] of [["a", q.a_row, q.a_col, hA(q)], ["b", q.b_row, q.b_col, hB(q)]]) {
      const [x0, y0] = scr(cc - h, rr - h), [x1, y1] = scr(cc + h + 1, rr + h + 1);
      const dd = Math.hypot(Math.max(x0 - x, 0, x - x1), Math.max(y0 - y, 0, y - y1));
      if (dd <= DEF.hit_px && (!best || dd < best.d)) best = {q, end, d: dd};
    }
    const [ax, ay] = scr(q.a_col + .5, q.a_row + .5), [bx, by] = scr(q.b_col + .5, q.b_row + .5);
    const ds = distSeg(x, y, ax, ay, bx, by);
    if (ds <= DEF.hit_px && (!best || ds < best.d)) best = {q, end: null, d: ds};
  }
  return best;
}

// ---- drawing
function patchRect(r, c, h, col, label, opt = {}) {
  const [x0, y0] = scr(c - h, r - h), [x1, y1] = scr(c + h + 1, r + h + 1);
  ctx.setLineDash(opt.dash || []);
  if (opt.active) { ctx.strokeStyle = "#fff"; ctx.lineWidth = 6; ctx.strokeRect(x0 - 2, y0 - 2, x1 - x0 + 4, y1 - y0 + 4); }
  ctx.strokeStyle = "#000"; ctx.lineWidth = 3; ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
  ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
  ctx.setLineDash([]);
  if (label) { ctx.font = "bold 12px system-ui"; ctx.fillStyle = "#000"; ctx.fillText(label, x1 + 3, y0 + 1);
               ctx.fillStyle = col; ctx.fillText(label, x1 + 2, y0); }
}
function seg(q, col, opt = {}) {
  const [ax, ay] = scr(q.a_col + .5, q.a_row + .5), [bx, by] = scr(q.b_col + .5, q.b_row + .5);
  ctx.setLineDash(opt.dash || []);
  if (opt.halo) { ctx.strokeStyle = "rgba(255,255,255,.75)"; ctx.lineWidth = 7; ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke(); }
  ctx.strokeStyle = "#000"; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
  ctx.strokeStyle = col; ctx.lineWidth = opt.major ? 3.5 : 1.5; ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
  ctx.setLineDash([]);
}
function draw() {
  if (!cv.width) return;
  const d = im(), v = view();
  ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.fillStyle = "#111"; ctx.fillRect(0, 0, cv.width, cv.height);
  ctx.setTransform(v.s, 0, 0, v.s, v.ox, v.oy); ctx.imageSmoothingEnabled = v.s < 2;
  const base = getImg(S.x4 ? "x4" : "base");
  if (base) ctx.drawImage(base, 0, 0);
  if (S.bad) { const o = getImg("bad"); if (o) { ctx.globalAlpha = .7; ctx.drawImage(o, 0, 0); ctx.globalAlpha = 1; } }
  if (S.cand) { const o = getImg("cand"); if (o) { ctx.globalAlpha = .8; ctx.drawImage(o, 0, 0); ctx.globalAlpha = 1; } }
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  if (S.cand) for (const c of d.cands) {
    const ver = (S.verdicts[d.stem] || {})[c.idx] || 0, [x0, y0] = scr(c.roi[0], c.roi[1]), [x1, y1] = scr(c.roi[2], c.roi[3]);
    ctx.setLineDash(ver ? [] : [6, 4]); ctx.strokeStyle = VER_COL[ver]; ctx.lineWidth = 1.5;
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0); ctx.setLineDash([]);
    ctx.font = "bold 13px system-ui"; ctx.fillStyle = VER_COL[ver];
    ctx.fillText("#" + c.idx + ["", " true", " partly", " not illum"][ver], x0 + 3, y0 + 14);
    for (const [s, col, t] of [[c.dark_seed, "#3d8bff", "D"], [c.lit_seed, "#ff9a3d", "L"]]) {
      const [sx, sy] = scr(s[0] + .5, s[1] + .5);
      ctx.fillStyle = col; ctx.beginPath(); ctx.arc(sx, sy, 5, 0, 7); ctx.fill(); ctx.fillStyle = "#000";
      ctx.font = "bold 9px system-ui"; ctx.fillText(t, sx - 3, sy + 3);
    }
  }
  if (S.edit) for (const q of S.deleted) {
    if (q.image !== d.stem) continue;
    const col = q.t === S.revDel ? "#ff9a3d" : "#888", dash = [4, 4];
    seg(q, col, {dash}); patchRect(q.a_row, q.a_col, hA(q), col, "del " + q.type + "A", {dash});
    patchRect(q.b_row, q.b_col, hB(q), col, "B", {dash});
  }
  S.pairs.forEach((q, k) => {
    if (q.image !== d.stem) return;
    const col = TYPE_COL[q.type], sel = S.edit && q.t === S.selT;
    seg(q, col, {halo: sel, major: !!q.major});
    patchRect(q.a_row, q.a_col, hA(q), col, q.type + (k + 1) + (q.major ? "M" : "") + (q.glossy ? "G" : "") + (q.lightness ? "L" : "") + "A", {active: sel && S.active === "a"});
    patchRect(q.b_row, q.b_col, hB(q), col, "B", {active: sel && S.active === "b"});
  });
  const sq = selPair();
  if (S.edit && sq && S.suggest && S.suggest.t === sq.t && S.suggest.h) {
    patchRect(sq.a_row, sq.a_col, S.suggest.h, "#ffffff", "", {dash: [3, 3]});
    patchRect(sq.b_row, sq.b_col, S.suggest.h, "#ffffff", "", {dash: [3, 3]});
  }
  if (S.edit && sq && S.mrev && sq.type === "m") {
    bigLabel(sq.a_row, sq.a_col, hA(sq), "A", "#7dff7d"); bigLabel(sq.b_row, sq.b_col, hB(sq), "B", "#ff9a3d");
    if (sq.glossy) { const [mx, my] = scr((sq.a_col + sq.b_col) / 2 + .5, (sq.a_row + sq.b_row) / 2 + .5);
      ctx.fillStyle = "#ffd400"; ctx.beginPath(); ctx.arc(mx, my - 22, 12, 0, 7); ctx.fill();
      ctx.font = "bold 16px system-ui"; ctx.fillStyle = "#000"; ctx.fillText("G", mx - 6, my - 16); }
    if (sq.lightness) { const [mx, my] = scr((sq.a_col + sq.b_col) / 2 + .5, (sq.a_row + sq.b_row) / 2 + .5);
      ctx.fillStyle = "#b388ff"; ctx.beginPath(); ctx.arc(mx + 28, my - 22, 12, 0, 7); ctx.fill();
      ctx.font = "bold 16px system-ui"; ctx.fillStyle = "#000"; ctx.fillText("L", mx + 23, my - 16); }
    const L = orderedPairs(q => q.type === "m"), k = L.findIndex(q => q.t === sq.t), Li = L.filter(q => q.image === sq.image);
    banner(`m review ${k + 1}/${L.length} (this image ${Li.findIndex(q => q.t === sq.t) + 1}/${Li.length})   glossy: ${sq.glossy ? "YES" : "no"} (G)   ` +
           (DATA.lightness_tag ? `lightness-only: ${sq.lightness ? "YES" : "no"} (L)   ` : "") +
           `A = green, B = orange (w swaps)   j / J next / previous`, "#00e5ff");
  } else if (S.edit && sq && S.viol && S.viol.t === sq.t) banner(`hard violation, ${sq.type} pair t=${sq.t}: ${S.viol.text}   (v / V next / previous)`, "#ff7a59");
  if (S.a) patchRect(S.a.r, S.a.c, S.half, "#7dff7d", "A");
  if (S.b) { patchRect(S.b.r, S.b.c, S.half, "#ff9a3d", "B");
             seg({a_row: S.a.r, a_col: S.a.c, b_row: S.b.r, b_col: S.b.c}, "#ffffff"); }
  if (excluded(d.stem)) {
    ctx.font = "bold 28px system-ui"; ctx.fillStyle = "rgba(0,0,0,.6)"; ctx.fillRect(0, 0, cv.width, 44);
    ctx.fillStyle = "#ff5050"; ctx.fillText("IMAGE EXCLUDED  (X to include it again)", 14, 31);
  }
  status(); info();
}
function counts(stem) {
  const n = {i: 0, m: 0, b: 0};
  for (const q of S.pairs) if (q.image === stem) n[q.type]++;
  return n;
}
function status() {
  const d = im(), n = counts(d.stem), v = view();
  document.getElementById("title").textContent = `${S.i + 1}/${DATA.images.length}  ${d.stem}`;
  const cls = (x, lo) => x >= lo ? "ok" : "warn";
  document.getElementById("counts").innerHTML =
    (excluded(d.stem) ? '<span class="warn"><b>IMAGE EXCLUDED</b> (X to undo)</span> &nbsp;' : "") +
    `<span class="${cls(n.i, TGT.i)}">i ${n.i}/${TGT.i}+</span> &nbsp;<span class="${cls(n.m, TGT.m)}">m ${n.m}/${TGT.m}+</span> &nbsp;b ${n.b}` +
    ` &nbsp;| total ${S.pairs.length}` + (S.deleted.length ? ` (${S.deleted.length} deleted)` : "");
  document.getElementById("mode").innerHTML = (S.edit ? '<span class="editon">EDIT</span> ' : "") +
    `half ${S.half} (${2 * S.half + 1}px)` + (S.x4 ? "  x4" : "") + (S.bad ? "  bad-px" : "") + (S.cand ? "  candidates" : "");
  document.getElementById("revclose").style.display = S.review ? "" : "none";
  const m = S.mouse ? `row ${S.mouse.r}  col ${S.mouse.c}` : "";
  const next = S.edit ? (selPair() ? "edit: i/m/b t w G  [ ] Alt+[ ]  a/z  arrows  drag  Del  g  u   v/V violations  j/J m pairs  (E leaves)"
                                   : "edit mode: click a pair or press Tab (E leaves)")
             : !S.a ? "click side A" : !S.b ? "click side B" : "press i / m / b (or click to restart A)";
  document.getElementById("status").textContent =
    `${m}   zoom ${v.s.toFixed(2)}   ${next}   sat ${(100 * d.sat_frac).toFixed(2)}%  near-black ${(100 * d.dark_frac).toFixed(2)}%`;
}
const pct = x => isFinite(x) ? (100 * x).toFixed(1) + "%" : "n/a";
function info() {   // patch QC only; deliberately nothing about the ISD
  const el = document.getElementById("info"), L = [];
  if (S.review) {
    const R = S.review, it = R.list[R.k];
    const done = R.list.filter(it => [...S.pairs, ...S.deleted].some(x => x.t === it.t && x.review_verdicts &&
      x.review_verdicts.some(v => v.list === R.name))).length;
    L.push(`<b>review</b> ${R.k + 1}/${R.list.length} <span class="dim">${esc(R.name)}; verdicts ${done}/${R.list.length}; ` +
           `k keep, f fixed, d delete, i/m/b relabel</span>` +
           (it ? `<br>t=${it.t}: <span class="acc">${esc(it.reason || "(no reason given)")}</span>` : "<br>press n for the first listed pair"));
  }
  const sel = S.edit ? selPair() : null, q = sel || (S.edit && S.revDel != null ? S.deleted.find(x => x.t === S.revDel) : null);
  if (q) {
    L.push(`<b>${sel ? "pair" : '<span class="warn">DELETED</span> pair'}</b> t=${q.t} <span class="dim">` +
           `${new Date(q.t).toISOString().slice(0, 19).replace("T", " ")} UTC</span>`);
    L.push(`type <b>${q.type}</b> &nbsp; half A ${hA(q)} / B ${hB(q)} &nbsp; active end <b>${S.active.toUpperCase()}</b>` +
           ` &nbsp; edits ${(q.edits || []).filter(e => e.op !== "delete" && e.op !== "restore").length}` +
           ` &nbsp; major <b>${q.major ? "yes" : "no"}</b>` + (DATA.glossy_tag ? ` &nbsp; glossy <b>${q.glossy ? "yes" : "no"}</b>` : "") +
           (DATA.lightness_tag ? ` &nbsp; lightness-only <b>${q.lightness ? "yes" : "no"}</b>` : ""));
    const p = plateau(q);
    if (!p) L.push(`<span class="dim">pixel data: ${RAW[q.image] ? RAW[q.image].state : "loading"}</span>`);
    else {
      for (const [nm, s, pp] of [["A", p.sA, p.pA], ["B", p.sB, p.pB]])
        L.push(`${nm}: valid <span class="${s.nValid === s.full ? "ok" : "warn"}">${s.nValid}/${s.full}</span> &nbsp;` +
               `bad <span class="${s.nBad ? "warn" : "ok"}">${s.nBad}</span> &nbsp;` +
               `plateau <span class="${pp <= DEF.plateau_tol ? "ok" : "warn"}">${pct(pp)}</span>`);
      L.push(`<span class="dim">step |&Delta;p| ${isFinite(p.step) ? p.step.toFixed(3) : "n/a"} (log); plateau = median change ` +
             `after a ${DEF.plateau_shift} px move away from the edge / |&Delta;p|; flagged above ${pct(DEF.plateau_tol)}</span>`);
    }
    if (q.review_verdicts && q.review_verdicts.length)
      L.push("review verdicts: " + q.review_verdicts.map(v => v.verdict + (v.to ? ` ${v.from}&rarr;${v.to}` : "") +
             " " + v.at.slice(11, 16)).join(", "));
    if (sel && S.suggest && S.suggest.t === sel.t)
      L.push(S.suggest.h ? `<span class="acc">suggested half ${S.suggest.h} (dashed): Enter applies, Esc dismisses</span>`
                         : `<span class="warn">no half-size 1-${DEF.suggest_max} keeps both patches valid and on a plateau</span>`);
    if (!sel) L.push("press <span class='k'>r</span> to restore it");
  }
  el.innerHTML = L.join("<br>"); el.style.display = L.length ? "block" : "none";
}
function toast(t) {
  const e = document.getElementById("toast"); e.textContent = t; e.style.display = "block";
  S.lastToast = t; clearTimeout(toast.h); toast.h = setTimeout(() => e.style.display = "none", 1800);
}

// ---- state, save, load
function state() {
  const cands = [];
  for (const d of DATA.images) for (const c of d.cands) {
    const v = (S.verdicts[d.stem] || {})[c.idx];
    if (v) cands.push({image: d.stem, idx: c.idx, verdict: ["", "true", "partly", "not_illumination"][v],
                       dark_seed: c.dark_seed, lit_seed: c.lit_seed, roi: c.roi});
  }
  return {tool: "annotate_pairs.html", version: 2, build_id: DATA.build_id, image_dir: DATA.image_dir,
          saved_at: new Date().toISOString(), coords: "row/col in the stored image frame, 0-based",
          loaded_from: S.loadedFrom, n_pairs: S.pairs.length, n_edited: S.pairs.filter(q => q.edits).length,
          n_deleted: S.deleted.length,
          pairs: S.pairs, deleted: S.deleted, candidates: cands, verdict_codes: S.verdicts,
          image_log: S.imgLog, excluded_images: DATA.images.map(d => d.stem).filter(excluded), ...(SESSION ? {session: SESSION} : {})};
}
// session guard (--session builds only): refuse files from another session or with pairs on images outside the list
function foreign(obj) {
  if (!SESSION) return null;
  if (!obj || obj.session !== SESSION) return `it belongs to session "${(obj && obj.session) || "none"}", not "${SESSION}"`;
  const okStem = new Set(DATA.images.map(d => d.stem));
  const bad = [...(obj.pairs || []), ...(obj.deleted || [])].filter(q => !okStem.has(q.image));
  return bad.length ? `${bad.length} pairs lie on images outside this session` : null;
}
function autosave() {
  if (S.test || S.rt) return;
  try { localStorage.setItem(KEY, JSON.stringify({pairs: S.pairs, deleted: S.deleted, verdicts: S.verdicts, loaded_from: S.loadedFrom,
                                                  image_log: S.imgLog, ...(SESSION ? {session: SESSION} : {})})); } catch (e) {}
}
function saveReview() {
  if (S.test || S.rt) return;
  try { localStorage.setItem(RKEY, JSON.stringify(S.review)); } catch (e) {}
}
function norm(q) {
  const o = {...q, a_row: +q.a_row, a_col: +q.a_col, b_row: +q.b_row, b_col: +q.b_col, half: +q.half, t: +q.t || 0};
  if (q.half_a != null) o.half_a = +q.half_a;
  if (q.half_b != null) o.half_b = +q.half_b;
  return o;
}
function restore(obj) {
  S.pairs = (obj.pairs || []).map(norm);
  S.deleted = (obj.deleted || []).map(norm);
  S.verdicts = obj.verdict_codes || obj.verdicts || {};
  S.loadedFrom = obj.loaded_from || [];
  S.imgLog = obj.image_log || [];
  const seen = new Set();
  for (const q of [...S.pairs, ...S.deleted]) {   // t must be a unique id: give a new one only if missing/duplicated
    if (!q.t || seen.has(q.t)) { const old = q.t; q.t = newT(); (q.edits = q.edits || []).push({op: "assign_t", at: new Date().toISOString(), before: {t: old}, after: {t: q.t}}); }
    seen.add(q.t);
  }
}
function saveName() {
  const t = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
  let n = `pairs_${t}.json`, k = 1;
  while (n === S.lastSave || S.loadedFrom.includes(n)) n = `pairs_${t}_${k++}.json`;   // never reuse a loaded name
  return n;
}
function save() {
  const blob = new Blob([JSON.stringify(state(), null, 1)], {type: "application/json"}), name = saveName();
  S.lastSave = name; S.lastBlob = blob;
  if (S.test) return name;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = name; document.body.appendChild(a); a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
  toast(`saved ${S.pairs.length} pairs (${S.deleted.length} deleted) to ${name}`);
  return name;
}
function loadJSONText(text, name, force) {
  const obj = JSON.parse(text);
  const why = foreign(obj);
  if (why) { toast(`refused ${name}: ${why}`); return false; }
  if (!force && (S.pairs.length || S.deleted.length) &&
      !confirm(`Replace the current ${S.pairs.length} pairs with ${(obj.pairs || []).length} from ${name}?`)) return false;
  restore(obj); S.loadedFrom = [...S.loadedFrom, name];
  S.undo = []; S.co = null; S.selT = null; S.revDel = null; S.suggest = null;
  autosave(); draw(); toast(`loaded ${S.pairs.length} pairs (${S.deleted.length} deleted) from ${name}`);
  return true;
}
function parseCSV(s) {
  const rows = []; let row = [], f = "", inq = false;
  for (let k = 0; k < s.length; k++) {
    const ch = s[k];
    if (inq) { if (ch === '"') { if (s[k + 1] === '"') { f += '"'; k++; } else inq = false; } else f += ch; }
    else if (ch === '"') inq = true;
    else if (ch === ",") { row.push(f); f = ""; }
    else if (ch === "\n" || ch === "\r") { if (ch === "\r" && s[k + 1] === "\n") k++; row.push(f); rows.push(row); row = []; f = ""; }
    else f += ch;
  }
  if (f !== "" || row.length) { row.push(f); rows.push(row); }
  return rows.filter(r => r.some(x => x.trim() !== ""));
}
function loadReviewText(text, name) {
  const rows = parseCSV(text.replace(/^\uFEFF/, ""));
  if (!rows.length) throw new Error("empty CSV");
  const hdr = rows[0].map(h => h.trim()), ti = hdr.findIndex(h => h.toLowerCase() === "t");
  if (ti < 0) throw new Error("no t column");
  const ri = hdr.findIndex(h => /^(reason|reasons|why|note|notes|flag|flags|issue|violation)$/i.test(h));
  const list = rows.slice(1).filter(r => (r[ti] || "").trim() !== "").map(r => ({t: Number(r[ti]),
    reason: ri >= 0 ? r[ri] : hdr.map((h, j) => j === ti || !r[j] ? "" : `${h}=${r[j]}`).filter(Boolean).join("  ").slice(0, 240)}));
  S.review = {name, list, k: -1}; saveReview();
  toast(`review list: ${list.length} pairs from ${name}; n / p step through them`); draw();
}
function reviewGo(dir) {
  const R = S.review, k = R.k + dir;
  if (k < 0 || k >= R.list.length) { toast(k < 0 ? "first listed pair" : "last listed pair"); return; }
  R.k = k; R.opened = new Date().toISOString(); saveReview();
  const it = R.list[k];
  let q = S.pairs.find(x => x.t === it.t), del = false;
  if (!q) { q = S.deleted.find(x => x.t === it.t); del = !!q; }
  if (!q) { S.selT = null; S.revDel = null; toast(`t=${it.t} is not among the loaded pairs`); draw(); return; }
  const ii = DATA.images.findIndex(d => d.stem === q.image);
  if (ii < 0) { toast(`image ${q.image} is not in this build`); return; }
  if (!S.edit) setEdit(true);
  if (ii !== S.i) { S.i = ii; S.a = S.b = null; }
  zoomTo(q); ensureRaw(q.image);
  if (del) { S.selT = null; S.suggest = null; S.revDel = q.t; draw(); } else select(q);
}
function readFile(f, kind) {
  const rd = new FileReader();
  rd.onload = () => {
    try {
      if (kind === "csv" || (!kind && /\.csv$/i.test(f.name))) loadReviewText(rd.result, f.name);
      else loadJSONText(rd.result, f.name);
    } catch (err) { alert("could not read " + f.name + ": " + err); }
  };
  rd.readAsText(f);
}
function go(k) { S.i = (S.i + k + DATA.images.length) % DATA.images.length; S.a = S.b = null; S.selT = null; S.revDel = null; S.suggest = null;
                 if (S.edit) ensureRaw(im().stem); draw(); }

// ---- annotate-mode actions (unchanged behaviour)
function place(r, c) {
  const d = im();
  if (r < 0 || c < 0 || r >= d.H || c >= d.W) return;
  if (!S.a || (S.a && S.b)) { S.a = {r, c}; S.b = null; } else S.b = {r, c};
  draw();
}
// "exclude image" (held-out inclusion check: judged from the raw image only): an append-only log of exclude / include
// actions; the image's state is its last action. Excluded images take no new pairs.
function excluded(stem) {
  let st = false;
  for (const e of S.imgLog) if (e.image === stem) st = e.action === "exclude";
  return st;
}
function toggleExclude() {
  const stem = im().stem, ex = excluded(stem);
  S.imgLog.push({image: stem, action: ex ? "include" : "exclude", at: new Date().toISOString()});
  autosave(); draw();
  toast(ex ? `${stem} included again (logged)` : `${stem} EXCLUDED (logged; X undoes). Move on to the next image (n).`);
}
function commit(type) {
  if (excluded(im().stem)) { toast("this image is excluded (X to include it again)"); S.a = S.b = null; draw(); return; }
  if (!S.a || !S.b) { toast("place A and B first"); return; }
  S.pairs.push({image: im().stem, type, a_row: S.a.r, a_col: S.a.c, b_row: S.b.r, b_col: S.b.c, half: S.half, t: newT()});
  S.a = S.b = null; autosave(); draw();
}
// optional "major" tag (a large, strong boundary; a human check of the importance weighting, never used for detection)
function majorLast() {
  let q = null;
  for (let k = S.pairs.length - 1; k >= 0; k--) if (S.pairs[k].image === im().stem) { q = S.pairs[k]; break; }
  if (!q || q.t < S.session || (q.edits && q.edits.length)) { toast("M tags the pair just placed; use edit mode (E) for other pairs"); return; }
  if (q.major) delete q.major; else q.major = true;
  autosave(); toast(q.major ? "tagged major" : "major tag removed"); draw();
}
// optional "glossy" tag (--glossy-tag builds): the patch pair lies on a glossy surface
function glossyLast() {
  let q = null;
  for (let k = S.pairs.length - 1; k >= 0; k--) if (S.pairs[k].image === im().stem) { q = S.pairs[k]; break; }
  if (!q || q.t < S.session || (q.edits && q.edits.length)) { toast("G tags the pair just placed; use edit mode (E) for other pairs"); return; }
  if (q.glossy) delete q.glossy; else q.glossy = true;
  autosave(); toast(q.glossy ? "tagged glossy" : "glossy tag removed"); draw();
}
// optional "lightness-only" tag (--lightness-tag builds, 2026-11-15): an m pair whose sides differ in lightness only
function lightLast() {
  let q = null;
  for (let k = S.pairs.length - 1; k >= 0; k--) if (S.pairs[k].image === im().stem) { q = S.pairs[k]; break; }
  if (!q || q.t < S.session || (q.edits && q.edits.length)) { toast("L tags the pair just placed; use edit mode (E) for other pairs"); return; }
  if (q.type !== "m") { toast("L (lightness-only) is for m pairs only"); return; }
  if (q.lightness) delete q.lightness; else q.lightness = true;
  autosave(); toast(q.lightness ? "tagged lightness-only" : "lightness-only tag removed"); draw();
}
function undo() {
  if (S.b) S.b = null;
  else if (S.a) S.a = null;
  else {
    for (let k = S.pairs.length - 1; k >= 0; k--) if (S.pairs[k].image === im().stem) {
      pushUndo("remove"); const q = S.pairs[k]; delPair(q, "remove"); toast(`removed ${q.type} pair (kept in the deleted list)`); break; }
    autosave();
  }
  draw();
}
function verdict(code) {
  const d = im();
  if (!S.cand || !S.mouse) { toast("show candidates (c) and point inside a candidate box"); return; }
  const inside = d.cands.filter(c => S.mouse.c >= c.roi[0] && S.mouse.c < c.roi[2] && S.mouse.r >= c.roi[1] && S.mouse.r < c.roi[3]);
  if (!inside.length) { toast("cursor is not inside a candidate box"); return; }
  inside.sort((p, q) => (p.roi[2] - p.roi[0]) * (p.roi[3] - p.roi[1]) - (q.roi[2] - q.roi[0]) * (q.roi[3] - q.roi[1]));
  const c = inside[0];
  S.verdicts[d.stem] = S.verdicts[d.stem] || {};
  if (code) S.verdicts[d.stem][c.idx] = code; else delete S.verdicts[d.stem][c.idx];
  autosave(); draw();
}

// ---- keys
// ---- review verdicts (blind label review): k keep, f fixed (after an edit), d delete; i/m/b relabel is logged too.
// Logged per pair in review_verdicts [{verdict, at, list, ...}]; undoable with u like any edit. No detections are shown.
function listedT() { const R = S.review; return R && R.k >= 0 && R.list[R.k] ? R.list[R.k].t : null; }
function addVerdict(q, verdict, extra) {
  (q.review_verdicts = q.review_verdicts || []).push(Object.assign(
    {verdict, at: new Date().toISOString(), list: S.review ? S.review.name : null}, extra || {}));
}
function verdictKey(k) {
  const lt = listedT(), q = S.pairs.find(x => x.t === lt);
  if (!q) { toast("the listed pair is deleted: r restores it first"); return; }
  const v = {k: "keep", f: "fixed", d: "delete"}[k];
  pushUndo("verdict " + v);
  if (v === "fixed" && !(q.edits || []).some(x => x.at >= (S.review.opened || ""))) toast("no edit since this pair was opened; 'fixed' recorded anyway");
  else toast(`verdict: ${v}`);
  addVerdict(q, v);
  if (v === "delete") delPair(q, "delete");
  autosave(); draw();
}
function editKey(e) {   // edit-mode keys; returns true if handled
  const k = e.key;
  if (e.altKey) {
    const d = (e.code === "BracketLeft" || k === "[") ? -1 : (e.code === "BracketRight" || k === "]") ? 1 : 0;
    if (!d) return false;
    edit("half", q => S.active === "a" ? setHalves(q, hA(q) + d, hB(q)) : setHalves(q, hA(q), hB(q) + d));
    return true;
  }
  if (k === "Escape") { if (S.suggest) S.suggest = null; else select(null); draw(); return true; }
  if (k === "Tab") { cycle(e.shiftKey ? -1 : 1); return true; }
  if (k === "u") { undoEdit(); return true; }
  if (k === "r") { restoreDeleted(); return true; }
  if ((k === "k" || k === "f" || k === "d") && listedT() != null && (S.selT === listedT() || S.revDel === listedT())) {
    verdictKey(k); return true; }
  const q = selPair();
  if (!q) {
    if ("imbtwazg".includes(k) && k.length === 1 || k.startsWith("Arrow") || k === "Delete" || k === "Backspace" || k === "Enter") {
      toast("select a pair first: click it or press Tab"); return true; }
    return false;   // [ ] etc. keep their annotate-mode meaning
  }
  const relabel = (q, to) => { const old = q.type; q.type = to;
    if (old !== to && q.t === listedT()) addVerdict(q, "relabel", {from: old, to}); };
  if (k === "i" || k === "m" || k === "b") edit("type", q => relabel(q, k));
  else if (k === "t") edit("type", q => relabel(q, TYPES[(TYPES.indexOf(q.type) + 1) % 3]));
  else if (k === "w") swapAB();
  else if (k === "M") edit("major", q => { if (q.major) delete q.major; else q.major = true; });
  else if (k === "G" && DATA.glossy_tag) edit("glossy", q => { if (q.glossy) delete q.glossy; else q.glossy = true; });
  else if (k === "L" && DATA.lightness_tag) {
    if (q.type !== "m" && !q.lightness) toast("L (lightness-only) is for m pairs only");
    else edit("lightness", q => { if (q.lightness) delete q.lightness; else q.lightness = true; }); }
  else if (k === "[" || k === "]") { const d = k === "[" ? -1 : 1; edit("half", q => setHalves(q, hA(q) + d, hB(q) + d)); }
  else if (k === "a" || k === "z") { S.active = k === "a" ? "a" : "b"; S.co = null; draw(); }
  else if (k.startsWith("Arrow")) {
    const st = e.shiftKey ? 5 : 1;
    nudge({ArrowUp: -st, ArrowDown: st}[k] || 0, {ArrowLeft: -st, ArrowRight: st}[k] || 0);
  }
  else if (k === "Delete" || k === "Backspace") { pushUndo("delete"); delPair(q, "delete"); autosave(); toast(`deleted ${q.type} pair (r restores, u undoes)`); draw(); }
  else if (k === "g") {
    if (!raw(q.image)) { toast("pixel data still loading"); return true; }
    S.suggest = {t: q.t, h: suggestHalf(q)}; draw();
  }
  else if (k === "Enter") {
    if (S.suggest && S.suggest.t === q.t && S.suggest.h) { const h = S.suggest.h; edit("suggest_half", q => setHalves(q, h, h)); }
    else toast("no suggestion to apply (press g)");
  }
  else return false;
  return true;
}
addEventListener("keydown", e => {
  if (e.ctrlKey || e.metaKey) return;
  if (e.target && e.target.id === "goto") {
    if (e.key === "Enter") { const t = Number(e.target.value.trim()); if (t) { gotoT(t); e.target.blur(); } else toast("type a pair id t"); e.preventDefault(); }
    else if (e.key === "Escape") e.target.blur();
    return;
  }
  const k = e.key;
  if (!e.altKey && (k === "v" || k === "V")) { nextViolation(k === "v" ? 1 : -1); e.preventDefault(); return; }
  if (!e.altKey && (k === "j" || k === "J")) { mStep(k === "j" ? 1 : -1); e.preventDefault(); return; }
  if (k === "E" && !e.altKey) { setEdit(!S.edit); toast(S.edit ? "edit mode" : "annotate mode"); e.preventDefault(); return; }
  if (S.edit && editKey(e)) { e.preventDefault(); return; }
  if (e.altKey) return;
  if (k === "i" || k === "m" || k === "b") commit(k);
  else if (k === "M") majorLast();
  else if (k === "G" && DATA.glossy_tag) glossyLast();
  else if (k === "L" && DATA.lightness_tag) lightLast();
  else if (k === "[") { S.half = Math.max(1, S.half - 1); draw(); }
  else if (k === "]") { S.half = Math.min(25, S.half + 1); draw(); }
  else if (k === "u") undo();
  else if (k === "s") save();
  else if (k === "e") { S.x4 = !S.x4; draw(); }
  else if (k === "x") { S.bad = !S.bad; draw(); }
  else if (k === "X") toggleExclude();
  else if (k === "c") { if (DATA.has_candidates) { S.cand = !S.cand; draw(); } else toast("built without candidates"); }
  else if (k === "n") S.review ? reviewGo(1) : go(1);
  else if (k === "p") S.review ? reviewGo(-1) : go(-1);
  else if (k === "N") go(1);
  else if (k === "P") go(-1);
  else if (k === "f" || k === "F") { fit(); draw(); }
  else if (k === "h" || k === "?") { const h = document.getElementById("help"); h.style.display = h.style.display === "block" ? "none" : "block"; }
  else if (k === "Escape") { S.a = S.b = null; draw(); }
  else if ("0123".includes(k) && k.length === 1) verdict(+k);
  else return;
  e.preventDefault();
});

// ---- mouse
let drag = null, pd = null;
cv.addEventListener("contextmenu", e => e.preventDefault());
cv.addEventListener("mousedown", e => {
  if (e.button === 1 || e.button === 2 || e.shiftKey) { const v = view(); drag = {x: e.clientX, y: e.clientY, ox: v.ox, oy: v.oy}; e.preventDefault(); return; }
  if (e.button !== 0 || !S.edit) return;
  const h = hit(e.clientX, e.clientY);
  if (!h) { select(null); return; }
  select(h.q, h.end || (h.q.t === S.selT ? S.active : "a"));
  if (h.end) {
    const p = toImg(e.clientX, e.clientY);
    pd = {t: h.q.t, end: h.end, x0: p.x, y0: p.y, r0: h.q[h.end + "_row"], c0: h.q[h.end + "_col"], before: pick(h.q), pushed: false};
  }
  e.preventDefault();
});
addEventListener("mousemove", e => {
  if (!pd) return;
  const q = S.pairs.find(x => x.t === pd.t), p = toImg(e.clientX, e.clientY);
  if (!q) { pd = null; return; }
  const dr = Math.round(p.y - pd.y0), dc = Math.round(p.x - pd.x0);
  if (!pd.pushed && !dr && !dc) return;
  if (!pd.pushed) { pushUndo("drag"); pd.pushed = true; }
  setEnd(q, pd.end, pd.r0 + dr, pd.c0 + dc); S.suggest = null; draw();
});
addEventListener("mouseup", () => {
  if (pd && pd.pushed) {
    const q = S.pairs.find(x => x.t === pd.t);
    if (!q || !logEdit(q, "drag", pd.before, new Date().toISOString())) S.undo.pop();
    S.co = null; autosave(); draw();
  }
  pd = null; setTimeout(() => drag = null, 0);
});
cv.addEventListener("mousemove", e => {
  if (drag) { const v = view(); v.ox = drag.ox + e.clientX - drag.x; v.oy = drag.oy + e.clientY - drag.y; drag.moved = true; }
  const p = toImg(e.clientX, e.clientY); S.mouse = {r: Math.floor(p.y), c: Math.floor(p.x)}; draw();
});
cv.addEventListener("click", e => {
  if (S.edit || e.button !== 0 || e.shiftKey || (drag && drag.moved)) return;
  const p = toImg(e.clientX, e.clientY); place(Math.floor(p.y), Math.floor(p.x));
});
cv.addEventListener("wheel", e => {
  e.preventDefault();
  const v = view(), r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
  const f = Math.exp(-e.deltaY * 0.0015), s = Math.min(40, Math.max(0.05, v.s * f)), g = s / v.s;
  v.ox = mx - (mx - v.ox) * g; v.oy = my - (my - v.oy) * g; v.s = s; draw();
}, {passive: false});
document.getElementById("savebtn").onclick = save;
document.getElementById("editbtn").onclick = () => { setEdit(!S.edit); toast(S.edit ? "edit mode" : "annotate mode"); };
document.getElementById("helpbtn").onclick = () => dispatchEvent(new KeyboardEvent("keydown", {key: "h"}));
document.getElementById("revclose").onclick = () => { S.review = null; saveReview(); draw(); };
document.getElementById("load").onchange = e => { const f = e.target.files[0]; if (f) readFile(f, "json"); e.target.value = ""; };
document.getElementById("loadcsv").onchange = e => { const f = e.target.files[0]; if (f) readFile(f, "csv"); e.target.value = ""; };
addEventListener("dragover", e => e.preventDefault());
addEventListener("drop", e => { e.preventDefault(); for (const f of e.dataTransfer.files) readFile(f); });
addEventListener("resize", resize);
addEventListener("beforeunload", e => { if (S.pairs.length && !S.test) { e.preventDefault(); e.returnValue = ""; } });

if (!S.test && !S.rt) {
  try { const st = JSON.parse(localStorage.getItem(KEY) || "null");
        if (st && foreign(st)) setTimeout(() => toast("autosave not restored: " + foreign(st)), 300);
        else if (st && ((st.pairs && st.pairs.length) || (st.deleted && st.deleted.length) || (st.image_log && st.image_log.length))) {
          restore(st); setTimeout(() => toast(`restored ${S.pairs.length} autosaved pairs`), 300); } }
  catch (e) {}
  try { const rv = JSON.parse(localStorage.getItem(RKEY) || "null"); if (rv && rv.list) S.review = rv; } catch (e) {}
}
resize();

// ---- round-trip test (#roundtrip, with window.RT_JSON injected by a test copy of this page): load through the real
// loader, print the state the tool would save. Never touches localStorage.
if (S.rt && window.RT_JSON) {
  loadJSONText(JSON.stringify(window.RT_JSON), window.RT_NAME || "roundtrip.json", true);
  const pre = document.getElementById("selftest");
  pre.style.display = "block"; pre.textContent = "RT " + JSON.stringify(state());
  document.title = "ROUNDTRIP DONE";
}

// ---- self-test (open with #selftest): drives the real key and mouse handlers and checks the resulting state
if (S.test) (async () => {
  const out = document.getElementById("selftest"), res = [];
  const ok = (name, c, extra) => { res.push((c ? "ok   " : "FAIL ") + name + (extra !== undefined ? "  " + JSON.stringify(extra) : "")); return c; };
  try {
    const key = (k, o = {}) => dispatchEvent(new KeyboardEvent("keydown", Object.assign({key: k, bubbles: true}, o)));
    const pt = (r, c) => { const v = view(), b = cv.getBoundingClientRect();
      return {clientX: b.left + v.ox + (c + .5) * v.s, clientY: b.top + v.oy + (r + .5) * v.s}; };
    const mouse = (type, r, c) => cv.dispatchEvent(new MouseEvent(type, Object.assign({button: 0, bubbles: true}, pt(r, c))));
    const click = (r, c) => { mouse("mousedown", r, c); mouse("mouseup", r, c); mouse("click", r, c); };
    const move = (r, c) => mouse("mousemove", r, c);
    // synthetic MouseEvent coordinates are rounded to whole screen px: use an integer zoom so clicks are exact
    const zoom4 = () => { S.views[S.i] = {s: 4, ox: 0, oy: 0}; };
    const ends = q => [q.a_row, q.a_col, q.b_row, q.b_col];
    const canon = x => JSON.stringify(x, (k, v) => v && typeof v === "object" && !Array.isArray(v) ?
                                       Object.fromEntries(Object.keys(v).sort().map(j => [j, v[j]])) : v);
    const same = (x, y) => canon(x) === canon(y);

    // 1. annotate mode (original test, unchanged expectations)
    zoom4(); click(100, 200); click(130, 260); key("i");
    key("]"); key("]"); click(300, 50); click(310, 90); key("m");
    click(5, 5); key("u"); key("u");
    click(400, 400); click(420, 420); key("b");
    key("["); key("n"); zoom4(); click(10, 20); click(30, 40); key("i");
    key("p"); zoom4();
    let ver = "no candidates";
    if (DATA.has_candidates && im().cands.length) {
      const c = im().cands[0]; key("c"); move(Math.floor((c.roi[1] + c.roi[3]) / 2), Math.floor((c.roi[0] + c.roi[2]) / 2));
      key("1"); ver = JSON.stringify(S.verdicts); key("c");
    }
    key("e"); key("x");
    const expect = [["i", 100, 200, 130, 260, 4], ["b", 400, 400, 420, 420, 6], ["i", 10, 20, 30, 40, 5]];
    const got = S.pairs.map(q => [q.type, q.a_row, q.a_col, q.b_row, q.b_col, q.half]);
    ok("annotate: place/commit/undo/half/next", same(got, expect) && S.pairs[2].image === DATA.images[1].stem && S.x4 && S.bad, got);
    ok("annotate: u on a committed pair keeps it in deleted", S.deleted.length === 1 && S.deleted[0].type === "m" &&
       S.deleted[0].edits[0].op === "remove", S.deleted.map(q => q.type));
    ok("annotate: candidate verdict", ver === "no candidates" || ver.includes('"1"'), ver);
    key("e"); key("x");
    const T1 = S.pairs[0].t, T3 = S.pairs[1].t, T4 = S.pairs[2].t, TD = S.deleted[0].t;
    const P = () => S.pairs.find(q => q.t === T1);
    ok("t ids unique", new Set([T1, T3, T4, TD]).size === 4);
    // exclude image: logged, blocks new pairs, X again includes it
    { const nb = S.pairs.length, st = im().stem; key("X");
      ok("X excludes the image and logs it", excluded(st) && S.imgLog.length === 1 && S.imgLog[0].action === "exclude" &&
         S.imgLog[0].image === st && state().excluded_images.includes(st));
      zoom4(); click(250, 300); click(270, 330); key("i");
      ok("no new pair on an excluded image", S.pairs.length === nb);
      key("X"); ok("X again includes it (logged)", !excluded(st) && S.imgLog.length === 2 && S.imgLog[1].action === "include" &&
                   !state().excluded_images.includes(st));
      S.imgLog = []; }
    // major tag: annotate mode tags the pair just placed (unlogged), edit mode toggles it as a logged edit
    { const nb = S.pairs.length; zoom4(); click(200, 300); click(220, 330); key("i");
      const TM = S.pairs[S.pairs.length - 1].t, PM = () => S.pairs.find(q => q.t === TM);
      key("M"); ok("annotate: M tags the pair just placed, not logged", PM().major === true && !PM().edits);
      key("M"); ok("annotate: M again removes the tag", !PM().major);
      key("E"); select(PM()); key("M");
      ok("edit: M toggles major as a logged edit", PM().major === true && PM().edits.length === 1 &&
         PM().edits[0].op === "major" && PM().edits[0].after.major === true && PM().edits[0].before.major === null, PM().edits);
      key("u"); ok("edit: u undoes the major edit", !PM().major && !PM().edits);
      key("Escape"); key("E");
      S.pairs.splice(S.pairs.findIndex(q => q.t === TM), 1);
      ok("major test pair removed", S.pairs.length === nb); }

    // glossy tag (--glossy-tag builds): as the major tag
    if (DATA.glossy_tag) for (const ty of ["i", "m", "b"]) { const nb = S.pairs.length; zoom4(); click(210, 300); click(230, 330); key(ty);
      const TG = S.pairs[S.pairs.length - 1].t, PG = () => S.pairs.find(q => q.t === TG);
      ok(`${ty} pair placed for the glossy test`, PG() && PG().type === ty);
      key("G"); ok(`annotate (${ty} pair): G tags the pair just placed, not logged`, PG().glossy === true && !PG().edits);
      ok(`annotate (${ty} pair): the tag is in the saved file's state`, JSON.parse(JSON.stringify(state())).pairs.some(q => q.t === TG && q.glossy === true));
      key("G"); ok(`annotate (${ty} pair): G again removes the tag`, !PG().glossy);
      key("E"); select(PG()); key("G");
      ok(`edit (${ty} pair): G toggles glossy as a logged edit`, PG().glossy === true && PG().edits.length === 1 &&
         PG().edits[0].op === "glossy" && PG().edits[0].after.glossy === true && PG().edits[0].before.glossy === null, PG().edits);
      key("u"); ok(`edit (${ty} pair): u undoes the glossy edit`, !PG().glossy && !PG().edits);
      key("Escape"); key("E");
      S.pairs.splice(S.pairs.findIndex(q => q.t === TG), 1);
      ok(`glossy test ${ty} pair removed`, S.pairs.length === nb); }
    else ok("glossy tag disabled in this build: G does nothing", (() => { const nb = S.pairs.length; key("G"); return S.pairs.length === nb; })());

    // lightness-only tag (--lightness-tag builds, 2026-11-15): as G, m pairs only, same refusal rules
    if (DATA.lightness_tag) { const nb = S.pairs.length; zoom4(); click(210, 300); click(230, 330); key("m");
      const TL = S.pairs[S.pairs.length - 1].t, PL = () => S.pairs.find(q => q.t === TL);
      ok("m pair placed for the lightness test", PL() && PL().type === "m");
      key("L"); ok("annotate (m pair): L tags the pair just placed, not logged", PL().lightness === true && !PL().edits);
      ok("annotate (m pair): the tag is in the saved file's state", JSON.parse(JSON.stringify(state())).pairs.some(q => q.t === TL && q.lightness === true));
      key("L"); ok("annotate (m pair): L again removes the tag", !PL().lightness);
      const s0 = S.session; S.session = TL + 1; key("L");
      ok("annotate: L refused on a pair from before this browser session", !PL().lightness); S.session = s0;
      key("E"); select(PL()); key("L");
      ok("edit (m pair): L toggles lightness as a logged edit", PL().lightness === true && PL().edits.length === 1 &&
         PL().edits[0].op === "lightness" && PL().edits[0].after.lightness === true && PL().edits[0].before.lightness === null, PL().edits);
      key("u"); ok("edit (m pair): u undoes the lightness edit", !PL().lightness && !PL().edits);
      key("M"); key("Escape"); key("E"); key("L");
      ok("annotate: L refused on a pair that has edits (use edit mode)", !PL().lightness);
      S.pairs.splice(S.pairs.findIndex(q => q.t === TL), 1);
      click(210, 300); click(230, 330); key("i");
      const TI2 = S.pairs[S.pairs.length - 1].t, PI2 = () => S.pairs.find(q => q.t === TI2);
      key("L"); ok("annotate: L refused on an i pair", !PI2().lightness);
      key("E"); select(PI2()); key("L"); ok("edit: L refused on an i pair, nothing logged", !PI2().lightness && !PI2().edits);
      key("Escape"); key("E");
      S.pairs.splice(S.pairs.findIndex(q => q.t === TI2), 1);
      ok("lightness test pairs removed", S.pairs.length === nb); }
    else ok("lightness tag disabled in this build: L does nothing", (() => { const n0 = JSON.stringify(state().pairs); key("L"); return JSON.stringify(state().pairs) === n0; })());
    // QC navigation and m-pair review (2026-11-14)
    { if (S.edit) key("E");
      const nb = S.pairs.length, st = im().stem;
      for (let w = 0; w < 200 && !raw(st); w++) await new Promise(r => setTimeout(r, 100));
      ok("pixel data ready for the QC navigation test", !!raw(st));
      zoom4(); key("["); key("["); key("["); key("["); key("["); const h0 = S.half;   // half 1
      click(220, 300); click(240, 330); key("m"); const TV = S.pairs[S.pairs.length - 1].t;
      key("]"); key("]"); key("]");                                                   // back to half 4
      click(260, 300); click(280, 330); key("m"); const TM2 = S.pairs[S.pairs.length - 1].t;
      click(300, 300); click(320, 330); key("i"); const TI = S.pairs[S.pairs.length - 1].t;
      ok("QC test pairs placed (half 1, then half 4)", h0 === 1 && S.pairs.find(q => q.t === TV).half === 1 && S.pairs.length === nb + 3);
      select(null);
      let hit = false;
      for (let n = 0; n < 50 && !hit; n++) { key("v"); hit = S.selT === TV; }
      ok("v reaches the half-size-1 pair, selected in edit mode", hit && S.edit, {selT: S.selT, viol: S.viol});
      ok("v shows the violation text", !!S.viol && S.viol.t === TV && S.viol.text.includes("half-size 1/1 < 2"), S.viol);
      ok("every pair v stops on has a hard violation", (() => { select(null); S.i = 0; const seen = [];
        for (let n = 0; n < 30; n++) { const t0 = S.selT; key("v"); if (S.selT === t0) break; seen.push(hardOf(selPair()).length > 0); }
        return seen.length > 0 && seen.every(Boolean); })());
      const gi = document.getElementById("goto"); gi.value = String(TI);
      gi.dispatchEvent(new KeyboardEvent("keydown", {key: "Enter", bubbles: true}));
      ok("go to pair t selects that pair", S.selT === TI && S.edit);
      gi.value = "123"; gi.dispatchEvent(new KeyboardEvent("keydown", {key: "Enter", bubbles: true}));
      ok("go to an unknown t keeps the selection and says so", S.selT === TI && /not among/.test(S.lastToast), S.lastToast);
      ok("typing in the go-to box does not trigger keys", (() => { const n0 = S.pairs.length; gi.value = ""; gi.dispatchEvent(new KeyboardEvent("keydown", {key: "m", bubbles: true}));
        return S.pairs.length === n0 && S.selT === TI; })());
      // m review: j steps through m pairs only, in order; G toggles (logged); w swaps (logged, patches and sizes)
      select(null); S.i = DATA.images.findIndex(d => d.stem === st);
      const Lm = orderedPairs(q => q.type === "m").filter(q => q.image === st).map(q => q.t);
      key("j"); const first = S.selT;
      ok("j selects the first m pair of this image, m review on", first === Lm[0] && S.mrev && S.edit, {first, Lm});
      let steps = [first];
      for (let n = 1; n < Lm.length; n++) { key("j"); steps.push(S.selT); }
      ok("j visits m pairs only, in order (the i pair is skipped)", same(steps, Lm) && !steps.includes(TI), steps);
      key("J"); ok("J goes back one m pair", S.selT === Lm[Lm.length - 2]);
      while (S.selT !== TV) key(Lm.indexOf(S.selT) < Lm.indexOf(TV) ? "j" : "J");
      const QV = () => S.pairs.find(q => q.t === TV);
      setHalves(QV(), 1, 3); const before = ends(QV());
      if (DATA.glossy_tag) { key("G"); ok("m review: G tags glossy (logged)", QV().glossy === true && QV().edits.slice(-1)[0].op === "glossy"); }
      key("w"); const e_ = QV().edits.slice(-1)[0];
      ok("m review: w swaps A and B, both patches and sizes (logged)", same(ends(QV()), [before[2], before[3], before[0], before[1]]) &&
         hA(QV()) === 3 && hB(QV()) === 1 && e_.op === "swap", {ends: ends(QV()), ha: hA(QV()), hb: hB(QV()), e_});
      key("u"); if (DATA.glossy_tag) key("u"); ok("m review: u undoes the swap and the tag", !QV().glossy && same(ends(QV()), before));
      if (DATA.lightness_tag) { key("L"); ok("m review: L tags lightness-only (logged)", QV().lightness === true && QV().edits.slice(-1)[0].op === "lightness");
        key("u"); ok("m review: u undoes the lightness tag", !QV().lightness); }
      for (const t of [TV, TM2, TI]) S.pairs.splice(S.pairs.findIndex(q => q.t === t), 1);
      if (S.edit) key("E"); S.half = DEF.half; S.mrev = false; S.viol = null;
      ok("QC test pairs removed", S.pairs.length === nb); }
    // session isolation (--session builds)
    if (SESSION) {
      const nb = S.pairs.length, st0 = im().stem;
      ok("session: own storage key", KEY === "pair_annot_v1__" + SESSION && KEY !== "pair_annot_v1");
      ok("session: saved state carries the session", state().session === SESSION);
      const other = JSON.stringify({session: "other", pairs: [{image: st0, type: "i", a_row: 1, a_col: 1, b_row: 2, b_col: 2, half: 4, t: 1}]});
      ok("session: refuses a file from another session", loadJSONText(other, "other.json", true) === false && S.pairs.length === nb);
      const nosess = JSON.stringify({pairs: [{image: st0, type: "i", a_row: 1, a_col: 1, b_row: 2, b_col: 2, half: 4, t: 1}]});
      ok("session: refuses a file without a session (e.g. the shared-key tool)", loadJSONText(nosess, "old.json", true) === false && S.pairs.length === nb);
      const outside = JSON.stringify({session: SESSION, pairs: [{image: "not_in_this_session", type: "i", a_row: 1, a_col: 1, b_row: 2, b_col: 2, half: 4, t: 1}]});
      ok("session: refuses pairs on images outside the list", loadJSONText(outside, "outside.json", true) === false && S.pairs.length === nb);
      ok("session: accepts its own file", foreign({session: SESSION, pairs: [{image: st0}]}) === null);
    } else ok("no session: shared key as before", KEY === "pair_annot_v1" && state().session === undefined);

    // 2. edit mode: select
    key("E"); ok("E enters edit mode, e still exposure", S.edit && !S.x4);
    key("e"); ok("e toggles exposure in edit mode", S.x4 && S.edit); key("e");
    zoom4(); click(115, 230);
    ok("select by clicking the segment", S.selT === T1 && S.active === "a");
    click(700, 50); ok("click on empty space deselects", S.selT === null);
    click(117, 230); ok("1.8 img px = 7.2 screen px off the segment: no select", S.selT === null);
    click(116, 230); ok("0.9 img px = 3.6 screen px off: selects", S.selT === T1);
    key("Escape"); ok("Esc deselects", S.selT === null);
    key("Tab"); ok("Tab selects the first pair", S.selT === T1);
    key("Tab"); ok("Tab cycles", S.selT === T3);
    key("Tab"); ok("Tab wraps", S.selT === T1);
    key("Tab", {shiftKey: true}); ok("Shift+Tab cycles back", S.selT === T3);
    key("Tab");
    // 3. type keys
    key("m"); const t1 = P().type; key("b"); const t2 = P().type; key("i"); const t3 = P().type;
    ok("i/m/b set the type", t1 === "m" && t2 === "b" && t3 === "i");
    key("t"); const c1 = P().type; key("t"); const c2 = P().type; key("t");
    ok("t cycles i->m->b->i", c1 === "m" && c2 === "b" && P().type === "i");
    // 4. swap
    key("w"); ok("w swaps A and B", same(ends(P()), [130, 260, 100, 200])); key("w");
    ok("w twice restores", same(ends(P()), [100, 200, 130, 260]));
    // 5. half-sizes
    key("]"); ok("] grows both", hA(P()) === 5 && hB(P()) === 5 && P().half === 5 && !("half_a" in P()));
    key("["); ok("[ shrinks both", hA(P()) === 4 && hB(P()) === 4);
    key("]", {altKey: true, code: "BracketRight"}); ok("Alt+] grows the active end only", hA(P()) === 5 && hB(P()) === 4 && P().half_a === 5);
    key("z"); key("[", {altKey: true, code: "BracketLeft"}); ok("z + Alt+[ shrinks B only", hA(P()) === 5 && hB(P()) === 3);
    key("w"); ok("w swaps the half-sizes too", hA(P()) === 3 && hB(P()) === 5); key("w");
    key("a"); key("[", {altKey: true, code: "BracketLeft"}); key("]", {altKey: true, code: "BracketRight"});
    ok("a + Alt+[ / Alt+] on A", hA(P()) === 5 && hB(P()) === 3 && S.active === "a");
    // 6. nudge (A: right 1, down 5; B: left 1, up 5); consecutive nudges of one end merge into one edit
    const nEd0 = P().edits.length;
    key("ArrowRight"); key("ArrowDown", {shiftKey: true});
    ok("arrows nudge A (1 px, Shift 5 px)", same(ends(P()), [105, 201, 130, 260]));
    ok("nudges of one end merge into one edit", P().edits.length === nEd0 + 1 && same(P().edits[nEd0].before, {a_row: 100, a_col: 200}),
       P().edits[nEd0]);
    key("z"); key("ArrowLeft"); key("ArrowUp", {shiftKey: true});
    ok("arrows nudge B", same(ends(P()), [105, 201, 125, 259]));
    // 7. drag the A patch by (+3, +2)
    mouse("mousedown", 105, 201); ok("mousedown on a patch makes it active", S.active === "a" && S.selT === T1);
    move(106, 202); move(108, 203); mouse("mouseup", 108, 203); mouse("click", 108, 203);
    ok("drag moves the patch", same(ends(P()), [108, 203, 125, 259]));
    const lastE = P().edits[P().edits.length - 1];
    ok("drag is one edit with before/after", lastE.op === "drag" && same(lastE.before, {a_row: 105, a_col: 201}) &&
       same(lastE.after, {a_row: 108, a_col: 203}), lastE);
    ok("click after drag does not place points", !S.a && !S.b);
    // 8. undo
    key("u"); ok("u undoes the drag", same(ends(P()), [105, 201, 125, 259]) && P().edits[P().edits.length - 1].op !== "drag");
    key("u"); ok("u undoes the merged B nudges", same(ends(P()), [105, 201, 130, 260]));
    key("u"); key("u"); key("u");
    ok("u undoes the A nudges and the two Alt half edits", same(ends(P()), [100, 200, 130, 260]) && hA(P()) === 5 && hB(P()) === 3);
    // 9. suggestion (g previews, Enter applies)
    await ensureRaw(im().stem);
    ok("pixel data decoded", RAW[im().stem].state === "ready", RAW[im().stem].state);
    const hBefore = [hA(P()), hB(P())];
    key("g"); const sg = S.suggest;
    ok("g makes a preview without applying it", sg && sg.t === T1 && same([hA(P()), hB(P())], hBefore), sg);
    if (sg && sg.h) {
      const pp = plateau(P(), sg.h, sg.h);
      let larger = true;
      for (let h = sg.h + 1; h <= DEF.suggest_max; h++) { const z = plateau(P(), h, h);
        if (patchOk(z.sA) && patchOk(z.sB) && z.pA <= DEF.plateau_tol && z.pB <= DEF.plateau_tol) larger = false; }
      ok("suggestion valid, on plateau and the largest such h", patchOk(pp.sA) && patchOk(pp.sB) &&
         pp.pA <= DEF.plateau_tol && pp.pB <= DEF.plateau_tol && larger, {h: sg.h, pA: pp.pA, pB: pp.pB});
      key("Enter"); ok("Enter applies the suggestion", hA(P()) === sg.h && hB(P()) === sg.h &&
                       P().edits[P().edits.length - 1].op === "suggest_half");
      key("u");
    } else { key("Enter"); ok("Enter without a usable suggestion changes nothing", same([hA(P()), hB(P())], hBefore)); }
    key("Escape");   // dismisses a pending suggestion, if any
    // a pair across a real step, found by search, so that g -> Enter is exercised with a usable suggestion
    let probe = null;
    search: for (let r = 60; r < im().H - 60; r += 23) for (let c = 60; c < im().W - 100; c += 17) {
      const q = {image: im().stem, type: "i", a_row: r, a_col: c, b_row: r, b_col: c + 24, half: 4};
      const p = plateau(q, 1, 1);
      if (p && p.step > 0.3) { const h = suggestHalf(q); if (h && h < DEF.suggest_max) { probe = q; break search; } }
    }
    if (ok("found a probe pair with a suggestion below the maximum", !!probe, probe && ends(probe))) {
      S.pairs.push({...probe, t: newT()}); const TP = S.pairs[S.pairs.length - 1].t, PP = () => S.pairs.find(q => q.t === TP);
      zoomTo(PP()); select(PP()); key("g"); const h = S.suggest && S.suggest.h;
      ok("g previews the probe's suggestion", h >= 1 && hA(PP()) === 4, S.suggest);
      key("Enter"); ok("Enter applies it as one audited edit", hA(PP()) === h && hB(PP()) === h &&
                       same(PP().edits, [{op: "suggest_half", at: PP().edits[0].at, before: {half: 4}, after: {half: h}}]), PP().edits);
      key("u"); ok("u reverts it", hA(PP()) === 4 && !PP().edits);
      S.pairs.pop(); S.undo = []; zoom4(); select(P());
    }
    // 10. delete and restore
    const n0 = S.pairs.length, idx0 = S.pairs.findIndex(q => q.t === T1);
    if (S.selT !== T1) select(P());
    key("Delete");
    ok("Delete moves the pair to the deleted list", S.pairs.length === n0 - 1 && S.deleted.some(q => q.t === T1) && S.selT === null);
    key("r"); ok("r restores it in place with an audit entry", S.pairs.length === n0 && S.pairs[idx0].t === T1 && S.selT === T1 &&
                 same(P().edits.slice(-2).map(x => x.op), ["delete", "restore"]) && !("deleted_at" in P()));
    key("Backspace"); ok("Backspace deletes", !S.pairs.some(q => q.t === T1));
    key("u"); ok("u undoes the delete", S.pairs.some(q => q.t === T1) && !S.deleted.some(q => q.t === T1));
    key("u"); ok("u undoes the restore", !S.pairs.some(q => q.t === T1));
    key("u"); ok("u undoes the first delete", S.pairs.findIndex(q => q.t === T1) === idx0 && !P().edits.some(x => x.op === "delete"));
    // 11. audit log contents
    ok("audit: every edit has op, timestamp and original values", P().edits.every(x => x.op && !isNaN(Date.parse(x.at)) && x.before),
       P().edits.map(x => x.op));
    ok("audit: first edit records the original type", P().edits[0].op === "type" && same(P().edits[0].before, {type: "i"}) &&
       same(P().edits[0].after, {type: "m"}));
    // 12. review CSV navigation
    loadReviewText(`image,t,reason\n${DATA.images[0].stem},${T3},check B patch\n${DATA.images[0].stem},${T1},"plateau, A side"\n` +
                   `x,${T4},second image\nx,${TD},deleted one\nx,123,missing\n`, "pairs_to_review.csv");
    ok("review list loaded", S.review.list.length === 5 && S.review.list[1].reason === "plateau, A side");
    key("n"); ok("n goes to the first listed pair", S.i === 0 && S.selT === T3 && document.getElementById("info").textContent.includes("check B patch"));
    key("n"); ok("n goes to the next listed pair (with its reason)", S.selT === T1 && document.getElementById("info").textContent.includes("plateau, A side"));
    key("n"); ok("n switches image", S.i === 1 && S.selT === T4);
    key("p"); ok("p goes back", S.i === 0 && S.selT === T1);
    key("n"); key("n"); ok("listed deleted pair is shown", S.revDel === TD && S.selT === null && document.getElementById("info").textContent.includes("DELETED"));
    key("r"); ok("r restores the listed deleted pair", S.pairs.some(q => q.t === TD) && !S.deleted.some(q => q.t === TD) && S.selT === TD);
    key("n"); ok("missing t is reported", S.review.k === 4 && S.selT === null && /not among/.test(S.lastToast));
    key("n"); ok("n stops at the end", S.review.k === 4);
    const i0 = S.i; key("N"); ok("N still changes image", S.i === (i0 + 1) % DATA.images.length); key("P");
    // 12b. review verdicts: k keep, i/m/b relabel (logged), f fixed, d delete (+ undo), F fit
    loadReviewText(`t,image\n${T3},x\n${T1},x\n${T4},x\n`, "review_blind.csv");
    const PT = t => S.pairs.find(q => q.t === t), lastV = t => { const q = PT(t) || S.deleted.find(x => x.t === t);
      return q && q.review_verdicts ? q.review_verdicts[q.review_verdicts.length - 1] : null; };
    ok("blind review list (t, image only) loads", S.review.list.length === 3);
    key("n"); key("k"); ok("k records keep on the listed pair", lastV(T3) && lastV(T3).verdict === "keep" && lastV(T3).list === "review_blind.csv");
    key("n"); const ty0 = PT(T1).type, ty1 = ty0 === "m" ? "i" : "m"; key(ty1);
    ok("i/m/b on a listed pair relabels and logs it", PT(T1).type === ty1 && lastV(T1).verdict === "relabel" &&
       lastV(T1).from === ty0 && lastV(T1).to === ty1);
    key("f"); ok("f records fixed (an edit was made)", lastV(T1).verdict === "fixed");
    key("n"); key("d"); ok("d records delete and deletes the pair", !PT(T4) && S.deleted.some(q => q.t === T4) && lastV(T4).verdict === "delete");
    key("u"); ok("u undoes the delete verdict", PT(T4) && !(PT(T4).review_verdicts || []).length);
    S.views[S.i] = {s: 7, ox: 3, oy: 3}; key("F"); fit(); const fv = JSON.stringify(S.views[S.i]); S.views[S.i] = {s: 7, ox: 3, oy: 3};
    key("F"); ok("F fits the view in review mode", JSON.stringify(S.views[S.i]) === fv);
    ok("no detection data in the tool", !("det" in DATA) && !DATA.images.some(d => "illum" in d));

    // 13. JSON save/load round trip (through the real save() blob and the real loader)
    const snapBefore = JSON.stringify({p: S.pairs, d: S.deleted, v: S.verdicts});
    const name1 = save(), txt = await S.lastBlob.text();
    S.pairs = []; S.deleted = []; S.verdicts = {};
    loadJSONText(txt, name1, true);
    ok("JSON round trip preserves pairs, edits, deleted and verdicts", JSON.stringify({p: S.pairs, d: S.deleted, v: S.verdicts}) === snapBefore);
    const obj = JSON.parse(txt);
    ok("saved JSON has the audit fields", obj.version === 2 && obj.deleted.length === S.deleted.length && obj.n_edited === S.pairs.filter(q => q.edits).length);
    const name2 = save();
    ok("save never reuses the loaded file name", name2 !== name1 && S.loadedFrom.includes(name1), [name1, name2]);
    key("E"); ok("E leaves edit mode", !S.edit && S.selT === null);
    // 14. per-patch statistics for the Python parity check
    const stats = [];
    for (const q of S.pairs.slice(0, 3)) {
      await ensureRaw(q.image);
      for (const [r, c, h] of [[q.a_row, q.a_col, hA(q)], [q.b_row, q.b_col, hB(q)]]) {
        const s = patchStats(q.image, r, c, h); stats.push({stem: q.image, r, c, h, med: s.med, nValid: s.nValid, nBad: s.nBad});
      }
    }
    res.push("STATS " + JSON.stringify(stats));
  } catch (err) { res.push("FAIL exception " + err + "\n" + err.stack); }
  const pass = res.every(r => !r.startsWith("FAIL"));
  out.style.display = "block";
  out.textContent = (pass ? "SELFTEST PASS" : "SELFTEST FAIL") + "\n" + res.join("\n") + "\nimages " + DATA.images.length;
  document.title = pass ? "SELFTEST PASS" : "SELFTEST FAIL";
  S.i = 0; setEdit(true); const q0 = S.pairs.find(q => q.image === im().stem);   // leave a selected pair on screen
  if (q0) { zoomTo(q0); select(q0); dispatchEvent(new KeyboardEvent("keydown", {key: "g"})); } else { fit(); draw(); }
  out.style.maxHeight = "45%";
})();
</script></body></html>
"""

if __name__ == "__main__":
    main()
