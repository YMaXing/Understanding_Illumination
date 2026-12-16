#!/usr/bin/env python3
"""Unified smoothness-loss weight w_union for any linear RGB TIFFs, plus a visualization gallery.

    w_union = clip(min(geom_v1_1 w, w_illum), 0.05, 1)

  geom_v1_1 w   geometric-edge weight (geometry/dedicated, the default pipeline): low at depth steps, folds, creases
  w_illum       illumination-edge weight of the default detector (export_weights.py arm "default" = h29_h35sb:
                H29 + H35-SB on step - material; working default by owner judgement, not validated):
                1 - 0.95 soft, soft = exp(-max(d - r0, 0)^2 / (2 sigma^2)) for d <= r0 + 3 sigma (frozen r0 2, sigma 1)
  w = 1 keeps the full smoothness penalty; w -> 0.05 relaxes it. Material edges are not relaxed.

This script computes no weight itself. It chains the project's own tools, skipping any step whose outputs already exist
(or whose folder you pass), then renders the maps:
  1 geometry   geometry/dedicated: python -m illum_baseline infer (DA3 on the GPU; CPU fallback)  -> <out>/geometry/
  2 ISD maps   log_chromaticity/make_isd_and_logchroma.py (resize-512 ViT maps, as on the dev set)  -> <out>/isd/
  3 raw step   illumination_edge/candidates.py run --baselines (step_raw = the ../edges step detector) -> <out>/candidates/
  4 weights    illumination_edge/export_weights.py run --arms default (the frozen runner; manifest checks) -> <out>/weights/
  5 gallery    <out>/viz/<stem>_*.png, <out>/index.html (relative paths; opens via file://), <out>/stats.json

    loss/run.sh unified_weight.py run --images DIR_OR_TIF --out OUT [--stems S ...]
        [--geom-dir G] [--isd-dir D] [--raw-dir R]     # reuse existing inputs instead of steps 1-3
        [--soft-r0 R0 --soft-sigma SG] [--workers N] [--force]
    loss/run.sh unified_weight.py viz --images DIR --weights OUT/weights/default --geom-dir G --out OUT

Inputs: 3-channel uint16 linear TIFFs named <stem>.tif (the exporter reads <img-dir>/<stem>.tif). All maps are in the
TIFF's stored pixel frame, at its full resolution. OUT must not be inside the image folder (the geometry tool refuses).
"""

import argparse
import datetime as dt
import html
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
CODEBASE = HERE.parent
IE = CODEBASE / "illumination_edge"
GEO = CODEBASE / "geometry" / "dedicated"
LC = CODEBASE / "log_chromaticity"
sys.path.insert(0, str(IE))
import common as C  # noqa: E402  (load_rgb, tone; illumination_edge helpers)

W_MIN, THR = 0.05, 0.5
ENV = ["env", "-u", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE=1"]


def sh(cmd, cwd=None):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)


def list_stems(images, stems):
    p = Path(images)
    if p.is_file():
        found = [p]
        img_dir = p.parent
    else:
        img_dir = p
        found = sorted(q for q in p.iterdir() if q.suffix.lower() in (".tif", ".tiff") and not q.name.startswith("."))
    bad = [q.name for q in found if q.suffix != ".tif"]
    if bad:
        raise SystemExit(f"the exporter reads <stem>.tif; rename or copy these first: {bad}")
    all_stems = [q.stem for q in found]
    if stems:
        miss = [s for s in stems if s not in all_stems]
        if miss:
            raise SystemExit(f"no <stem>.tif in {img_dir} for {miss}")
        all_stems = list(stems)
    if not all_stems:
        raise SystemExit(f"no .tif images in {images}")
    return img_dir.resolve(), all_stems


def missing(d, stems, pattern):
    return [s for s in stems if not (Path(d) / pattern.format(s)).exists()]


# ---------------------------------------------------------------- steps 1-4
def ensure_geometry(img_dir, stems, out, a):
    if a.geom_dir:
        return Path(a.geom_dir)
    gdir = out / "geometry" / "stage_b" / "geom_v1_1"
    todo = stems if a.force else missing(gdir, stems, "{}.npz")
    if todo:
        sh(ENV + ["uv", "run", "--project", GEO, "python", "-m", "illum_baseline", "infer", "-i", img_dir, "-o", out / "geometry",
                  "--stems", *todo, "--no-viz"] + (["--force"] if a.force else []), cwd=GEO)
    return gdir


def ensure_isd(img_dir, stems, out, a):
    if a.isd_dir:
        return Path(a.isd_dir)
    d = out / "isd"
    todo = stems if a.force else missing(d, stems, "{}_isd.tiff")
    for s in todo:               # per file: the tool takes a file or a whole folder
        sh(ENV + ["uv", "run", "--project", LC, "python", LC / "make_isd_and_logchroma.py", img_dir / f"{s}.tif", d, "--no-preview"])
    return d


def ensure_raw(img_dir, stems, isd_dir, out, a):
    if a.raw_dir:
        return Path(a.raw_dir)
    d = out / "candidates"
    todo = stems if a.force else missing(d / "step_raw", stems, "{}.npz")
    for s in todo:
        sh([IE / "run.sh", "candidates.py", "run", img_dir / f"{s}.tif", "--isd-dir", isd_dir, "--out", d,
            "--candidates", "step_minus_material", "--baselines", "--workers", "1"])
    return d / "step_raw"


def ensure_weights(img_dir, stems, isd_dir, raw_dir, geom_dir, out, a):
    d = out / "weights"
    todo = stems if a.force else missing(d / "default", stems, "{}.npz")
    if todo:
        width = ["--soft-r0", a.soft_r0, "--soft-sigma", a.soft_sigma] if a.soft_r0 is not None else []
        sh([IE / "run.sh", "export_weights.py", "run", "--stems", *todo, "--img-dir", img_dir, "--isd-dir", isd_dir,
            "--raw-dir", raw_dir, "--geom-dir", geom_dir, "--out", d, "--arms", "default", "--workers", a.workers] + width)
    return d / "default"


# ---------------------------------------------------------------- step 5: gallery
def gray(w):
    return cv2.cvtColor((np.clip(w, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def source_map(photo_bgr, wg, wi, wu):
    """Dimmed photo; w_union < 0.5 coloured by the term(s) below 0.5 there (BGR)."""
    out = (photo_bgr * 0.45).astype(np.uint8)
    g, i = (wg < THR), (wi < THR)
    out[g & ~i] = (255, 140, 40)       # geometry only: blue
    out[i & ~g] = (0, 150, 255)        # illumination only: orange
    out[g & i] = (230, 80, 210)        # both: magenta
    return out


def render(stem, img_dir, weights_dir, geom_dir, vdir, width):
    img = C.load_rgb(img_dir / f"{stem}.tif")
    H, W = img.shape[:2]
    z = np.load(weights_dir / f"{stem}.npz")
    wi, wu = z["w_illum"].astype(np.float32), z["w_union"].astype(np.float32)
    wg = np.load(geom_dir / f"{stem}.npz")["w"].astype(np.float32)
    if not (wg.shape == wi.shape == wu.shape == (H, W)):
        raise SystemExit(f"{stem}: shapes image {(H, W)}, geom {wg.shape}, w_illum {wi.shape}, w_union {wu.shape}")
    # w_union is the exporter's; check it is the stated combination of the two terms
    exp = np.clip(np.minimum(wg, wi), W_MIN, 1)
    if not np.allclose(wu, exp, atol=1e-6):
        raise SystemExit(f"{stem}: w_union differs from clip(min(geom w, w_illum)) by {np.abs(wu - exp).max():.2e}")
    photo = C.tone(img)[..., ::-1]
    h = int(round(H * width / W))
    rs = lambda x, it=cv2.INTER_AREA: cv2.resize(x, (width, h), interpolation=it)
    panels = {"photo": photo, "geom": gray(wg), "illum": gray(wi), "union": gray(wu), "source": source_map(photo, wg, wi, wu)}
    for k, v in panels.items():
        cv2.imwrite(str(vdir / f"{stem}_{k}.png"), rs(v))
        if k != "photo":
            cv2.imwrite(str(vdir / "full" / f"{stem}_{k}.png"), v)     # full resolution, for zooming
    lo = lambda x: float((x < THR).mean())
    g, i = wg < THR, wi < THR
    return dict(stem=stem, H=H, W=W, w=width, h=h, frac_geom=lo(wg), frac_illum=lo(wi), frac_union=lo(wu),
                frac_geom_only=float((g & ~i).mean()), frac_illum_only=float((i & ~g).mean()), frac_both=float((g & i).mean()),
                arm=str(z["arm"]), soft_r0=float(z["soft_r0"]), soft_sigma=float(z["soft_sigma"]))


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Unified smoothness weight</title>
<style>
:root { --bg:#16181c; --panel:#202329; --line:#363a42; --fg:#e8e8e8; --dim:#9aa0a8; --acc:#ffb020; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.45 system-ui, sans-serif; padding:16px max(16px, 2vw) 48px; }
h1 { font-size:18px; margin:0 0 6px; } h2 { font-size:15px; margin:0; }
.note { color:var(--dim); max-width:110ch; margin:4px 0; } code { background:#2a2d33; padding:0 4px; border-radius:3px; }
.legend { display:flex; flex-wrap:wrap; gap:6px 18px; align-items:center; margin:10px 0 18px; color:var(--dim); font-size:13px; }
.ramp { width:150px; height:10px; background:linear-gradient(90deg,#0d0d0d,#fff); border:1px solid var(--line); display:inline-block; vertical-align:middle; margin:0 6px; }
.sw { width:14px; height:14px; display:inline-block; vertical-align:middle; margin-right:5px; border-radius:2px; }
.img { background:var(--panel); border:1px solid var(--line); border-radius:6px; padding:10px; margin:0 0 16px; }
.head { display:flex; flex-wrap:wrap; justify-content:space-between; gap:6px 16px; margin-bottom:8px; }
.stats { color:var(--dim); font-size:12.5px; font-variant-numeric:tabular-nums; }
.row { display:grid; grid-template-columns:repeat(5, minmax(0, 1fr)); gap:6px; }
figure { margin:0; } figure img { width:100%; height:auto; display:block; border-radius:3px; }
figcaption { color:var(--dim); font-size:12px; margin-top:3px; }
table { border-collapse:collapse; margin:6px 0 20px; font-size:13px; font-variant-numeric:tabular-nums; }
td, th { border:1px solid var(--line); padding:3px 8px; text-align:right; } th { background:var(--panel); font-weight:600; } td:first-child, th:first-child { text-align:left; }
@media (max-width:900px) { .row { grid-template-columns:repeat(2, minmax(0, 1fr)); } }
</style></head><body>
<h1>Unified smoothness-loss weight: w_union = clip(min(geom_v1_1 w, w_illum), 0.05, 1)</h1>
<p class="note">__INFO__</p>
<div class="legend"><span>weights: 0.05 <span class="ramp"></span> 1 &nbsp;(black = relaxed, white = full smoothness)</span>
<span>source of w_union &lt; 0.5:</span><span><span class="sw" style="background:#2f8cff"></span>geometry only</span>
<span><span class="sw" style="background:#ff9600"></span>illumination only</span><span><span class="sw" style="background:#d250e6"></span>both</span></div>
__TABLE__
__ROWS__
</body></html>"""


def gallery(rows, out, meta):
    pct = lambda x: f"{100 * x:.1f}%"
    tbl = ("<table><tr><th>image</th><th>geom w &lt; 0.5</th><th>w_illum &lt; 0.5</th><th>w_union &lt; 0.5</th>"
           "<th>geometry only</th><th>illumination only</th><th>both</th></tr>" +
           "".join(f"<tr><td>{html.escape(r['stem'])}</td><td>{pct(r['frac_geom'])}</td><td>{pct(r['frac_illum'])}</td>"
                   f"<td>{pct(r['frac_union'])}</td><td>{pct(r['frac_geom_only'])}</td><td>{pct(r['frac_illum_only'])}</td>"
                   f"<td>{pct(r['frac_both'])}</td></tr>" for r in rows) + "</table>")
    cap = {"photo": "photo (tonemapped)", "geom": "geom_v1_1 w", "illum": "w_illum (default detector)",
           "union": "<b>w_union</b> (the loss weight)", "source": "where w_union &lt; 0.5, by source"}
    body = []
    for r in rows:
        s = html.escape(r["stem"])
        figs = "".join(f'<figure><a href="viz/{"full/" if k != "photo" else ""}{s}_{k}.png"><img src="viz/{s}_{k}.png" alt="{s} {k}" '
                       f'width="{r["w"]}" height="{r["h"]}" loading="lazy"></a><figcaption>{c}</figcaption></figure>' for k, c in cap.items())
        body.append(f'<section class="img"><div class="head"><h2>{s}</h2><span class="stats">{r["W"]}&times;{r["H"]} &middot; '
                    f'w_union &lt; 0.5 on {pct(r["frac_union"])} (geometry {pct(r["frac_geom"])}, illumination {pct(r["frac_illum"])})</span></div>'
                    f'<div class="row">{figs}</div></section>')
    info = (f"{len(rows)} images &middot; illumination arm <code>{html.escape(meta['arm'])}</code> (export_weights.py "
            f"<code>default</code>; working default by owner judgement, failed blind confirmation, not validated) &middot; soft width "
            f"r0 {meta['soft_r0']:g} px, sigma {meta['soft_sigma']:g} px (a loss hyperparameter) &middot; built {meta['at']}. "
            "All maps are in each TIFF's stored frame at full resolution; click a panel for the full-resolution PNG. "
            "Use the map as weights on neighbour differences (multiply, never divide).")
    (out / "index.html").write_text(PAGE.replace("__INFO__", info).replace("__TABLE__", tbl).replace("__ROWS__", "\n".join(body)))


def do_viz(img_dir, stems, weights_dir, geom_dir, out, width):
    vdir = out / "viz"
    (vdir / "full").mkdir(parents=True, exist_ok=True)
    rows = [render(s, img_dir, Path(weights_dir), Path(geom_dir), vdir, width) for s in stems]
    arms = {(r["arm"], r["soft_r0"], r["soft_sigma"]) for r in rows}
    if len(arms) != 1:
        raise SystemExit(f"mixed arms / widths across images: {arms}")
    arm, r0, sg = arms.pop()
    meta = dict(at=dt.datetime.now().isoformat(timespec="seconds"), arm=arm, soft_r0=r0, soft_sigma=sg, w_min=W_MIN, threshold=THR,
                weights_dir=str(weights_dir), geom_dir=str(geom_dir), images=str(img_dir))
    (out / "stats.json").write_text(json.dumps(dict(meta=meta, images=rows), indent=1))
    gallery(rows, out, meta)
    print(out / "index.html")
    return rows


def cmd_run(a):
    out = Path(a.out).resolve()
    img_dir, stems = list_stems(a.images, a.stems)
    if out == img_dir or img_dir in out.parents:
        raise SystemExit("--out must not be inside the image folder")
    out.mkdir(parents=True, exist_ok=True)
    geom = ensure_geometry(img_dir, stems, out, a)
    isd = ensure_isd(img_dir, stems, out, a)
    raw = ensure_raw(img_dir, stems, isd, out, a)
    for d, pat, nm in ((geom, "{}.npz", "geometry"), (isd, "{}_isd.tiff", "ISD"), (raw, "{}.npz", "raw step")):
        miss = missing(d, stems, pat)
        if miss:
            raise SystemExit(f"{nm} inputs missing in {d}: {miss}")
    weights = ensure_weights(img_dir, stems, isd, raw, geom, out, a)
    (out / "inputs.json").write_text(json.dumps(dict(images=str(img_dir), stems=stems, geom_dir=str(geom), isd_dir=str(isd),
                                                     raw_dir=str(raw), weights_dir=str(weights)), indent=1))
    do_viz(img_dir, stems, weights, geom, out, a.width)


def cmd_viz(a):
    img_dir, stems = list_stems(a.images, a.stems)
    do_viz(img_dir, stems, Path(a.weights), Path(a.geom_dir), Path(a.out).resolve(), a.width)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="compute missing inputs, export w_union, render the gallery")
    v = sub.add_parser("viz", help="render the gallery from existing w_union and geometry npz files")
    for p in (r, v):
        p.add_argument("--images", required=True, help="folder of <stem>.tif, or one .tif")
        p.add_argument("--out", required=True)
        p.add_argument("--stems", nargs="+")
        p.add_argument("--width", type=int, default=480, help="panel width in the gallery (px)")
    r.add_argument("--geom-dir", help="existing geom_v1_1 <stem>.npz folder (skips step 1)")
    r.add_argument("--isd-dir", help="existing <stem>_isd.tiff folder (skips step 2)")
    r.add_argument("--raw-dir", help="existing raw step <stem>.npz folder with 'illum' (skips step 3)")
    r.add_argument("--soft-r0", type=float, help="soft-map plateau (px); with --soft-sigma; default: the arm's frozen width")
    r.add_argument("--soft-sigma", type=float)
    r.add_argument("--workers", type=int, default=6)
    r.add_argument("--force", action="store_true", help="recompute steps whose outputs exist")
    v.add_argument("--weights", required=True, help="folder of exporter <stem>.npz (w_illum, w_union)")
    v.add_argument("--geom-dir", required=True)
    a = ap.parse_args()
    if a.cmd == "run" and (a.soft_r0 is None) != (a.soft_sigma is None):
        ap.error("--soft-r0 and --soft-sigma go together")
    cv2.setNumThreads(1)
    {"run": cmd_run, "viz": cmd_viz}[a.cmd](a)


if __name__ == "__main__":
    main()
