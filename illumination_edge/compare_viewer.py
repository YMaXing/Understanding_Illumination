#!/usr/bin/env python3
"""Visual comparison of the three frozen candidates on the 10 development images (no tuning, existing outputs).

    PAIRS_SNAPSHOT=v2 illumination_edge/run.sh compare_viewer.py build      # outputs/viewer/compare.html + compare_data/
    PAIRS_SNAPSHOT=v2 illumination_edge/run.sh compare_viewer.py sheets     # outputs/viewer/sheets/<stem>.png
    PAIRS_SNAPSHOT=v2 illumination_edge/run.sh compare_viewer.py selftest   # headless Chrome: compare.html#selftest
    PAIRS_SNAPSHOT=v2 illumination_edge/run.sh compare_viewer.py all

Detections: outputs/frozen_verify/<candidate>/<stem>.npz, written by the frozen CLI (candidates.py verify; bit-identical
to outputs/det/{diag_mat, p4, ablC}). Geometric mask: geom_v1_1 w < 0.5. Pairs: the frozen v2 CSV (sky rule applied).

Viewer (self-contained HTML; per-image pixel data lazily loaded from compare_data/<stem>.js next to it):
  base = tonemapped image (e: x4 exposure, d: dim), wheel zoom, drag pan, f fit
  layers  y illumination (yellow)  c ambiguous (cyan)  m material (magenta)  g geometric w < 0.5 (translucent blue)
          i i/b pairs  k m pairs: green = correct outcome (i/b: hit; m: no detection), red = error (i/b: miss;
          m: hit = confusion). Hit = an illumination pixel within 1 px of the A-B segment (pairs_score.near_segment),
          computed for the candidate shown in that panel
  modes   overlay (one candidate; 1 / 2 / 3 switch instantly), s toggles side by side (three synchronized panels)
  N / P (or n / p) image; h help. The panel lists the selected candidate's per-image numbers (split_metrics
  default points): i+b recall, (a) boundary confusion, (b) off-boundary false alarms, (c) patch false-alarm rate.
  #selftest checks the decoded bitplanes against the npz pixel counts, recomputes every pair hit in JavaScript, and
  drives the key / wheel handlers.
Sheets (no pair labels): row 1 input | step - material | Phase 4 | variant C (illumination yellow, ambiguous cyan, dimmed
  base); row 2 unique detections (illumination or ambiguous of exactly one candidate: no other candidate's detection
  within 1 px), full image and both crops, coloured by candidate; rows 3-4 the two crops per candidate at x2:
  "largest shadow boundary" = the largest connected consensus illumination edge (>= 2 candidates within 1 px; more than
  2 px from geom_v1_1 w < 0.5 and from every candidate's material edges; 3x3
  bridging; components whose bounding box is >= 4% filled are texture clusters and rank last),
  "most textured" = the window with the highest high-pass log-luminance energy (sky and invalid pixels excluded).
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import base64
import html
import json
import re
import subprocess
import zlib
from pathlib import Path

import cv2
import numpy as np

import common as C

OUT = C.OUT / "viewer"
DETS = C.OUT / "frozen_verify"
CANDS = [("step_minus_material", "step \u2212 material", "ref_nogeom", (40, 120, 220)),
         ("phase4", "Phase 4", "p4", (220, 110, 30)),
         ("variant_c", "variant C", "ablC", (60, 170, 60))]
CLASSES = ("illum", "ambiguous", "material")
CHROME = PP.tool_or_none("chrome") or ""  # paths.local.json: chrome
CROP = 200


def b64png(bgr):
    return base64.b64encode(cv2.imencode(".png", bgr)[1].tobytes()).decode()


def bits(m):
    return base64.b64encode(zlib.compress(np.packbits(m.astype(bool).ravel()).tobytes(), 9)).decode()


def load_det(cand, stem):
    z = np.load(DETS / cand / f"{stem}.npz")
    return {k: z[k].astype(bool) for k in CLASSES}


def pairs_v2():
    import pairs_score as PS
    if PS.snapshot()[0] != "v2":
        raise SystemExit("run with PAIRS_SNAPSHOT=v2")
    return PS.read_pairs(PS.snapshot()[1]["csv"]), PS


# ---------------------------------------------------------------- viewer
def build(args):
    import split_metrics as SM
    pairs, PS = pairs_v2()
    data_dir = OUT / "compare_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    images = []
    for p in C.list_images():
        s = p.stem
        img = C.load_rgb(p)
        H, W = img.shape[:2]
        w, _ = C.load_geom(s, (H, W))
        geom = w < 0.5
        dets = {c: load_det(c, s) for c, _, _, _ in CANDS}
        Q = [q for q in pairs if q["image"] == s]
        plist = [dict(t=q["t"], type=q["type"], a=[int(q["a_row"]), int(q["a_col"])], b=[int(q["b_row"]), int(q["b_col"])],
                      ha=int(q["half_a"]), hb=int(q["half_b"]),
                      hit={c: bool(PS.near_segment(q, dets[c]["illum"])) for c, _, _, _ in CANDS}) for q in Q]
        nums = {}
        for c, _, dev, _ in CANDS:
            rows = {r["set"]: (r["hit"], r["n"]) for r in SM.eval_default((s, dev))}
            nums[c] = {k: [int(v[0]), int(v[1])] for k, v in rows.items()}
        counts = {c: {k: int(dets[c][k].sum()) for k in CLASSES} for c, _, _, _ in CANDS}
        payload = dict(base=b64png(C.tone(img)[..., ::-1]), x4=b64png(C.tone(img, gain=4.0)[..., ::-1]), geom=bits(geom),
                       masks={c: {k: bits(dets[c][k]) for k in CLASSES} for c, _, _, _ in CANDS})
        (data_dir / f"{s}.js").write_text(f"window.VIEW_DATA = window.VIEW_DATA || {{}}; window.VIEW_DATA[{json.dumps(s)}] = "
                                          + json.dumps(payload) + ";\n")
        images.append(dict(stem=s, H=H, W=W, pairs=plist, nums=nums, counts=counts, geom_count=int(geom.sum())))
        print(f"{s}: {len(plist)} pairs; " + ", ".join(f"{c} illum {counts[c]['illum']}" for c, _, _, _ in CANDS))
    data = dict(images=images, data_dir=data_dir.name,
                cands=[dict(key=c, name=n, color=list(col)) for c, n, _, col in CANDS],
                snapshot=PS.snapshot()[0], dets=str(DETS))
    (OUT / "compare.html").write_text(HTML.replace("__DATA__", json.dumps(data)), encoding="utf-8")
    side = sum(f.stat().st_size for f in data_dir.glob("*.js")) / 1e6
    print(f"wrote {OUT / 'compare.html'} ({(OUT / 'compare.html').stat().st_size / 1e6:.2f} MB) + {data_dir.name}/ ({side:.1f} MB)")


HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>Candidate comparison</title>
<style>
 html,body{margin:0;height:100%;background:#111;color:#ddd;font:13px system-ui,sans-serif;overflow:hidden}
 #top{height:28px;display:flex;align-items:center;gap:14px;padding:0 10px;background:#222}
 #main{position:absolute;top:28px;left:0;right:300px;bottom:0;display:flex;gap:4px}
 .panel{position:relative;flex:1;min-width:0;background:#000}
 .panel canvas{position:absolute;left:0;top:0;width:100%;height:100%}
 .panel .lab{position:absolute;left:6px;top:4px;padding:1px 6px;border-radius:3px;background:rgba(0,0,0,.6);font-weight:600}
 #side{position:absolute;top:28px;right:0;width:292px;bottom:0;padding:6px 8px;background:#1a1a1a;overflow:auto}
 #side table{border-collapse:collapse;width:100%} #side td{padding:1px 4px} .on{color:#fff}.off{color:#666}
 .sw{display:inline-block;width:12px;height:12px;margin-right:5px;vertical-align:-2px;border:1px solid #555}
 kbd{background:#333;border-radius:3px;padding:0 4px;font-family:monospace}
 #help{display:none;position:absolute;top:40px;left:40px;background:#000d;padding:12px 16px;border:1px solid #444;z-index:5}
 #selftest{display:none;position:fixed;top:30px;left:10px;background:#000;color:#0f0;z-index:9;max-height:90%;overflow:auto}
</style></head><body>
<div id="top"><b>Candidate comparison</b><span id="title"></span><span id="mode"></span><span id="status"></span></div>
<div id="main"></div>
<div id="side"></div>
<div id="help"><b>Keys</b><br>
<kbd>1</kbd><kbd>2</kbd><kbd>3</kbd> candidate (overlay: switches instantly) &nbsp; <kbd>s</kbd> overlay / side by side<br>
<kbd>N</kbd>/<kbd>P</kbd> (or <kbd>n</kbd>/<kbd>p</kbd>) next / previous image<br>
<kbd>y</kbd> illumination &nbsp; <kbd>c</kbd> ambiguous &nbsp; <kbd>m</kbd> material &nbsp; <kbd>g</kbd> geometric w&lt;0.5<br>
<kbd>i</kbd> i/b pairs &nbsp; <kbd>k</kbd> m pairs<br>
<kbd>e</kbd> x4 exposure &nbsp; <kbd>d</kbd> dim base &nbsp; <kbd>f</kbd> fit &nbsp; wheel zoom, drag pan &nbsp; <kbd>h</kbd> help</div>
<pre id="selftest"></pre>
<script>const DATA = __DATA__;</script>
<script>
"use strict";
const LAYERS = {y: "illum", c: "ambiguous", m: "material", g: "geom", i: "pairs_ib", k: "pairs_m"};
const LNAME = {illum: "illumination", ambiguous: "ambiguous", material: "material", geom: "geometric w<0.5",
               pairs_ib: "i/b pairs", pairs_m: "m pairs"};
const COL = {illum: [255, 230, 0], ambiguous: [0, 230, 255], material: [255, 0, 255], geom: [60, 110, 255]};
const S = {i: 0, cand: 0, side: false, x4: false, dim: false, view: null, drag: null,
           on: {illum: true, ambiguous: true, material: false, geom: false, pairs_ib: false, pairs_m: false},
           test: location.hash === "#selftest", shot: (location.hash.match(/shot=([^&]*)/) || [])[1]};
const IMG = {};   // stem -> {base, x4: Image, bits: {cand: {cls: Uint8Array}}, geom, cache}
const main = document.getElementById("main"), side = document.getElementById("side");
const im = () => DATA.images[S.i];

function inflate(b64) {
  const bin = atob(b64), u8 = new Uint8Array(bin.length);
  for (let k = 0; k < bin.length; k++) u8[k] = bin.charCodeAt(k);
  const ds = new Blob([u8]).stream().pipeThrough(new DecompressionStream("deflate"));
  return new Response(ds).arrayBuffer().then(b => new Uint8Array(b));
}
function unpack(packed, n) {
  const m = new Uint8Array(n);
  for (let k = 0; k < n; k++) m[k] = (packed[k >> 3] >> (7 - (k & 7))) & 1;
  return m;
}
function loadImage(src) { return new Promise((res, rej) => { const x = new Image(); x.onload = () => res(x); x.onerror = rej; x.src = src; }); }

function ensure(stem) {
  if (IMG[stem]) return IMG[stem].p;
  const slot = IMG[stem] = {state: "loading"};
  slot.p = new Promise((res, rej) => {
    const el = document.createElement("script");
    el.src = DATA.data_dir + "/" + encodeURIComponent(stem) + ".js";
    el.onerror = () => { slot.state = "missing " + DATA.data_dir + "/ (keep it next to the HTML)"; status(); rej(slot.state); };
    el.onload = async () => {
      const d = window.VIEW_DATA[stem], meta = DATA.images.find(x => x.stem === stem), n = meta.H * meta.W;
      slot.base = await loadImage("data:image/png;base64," + d.base);
      slot.x4 = await loadImage("data:image/png;base64," + d.x4);
      slot.geom = unpack(await inflate(d.geom), n);
      slot.bits = {};
      for (const c of DATA.cands) {
        slot.bits[c.key] = {};
        for (const k of ["illum", "ambiguous", "material"]) slot.bits[c.key][k] = unpack(await inflate(d.masks[c.key][k]), n);
      }
      delete window.VIEW_DATA[stem];
      slot.cache = {};
      slot.state = "ok";
      res(slot); draw();
    };
    document.head.appendChild(el);
  });
  return slot.p;
}

// overlay canvas (native resolution) for one candidate and the enabled mask layers, dilated by r px for zoomed-out views
function overlay(stem, cand, r) {
  const slot = IMG[stem], meta = DATA.images.find(x => x.stem === stem);
  const key = [cand, r, S.on.illum, S.on.ambiguous, S.on.material, S.on.geom].join("|");
  if (slot.cache[key]) return slot.cache[key];
  const H = meta.H, W = meta.W, cv = document.createElement("canvas");
  cv.width = W; cv.height = H;
  const ctx = cv.getContext("2d"), id = ctx.createImageData(W, H), px = id.data;
  const paint = (m, col, a, rad) => {
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      if (!m[y * W + x]) continue;
      for (let dy = -rad; dy <= rad; dy++) { const yy = y + dy; if (yy < 0 || yy >= H) continue;
        for (let dx = -rad; dx <= rad; dx++) { const xx = x + dx; if (xx < 0 || xx >= W) continue;
          const o = 4 * (yy * W + xx); px[o] = col[0]; px[o + 1] = col[1]; px[o + 2] = col[2]; px[o + 3] = a; } }
    }
  };
  if (S.on.geom) paint(slot.geom, COL.geom, 90, 0);
  const b = slot.bits[cand];
  if (S.on.material) paint(b.material, COL.material, 255, r);
  if (S.on.ambiguous) paint(b.ambiguous, COL.ambiguous, 255, r);
  if (S.on.illum) paint(b.illum, COL.illum, 255, r);
  ctx.putImageData(id, 0, 0);
  const keys = Object.keys(slot.cache); if (keys.length > 24) delete slot.cache[keys[0]];
  return slot.cache[key] = cv;
}

// ---- panels and view (shared by all panels: s = screen px per image px, ox / oy = panel offset of image origin)
function panels() {
  const want = S.side ? DATA.cands.length : 1;
  if (main.children.length !== want) {
    main.innerHTML = "";
    for (let k = 0; k < want; k++) {
      const d = document.createElement("div"); d.className = "panel";
      d.innerHTML = '<canvas></canvas><div class="lab"></div>';
      main.appendChild(d);
      const cv = d.firstChild;
      cv.addEventListener("wheel", onWheel, {passive: false});
      cv.addEventListener("mousedown", e => { S.drag = {x: e.clientX, y: e.clientY, v: Object.assign({}, S.view)}; });
    }
  }
  return [...main.children].map((d, k) => ({div: d, cv: d.firstChild, lab: d.lastChild, cand: S.side ? k : S.cand}));
}
function fit() {
  const P = panels()[0], r = P.div.getBoundingClientRect(), m = im();
  const s = Math.min(r.width / m.W, r.height / m.H);
  S.view = {s, ox: (r.width - m.W * s) / 2, oy: (r.height - m.H * s) / 2};
}
function onWheel(e) {
  e.preventDefault();
  const r = e.target.getBoundingClientRect(), f = e.deltaY < 0 ? 1.25 : 0.8, v = S.view;
  const mx = e.clientX - r.left, my = e.clientY - r.top;
  S.view = {s: v.s * f, ox: mx - (mx - v.ox) * f, oy: my - (my - v.oy) * f};
  draw();
}
addEventListener("mousemove", e => { if (!S.drag) return;
  S.view = {s: S.drag.v.s, ox: S.drag.v.ox + e.clientX - S.drag.x, oy: S.drag.v.oy + e.clientY - S.drag.y}; draw(); });
addEventListener("mouseup", () => { S.drag = null; });
addEventListener("resize", () => { fit(); draw(); });

function hitColor(q, cand) {
  const hit = q.hit[DATA.cands[cand].key], good = q.type === "m" ? !hit : hit;
  return good ? "#2f2" : "#f33";
}
function draw() {
  const m = im(), slot = IMG[m.stem];
  status();
  if (!slot || slot.state !== "ok") return;
  if (!S.view) fit();
  const v = S.view, r = Math.max(0, Math.ceil(1 / v.s) - 1);
  for (const P of panels()) {
    const box = P.div.getBoundingClientRect();
    P.cv.width = Math.round(box.width); P.cv.height = Math.round(box.height);
    const ctx = P.cv.getContext("2d");
    ctx.fillStyle = "#000"; ctx.fillRect(0, 0, P.cv.width, P.cv.height);
    ctx.imageSmoothingEnabled = v.s < 1;
    ctx.globalAlpha = S.dim ? 0.45 : 1;
    ctx.drawImage(S.x4 ? slot.x4 : slot.base, v.ox, v.oy, m.W * v.s, m.H * v.s);
    ctx.globalAlpha = 1;
    ctx.imageSmoothingEnabled = false;
    const c = DATA.cands[P.cand];
    ctx.drawImage(overlay(m.stem, c.key, r), v.ox, v.oy, m.W * v.s, m.H * v.s);
    for (const q of m.pairs) {
      if (!(q.type === "m" ? S.on.pairs_m : S.on.pairs_ib)) continue;
      const col = hitColor(q, P.cand);
      const X = x => v.ox + (x + .5) * v.s, Y = y => v.oy + (y + .5) * v.s;
      ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.setLineDash(q.type === "m" ? [5, 3] : []);
      ctx.beginPath(); ctx.moveTo(X(q.a[1]), Y(q.a[0])); ctx.lineTo(X(q.b[1]), Y(q.b[0])); ctx.stroke();
      ctx.setLineDash([]);
      for (const [e, h] of [[q.a, q.ha], [q.b, q.hb]])
        ctx.strokeRect(X(e[1] - h) - .5 * v.s, Y(e[0] - h) - .5 * v.s, (2 * h + 1) * v.s, (2 * h + 1) * v.s);
    }
    P.lab.textContent = c.name; P.lab.style.color = `rgb(${c.color})`;
  }
  sidebar();
}
function status() {
  const m = im(), slot = IMG[m.stem];
  document.getElementById("title").textContent = `${m.stem}  (${S.i + 1}/${DATA.images.length})`;
  document.getElementById("mode").textContent = S.side ? "side by side" : "overlay: " + DATA.cands[S.cand].name;
  document.getElementById("status").textContent = (slot ? (slot.state === "ok" ? "" : slot.state) : "loading") +
    (S.x4 ? "  x4 exposure" : "") + (S.dim ? "  dimmed" : "");
}
function frac(a) { return a[1] ? (a[0] / a[1]).toFixed(3) + ` (${a[0]}/${a[1]})` : "-"; }
function sidebar() {
  const m = im(), c = DATA.cands[S.cand], n = m.nums[c.key];
  const sw = rgb => `<span class="sw" style="background:rgb(${rgb})"></span>`;
  let h = `<b style="color:rgb(${c.color})">${c.name}</b> on ${m.stem} (v2 pairs)<table>` +
    `<tr><td>i+b recall</td><td>${frac(n.ib)}</td></tr>` +
    `<tr><td>(a) boundary confusion</td><td>${frac(n.m_boundary)}</td></tr>` +
    `<tr><td>(b) off-boundary FA</td><td>${frac(n.m_off)}</td></tr>` +
    `<tr><td>(c) patch FA rate</td><td>${n.patch[1] ? (n.patch[0] / n.patch[1]).toFixed(4) : "-"} (${n.patch[0]}/${n.patch[1]} px)</td></tr>` +
    `</table><p style="color:#999">Illumination only, as in the report's default points. Pixels: illum ${m.counts[c.key].illum}, ` +
    `ambiguous ${m.counts[c.key].ambiguous}, material ${m.counts[c.key].material}.</p><b>Layers</b><table>`;
  for (const [k, l] of Object.entries(LAYERS)) {
    const sample = COL[l] ? sw(COL[l]) : `<span class="sw" style="background:linear-gradient(90deg,#2f2 50%,#f33 50%)"></span>`;
    h += `<tr class="${S.on[l] ? "on" : "off"}"><td><kbd>${k}</kbd></td><td>${sample}${LNAME[l]}</td><td>${S.on[l] ? "on" : "off"}</td></tr>`;
  }
  h += `</table><p>Pairs: solid = i/b, dashed = m. <span style="color:#2f2">green</span> = correct (i/b hit; m no detection), ` +
    `<span style="color:#f33">red</span> = error (i/b miss; m confusion). Hit = an illumination pixel within 1 px of the A-B ` +
    `segment, for the candidate in that panel.</p><b>Candidates</b><table>`;
  DATA.cands.forEach((x, k) => { h += `<tr class="${k === S.cand ? "on" : "off"}"><td><kbd>${k + 1}</kbd></td>` +
    `<td>${sw(x.color)}${x.name}</td><td>${frac(m.nums[x.key].ib)}</td></tr>`; });
  h += `</table><p>${S.side ? "side by side (<kbd>s</kbd> for overlay)" : "overlay (<kbd>s</kbd> for side by side)"} &middot; ` +
    `<kbd>e</kbd> x4 &middot; <kbd>d</kbd> dim &middot; <kbd>f</kbd> fit &middot; <kbd>N</kbd>/<kbd>P</kbd> image &middot; <kbd>h</kbd> help</p>`;
  side.innerHTML = h;
}
function go(i) { S.i = (i + DATA.images.length) % DATA.images.length; S.view = null; ensure(im().stem).then(() => { fit(); draw(); }); draw(); }
addEventListener("keydown", e => {
  const k = e.key;
  if (k === "1" || k === "2" || k === "3") { S.cand = +k - 1; }
  else if (k === "s") { S.side = !S.side; panels(); fit(); }
  else if (k === "N" || k === "n") { go(S.i + 1); return; }
  else if (k === "P" || k === "p") { go(S.i - 1); return; }
  else if (LAYERS[k]) { S.on[LAYERS[k]] = !S.on[LAYERS[k]]; }
  else if (k === "e") S.x4 = !S.x4;
  else if (k === "d") S.dim = !S.dim;
  else if (k === "f") fit();
  else if (k === "h") { const hp = document.getElementById("help"); hp.style.display = hp.style.display === "block" ? "none" : "block"; }
  else return;
  e.preventDefault(); draw();
});
panels(); go(0);

// ---- screenshots (#shot=side or #shot=overlay)
if (S.shot) ensure(im().stem).then(() => {
  S.on.pairs_ib = S.on.pairs_m = true; S.side = S.shot === "side"; panels(); fit(); draw();
});

// ---- self-test (#selftest)
function nearSegment(q, m, W, H, tol = 1) {   // = pairs_score.near_segment
  const ar = q.a[0], ac = q.a[1], br = q.b[0], bc = q.b[1];
  const r0 = Math.max(Math.floor(Math.min(ar, br) - tol), 0), r1 = Math.min(Math.ceil(Math.max(ar, br) + tol), H - 1);
  const c0 = Math.max(Math.floor(Math.min(ac, bc) - tol), 0), c1 = Math.min(Math.ceil(Math.max(ac, bc) + tol), W - 1);
  const dr = br - ar, dc = bc - ac, L2 = dr * dr + dc * dc;
  for (let r = r0; r <= r1; r++) for (let c = c0; c <= c1; c++) {
    if (!m[r * W + c]) continue;
    const u = L2 ? Math.min(Math.max(((r - ar) * dr + (c - ac) * dc) / L2, 0), 1) : 0;
    if (Math.hypot(r - ar - u * dr, c - ac - u * dc) <= tol + 1e-9) return true;
  }
  return false;
}
if (S.test) (async () => {
  const out = document.getElementById("selftest"), res = [];
  const ok = (name, c, extra) => { res.push((c ? "ok   " : "FAIL ") + name + (extra !== undefined ? "  " + JSON.stringify(extra) : "")); return c; };
  const key = k => dispatchEvent(new KeyboardEvent("keydown", {key: k, bubbles: true}));
  try {
    // 1. data integrity, every image: decoded bitplanes vs the npz pixel counts; JS pair hits vs Python
    let nbad = 0, nhit = 0, npx = 0;
    for (const m of DATA.images) {
      const slot = await ensure(m.stem), n = m.W * m.H;
      const cnt = a => { let s = 0; for (let k = 0; k < n; k++) s += a[k]; return s; };
      if (cnt(slot.geom) !== m.geom_count) { nbad++; ok(`${m.stem} geom count`, false, [cnt(slot.geom), m.geom_count]); }
      for (const c of DATA.cands) for (const k of ["illum", "ambiguous", "material"]) {
        npx++;
        if (cnt(slot.bits[c.key][k]) !== m.counts[c.key][k]) { nbad++; ok(`${m.stem} ${c.key} ${k} count`, false); }
      }
      for (const q of m.pairs) for (const c of DATA.cands) {
        nhit++;
        if (nearSegment(q, slot.bits[c.key].illum, m.W, m.H) !== q.hit[c.key]) { nbad++; ok(`${m.stem} pair ${q.t} ${c.key} hit`, false); }
      }
    }
    ok(`decoded bitplanes and pair hits match Python (${DATA.images.length} images, ${npx} masks, ${nhit} pair-candidate hits)`, nbad === 0, nbad);
    // 2. keys
    go(0); await ensure(im().stem); fit(); draw();
    key("2"); ok("2 selects Phase 4", S.cand === 1 && document.getElementById("mode").textContent.includes("Phase 4"));
    key("3"); ok("3 selects variant C", S.cand === 2);
    key("1"); ok("1 selects step - material", S.cand === 0);
    key("N"); await ensure(im().stem); ok("N next image", S.i === 1);
    key("P"); await ensure(im().stem); ok("P previous image", S.i === 0);
    key("P"); await ensure(im().stem); ok("P wraps", S.i === DATA.images.length - 1);
    key("N"); await ensure(im().stem);
    const before = JSON.stringify(S.on);
    for (const k of Object.keys(LAYERS)) key(k);
    ok("each layer key toggles its layer", Object.entries(S.on).every(([l, v]) => v === !JSON.parse(before)[l]));
    for (const k of Object.keys(LAYERS)) key(k);
    ok("toggled back", JSON.stringify(S.on) === before);
    key("e"); ok("e x4 exposure", S.x4 === true); key("e");
    // 3. rendered pixel: illumination only, zoom 4, a known illumination pixel of the selected candidate is yellow
    S.on = {illum: true, ambiguous: false, material: false, geom: false, pairs_ib: false, pairs_m: false};
    const m = im(), b = IMG[m.stem].bits[DATA.cands[0].key].illum, b1 = IMG[m.stem].bits[DATA.cands[1].key].illum;
    let at = -1; for (let k = 0; k < b.length && at < 0; k++) if (b[k] && !b1[k]) at = k;   // step-material only
    const y0 = Math.floor(at / m.W), x0 = at % m.W;
    S.view = {s: 4, ox: -(x0 - 10) * 4, oy: -(y0 - 10) * 4}; draw();
    const P0 = panels()[0], px = P0.cv.getContext("2d").getImageData(10 * 4 + 2, 10 * 4 + 2, 1, 1).data;
    ok("illumination pixel renders yellow", px[0] === 255 && px[1] === 230 && px[2] === 0, [...px]);
    key("2"); const px2 = panels()[0].cv.getContext("2d").getImageData(10 * 4 + 2, 10 * 4 + 2, 1, 1).data;
    const p4has = IMG[m.stem].bits[DATA.cands[1].key].illum[at] === 1;
    ok("candidate switch re-renders (Phase 4 at that pixel " + (p4has ? "detects" : "does not detect") + ")",
       p4has ? px2[2] === 0 : !(px2[0] === 255 && px2[1] === 230 && px2[2] === 0), [...px2]);
    key("1");
    // 4. side by side: three panels, one shared view; wheel on panel 3 zooms all
    key("s"); ok("s side by side: three panels", panels().length === 3 && S.side);
    const s0 = S.view.s, cv3 = panels()[2].cv, rr = cv3.getBoundingClientRect();
    cv3.dispatchEvent(new WheelEvent("wheel", {deltaY: -100, clientX: rr.left + 50, clientY: rr.top + 50, bubbles: true, cancelable: true}));
    ok("wheel zooms the shared view", Math.abs(S.view.s - s0 * 1.25) < 1e-9);
    const labs = panels().map(P => P.lab.textContent);
    ok("panels labelled by candidate", labs.join("|") === DATA.cands.map(c => c.name).join("|"), labs);
    key("s"); ok("s back to overlay: one panel", panels().length === 1 && !S.side);
    // 5. pairs drawn with the hit colour of the panel's candidate
    const q = im().pairs[0];
    ok("pair colour follows hit/miss", hitColor(q, 0) === ((q.type === "m" ? !q.hit[DATA.cands[0].key] : q.hit[DATA.cands[0].key]) ? "#2f2" : "#f33"));
  } catch (err) { ok("exception " + err, false); }
  const fails = res.filter(r => r.startsWith("FAIL")).length;
  out.textContent = res.join("\n") + "\n" + (fails ? `SELFTEST FAIL (${fails})` : `SELFTEST PASS (${res.length} checks)`);
  out.style.display = "block";
})();
</script></body></html>
"""


# ---------------------------------------------------------------- static sheets
def dimmed(img):
    return (C.tone(img)[..., ::-1].astype(np.float32) * 0.45).astype(np.uint8)


def shrink_mask(m, f):
    if f == 1:
        return m
    return cv2.resize(m.astype(np.uint8) * 255, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) > 0


def paint(base, layers):
    out = base.copy()
    for m, bgr in layers:
        out[m] = bgr
    return out


def resize(img, f, nearest=False):
    return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)


def crops(stem, img, dets):
    """Two CROP x CROP windows: the largest consensus illumination edge and the most textured region."""
    H, W = img.shape[:2]
    near = [C.dist_to(dets[c]["illum"]) <= 1 for c, _, _, _ in CANDS]
    cons = (np.sum(near, 0) >= 2) & np.any([dets[c]["illum"] for c, _, _, _ in CANDS], 0)
    # not a geometric (geom_v1_1 w < 0.5) or material edge of any candidate within 2 px: rails, frames, kerbs
    w, sky = C.load_geom(stem, (H, W))
    cons &= ~(C.dist_to(w < 0.5) <= 2) & ~(C.dist_to(np.any([dets[c]["material"] for c, _, _, _ in CANDS], 0)) <= 2)
    # 3x3 bridging only (5x5 merged texture fragments into one blob); a boundary is long and sparse, so rank the
    # components by pixel count among those whose bounding box is < 4% filled (texture clusters are denser)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(cons.astype(np.uint8), np.ones((3, 3), np.uint8)), 8)
    def window(r, c):
        r0, c0 = int(np.clip(r - CROP // 2, 0, H - CROP)), int(np.clip(c - CROP // 2, 0, W - CROP))
        return r0, c0
    if n > 1:
        area = stats[1:, cv2.CC_STAT_AREA].astype(float)
        fill = area / np.maximum(stats[1:, cv2.CC_STAT_WIDTH] * stats[1:, cv2.CC_STAT_HEIGHT], 1)
        score = np.where(fill < 0.04, area, area * 1e-3)
        k = 1 + int(np.argmax(score))
        rr, cc = np.nonzero((lab == k) & cons)
        # the window position that holds the most of this edge
        acc = np.zeros((H, W), np.float32)
        acc[rr, cc] = 1
        box = cv2.boxFilter(acc, -1, (CROP, CROP), normalize=False)
        r, c = np.unravel_index(np.argmax(box * (lab == k)), box.shape)
        w1 = window(r, c)
    else:
        w1 = window(H // 2, W // 2)
    L = np.log(np.maximum(img.astype(np.float32).mean(-1), 1))
    hp = L - cv2.GaussianBlur(L, (0, 0), 2)
    bad = ~C.valid_mask(img) | sky
    e = cv2.boxFilter(np.where(bad, 0, hp * hp).astype(np.float32), -1, (CROP, CROP))
    badf = cv2.boxFilter(bad.astype(np.float32), -1, (CROP, CROP))
    e[badf > 0.02] = -1
    half = CROP // 2
    e[:half], e[-half:], e[:, :half], e[:, -half:] = -1, -1, -1, -1
    r1, c1 = w1[0] + half, w1[1] + half
    e[max(r1 - CROP, 0):r1 + CROP, max(c1 - CROP, 0):c1 + CROP] = -1          # no overlap with crop 1
    r, c = np.unravel_index(np.argmax(e), e.shape)
    return [("largest shadow boundary", w1), ("most textured region", window(r, c))]


def label(img, text, color=(255, 255, 255)):
    cv2.rectangle(img, (0, 0), (min(img.shape[1], 9 * len(text) + 12), 22), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return img


def sheets(args):
    d = OUT / "sheets"
    d.mkdir(parents=True, exist_ok=True)
    Y, CY = (0, 230, 255), (255, 230, 0)                      # BGR yellow, cyan
    for p in C.list_images():
        s = p.stem
        img = C.load_rgb(p)
        H, W = img.shape[:2]
        dets = {c: load_det(c, s) for c, _, _, _ in CANDS}
        PW = 420
        f = PW / W
        base = dimmed(img)
        bs = resize(base, f)
        tone_s = resize(C.tone(img)[..., ::-1], f)
        wins = crops(s, img, dets)
        # row 1
        r1 = [tone_s.copy()]
        for (name, (r0, c0)), col in zip(wins, ((255, 255, 255), (0, 200, 255))):
            cv2.rectangle(r1[0], (int(c0 * f), int(r0 * f)), (int((c0 + CROP) * f), int((r0 + CROP) * f)), col, 1)
        label(r1[0], "input (boxes: crops)")
        for c, name, _, _ in CANDS:
            il, am = shrink_mask(dets[c]["illum"], f), shrink_mask(dets[c]["ambiguous"], f)
            r1.append(label(paint(bs, [(am, CY), (il, Y)]), name))
        # unique detections: illum or ambiguous of exactly one candidate, no other candidate within 1 px
        det_any = {c: dets[c]["illum"] | dets[c]["ambiguous"] for c, _, _, _ in CANDS}
        near = {c: C.dist_to(det_any[c]) <= 1 for c in det_any}
        uniq = [(det_any[c] & ~np.any([near[o] for o in det_any if o != c], 0), tuple(col[::-1])) for c, _, _, col in CANDS]
        r2 = [label(paint(bs, [(shrink_mask(m, f), col) for m, col in uniq]), "unique detections")]
        z = 2
        for name, (r0, c0) in wins:
            sl = (slice(r0, r0 + CROP), slice(c0, c0 + CROP))
            r2.append(label(resize(paint(base[sl], [(m[sl], col) for m, col in uniq]), z, True), f"unique: {name}"))
        legend = np.zeros_like(r2[0])
        yy = 30
        cv2.putText(legend, s, (10, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        for c, name, _, col in CANDS:
            yy += 26
            cv2.rectangle(legend, (10, yy - 12), (24, yy + 2), tuple(col[::-1]), -1)
            n_u = int([m for m, cc in uniq if cc == tuple(col[::-1])][0].sum())
            cv2.putText(legend, f"{name}: {n_u} unique px", (32, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        for t in ("rows 1, 3, 4: yellow illumination,", "cyan ambiguous, dimmed base", "row 2: detections of exactly one",
                  "candidate (none other within 1 px)", f"crops {CROP}x{CROP} px shown x{z}", "no pair labels"):
            yy += 24
            cv2.putText(legend, t, (10, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1, cv2.LINE_AA)
        r2.append(legend)
        # rows 3-4: crops per candidate
        rows_c = []
        for name, (r0, c0) in wins:
            sl = (slice(r0, r0 + CROP), slice(c0, c0 + CROP))
            row = [label(resize(C.tone(img)[..., ::-1][sl], z, True), f"{name} (x{z})")]
            for c, cname, _, _ in CANDS:
                row.append(label(resize(paint(base[sl], [(dets[c]["ambiguous"][sl], CY), (dets[c]["illum"][sl], Y)]), z, True), cname))
            rows_c.append(row)

        def hstack(row):
            h = max(x.shape[0] for x in row)
            row = [cv2.copyMakeBorder(x, 0, h - x.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20)) for x in row]
            return np.hstack([np.pad(x, ((0, 0), (0, 4), (0, 0)), constant_values=20) for x in row])
        rows = [hstack(r) for r in [r1, r2] + rows_c]
        wmax = max(r.shape[1] for r in rows)
        rows = [cv2.copyMakeBorder(r, 0, 4, 0, wmax - r.shape[1], cv2.BORDER_CONSTANT, value=(20, 20, 20)) for r in rows]
        cv2.imwrite(str(d / f"{s}.png"), np.vstack(rows))
        print(f"{d / (s + '.png')}: crops {wins}")


# ---------------------------------------------------------------- headless self-test
def chrome(url, extra):
    return subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-first-run",
                           f"--user-data-dir={PP.tool('win_temp')}\\compare_chrome_test", *extra, url],
                          capture_output=True, text=True, timeout=600)


def selftest(args):
    win = subprocess.run(["wslpath", "-w", str(OUT / "compare.html")], capture_output=True, text=True).stdout.strip()
    url = "file:///" + win.replace("\\", "/").replace(" ", "%20")
    dom = chrome(url + "#selftest", ["--window-size=1600,900", "--virtual-time-budget=60000", "--dump-dom"]).stdout
    m = re.search(r'<pre id="selftest"[^>]*>(.*?)</pre>', dom, re.S)
    txt = html.unescape(m.group(1)) if m else "no self-test output"
    print(txt)
    (OUT / "selftest.txt").write_text(txt + "\n")
    for mode in ("overlay", "side"):
        shot = subprocess.run(["wslpath", "-w", str(OUT / f"screenshot_{mode}.png")], capture_output=True, text=True).stdout.strip()
        chrome(url + f"#shot={mode}", ["--window-size=1600,900", "--virtual-time-budget=20000", f"--screenshot={shot}"])
    if "SELFTEST PASS" not in txt:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "sheets", "selftest", "all"])
    args = ap.parse_args()
    for c in (["build", "sheets", "selftest"] if args.cmd == "all" else [args.cmd]):
        dict(build=build, sheets=sheets, selftest=selftest)[c](args)


if __name__ == "__main__":
    main()
