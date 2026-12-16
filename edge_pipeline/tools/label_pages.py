#!/usr/bin/env python3
"""Offline labelling pages for the two annotation queues (generated only; nothing is labelled).

    edge_pipeline/run_cpu.sh tools/label_pages.py contours   # outputs/phase8j/annotation_queue/label.html
    edge_pipeline/run_cpu.sh tools/label_pages.py pairs      # outputs/phase8m/queue/label.html

Each page is one self-contained HTML file (crops and thumbnails embedded as base64; no external resources) that works
offline when opened from disk. Per item it shows the crop as already rendered (the Phase 8j crops without their 18-px
header strip, which printed the rank and the score), a thumbnail of the whole image with the item's location marked, the
image name and the item number. No score, tier, ranking reason or linked/rejected status is shown; the pair page never
reads key.csv. Progress autosaves in localStorage; Export writes the queue's own CSV format (all original columns, same
order, values verbatim, label filled; notes in the queue's notes column, appended as the last column where the queue has
none); Import reloads an exported CSV.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from edge_pipeline import sources as SRC  # noqa: E402

THUMB_W = 360
HEADER_8J = 18  # rows of the Phase 8j crops' text strip ("#rank cID p=…")
AQ8J = SRC.OUT / "phase8j" / "annotation_queue"
Q8M = SRC.OUT / "phase8m" / "queue"

CONTOUR_LABELS = ["material", "shadow", "both", "unsure"]
CONTOUR_DEFS = [
    ("material", "the surface's own colour or lightness changes across the edge"),
    ("shadow", "only the light changes, including shading of a face turned away from the light"),
    ("both", "a shadow edge running along a material edge"),
    ("unsure", "anything else (texture, foliage, glass, too small to tell)"),
]
PAIR_LABELS = ["same material", "different material", "unsure"]
PAIR_DEFS = [("same material", ""), ("different material", ""), ("unsure", "")]
PAIR_NOTE = "Judge from colour, texture and context; ignore brightness, since one piece is shadowed by construction."


def read_queue(path: Path):
    """Header and rows (lists of strings, verbatim) of a queue CSV."""
    with open(path, newline="") as f:
        r = list(csv.reader(f))
    return r[0], r[1:]


def b64(buf: bytes) -> str:
    return base64.b64encode(buf).decode("ascii")


def png_b64(img_bgr: np.ndarray) -> str:
    import cv2
    ok, buf = cv2.imencode(".png", img_bgr)
    assert ok
    return b64(buf.tobytes())


def jpg_b64(img_bgr: np.ndarray, q: int = 85) -> str:
    import cv2
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
    assert ok
    return b64(buf.tobytes())


def thumb(img_bgr: np.ndarray, draw) -> np.ndarray:
    """Resize to THUMB_W wide (area), then let draw(img, scale) mark the location on the thumbnail."""
    import cv2
    H, W = img_bgr.shape[:2]
    s = THUMB_W / W
    t = cv2.resize(img_bgr, (THUMB_W, max(1, int(round(H * s)))), interpolation=cv2.INTER_AREA)
    draw(t, s)
    return t


def mark_box(t, s, box, colour, min_px=10, th=2):
    """Rectangle for an image-space box [r0, c0, r1, c1] on a thumbnail of scale s (at least min_px on a side)."""
    import cv2
    r0, c0, r1, c1 = (v * s for v in box)
    cr, cc = (r0 + r1) / 2, (c0 + c1) / 2
    hh, ww = max(r1 - r0, min_px) / 2, max(c1 - c0, min_px) / 2
    p0 = (int(round(cc - ww)), int(round(cr - hh)))
    p1 = (int(round(cc + ww)), int(round(cr + hh)))
    cv2.rectangle(t, p0, p1, (0, 0, 0), th + 2)
    cv2.rectangle(t, p0, p1, colour, th)


# ---------------------------------------------------------------- page
CSS = """
:root{--bg:#f5f5f3;--fg:#1c1c1e;--muted:#5d5d64;--card:#ffffff;--line:#d9d9d4;--accent:#2563eb;--sel:#2563eb;--selfg:#fff;
--bar:#e4e4e0;--done:#16a34a}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#141416;--fg:#ececee;--muted:#a1a1a9;--card:#1d1d20;
--line:#34343a;--accent:#60a5fa;--sel:#3b82f6;--selfg:#fff;--bar:#2a2a2f;--done:#22c55e}}
:root[data-theme="dark"]{--bg:#141416;--fg:#ececee;--muted:#a1a1a9;--card:#1d1d20;--line:#34343a;--accent:#60a5fa;--sel:#3b82f6;
--selfg:#fff;--bar:#2a2a2f;--done:#22c55e}
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:1280px;margin:0 auto;padding:12px 16px 40px}
h1{font-size:20px;margin:4px 0 6px}
.defs{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px 12px;margin-bottom:10px;font-size:14px}
.defs dl{display:grid;grid-template-columns:max-content 1fr;gap:2px 12px;margin:4px 0}
.defs dt{font-weight:600}.defs dd{margin:0;color:var(--muted)}
.defs p{margin:4px 0;color:var(--muted)}
kbd{border:1px solid var(--line);border-bottom-width:2px;border-radius:4px;padding:0 5px;font:12px ui-monospace,monospace;background:var(--card)}
.bar{height:10px;background:var(--bar);border-radius:5px;overflow:hidden;margin:6px 0}
.bar>div{height:100%;background:var(--done);width:0}
.stats{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:13.5px;color:var(--muted);align-items:center}
.stats b{color:var(--fg)}
.tools{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}
button{font:inherit;font-size:14px;padding:5px 12px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}
button:hover{border-color:var(--accent)}
.item{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.head{display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px;margin-bottom:8px}
.head .name{font-weight:600;word-break:break-all}
.head .pos{color:var(--muted)}
.view{display:grid;grid-template-columns:minmax(0,1fr) 360px;gap:12px;align-items:start}
.crop img{display:block;height:58vh;min-height:240px;width:auto;max-width:100%;object-fit:contain;object-position:left top;image-rendering:pixelated;border-radius:4px}
.thumb img{display:block;width:100%;height:auto;border-radius:4px}
.thumb .cap{font-size:12px;color:var(--muted);margin-top:3px}
.labels{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}
.labels button{min-width:150px;text-align:left}
.labels button.on{background:var(--sel);color:var(--selfg);border-color:var(--sel)}
.nav{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px;align-items:center}
.note{margin-top:10px;display:none}
.note.open{display:block}
.note textarea{width:100%;min-height:54px;font:inherit;font-size:14px;padding:6px;border-radius:6px;border:1px solid var(--line);
background:var(--bg);color:var(--fg)}
.msg{font-size:13px;color:var(--muted);min-height:18px;margin-top:6px}
@media (max-width:800px){.view{grid-template-columns:1fr}.labels button{min-width:0;flex:1 1 40%}}
"""

JS = r"""
(function(){
const D = JSON.parse(document.getElementById('qdata').textContent);
const N = D.items.length, LABELS = D.labels, H = D.header;
const iKey = H.indexOf(D.key_col), iLab = H.indexOf('label');
let iNote = H.indexOf('notes');
const outHeader = H.slice(); if (iNote < 0) { outHeader.push('notes'); iNote = outHeader.length - 1; }
let S = {labels:{}, notes:{}, pos:0};
function load(){ try { const t = localStorage.getItem(D.storage_key); if (t) { const o = JSON.parse(t);
  S.labels = o.labels || {}; S.notes = o.notes || {}; S.pos = Math.min(Math.max(o.pos|0,0),N-1); } } catch(e) {} }
function save(){ try { localStorage.setItem(D.storage_key, JSON.stringify(S)); } catch(e) {} }
const $ = id => document.getElementById(id);
const keyOf = i => D.items[i].key;
function msg(t){ $('msg').textContent = t || ''; }
function render(){
  const i = S.pos, it = D.items[i], k = it.key;
  $('name').textContent = it.stem;
  $('pos').textContent = 'Item ' + (i+1) + ' / ' + N;
  const ci = $('cropimg'); ci.src = 'data:image/png;base64,' + it.crop; ci.alt = 'crop ' + (i+1);
  $('thumbimg').src = 'data:image/jpeg;base64,' + it.thumb;
  document.querySelectorAll('.labels button').forEach((b,j)=>b.classList.toggle('on', S.labels[k] === LABELS[j]));
  const n = S.notes[k] || ''; $('notetext').value = n; $('note').classList.toggle('open', n.length > 0);
  stats();
}
function stats(){
  let done = 0; const c = {}; LABELS.forEach(l=>c[l]=0);
  for (const it of D.items) { const l = S.labels[it.key]; if (l) { done++; if (l in c) c[l]++; } }
  $('fill').style.width = (100*done/N).toFixed(2) + '%';
  $('done').textContent = done + ' / ' + N + ' labelled';
  $('counts').innerHTML = LABELS.map(l=>'<span>'+l+': <b>'+c[l]+'</b></span>').join('') + '<span>unlabelled: <b>'+(N-done)+'</b></span>';
}
function go(i){ S.pos = Math.min(Math.max(i,0),N-1); save(); render(); window.scrollTo({top: $('item').offsetTop - 8}); }
function setLabel(j){ S.labels[keyOf(S.pos)] = LABELS[j]; save(); if (S.pos < N-1) go(S.pos+1); else { render(); msg('Last item labelled.'); } }
function clearLabel(){ delete S.labels[keyOf(S.pos)]; save(); render(); }
function nextUnlabelled(){
  for (let d = 1; d <= N; d++) { const i = (S.pos + d) % N; if (!S.labels[keyOf(i)]) { go(i); msg(''); return; } }
  msg('Every item is labelled.');
}
function openNote(){ $('note').classList.add('open'); $('notetext').focus(); }
$('notetext').addEventListener('input', e => { const v = e.target.value; const k = keyOf(S.pos);
  if (v) S.notes[k] = v; else delete S.notes[k]; save(); });
$('notetext').addEventListener('keydown', e => { if (e.key === 'Escape') { e.target.blur(); e.preventDefault(); } e.stopPropagation(); });
document.addEventListener('keydown', e => {
  const t = e.target; if (t && (t.tagName === 'TEXTAREA' || t.tagName === 'INPUT')) return;
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const n = parseInt(e.key, 10);
  if (n >= 1 && n <= LABELS.length) { setLabel(n-1); e.preventDefault(); }
  else if (e.key === 'ArrowLeft') { go(S.pos-1); e.preventDefault(); }
  else if (e.key === 'ArrowRight') { go(S.pos+1); e.preventDefault(); }
  else if (e.key === 'n' || e.key === 'N') { openNote(); e.preventDefault(); }
});
LABELS.forEach((l,j) => { const b = document.createElement('button'); b.type = 'button';
  b.innerHTML = '<kbd>'+(j+1)+'</kbd> ' + l; b.addEventListener('click', () => setLabel(j)); $('labels').appendChild(b); });
$('prev').onclick = () => go(S.pos-1); $('next').onclick = () => go(S.pos+1);
$('nextun').onclick = nextUnlabelled; $('notebtn').onclick = openNote; $('clear').onclick = clearLabel;
function q(v){ v = v == null ? '' : String(v); return /[",\r\n]/.test(v) ? '"' + v.replace(/"/g,'""') + '"' : v; }
function toCSV(){
  const lines = [outHeader.map(q).join(',')];
  for (const it of D.items) {
    const r = it.row.slice(); while (r.length < outHeader.length) r.push('');
    r[iLab] = S.labels[it.key] || ''; r[iNote] = S.notes[it.key] || '';
    lines.push(r.map(q).join(','));
  }
  return lines.join('\r\n') + '\r\n';
}
$('export').onclick = () => {
  const blob = new Blob([toCSV()], {type:'text/csv'}); const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = D.export_name; document.body.appendChild(a); a.click();
  setTimeout(()=>{ URL.revokeObjectURL(a.href); a.remove(); }, 1000); msg('Exported ' + D.export_name + '.');
};
function parseCSV(t){
  const rows = []; let row = [], f = '', i = 0, inq = false;
  if (t.charCodeAt(0) === 0xFEFF) i = 1;
  for (; i < t.length; i++) { const c = t[i];
    if (inq) { if (c === '"') { if (t[i+1] === '"') { f += '"'; i++; } else inq = false; } else f += c; }
    else if (c === '"') inq = true;
    else if (c === ',') { row.push(f); f = ''; }
    else if (c === '\n' || c === '\r') { if (c === '\r' && t[i+1] === '\n') i++; row.push(f); rows.push(row); row = []; f = ''; }
    else f += c; }
  if (f.length || row.length) { row.push(f); rows.push(row); }
  return rows.filter(r => !(r.length === 1 && r[0] === ''));
}
$('importfile').addEventListener('change', e => {
  const file = e.target.files[0]; if (!file) return; const rd = new FileReader();
  rd.onload = () => { try {
    const R = parseCSV(String(rd.result)); const h = R[0] || [];
    const ik = h.indexOf(D.key_col), il = h.indexOf('label'), inn = h.indexOf('notes');
    if (ik < 0 || il < 0) { msg('Import failed: no ' + D.key_col + ' or label column.'); return; }
    const known = new Set(D.items.map(it=>it.key)); let nl = 0, nn = 0, bad = 0, unk = 0;
    const L = {}, Nt = {};
    for (const r of R.slice(1)) { const k = r[ik]; if (!known.has(k)) { unk++; continue; }
      const l = (r[il] || '').trim(); if (l) { if (LABELS.includes(l)) { L[k] = l; nl++; } else bad++; }
      const n = inn >= 0 ? (r[inn] || '') : ''; if (n) { Nt[k] = n; nn++; } }
    if (!confirm('Replace the labels in this browser with ' + nl + ' labels and ' + nn + ' notes from ' + file.name + '?')) return;
    S.labels = L; S.notes = Nt; save(); render();
    msg('Imported ' + nl + ' labels, ' + nn + ' notes' + (bad ? ', ' + bad + ' unrecognised labels skipped' : '') + (unk ? ', ' + unk + ' unknown rows skipped' : '') + '.');
  } catch(err) { msg('Import failed: ' + err); } finally { e.target.value = ''; } };
  rd.readAsText(file);
});
$('import').onclick = () => $('importfile').click();
load(); render();
})();
"""


def page(title: str, intro: str, defs: list, note: str, labels: list, header: list, items: list, key_col: str,
         storage_key: str, export_name: str) -> str:
    """items: [{key, stem, crop (b64 PNG), thumb (b64 JPEG), row (verbatim queue row)}], in queue order."""
    for k in ("label", key_col):
        assert k in header, k
    dl = "".join(f"<dt><kbd>{i + 1}</kbd> {html.escape(l)}</dt><dd>{html.escape(d)}</dd>" for i, (l, d) in enumerate(defs))
    data = dict(labels=labels, header=header, key_col=key_col, storage_key=storage_key, export_name=export_name, items=items)
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    keys = f"<kbd>1</kbd>–<kbd>{len(labels)}</kbd>"
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title><style>{CSS}</style></head>
<body><div class="wrap">
<h1>{html.escape(title)}</h1>
<div class="defs"><p>{html.escape(intro)}</p><dl>{dl}</dl>{f'<p><b>{html.escape(note)}</b></p>' if note else ''}
<p>Keys: {keys} set the label and move on · <kbd>←</kbd> back · <kbd>→</kbd> skip forward · <kbd>N</kbd> note
(<kbd>Esc</kbd> leaves the note). Progress saves in this browser automatically; use Export to keep a copy, and Import to
resume in another browser.</p></div>
<div class="bar"><div id="fill"></div></div>
<div class="stats"><span id="done"></span><span id="counts" class="stats"></span></div>
<div class="tools"><button type="button" id="nextun">Next unlabelled</button><button type="button" id="export">Export CSV</button>
<button type="button" id="import">Import CSV</button><input type="file" id="importfile" accept=".csv,text/csv" hidden></div>
<div class="item" id="item">
<div class="head"><span class="name" id="name"></span><span class="pos" id="pos"></span></div>
<div class="view"><div class="crop" id="crop"><img id="cropimg" alt=""></div>
<div class="thumb"><img id="thumbimg" alt="whole image, item location marked"><div class="cap">Whole image; the item's location is marked.</div></div></div>
<div class="labels" id="labels"></div>
<div class="nav"><button type="button" id="prev">← Back</button><button type="button" id="next">Skip →</button>
<button type="button" id="notebtn">Note (N)</button><button type="button" id="clear">Clear label</button></div>
<div class="note" id="note"><textarea id="notetext" placeholder="Optional note for this item"></textarea></div>
<div class="msg" id="msg"></div>
</div></div>
<script type="application/json" id="qdata">{blob}</script>
<script>{JS}</script></body></html>
"""


def storage_key(name: str, queue_csv: Path) -> str:
    return f"labelq:{name}:{hashlib.sha256(queue_csv.read_bytes()).hexdigest()[:12]}"


# ---------------------------------------------------------------- queues
def build_contours():
    import cv2
    qcsv = AQ8J / "queue.csv"
    header, rows = read_queue(qcsv)
    ix = {h: i for i, h in enumerate(header)}
    items, cache = [], {}
    for r in rows:
        stem = r[ix["stem"]]
        cr = cv2.imread(str(AQ8J / r[ix["crop_file"]]))
        assert cr is not None, r[ix["crop_file"]]
        cr = cr[HEADER_8J:]
        if stem not in cache:
            cache = {stem: cv2.imread(str(SRC.OUT / "phase8i" / "sam" / "png" / f"{stem}.png"))}
        img = cache[stem]
        box = json.loads(r[ix["crop_box"]])  # the crop's extent, so the marked area is what the crop shows
        th = thumb(img, lambda t, s: mark_box(t, s, box, (0, 0, 255)))
        items.append(dict(key=r[ix["crop_file"]], stem=stem, crop=png_b64(cr), thumb=jpg_b64(th), row=r))
    out = AQ8J / "label.html"
    out.write_text(page(
        "Contour labelling (Phase 8j queue)",
        "Each crop shows the image (left) and the same view with the contour in red (right). Label the edge along the red contour.",
        CONTOUR_DEFS, "", CONTOUR_LABELS, header, items, "crop_file", storage_key("phase8j_contours", qcsv),
        "queue_labelled.csv"))
    return out, len(items)


def build_pairs():
    import cv2
    SRC.ie_path()
    import common as C
    from edge_pipeline import adapters as AD
    import phase8k as P8K
    qcsv = Q8M / "queue.csv"
    header, rows = read_queue(qcsv)
    ix = {h: i for i, h in enumerate(header)}
    sets = {X["stem"]: X["set"] for X in json.loads((SRC.OUT / "phase8m" / "records.json").read_text())}
    items, cache = [], {}
    for r in rows:
        stem = r[ix["stem"]]
        cr = cv2.imread(str(Q8M / r[ix["crop"]]))
        assert cr is not None, r[ix["crop"]]
        if stem not in cache:
            tone = C.tone(C.load_rgb(AD.image_inputs(sets[stem], stem)["image"]))
            cache = {stem: (np.ascontiguousarray(tone[..., ::-1]), np.load(P8K.OUT / "state" / f"{stem}.npz")["units"])}
        tone, units = cache[stem]
        a, b = int(r[ix["lit_piece"]]), int(r[ix["shadowed_piece"]])

        def draw(t, s, units=units, a=a, b=b):
            h, w = t.shape[:2]
            boxes = []
            for u in (a, b):
                m = cv2.resize((units == u).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                if not m.any():  # piece thinner than a thumbnail pixel: mark its box instead
                    rr, cc = np.nonzero(units == u)
                    mark_box(t, s, [rr.min(), cc.min(), rr.max() + 1, cc.max() + 1], (255, 0, 255), min_px=6)
                    continue
                cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(t, cs, -1, (255, 0, 255), 2)
                rr, cc = np.nonzero(m)
                boxes.append((rr.min(), cc.min(), rr.max() + 1, cc.max() + 1))
            if boxes:  # a white frame around both pieces so small pieces are easy to find
                r0, c0 = min(x[0] for x in boxes) - 6, min(x[1] for x in boxes) - 6
                r1, c1 = max(x[2] for x in boxes) + 6, max(x[3] for x in boxes) + 6
                cv2.rectangle(t, (int(c0), int(r0)), (int(c1), int(r1)), (255, 255, 255), 1)

        th = thumb(tone, draw)
        items.append(dict(key=r[ix["item"]], stem=stem, crop=png_b64(cr), thumb=jpg_b64(th), row=r))
    out = Q8M / "label.html"
    out.write_text(page(
        "Piece-pair labelling (Phase 8m queue)",
        "Each crop shows two pieces side by side, each outlined in magenta with its surroundings. Do the two outlined pieces "
        "belong to the same material?",
        PAIR_DEFS, PAIR_NOTE, PAIR_LABELS, header, items, "item", storage_key("phase8m_pairs", qcsv), "queue_labelled.csv"))
    return out, len(items)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("contours", "pairs", "both"))
    a = ap.parse_args()
    for c in (("contours", "pairs") if a.cmd == "both" else (a.cmd,)):
        out, n = (build_contours if c == "contours" else build_pairs)()
        print(c, n, out, f"{out.stat().st_size / 1e6:.1f} MB", hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
