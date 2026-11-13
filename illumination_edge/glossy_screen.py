#!/usr/bin/env python3
"""Glossy test set: pre-registered MANUAL screen (GLOSSY_PROTOCOL.md §2). Minimal page: image + yes / no + one-line
reason; own browser storage key; no detector outputs, no overlays (tonemapped previews only).

    illumination_edge/run.sh glossy_screen.py build      # outputs/glossy_screen/screen.html + previews/ (all screenable images)
    illumination_edge/run.sh glossy_screen.py export JSON  # -> glossy_test/screening/screening.csv (+ the test set: first 20 yes)

Order: the seeded draw sequence (heldout_frozen/sample.json), starting after the fresh set's maximum range (the 160th
eligible image from position 26 = position 199, so screening starts at position 200). Skipped: the 40 glossy dev images,
the held-out images, and sample.json's excluded list. The page shows images strictly in that order; a decision is
required before the next image (decisions can be revised by going back). Criterion (shown on the page): include if the
image has a cast-shadow edge >= 50 px long on a non-metal glossy surface (car paint, painted metal / wood with visible
sheen, glazed ceramic, polished stone). Test set = the first 20 included images in draw order. Every screened image
gets yes / no and a one-line reason (this also estimates prevalence).
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

import common as C

HERE = Path(__file__).resolve().parent
OUT = C.OUT / "glossy_screen"
RES = HERE / "glossy_test" / "screening"
KEY = "glossy_screen_v1"
CRITERION = ("Include if the image has a cast-shadow edge at least 50 px long on a NON-METAL GLOSSY surface: car paint, "
             "painted metal or wood with visible sheen, glazed ceramic, polished stone. Otherwise no. Give a one-line reason either way.")


def sequence():
    S = json.loads((HERE / "heldout_frozen" / "sample.json").read_text())
    gl = {r["stem"] for r in csv.DictReader(open(C.CODEBASE / "image_data" / "glossy" / "glossy_40_audit.csv"))}
    excl = {e["stem"] for e in S.get("excluded", [])}
    used = set(json.loads((HERE / "heldout_frozen" / "frozen.json").read_text())["included"])
    pos = [(i + 1, e["stem"], e["path"]) for i, e in enumerate(S["sequence"])]
    fresh = [x for x in pos if x[0] >= 26 and x[1] not in gl and x[1] not in used and x[1] not in excl]
    p160 = fresh[159][0]
    return p160, [x for x in pos if x[0] > p160 and x[1] not in gl and x[1] not in used and x[1] not in excl]


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Glossy screen</title><style>
:root{--bg:#111;--fg:#ddd;--dim:#999;--acc:#ffcc00}
html,body{margin:0;height:100%;background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif}
#bar{padding:6px 10px;background:#222;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
#bar button{font:inherit;padding:2px 10px}
#crit{padding:4px 10px;color:var(--dim);font-size:13px}
#wrap{display:flex;justify-content:center;align-items:center;height:calc(100% - 120px)}
img{max-width:100%;max-height:100%;object-fit:contain}
#dec{padding:6px 10px;background:#222;display:flex;gap:10px;align-items:center}
#reason{flex:1;font:inherit;padding:3px}
.yes{background:#2e7d32;color:#fff}.no{background:#8e2424;color:#fff}.cur{outline:2px solid var(--acc)}
</style></head><body>
<div id="bar"><b>Glossy screen</b><span id="pos"></span><span id="cnt"></span>
<button id="prev">◀ prev (←)</button><button id="next">next (→)</button><button id="save">save JSON (s)</button>
<label>load JSON <input type="file" id="load" accept=".json"></label></div>
<div id="crit">__CRIT__ &nbsp; Keys: y yes, n no, Enter next, ← → navigate. No detector output is shown.</div>
<div id="wrap"><img id="im" alt=""></div>
<div id="dec"><button id="by" class="yes">yes (y)</button><button id="bn" class="no">no (n)</button>
<input id="reason" placeholder="one-line reason (required)"><span id="st"></span></div>
<script>
"use strict";
const D = __DATA__, KEY = D.key;
let S = {i: 0, rec: {}};
try { const st = JSON.parse(localStorage.getItem(KEY) || "null"); if (st && st.key === KEY && st.rec) S.rec = st.rec; } catch (e) {}
const first = () => { for (let k = 0; k < D.items.length; k++) if (!S.rec[D.items[k].stem]) return k; return D.items.length - 1; };
S.i = first();
const $ = id => document.getElementById(id);
function persist() { try { localStorage.setItem(KEY, JSON.stringify({key: KEY, rec: S.rec})); } catch (e) {} }
function show() {
  const it = D.items[S.i], r = S.rec[it.stem];
  $("im").src = it.preview; $("pos").textContent = `${S.i + 1} / ${D.items.length} — position ${it.pos} ${it.stem}`;
  const yes = D.items.filter(x => (S.rec[x.stem] || {}).decision === "yes").length;
  const done = D.items.filter(x => S.rec[x.stem]).length;
  $("cnt").textContent = `screened ${done}, included ${yes} (test set = first 20)`;
  $("reason").value = r ? r.reason : ""; $("by").classList.toggle("cur", !!r && r.decision === "yes");
  $("bn").classList.toggle("cur", !!r && r.decision === "no"); $("st").textContent = r ? `decided: ${r.decision}` : "undecided";
}
function decide(v) {
  const why = $("reason").value.trim();
  if (!why) { $("st").textContent = "a one-line reason is required"; $("reason").focus(); return; }
  const it = D.items[S.i];
  S.rec[it.stem] = {stem: it.stem, pos: it.pos, decision: v, reason: why, at: new Date().toISOString()}; persist(); show();
}
function go(d) {
  const it = D.items[S.i];
  if (d > 0 && !S.rec[it.stem]) { $("st").textContent = "decide this image first (strict draw order)"; return; }
  S.i = Math.max(0, Math.min(D.items.length - 1, S.i + d)); show();
}
function save() {
  const out = {tool: "glossy_screen.html", key: KEY, saved_at: new Date().toISOString(), criterion: D.criterion,
               start_position: D.start, records: D.items.filter(x => S.rec[x.stem]).map(x => S.rec[x.stem])};
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: "application/json"}));
  a.download = "glossy_screen_" + new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19) + ".json"; a.click();
}
$("by").onclick = () => decide("yes"); $("bn").onclick = () => decide("no");
$("prev").onclick = () => go(-1); $("next").onclick = () => go(1); $("save").onclick = save;
$("load").onchange = e => { const f = e.target.files[0]; if (!f) return; f.text().then(t => { const o = JSON.parse(t);
  if (o.key !== KEY) { alert("refused: not a glossy-screen file"); return; }
  for (const r of o.records) S.rec[r.stem] = r; persist(); S.i = first(); show(); }); };
addEventListener("keydown", e => {
  if (e.target === $("reason")) { if (e.key === "Enter") { e.preventDefault(); go(1); } return; }
  if (e.key === "y") decide("yes"); else if (e.key === "n") decide("no");
  else if (e.key === "ArrowRight" || e.key === "Enter") go(1); else if (e.key === "ArrowLeft") go(-1);
  else if (e.key === "s") save();
});
show();
</script></body></html>
"""


def cmd_build(a):
    p160, seq = sequence()
    (OUT / "previews").mkdir(parents=True, exist_ok=True)
    items = []
    for pos, stem, path in seq:
        f = OUT / "previews" / f"{stem}.jpg"
        if not f.exists():
            img = C.load_rgb(path)
            t = C.tone(img)[..., ::-1]
            s = 1400 / max(t.shape[:2])
            if s < 1:
                t = cv2.resize(t, (int(t.shape[1] * s), int(t.shape[0] * s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(f), t, [cv2.IMWRITE_JPEG_QUALITY, 90])
        items.append(dict(pos=pos, stem=stem, preview=f"previews/{stem}.jpg"))
    data = dict(key=KEY, criterion=CRITERION, start=seq[0][0], fresh_max_position=p160, items=items)
    (OUT / "screen.html").write_text(PAGE.replace("__DATA__", json.dumps(data)).replace("__CRIT__", CRITERION), encoding="utf-8")
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "screen_list.json").write_text(json.dumps(dict(start_position=seq[0][0], fresh_max_position=p160,
                                                          items=[dict(pos=x["pos"], stem=x["stem"]) for x in items]), indent=1))
    print(f"{OUT / 'screen.html'}: {len(items)} images from position {seq[0][0]} (fresh set max = position {p160}); key {KEY}")


def cmd_export(a):
    d = json.loads(Path(a.json).read_text())
    if d.get("key") != KEY:
        raise SystemExit("not a glossy-screen file")
    order = [x["stem"] for x in json.loads((RES / "screen_list.json").read_text())["items"]]
    rec = {r["stem"]: r for r in d["records"]}
    done = [s for s in order if s in rec]
    gaps = [s for s in order[:len(done)] if s not in rec]
    RES.mkdir(parents=True, exist_ok=True)
    with open(RES / "screening.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pos", "stem", "decision", "reason", "at"])
        w.writeheader()
        for s in done:
            w.writerow({k: rec[s].get(k, "") for k in w.fieldnames})
    yes = [s for s in done if rec[s]["decision"] == "yes"]
    (RES / "test_set.json").write_text(json.dumps(dict(test_set=yes[:20], n_screened=len(done), n_yes=len(yes),
                                                       prevalence=len(yes) / max(len(done), 1), gaps_in_order=gaps), indent=1))
    print(f"screened {len(done)}, yes {len(yes)} ({len(yes) / max(len(done), 1):.1%}); test set {len(yes[:20])} / 20"
          + (f"; WARNING out-of-order gaps: {gaps}" if gaps else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    e = sub.add_parser("export")
    e.add_argument("json", type=Path)
    a = ap.parse_args()
    {"build": cmd_build, "export": cmd_export}[a.cmd](a)


if __name__ == "__main__":
    main()
