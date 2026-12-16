#!/usr/bin/env python3
"""Failure review for the working default detector, with before / after against the frozen step - material.

The default is export_weights.ALIASES["default"] = h29_h35sb (H29 + H35-SB on step - material, frozen/h29_h35sb/;
status: working default by owner judgement, failed blind confirmation, not validated; see frozen/README.md). Detections
come from the frozen runner (glossy_h35sb.py run, which refuses to start if any frozen file changed). The page is the
reference failure_review.py page (dev set, same records, same layout, same relative-path layer images), with:
  - layers: raw step, material edges (the default's, after H35-SB), illumination (the default's final output), the
    previous frozen step - material illumination, the material pixels H35-SB released and the ones H29 dropped;
  - a side-by-side mode (raw | material | illumination [| previous]) sharing one zoom / pan;
  - every pair listed with pass / fail now and before (the reference page's records.json), and fixed / broken flips.
Writes only under outputs/failure_review/<name>/; changes no detector code and no existing output.

    illumination_edge/run.sh failure_review_default.py detect --stems taiwei_cui_084       # frozen runner -> <name>/det/
    illumination_edge/run.sh failure_review_default.py build  --stems taiwei_cui_084       # page + layers
    illumination_edge/run.sh failure_review_default.py selftest                            # headless Chrome, as failure_review.py
"""

import argparse
import ast
import json
import multiprocessing
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import common as C
import failure_review as FR

HERE = Path(__file__).resolve().parent
REF = FR.OUT / "dev"                                  # the reference page (read only)
REF_DET = C.OUT / "det" / "diag_mat"                  # its detections: frozen step - material on dev v2
RAW_DIR = C.OUT / "det" / "step_raw"
VERIFY_DIR = C.OUT / "export_verify_default" / "dev" / "frozen_runner"   # earlier verify-default run (optional check)


def default_arm():
    """export_weights.ALIASES["default"], read from the source (importing export_weights puts frozen-draft copies on sys.path)."""
    tree = ast.parse((HERE / "export_weights.py").read_text())
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "ALIASES" for t in n.targets):
            return ast.literal_eval(n.value)["default"]
    raise SystemExit("ALIASES not found in export_weights.py")


def paths(name):
    out = FR.OUT / name
    return out, out / "det", out / f"{name}_data"


def detected(det):
    """Stems with every arm the page reads (the runner's run_log.json lists only its last call)."""
    arms = ("sm", "h29", "h29_h35sb")
    return {p.stem for p in (det / "h29_h35sb").glob("*.npz") if all((det / a / p.name).exists() for a in arms)} if det.exists() else set()


# ---------------------------------------------------------------- detect
def cmd_detect(a):
    arm = default_arm()
    if arm != "h29_h35sb":
        raise SystemExit(f"export_weights default is {arm!r}, not h29_h35sb: stop and check before running")
    out, det, _ = paths(a.name)
    done = detected(det)
    if not a.force and set(a.stems) <= done:
        print("already detected:", a.stems)
        return
    det.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(HERE / "glossy_h35sb.py"), "run", "--stems", *a.stems, "--img-dir", str(C.IMAGE_DIR),
                    "--isd-dir", str(C.ISD_DIR), "--raw-dir", str(RAW_DIR), "--geom-dir", str(C.GEOM_DIR), "--out", str(det),
                    "--workers", str(a.workers)], check=True)
    # checks: the runner's step - material base equals the reference page's detections (same inputs), and the default
    # equals the earlier verify-default run where it exists
    rows = []
    for s in a.stems:
        sm, ref = np.load(det / "sm" / f"{s}.npz"), np.load(REF_DET / f"{s}.npz")
        r = dict(stem=s, sm_illum_equal_reference=bool(np.array_equal(sm["illum"], ref["illum"].astype(bool))),
                 sm_material_equal_reference=bool(np.array_equal(sm["material"], ref["material"].astype(bool))))
        v = VERIFY_DIR / "h29_h35sb" / f"{s}.npz"
        if v.exists():
            r["default_equal_verify_default_run"] = bool(np.array_equal(np.load(det / "h29_h35sb" / f"{s}.npz")["illum"], np.load(v)["illum"]))
        rows.append(r)
        print(r)
    (det / "checks.json").write_text(json.dumps(dict(default_arm=arm, rows=rows), indent=1))
    if not all(all(v for k, v in r.items() if k != "stem") for r in rows):
        raise SystemExit("detection check FAILED")


# ---------------------------------------------------------------- build
def _layer(mask, rgb, a):
    x = np.zeros(mask.shape + (4,), np.uint8)
    x[mask] = (rgb[2], rgb[1], rgb[0], a)
    return x


def _image(job):
    cv2.setNumThreads(1)
    cfg, stem, dd, det = job
    res = FR._image((cfg, stem, dd))                   # reference records + layers, on the default's detections
    ld = lambda arm, k: np.load(det / arm / f"{stem}.npz")[k].astype(bool)
    extra = {"prev": (np.load(REF_DET / f"{stem}.npz")["illum"].astype(bool), (255, 255, 255), 255),
             "rel": (ld("h29", "material") & ~ld("h29_h35sb", "material"), (0, 255, 128), 255),
             "h29": (ld("sm", "material") & ~ld("h29", "material"), (255, 128, 128), 255)}
    for nm, (m, rgb, al) in extra.items():
        cv2.imwrite(str(dd / f"{stem}_{nm}.png"), _layer(m, rgb, al))
    res["n_px"] = {nm: int(v[0].sum()) for nm, v in extra.items()}
    return res


def cmd_build(a):
    import pairs_score as PS
    out, det, dd = paths(a.name)
    done = detected(det)
    cfg = FR.set_config("dev")
    stems = a.stems or [s for s in cfg["stems"] if s in done]
    miss = [s for s in stems if s not in done]
    if miss:
        raise SystemExit(f"not detected yet: {miss} (run detect first)")
    cfg.update(stems=stems, det=det / "h29_h35sb", pairs=[q for q in cfg["pairs"] if q["image"] in stems],
               title=f"dev v2 ({len(stems)} of 10 images; development set, not unbiased)")
    dd.mkdir(parents=True, exist_ok=True)
    jobs = [(cfg, s, dd, det) for s in stems]
    # spawn, not fork: a forked worker inherits the parent's thread-pool locks and can block forever (it did, at 0 CPU)
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn"), initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        res = list(ex.map(_image, jobs))
    recs = [r for x in res for r in x["recs"]]
    # before: the reference page's records (frozen step - material), checked against the scorer on its detections
    prev = {r["t"]: r for r in json.loads((REF / "dev_data" / "records.json").read_text())}
    sc_prev = {str(r["t"]): bool(r["centre_illum_hit"]) for r in PS.score_pairs(cfg["pairs"], REF_DET)}
    sc_now = {str(r["t"]): bool(r["centre_illum_hit"]) for r in PS.score_pairs(cfg["pairs"], cfg["det"])}
    L, ok = [], True
    for r in recs:
        p = prev[r["t"]]
        assert p["image"] == r["image"] and p["type"] == r["type"], r["t"]
        r.update(prev_hit=p["hit"], prev_failure=p["failure"], prev_cause=p.get("cause_key", ""),
                 flip="fixed" if p["failure"] and not r["failure"] else "broken" if r["failure"] and not p["failure"] else "")
        if r["hit"] != sc_now[r["t"]] or p["hit"] != sc_prev[r["t"]]:
            ok = False
            L.append(f"FAIL t={r['t']}: hit now {r['hit']} vs scorer {sc_now[r['t']]}; before {p['hit']} vs scorer {sc_prev[r['t']]}")
    E = dict(scorer={}, prev_scorer={}, decomp=None, major_diag=None)
    for s in stems:
        X = [q for q in cfg["pairs"] if q["image"] == s]
        for key, sc in (("scorer", sc_now), ("prev_scorer", sc_prev)):
            E[key][s] = dict(recall_miss=sum(q["type"] in ("i", "b") and not sc[str(q["t"])] for q in X),
                             m_confused=sum(q["type"] == "m" and sc[str(q["t"])] for q in X),
                             n_ib=sum(q["type"] in ("i", "b") for q in X), n_m=sum(q["type"] == "m" for q in X))
    tot = lambda k, f: sum(E[k][s][f] for s in stems)
    L.insert(0, f"{'PASS' if ok else 'FAIL'}: {len(stems)} images, {len(recs)} pairs; every pair's hit equals the scorer "
                f"(default: recall misses {tot('scorer', 'recall_miss')}, m confusions {tot('scorer', 'm_confused')}; "
                f"before: {tot('prev_scorer', 'recall_miss')} / {tot('prev_scorer', 'm_confused')})")
    L.append(f"default arm: {default_arm()} (export_weights ALIASES); detections {cfg['det']}; before: {REF_DET}")
    (dd / "records.json").write_text(json.dumps(recs, indent=0, default=float))
    data = dict(set=a.name, title=cfg["title"], sky_excluded=0, key=f"failure_review_v1:notes:{a.name}",
                images=[dict(stem=x["stem"], H=x["H"], W=x["W"]) for x in res], data_dir=f"{a.name}_data",
                pairs=recs, expected=E, mcat=FR.MCAT, rcause=FR.RCAUSE, py_check=L, n_px={x["stem"]: x["n_px"] for x in res})
    page = html().replace("__DATA__", json.dumps(data, default=float).replace("</", "<\\/")).replace("__TITLE__", f"Failure review: default detector ({a.name})")
    p = out / f"failure_review_{a.name}.html"
    if p.resolve() == (REF / "failure_review_dev.html").resolve():
        raise SystemExit("refusing to overwrite the reference page")
    p.write_text(page)
    print("\n".join(L))
    print(p)
    if not ok:
        raise SystemExit(1)


# ---------------------------------------------------------------- page: the reference template, patched
def sub(s, old, new, count=1):
    n = s.count(old)
    if n != count:
        raise SystemExit(f"template patch expected {count} match(es), found {n}: {old[:80]!r}")
    return s.replace(old, new)


def between(s, start, end, new):
    i, j = s.index(start), s.index(end)
    assert i < j and s.count(start) == 1 and s.count(end) == 1
    return s[:i] + new + s[j:]


def html():
    h = FR.HTML
    h = sub(h, ".t-harm { background:#7a2a00; }",
            ".t-harm { background:#7a2a00; } .t-pass { background:#1f4a1f; } .t-fixed { background:#1f6a3a; } .t-broken { background:#8a3a00; }\n"
            "#summary { margin:4px 0; } #summary b { color:var(--acc); }")
    h = sub(h, '<span class="ro">READ-ONLY review of detector failures',
            '<span class="ro">READ-ONLY review of the default detector (working default by owner judgement; failed blind confirmation; not validated)')
    h = sub(h, '<label><input type="checkbox" id="L_smm" checked> 1 step&minus;material</label>',
            '<label><input type="checkbox" id="L_smm" checked> 1 illumination (default)</label>')
    h = sub(h, '<label><input type="checkbox" id="L_mat"> 3 material edges</label>',
            '<label><input type="checkbox" id="L_mat"> 3 material edges (after H35-SB)</label>')
    h = sub(h, '<label><input type="checkbox" id="L_x4"> e &times;4</label>',
            '<label><input type="checkbox" id="L_x4"> e &times;4</label>\n'
            '<label><input type="checkbox" id="L_prev"> 8 previous step&minus;material</label>\n'
            '<label><input type="checkbox" id="L_rel"> 9 H35-SB released</label>\n'
            '<label><input type="checkbox" id="L_h29"> 0 H29 dropped</label>\n'
            '<label><input type="checkbox" id="L_split"> s side by side</label>')
    h = sub(h, 'pairs: <b style="color:#ff4d4d">i/b missed</b>, <b style="color:#ff4dff">m confused</b> (white halo = harmful, strict rule), grey = other;',
            'pairs: <b style="color:#ff4d4d">i/b missed</b>, <b style="color:#ff4dff">m confused</b> (white halo = harmful, strict rule), <b style="color:#46e846">pass</b>;')
    h = sub(h, '<b style="color:#ff8c00">step&minus;material</b>,',
            '<b style="color:#ff8c00">illumination (default)</b>, <b style="color:#ffffff">previous step&minus;material</b>, '
            '<b style="color:#00ff80">H35-SB released</b>, <b style="color:#ff8080">H29 dropped</b>,')
    h = sub(h, '<option value="harms">m harmful (strict rule)</option>',
            '<option value="harms">m harmful (strict rule)</option><option value="pairs">all pairs (pass and fail)</option>'
            '<option value="changed">changed vs step&minus;material</option><option value="fixed">fixed: fail &rarr; pass</option>'
            '<option value="broken">broken: pass &rarr; fail</option>')
    h = sub(h, 'const LAYERS = ["smm", "raw", "mat", "geom", "sky", "sat", "seg", "oth", "x4"];',
            'const LAYERS = ["smm", "raw", "mat", "geom", "sky", "sat", "seg", "oth", "x4", "prev", "rel", "h29", "split"];')
    h = sub(h, "  if (!isFail(q)) return false;\n",
            '  if (ftype === "pairs") return true;\n  if (ftype === "changed") return !!q.flip;\n'
            '  if (ftype === "fixed" || ftype === "broken") return q.flip === ftype;\n  if (!isFail(q)) return false;\n')
    # list items: pass / fail tag and flip
    h = sub(h, "// ---- list + info\n",
            "// ---- list + info\nfunction tagOf(q) {\n"
            "  const t = q.failure === \"recall\" ? `<span class=\"tag t-recall\">${q.type} miss</span>` : q.failure === \"precision\" ? '<span class=\"tag t-precision\">m conf</span>' : `<span class=\"tag t-pass\">${q.type} pass</span>`;\n"
            "  return t + (q.flip === \"fixed\" ? '<span class=\"tag t-fixed\">fixed</span>' : q.flip === \"broken\" ? '<span class=\"tag t-broken\">broken</span>' : \"\"); }\n")
    h = sub(h, '<span class="tag t-${q.failure}">${q.failure === "recall" ? q.type + " miss" : "m conf"}</span>', "${tagOf(q)}")
    h = sub(h, '<br><span class="keys">${esc(q.cause_key)}',
            '<br><span class="keys">${esc(q.cause_key || "")}${q.flip ? " &middot; before: " + esc(q.prev_failure ? q.prev_cause : "pass") : ""}')
    h = sub(h, "'<div class=\"item keys\">no failures under this filter</div>'", "'<div class=\"item keys\">no pairs under this filter</div>'")
    # info panel: before / after
    h = sub(h, 'row("hit (centre rule)", q.hit ? "yes" : "no");',
            'row("hit (centre rule)", q.hit ? "yes" : "no") +\n'
            '       row("before: frozen step − material", `${q.prev_hit ? "hit" : "no hit"}: ${q.prev_failure ? q.prev_failure + " failure (" + esc(q.prev_cause) + ")" : "pass"}${q.flip ? " &rarr; now <b>" + q.flip + "</b>" : ""}`);')
    h = sub(h, '${q.failure ? q.failure + " failure" : "not a failure"}', '${q.failure ? q.failure + " failure" : "pass"}')
    h = sub(h, 'function pairColor(q) { return q.failure === "recall" ? "#ff4d4d" : q.failure === "precision" ? "#ff4dff" : "#9aa0a8"; }',
            'function pairColor(q) { return q.failure === "recall" ? "#ff4d4d" : q.failure === "precision" ? "#ff4dff" : "#46e846"; }')
    # view: side by side panels sharing one zoom / pan
    h = sub(h, "function fit() { const im = cur(), r = cv.getBoundingClientRect(), z = Math.min(r.width / im.W, r.height / im.H);\n"
               "  S.view = {z, x: (r.width - im.W * z) / 2, y: (r.height - im.H * z) / 2}; }",
            "function nPanels() { return L.split.checked ? (L.prev.checked ? 4 : 3) : 1; }\n"
            "function panelW() { return cv.getBoundingClientRect().width / nPanels(); }\n"
            "function fit() { const im = cur(), r = cv.getBoundingClientRect(), pw = panelW(), z = Math.min(pw / im.W, r.height / im.H);\n"
            "  S.view = {z, x: (pw - im.W * z) / 2, y: (r.height - im.H * z) / 2}; }")
    h = between(h, "function draw() {", "function zoomTo(q)", r"""const SPLIT = [["raw step", "raw"], ["material edges (after H35-SB)", "mat"], ["illumination (default)", "smm"], ["previous step−material", "prev"]];
function drawPanel(im, layers, ox, pw, ph, label) {
  ctx.save(); ctx.beginPath(); ctx.rect(ox, 0, pw, ph); ctx.clip(); ctx.translate(ox, 0);
  const base = getImg(im.stem, L.x4.checked ? "x4" : "base");
  if (base.complete && base.naturalWidth) ctx.drawImage(base, S.view.x, S.view.y, im.W * S.view.z, im.H * S.view.z);
  for (const nm of layers) { const o = getImg(im.stem, nm);
    if (o.complete && o.naturalWidth) ctx.drawImage(o, S.view.x, S.view.y, im.W * S.view.z, im.H * S.view.z); }
  const [ft, fc] = F(), shown = new Set(listFor(im.stem, ft, fc).map(q => q.t));
  for (const q of byImg[im.stem] || []) if (!shown.has(q.t) && L.oth.checked) drawPair(q, true);
  for (const q of byImg[im.stem] || []) if (shown.has(q.t) || q.t === S.sel) drawPair(q, false);
  if (label) { ctx.font = "12px system-ui, sans-serif"; const w = ctx.measureText(label).width;
    ctx.fillStyle = "#000b"; ctx.fillRect(4, 4, w + 12, 20); ctx.fillStyle = "#fff"; ctx.fillText(label, 10, 18); }
  ctx.restore();
}
function draw() {
  if (!S.view) return;
  const im = cur(), dpr = devicePixelRatio, r = cv.getBoundingClientRect();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.fillStyle = "#16181c"; ctx.fillRect(0, 0, r.width, r.height);
  ctx.imageSmoothingEnabled = S.view.z < 2;
  if (L.split.checked) {
    const n = nPanels(), pw = r.width / n, under = ["geom", "sky", "sat"].filter(k => L[k].checked);
    SPLIT.slice(0, n).forEach(([lab, nm], k) => drawPanel(im, [...under, nm], k * pw, pw, r.height, lab));
    ctx.strokeStyle = "#363a42"; ctx.lineWidth = 2;
    for (let k = 1; k < n; k++) { ctx.beginPath(); ctx.moveTo(k * pw, 0); ctx.lineTo(k * pw, r.height); ctx.stroke(); }
  } else drawPanel(im, ["geom", "sky", "sat", "h29", "rel", "mat", "raw", "prev", "smm"].filter(k => L[k].checked), 0, r.width, r.height, null);
  S.drawn = (S.drawn || 0) + 1;
}
""")
    h = sub(h, "const r = cv.getBoundingClientRect(), z = Math.max(S.view.z, Math.min(8, Math.min(r.width, r.height) / 160));",
            "const r = cv.getBoundingClientRect(), pw = panelW(), z = Math.max(S.view.z, Math.min(8, Math.min(pw, r.height) / 160));")
    h = sub(h, "S.view = {z, x: r.width / 2 - (cc + 0.5) * z, y: r.height / 2 - (cr + 0.5) * z}; }",
            "S.view = {z, x: pw / 2 - (cc + 0.5) * z, y: r.height / 2 - (cr + 0.5) * z}; }")
    h = sub(h, "const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;",
            "const r = cv.getBoundingClientRect(), mx = (e.clientX - r.left) % panelW(), my = e.clientY - r.top;", count=2)
    h = sub(h, "if (d < bd && (isFail(q) || L.oth.checked)) {", "if (d < bd && (isFail(q) || L.oth.checked || passes(q, ...F()))) {")
    h = sub(h, "for (const k of LAYERS) L[k].onchange = draw;",
            "for (const k of LAYERS) L[k].onchange = draw;\nL.split.onchange = L.prev.onchange = () => { if (L.split.checked || nPanels() === 1) fit(); draw(); };")
    h = sub(h, 'const k = e.key, tog = {"1": "smm", "2": "raw", "3": "mat", "4": "geom", "5": "sky", "7": "sat", "6": "seg", o: "oth", e: "x4"};',
            'const k = e.key, tog = {"1": "smm", "2": "raw", "3": "mat", "4": "geom", "5": "sky", "7": "sat", "6": "seg", o: "oth", e: "x4", "8": "prev", "9": "rel", "0": "h29", s: "split"};')
    h = sub(h, "if (tog[k]) { L[tog[k]].checked = !L[tog[k]].checked; draw(); }",
            "if (tog[k]) { L[tog[k]].checked = !L[tog[k]].checked; if (tog[k] === \"split\" || (tog[k] === \"prev\" && L.split.checked)) fit(); draw(); }")
    # counts: before / after columns and a pooled summary
    h = sub(h, '"harmful zone", "harmful strict"];', '"harmful zone", "harmful strict", "before: missed", "before: confused", "fixed", "broken"];')
    h = sub(h, "m.filter(q => q.harmful).length, m.filter(q => q.harmful_strict).length];",
            "m.filter(q => q.harmful).length, m.filter(q => q.harmful_strict).length,\n"
            "          X.filter(q => q.prev_failure === \"recall\").length, X.filter(q => q.prev_failure === \"precision\").length,\n"
            "          X.filter(q => q.flip === \"fixed\").length, X.filter(q => q.flip === \"broken\").length];")
    h = sub(h, "  if (DATA.sky_excluded) h +=",
            "  h += summaryHTML();\n  if (DATA.sky_excluded) h +=")
    h = sub(h, "function renderCounts() {",
            "function summaryHTML() {\n"
            "  const P = DATA.images.flatMap(im => byImg[im.stem] || []), by = t => P.filter(q => t.includes(q.type));\n"
            "  const fr = (X, f) => X.length ? `${X.filter(f).length}/${X.length} = ${(X.filter(f).length / X.length).toFixed(3)}` : \"n/a\";\n"
            "  const part = (lab, X, f, g) => `${lab}: <b>${fr(X, f)}</b> (before ${fr(X, g)})`;\n"
            "  return '<div id=\"summary\">' + [part(\"i recall\", by(\"i\"), q => q.hit, q => q.prev_hit), part(\"b recall\", by(\"b\"), q => q.hit, q => q.prev_hit),\n"
            "    part(\"i+b recall\", by(\"ib\"), q => q.hit, q => q.prev_hit), part(\"m pass (not confused)\", by(\"m\"), q => !q.hit, q => !q.prev_hit),\n"
            "    `fixed ${P.filter(q => q.flip === \"fixed\").length}, broken ${P.filter(q => q.flip === \"broken\").length}`].join(\" &nbsp;|&nbsp; \") + \"</div>\";\n}\n"
            "function renderCounts() {")
    h = sub(h, 'document.getElementById("ttl").textContent = "Failure review: step \\u2212 material, " + DATA.title;',
            'document.getElementById("ttl").textContent = "Failure review: default detector (H29 + H35-SB on step \\u2212 material), " + DATA.title;')
    # self-test: scorer counts now and before; the frozen decomposition / major_diag / walkthrough checks do not apply
    h = sub(h, "const s = im.stem, sc = E.scorer[s], dc = E.decomp[s];", "const s = im.stem, sc = E.scorer[s], pv = E.prev_scorer[s];")
    h = between(h, "    ok(`${s}: m confusions = scorer (${sc.m_confused}) = decomposition", "    ok(`${s}: list sorted by |s(4)| descending`",
                "    ok(`${s}: m confusions = scorer (${sc.m_confused})`, conf === sc.m_confused, conf);\n"
                "    const X = byImg[s] || [];\n"
                "    ok(`${s}: before: recall misses = frozen scorer (${pv.recall_miss})`, X.filter(q => q.prev_failure === \"recall\").length === pv.recall_miss, null);\n"
                "    ok(`${s}: before: m confusions = frozen scorer (${pv.m_confused})`, X.filter(q => q.prev_failure === \"precision\").length === pv.m_confused, null);\n"
                "    ok(`${s}: fixed / broken = failure changes`, X.every(q => q.flip === (q.prev_failure && !q.failure ? \"fixed\" : q.failure && !q.prev_failure ? \"broken\" : \"\")), null);\n"
                "    ok(`${s}: all-pairs filter lists every pair`, listFor(s, \"pairs\", \"\").length === X.length, null);\n")
    return h


def cmd_selftest(a):
    if not FR.selftest(a.name):
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("detect")
    d.add_argument("--stems", nargs="+", required=True)
    d.add_argument("--force", action="store_true")
    b = sp.add_parser("build")
    b.add_argument("--stems", nargs="*")
    t = sp.add_parser("selftest")
    for p in (d, b, t):
        p.add_argument("--name", default="dev_default")
        p.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    {"detect": cmd_detect, "build": cmd_build, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
