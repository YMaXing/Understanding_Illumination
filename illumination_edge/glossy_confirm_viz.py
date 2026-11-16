#!/usr/bin/env python3
"""Glossy confirmation run: post-hoc inspection page (descriptive only; no re-scoring; frozen labels, strata and arm
outputs are read, never changed).

    illumination_edge/run.sh glossy_confirm_viz.py [--workers 6]   # -> outputs/glossy_confirm_eval/viz/index.html (self-contained)

Inputs: glossy_confirm/frozen (labels + strata, hashes re-checked), outputs/glossy_confirm_run/arms (the frozen arms'
masks from `glossy_confirm_score.py compute`), geom_v1_1, desc_glossy_confirm.json (|s(4)|, edge_pos, walkthrough class).
Cells as the scorer (glossy_confirm_score.load: armb2.cells_of; weight form; sky rule; strata; 30 px thinning).
Display: tonemap as the annotation tool (common.tone: 99.5th-percentile scaling, gamma 2.2).
Categories (main-set G i/b pairs): a = relaxed by H29 and by H29 + H35-SB; b = missed by H29, recovered by H35-SB;
c = missed by both; FLAG = relaxed by H29 but not by H29 + H35-SB (should be impossible). New confusion = an m pair
(any tag, any stratum) not confused (weight form, contours >= 16 px) under H29 and confused under H29 + H35-SB.
Crops (window about 64 px around the pair, x4): (1) image with A / B and the segment; (2) w_illum of H29 (grey: white = 1,
black = 0.05) with the edge zone outlined (yellow); (3) w_illum of H29 + H35-SB with released pixels (w_illum >= 0.5 under
H29, < 0.5 under H29 + H35-SB) in magenta and H35-SB's blocking material (H29 + H35-SB material within 2 px of a raw
step pixel) in orange.
First failing H35-SB condition of a miss by both arms (category c; as dev25_h35sb.py, on the H29 base): the raw step pixels within 1 px of the
segment are subtracted by the arm's material within 2 px; each such pixel's first failing condition in pipeline order
(not a candidate | S = 0 | D(S) >= 2 at the surface bound | D(S) >= 2 below it | cosine < 0.5); the pair's is the most
frequent. "No raw step pixel near the segment" = nothing to restore; "no blocking material at the segment" = the
segment is clear and the miss is in the weight zone (w_illum >= 0.5 throughout the edge zone).
Surface and S of a new confusion: the released material pixels (H29 material removed by H35-SB) within 6 px of its
edge zone, by fitted surface (id, geom region, S, pixels).
Release-maps tab (the 9 A images) and metal tab (the 5 B images): connected groups of released material pixels (8-connected, merged within 6 px), largest
first, up to 10 per image.
"""

import argparse
import base64
import html
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C
import glossy_confirm_score as GCS

HERE = Path(__file__).resolve().parent
OUT = C.OUT / "glossy_confirm_eval" / "viz"
CATS = ["not a candidate (> 2 px from the raw step)", "S = 0 on its surface", "D(S) >= 2, S at the surface bound",
        "D(S) >= 2, S below the bound", "direction cosine < 0.5"]
WIN, SC = 64, 4


def b64(img_rgb, q=85):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def sb_detail(img, isd, raw, mat, regions):
    """Per candidate pixel of the H29 base: first failing code (-1 released), surface id, geom region, S; images."""
    import glossy_h35sb as GH
    import major_edges as MJ
    import walkthrough_h35 as WH
    cand = mat & (C.dist_to(raw) <= GH.PARAMS["candidates_px"])
    rr, cc, rec = MJ.me_stats(img, isd, cand)
    P = WH.prep(rec)
    surf, reg = WH.surfaces(P, regions, rr, cc)
    code = np.full(len(rr), -1, np.int64)
    Sval = np.zeros(len(rr))
    for s_ in np.unique(surf):
        idx = np.flatnonzero(surf == s_)
        smax = np.percentile(P["pmax"][idx].min(1), GH.PARAMS["bound_pct"])
        Sk = np.maximum(smax, 0) * np.arange(WH.NS) / WH.NS
        Sv = np.broadcast_to(np.repeat(Sk[:, None], 3, 1)[None], (len(idx), WH.NS, 3))
        D = WH.D_of(P, idx, Sv)
        k = int(np.argmin(np.minimum(D, WH.CLIP).mean(0)))
        S, Dk = Sk[k], D[:, k]
        Sval[idx] = S
        if not S > 0:
            code[idx] = 1
            continue
        cos = WH._cos_rows(P, idx, np.broadcast_to(np.full(3, S), (len(idx), 3)))
        c = np.full(len(idx), -1)
        c[cos < WH.COS] = 4
        c[Dk >= WH.TAU] = 2 if k == WH.NS - 1 else 3
        code[idx] = c
    rel = code == -1
    assert np.array_equal(rel, GH.release_sb(P, surf))
    H, W = mat.shape
    cimg = np.full((H, W), -2, np.int8)
    cimg[mat] = 0
    cimg[rr, cc] = code
    simg = np.full((H, W), -1, np.int32)
    simg[rr, cc] = surf
    gimg = np.full((H, W), -1, np.int32)
    gimg[rr, cc] = reg
    Simg = np.zeros((H, W), np.float32)
    Simg[rr, cc] = Sval
    return cimg, simg, gimg, Simg, WH.released_material(mat, rr, cc, rel)


def window(q, shape):
    H, W = shape
    a = np.array([float(q["a_row"]), float(q["a_col"])])
    b = np.array([float(q["b_row"]), float(q["b_col"])])
    S = int(max(WIN, np.linalg.norm(a - b) + 24))
    mid = (a + b) / 2
    r0 = int(np.clip(round(mid[0]) - S // 2, 0, max(H - S, 0)))
    c0 = int(np.clip(round(mid[1]) - S // 2, 0, max(W - S, 0)))
    return r0, c0, min(S, H), min(S, W)


def up(x, S):
    f = 256 / S
    return cv2.resize(x, (int(round(x.shape[1] * f)), int(round(x.shape[0] * f))), interpolation=cv2.INTER_NEAREST), f


def outline(canvas, mask, f, col):
    m = cv2.resize(mask.astype(np.uint8), (canvas.shape[1], canvas.shape[0]), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(canvas, cs, -1, col, 1)


def patches(canvas, q, r0, c0, f):
    pts = []
    for e, col in (("a", (80, 255, 80)), ("b", (255, 80, 255))):
        h = float(q.get(f"half_{e}") or q["half"])
        r, c = float(q[f"{e}_row"]) - r0, float(q[f"{e}_col"]) - c0
        cv2.rectangle(canvas, (int((c - h) * f), int((r - h) * f)), (int((c + h + 1) * f), int((r + h + 1) * f)), col, 1)
        pts.append((int((c + .5) * f), int((r + .5) * f)))
    cv2.line(canvas, pts[0], pts[1], (255, 255, 255), 1, cv2.LINE_AA)


def gray(w):
    g = (np.clip(w, 0, 1) * 255).astype(np.uint8)
    return np.repeat(g[..., None], 3, -1)


def _image(job):
    cv2.setNumThreads(1)
    import armb2 as AB
    import candidates_v2 as CV
    import make_benchmark as MB
    import m_confusion as MC
    import validation as V
    stem, items = job          # items: list of (t, q, desc record, extra dict)
    img = C.load_rgb(GCS.GLOSSY / f"{stem}.tif")
    tone = C.tone(img)
    isd = cv2.imread(str(GCS.ISD / f"{stem}_isd.tiff"), cv2.IMREAD_UNCHANGED)
    raw = np.load(GCS.DET / "step_raw" / f"{stem}.npz")["illum"].astype(bool)
    gw = np.load(GCS.GEOM / f"{stem}.npz")["w"].astype(np.float32)
    Z = np.load(GCS.RUN / "arms" / f"{stem}.npz")
    il29, il35 = Z["il_h29"].astype(bool), Z["il_h29_h35sb"].astype(bool)
    m29, m35 = Z["mat_h29"].astype(bool), Z["mat_h29_h35sb"].astype(bool)
    w29, w35 = CV.w_illum(il29, 2.0, 1.0), CV.w_illum(il35, 2.0, 1.0)
    cimg, simg, gimg, Simg, m1 = sb_detail(img, isd, raw, m29, MB.geom_regions(gw))
    assert np.array_equal(m1, m35), "replica material differs from the frozen arm"
    released_w = (w29 >= 0.5) & (w35 < 0.5)
    blocking = m35 & (C.dist_to(raw) <= 2)
    released_m = m29 & ~m35
    H, W = raw.shape
    cards = []
    for t, q, r, extra in items:
        zr, zc, _, _ = V.band(q, (H, W), r["edge_pos"])
        zone = np.zeros((H, W), bool)
        zone[zr, zc] = True
        r0, c0, Sh, Sw = window(q, (H, W))
        S = max(Sh, Sw)
        sl = (slice(r0, r0 + Sh), slice(c0, c0 + Sw))
        c1, f = up(tone[sl].copy(), S)
        patches(c1, q, r0, c0, f)
        c2, _ = up(gray(w29[sl]), S)
        outline(c2, zone[sl], f, (255, 230, 0))
        g3 = gray(w35[sl])
        g3[blocking[sl]] = (255, 140, 0)
        g3[released_w[sl]] = (255, 0, 255)
        c3, _ = up(g3, S)
        outline(c3, zone[sl], f, (255, 230, 0))
        wz29, wz35 = w29[zr, zc], w35[zr, zc]
        d = dict(t=t, image=stem, type=q["type"], minw29=float(wz29.min()) if len(wz29) else None, minw35=float(wz35.min()) if len(wz35) else None,
                 relax29=float(np.mean(1 - wz29)) if len(wz29) else 0.0, relax35=float(np.mean(1 - wz35)) if len(wz35) else 0.0,
                 crops=[b64(c1), b64(c2), b64(c3)], **extra)
        if extra.get("miss"):
            R = MC.seg_hits(q, raw)
            if not len(R):
                d["first_fail"] = "no raw step pixel near the segment"
            else:
                near = np.zeros((H, W), bool)
                near[R[:, 0], R[:, 1]] = True
                blk = m35 & (C.dist_to(near) <= 2)
                cnt = {}
                for x in cimg[blk]:
                    k = CATS[int(x)] if x >= 0 else "released?"
                    cnt[k] = cnt.get(k, 0) + 1
                d["first_fail"] = (min(cnt, key=lambda k: (-cnt[k], CATS.index(k) if k in CATS else 9)) + f" {cnt}") if cnt else \
                    "no blocking material at the segment (miss in the weight zone)"
        if extra.get("newconf"):
            near = C.dist_to(zone) <= 6
            sel = released_m & near
            ss = {}
            for (rr_, cc_) in np.argwhere(sel):
                k = int(simg[rr_, cc_])
                e = ss.setdefault(k, dict(surface=k, region=int(gimg[rr_, cc_]), S=float(Simg[rr_, cc_]), px=0))
                e["px"] += 1
            d["surfaces"] = sorted(ss.values(), key=lambda e: -e["px"])
        cards.append(d)
    # thumbnail (labels only)
    th_w = 360
    f = th_w / W
    thumb = cv2.resize(tone, (th_w, int(round(H * f))), interpolation=cv2.INTER_AREA)
    return dict(stem=stem, cards=cards, thumb=b64(thumb, 80), tf=f, shape=[H, W], released_px=int(released_m.sum()))


def _metal(stem):
    cv2.setNumThreads(1)
    img = C.load_rgb(GCS.GLOSSY / f"{stem}.tif")
    tone = C.tone(img)
    Z = np.load(GCS.RUN / "arms" / f"{stem}.npz")
    rel = Z["mat_h29"].astype(bool) & ~Z["mat_h29_h35sb"].astype(bool)
    H, W = rel.shape
    lab, n = ndi.label(cv2.dilate(rel.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0, structure=np.ones((3, 3)))
    groups = []
    for k, sl in enumerate(ndi.find_objects(lab), 1):
        m = rel & (lab == k)
        groups.append((int(m.sum()), k, sl))
    groups.sort(key=lambda g: -g[0])
    out = []
    for npx, k, sl in groups[:10]:
        r0, r1, c0, c1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        S = int(max(WIN, r1 - r0 + 24, c1 - c0 + 24))
        a0 = int(np.clip((r0 + r1) // 2 - S // 2, 0, max(H - S, 0)))
        b0 = int(np.clip((c0 + c1) // 2 - S // 2, 0, max(W - S, 0)))
        s_ = (slice(a0, a0 + S), slice(b0, b0 + S))
        plain = tone[s_].copy()
        mk = plain.copy()
        mk[(rel & (lab == k))[s_]] = (255, 0, 0)
        p1, _ = up(plain, S)
        p2, _ = up(mk, S)
        out.append(dict(px=npx, row=(r0 + r1) // 2, col=(c0 + c1) // 2, crops=[b64(p1), b64(p2)]))
    return dict(stem=stem, released_px=int(rel.sum()), groups=len(groups), shown=out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    X = GCS.load()                       # frozen hashes re-checked; cells as the scorer
    D, Q, J, cells, kept = X["D"], X["Q"], X["J"], X["cells"], X["kept"]
    stratum = {t: n for n, S in X["strata"].items() for t in S}
    desc_all = {t: r for t, r in D.items()}
    jobs, rows = {s: [] for s in GCS.A_STEMS}, []
    counts = {k: {s: dict(a=0, b=0, c=0, flag=0, nc_G=0, nc_L=0, nc_non=0) for s in GCS.A_STEMS} for k in ("thinned", "all")}
    for t, r in D.items():
        s = r["image"]
        if t in X["sky_drop"]:
            continue
        g, l, st, th = X["G"](t), X["L"](t), stratum.get(t, "main"), t in kept
        c29, c35 = cells["h29"][t], cells["h29_h35sb"][t]
        extra = dict(G=g, L=l, stratum=st, thinned=th, w4=r["w4"], cls=r.get("class"))
        cat = None
        if r["type"] != "m" and g and st == "main":
            cat = "a" if c29["wrel"] and c35["wrel"] else "b" if c35["wrel"] else "flag" if c29["wrel"] else "c"
            extra.update(cat=cat, pass29=c29["wrel"], pass35=c35["wrel"], miss=cat in ("c", "flag"), h29miss=not c29["wrel"])
        newc = r["type"] == "m" and c35["wrel_long"] and not c29["wrel_long"]
        if newc:
            extra.update(cat="newconf", newconf=True, pass29=c29["wrel_long"], pass35=c35["wrel_long"])
        for k in ("thinned", "all"):
            if k == "thinned" and not th:
                continue
            if cat:
                counts[k][s][cat] += 1
            if newc:
                counts[k][s]["nc_L" if (g and l) else "nc_G" if g else "nc_non"] += 1
        if cat or newc:
            q = Q[t]
            jobs[s].append((t, q, r, extra))
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_image, [(s, jobs[s]) for s in GCS.A_STEMS]))
        metal = list(ex.map(_metal, GCS.B_STEMS))
        relmaps = list(ex.map(_metal, GCS.A_STEMS))
    rel_px = {x["stem"]: x["released_px"] for x in res}
    # ------------------------------------------------------------------ HTML
    E = html.escape
    css = """body{font:13px system-ui,sans-serif;margin:0;background:#111;color:#ddd}header{position:sticky;top:0;background:#222;padding:8px 14px;z-index:5;border-bottom:1px solid #444}
h1{font-size:17px;margin:0 0 4px}.ph{color:#ffb000;font-weight:600}.tabs button{margin-right:6px}main{padding:12px 16px}table{border-collapse:collapse;margin:8px 0}
td,th{border:1px solid #444;padding:3px 7px;text-align:right}th{background:#2a2a2a}td:first-child{text-align:left}.flag{color:#f55;font-weight:700}
.card{display:inline-block;vertical-align:top;margin:6px;padding:6px;background:#1b1b1b;border:1px solid #333;width:792px}.card.sel{border-color:#ffb000}
.card img{width:256px;height:auto;margin-right:4px;image-rendering:pixelated}.meta{margin-top:4px;line-height:1.45}.cat-a{color:#7d7}.cat-b{color:#6af}.cat-c{color:#f66}.cat-newconf{color:#fa3}
.thumbs{display:flex;flex-wrap:wrap;gap:10px}.thumb{position:relative;display:inline-block}.thumb svg{position:absolute;left:0;top:0}.hide{display:none!important}
label{margin-right:10px}select{background:#222;color:#ddd}"""
    L = [f"<!doctype html><html><head><meta charset='utf-8'><title>Glossy confirmation — post hoc</title><style>{css}</style></head><body><header>",
         "<h1>Glossy confirmation run: inspection page <span class='ph'>(post hoc, descriptive)</span></h1>",
         "<div>H29 + H35-SB vs H29 on the 9 category-A images; frozen labels / strata / arms, nothing re-scored. Display tonemap as the annotation tool. "
         "Keys: <b>n</b> / <b>p</b> next / previous visible card.</div><div class='tabs' style='margin-top:6px'>"
         "<button onclick=\"tab('pairs')\">Pairs</button><button onclick=\"tab('newconf')\">New confusions</button><button onclick=\"tab('relmaps')\">Release maps (A images)</button><button onclick=\"tab('metal')\">Metal check (B images)</button></div>"
         "<div id='filters' style='margin-top:6px'>Image <select id='f-img'><option value=''>all</option>" +
         "".join(f"<option>{s}</option>" for s in GCS.A_STEMS) + "</select> Category <select id='f-cat'><option value=''>all</option><option value='b'>b recovered</option>"
         "<option value='c'>c missed by both</option><option value='a'>a detected</option><option value='newconf'>new confusion</option><option value='flag'>FLAG</option></select> "
         "G <select id='f-g'><option value=''>any</option><option value='1'>yes</option><option value='0'>no</option></select> "
         "L <select id='f-l'><option value=''>any</option><option value='1'>yes</option><option value='0'>no</option></select> "
         "Stratum <select id='f-st'><option value=''>any</option><option>main</option><option>glass_side</option><option>glass_over_backing</option><option>bare_metal</option></select> "
         "<label><input type='checkbox' id='f-thin' checked> thinned only</label><label><input type='checkbox' id='f-a'> show detected (a)</label></div></header><main>"]
    # summary
    L.append("<section id='tab-pairs'><h2>Summary per image</h2><div><label><input type='radio' name='sv' checked onclick=\"sv('thinned')\"> thinned (primary)</label>"
             "<label><input type='radio' name='sv' onclick=\"sv('all')\"> all pairs</label></div>")
    for k in ("thinned", "all"):
        L.append(f"<table id='sum-{k}' class='{'' if k == 'thinned' else 'hide'}'><tr><th>image</th><th>(a) relaxed by both</th><th>(b) missed by H29, recovered</th>"
                 "<th>(c) missed by both</th><th>FLAG relaxed by H29 only</th><th>new conf. G (not L)</th><th>new conf. L</th><th>new conf. non-glossy</th><th>released px</th></tr>")
        tot = {x: 0 for x in ("a", "b", "c", "flag", "nc_G", "nc_L", "nc_non")}
        for s in GCS.A_STEMS:
            c = counts[k][s]
            for x in tot:
                tot[x] += c[x]
            L.append(f"<tr><td>{s}</td><td>{c['a']}</td><td>{c['b']}</td><td>{c['c']}</td><td class='{'flag' if c['flag'] else ''}'>{c['flag']}</td>"
                     f"<td>{c['nc_G']}</td><td>{c['nc_L']}</td><td>{c['nc_non']}</td><td>{rel_px[s]}</td></tr>")
        L.append(f"<tr><th>total</th><th>{tot['a']}</th><th>{tot['b']}</th><th>{tot['c']}</th><th class='{'flag' if tot['flag'] else ''}'>{tot['flag']}</th>"
                 f"<th>{tot['nc_G']}</th><th>{tot['nc_L']}</th><th>{tot['nc_non']}</th><th>{sum(rel_px.values())}</th></tr></table>")
    L.append("<p>(a)–(c): main-set G i/b pairs. New confusions: m pairs, any stratum. Released px: H29 material removed by H35-SB.</p>")
    # thumbnails
    col = {"a": "#3c3", "b": "#39f", "c": "#f33", "newconf": "#f93", "flag": "#fff"}
    L.append("<h2>Images (labels only: markers at pair midpoints; click to jump)</h2><div class='thumbs'>")
    for x in res:
        H, W = x["shape"]
        f = x["tf"]
        circ = []
        for d in x["cards"]:
            q = Q[d["t"]]
            cx, cy = (float(q["a_col"]) + float(q["b_col"])) / 2 * f, (float(q["a_row"]) + float(q["b_row"])) / 2 * f
            circ.append(f"<a href='#card-{d['t']}' onclick=\"reveal('{d['t']}')\"><circle cx='{cx:.1f}' cy='{cy:.1f}' r='3.2' fill='none' stroke='{col.get(d['cat'], '#fff')}' stroke-width='1.6'"
                        f" data-thin='{int(d['thinned'])}'><title>{d['t']} {d['cat']}</title></circle></a>")
        hh = int(round(H * f))
        L.append(f"<div class='thumb' data-img='{x['stem']}'><div>{x['stem']}</div><div style='position:relative'><img src='{x['thumb']}' width='360'>"
                 f"<svg width='360' height='{hh}'>{''.join(circ)}</svg></div></div>")
    L.append("</div><p>Markers: <span class='cat-a'>a</span> green, <span class='cat-b'>b</span> blue, <span class='cat-c'>c</span> red, "
             "<span class='cat-newconf'>new confusion</span> orange.</p>")

    def card(d):
        cls = d.get("cls") or "–"
        rows_ = [f"<b class='cat-{d['cat']}'>{d['cat']}</b> · {E(d['image'])} · t={d['t']} · {d['type']} pair · G {'yes' if d['G'] else 'no'} · L {'yes' if d['L'] else 'no'} · "
                 f"stratum {d['stratum']} · |s(4)| {d['w4']:.2f} · {'thinned-in' if d['thinned'] else 'thinned-out'}",
                 f"min w_illum in the edge zone: H29 {d['minw29']:.3f} / H29 + H35-SB {d['minw35']:.3f} · pass ({'relaxed' if d['type'] != 'm' else 'confused'}): "
                 f"H29 {'yes' if d.get('pass29') else 'no'} / H29 + H35-SB {'yes' if d.get('pass35') else 'no'} · continuous relaxation: H29 {d['relax29']:.3f} / H29 + H35-SB {d['relax35']:.3f}"]
        if d.get("miss"):
            rows_.append(f"walkthrough recall class: {E(str(cls))} · H35-SB first failing: {E(d.get('first_fail', '–'))}")
        elif d.get("h29miss"):
            rows_.append(f"walkthrough recall class: {E(str(cls))} · recovered by H35-SB (weight form)")
        if d.get("newconf"):
            ss = d.get("surfaces") or []
            rows_.append("released by: " + ("; ".join(f"surface {e['surface']} (geom region {e['region']}), S = {e['S']:.0f}, {e['px']} px" for e in ss) if ss else
                                            "no released material within 6 px of the edge zone (relaxed by a released piece farther away)"))
        return (f"<div class='card' id='card-{d['t']}' data-img='{d['image']}' data-cat='{d['cat']}' data-g='{int(d['G'])}' data-l='{int(d['L'])}' data-st='{d['stratum']}' "
                f"data-thin='{int(d['thinned'])}'><img src='{d['crops'][0]}'><img src='{d['crops'][1]}'><img src='{d['crops'][2]}'><div class='meta'>" + "<br>".join(rows_) + "</div></div>")
    L.append("<h2>Pair cards (G i/b, main set)</h2><p>Crops: image with A (green) / B (magenta) · w_illum H29, edge zone yellow · w_illum H29 + H35-SB, "
             "released (≥ 0.5 → < 0.5) magenta, blocking material orange.</p><div id='cards'>")
    order = {"b": 0, "c": 1, "flag": 2, "a": 3}
    for x in res:
        for d in sorted(x["cards"], key=lambda d: (order.get(d["cat"], 9), d["t"])):
            if d["cat"] != "newconf":
                L.append(card(d))
    L.append("</div></section>")
    L.append("<section id='tab-newconf' class='hide'><h2>New confusions: m pairs newly confused by H29 + H35-SB (any tag, any stratum; thinned and all pairs)</h2><div id='nc'>")
    nnc = 0
    for x in res:
        for d in x["cards"]:
            if d["cat"] == "newconf":
                L.append(card(d))
                nnc += 1
    if not nnc:
        L.append("<p>None.</p>")
    L.append("</div></section>")
    L.append("<section id='tab-metal' class='hide'><h2>Metal check: released material pixels of H29 + H35-SB in the 5 category-B images</h2>"
             "<p>Largest groups first (up to 10 per image); left plain, right with the released pixels in red. Judge whether they lie on metal.</p>")
    for m in metal:
        L.append(f"<h3>{m['stem']}: {m['released_px']} released px in {m['groups']} groups</h3>")
        for k, gp in enumerate(m["shown"], 1):
            L.append(f"<div class='card' style='width:530px'><img src='{gp['crops'][0]}'><img src='{gp['crops'][1]}'><div class='meta'>group {k}: {gp['px']} px at row {gp['row']}, col {gp['col']}</div></div>")
        if not m["shown"]:
            L.append("<p>No released pixels.</p>")
    L.append("</section>")
    L.append("<section id='tab-relmaps' class='hide'><h2>Release maps: released material pixels of H29 + H35-SB in the 9 category-A images</h2>"
             "<p>Released = H29 material-edge pixels that H35-SB removes. Largest groups first (up to 10 per image; 8-connected, merged within 6 px); "
             "left plain, right with the released pixels in red.</p>")
    for m in relmaps:
        L.append(f"<h3>{m['stem']}: {m['released_px']} released px in {m['groups']} groups</h3>")
        for k, gp in enumerate(m["shown"], 1):
            L.append(f"<div class='card' style='width:530px'><img src='{gp['crops'][0]}'><img src='{gp['crops'][1]}'><div class='meta'>group {k}: {gp['px']} px at row {gp['row']}, col {gp['col']}</div></div>")
        if not m["shown"]:
            L.append("<p>No released pixels.</p>")
    L.append("</section></main>")
    L.append("""<script>
let cur=-1;const $=id=>document.getElementById(id);
function tab(t){for(const s of ['pairs','newconf','relmaps','metal'])$('tab-'+s).classList.toggle('hide',s!==t);$('filters').style.display=(t==='metal'||t==='relmaps')?'none':'';cur=-1;apply();}
function sv(k){$('sum-thinned').classList.toggle('hide',k!=='thinned');$('sum-all').classList.toggle('hide',k!=='all');}
function apply(){const fi=$('f-img').value,fc=$('f-cat').value,fg=$('f-g').value,fl=$('f-l').value,fs=$('f-st').value,th=$('f-thin').checked,sa=$('f-a').checked;
 document.querySelectorAll('.card[data-cat]').forEach(c=>{const d=c.dataset;let ok=(!fi||d.img===fi)&&(!fc||d.cat===fc)&&(!fg||d.g===fg)&&(!fl||d.l===fl)&&(!fs||d.st===fs)&&(!th||d.thin==='1');
  if(d.cat==='a'&&!sa&&fc!=='a')ok=false;c.classList.toggle('hide',!ok);});
 document.querySelectorAll('.thumb').forEach(t=>t.classList.toggle('hide',!!fi&&t.dataset.img!==fi));
 document.querySelectorAll('circle').forEach(c=>c.style.display=(th&&c.dataset.thin!=='1')?'none':'');}
function reveal(t){const c=$('card-'+t);if(!c)return;if(c.dataset.cat==='a')$('f-a').checked=true;if(c.dataset.thin!=='1')$('f-thin').checked=false;
 for(const k of ['f-img','f-cat','f-g','f-l','f-st'])$(k).value='';tab(c.dataset.cat==='newconf'?'newconf':'pairs');setTimeout(()=>{c.scrollIntoView({block:'center'});sel(c);},0);}
function vis(){return [...document.querySelectorAll('section:not(.hide) .card[data-cat]:not(.hide)')];}
function sel(c){document.querySelectorAll('.card.sel').forEach(x=>x.classList.remove('sel'));c.classList.add('sel');}
document.addEventListener('keydown',e=>{if(e.target.tagName==='SELECT'||e.target.tagName==='INPUT')return;const v=vis();if(!v.length)return;
 if(e.key==='n'||e.key==='p'){const i=v.findIndex(x=>x.classList.contains('sel'));cur=e.key==='n'?Math.min(i+1,v.length-1):Math.max(i-1,0);if(i<0)cur=0;
 sel(v[cur]);v[cur].scrollIntoView({block:'center'});e.preventDefault();}});
for(const k of ['f-img','f-cat','f-g','f-l','f-st','f-thin','f-a'])$(k).addEventListener('change',apply);apply();
</script></body></html>""")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "index.html").write_text("\n".join(L))
    summ = {k: {x: sum(counts[k][s][x] for s in GCS.A_STEMS) for x in ("a", "b", "c", "flag", "nc_G", "nc_L", "nc_non")} for k in counts}
    (OUT / "counts.json").write_text(json.dumps(dict(per_image=counts, totals=summ, released_px=rel_px,
                                                     metal={m["stem"]: dict(released_px=m["released_px"], groups=m["groups"]) for m in metal}), indent=1))
    print(json.dumps(summ, indent=1))
    print("page:", OUT / "index.html", f"({(OUT / 'index.html').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
