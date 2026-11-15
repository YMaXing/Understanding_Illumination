#!/usr/bin/env python3
"""Glossy dev subset evaluation (walkthrough/study2/DEV_EVAL_PLAN.md; development data, descriptive; frozen labels).

    illumination_edge/run.sh glossy_eval.py compute [--workers 6]   # arms, cells, H35 diagnostics -> outputs/glossy_eval/
    illumination_edge/run.sh glossy_eval.py report                  # -> walkthrough/study2/dev_eval.md (+ lists with crops)

Inputs: frozen labels (glossy_dev/frozen; SHA-256 verified), walkthrough descriptors (outputs/walkthrough/desc_glossy.json:
edge_pos, |s(4)|, recall taxonomy), the frozen detector's run (outputs/glossy_dev/det; the walkthrough cache reproduces
its material edges bit-exactly), geom_v1_1 (outputs/glossy_dev/geom), strata and the 30 px thinning list
(glossy_dev/strata). Sky rule: pairs with any patch pixel on the geom_v1_1 sky mask are dropped.
Arms (soft map 2 / 1 for all): SM (frozen step - material), SM + H35, H29, H29 + H35 (H35 all constraints, frozen
settings, walkthrough_h35 functions), and descriptive SM with loosen-only alpha (k = 1): alpha_img =
clip(tan(sigma_ISD,img), 0.04, 0.09) from study1d.calibrate on the image's own step - material contours (study1c
contour features; pooled over these 12 images for the fallback), alpha = max(alpha_img, 0.06), material_edges.detect at
that alpha, mask = raw step & ~(distance to the material edges <= 2).
Weight form (primary): relaxed if w_illum < 0.5 in the edge zone (validation band at edge_pos); conf_long: a relaxed
zone pixel whose nearest detection is on a contour >= 16 px. Continuous (secondary): mean relaxation over the zone.
H35 bound hit: the surface's fitted neutral S is the top of its grid, i.e. it sits at the bound set by the region's
darkest 5 x 5 pixel.
"""

import argparse
import hashlib
import json
import multiprocessing
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C
import walkthrough as W

HERE = Path(__file__).resolve().parent
OUT = C.OUT / "glossy_eval"
DOC = HERE / "walkthrough" / "study2"
STRATA = HERE / "glossy_dev" / "strata"
FROZEN = HERE / "glossy_dev" / "frozen"
ARMS = ["SM", "SM + H35", "H29", "H29 + H35", "SM loosen-alpha (k 1)"]
BASE = {"SM + H35": "SM", "H29": "SM", "H29 + H35": "H29", "SM loosen-alpha (k 1)": "SM"}
G097 = "taiwei_cui_097"
DBINS = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 99)]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify_frozen():
    F = json.loads((FROZEN / "frozen.json").read_text())
    bad = [k for k, f in (("json", F["json"]), ("csv", F["csv"])) if sha(HERE / f) != F[f"{k}_sha256"]]
    bad += [n for n, h in F["strata_sha256"].items() if sha(STRATA / n) != h]
    if bad:
        raise SystemExit(f"frozen files changed: {bad}")
    return F


def h35_full(img, isd_raw, raw, material, regions):
    import major_edges as MJ
    import walkthrough_h35 as WH
    cand = material & (C.dist_to(raw) <= 2)
    rr, cc, rec = MJ.me_stats(img, isd_raw, cand)
    P = WH.prep(rec)
    surf, reg = WH.surfaces(P, regions, rr, cc)
    dark = WH.region_dark(img, regions)
    rel, info = WH.release(P, surf, reg, dark, WH.CONFIGS["H35 (all constraints)"])
    m35 = WH.released_material(material, rr, cc, rel)
    surfs = []
    for s_, inf in zip(np.unique(surf), info):
        idx = np.flatnonzero(surf == s_)
        smax = max(float(dark[reg[idx[0]]].min()), 0.0)
        top = smax * (WH.NS - 1) / WH.NS
        surfs.append(dict(n=inf["n"], n_rel=inf["n_rel"], S=inf["S"][0], smax=smax, bound_hit=bool(smax > 0 and inf["S"][0] >= top - 1e-9)))
    return m35, material & ~m35, surfs


def load_image(stem):
    import make_benchmark as MB
    cfg = W.set_config("glossy")
    img = C.load_rgb(cfg["img"][stem])
    isd_raw = cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED)
    raw = np.load(Path(cfg["raw"]) / f"{stem}.npz")["illum"].astype(bool)
    det = np.load(Path(cfg["det"]) / f"{stem}.npz")
    sm, mat = det["illum"].astype(bool), det["material"].astype(bool)
    sp = np.load(W.CACHE / "me" / f"{stem}_supp.npz")
    me = np.load(W.CACHE / "me" / f"{stem}_me.npz")
    pre = sp["fcand"].astype(bool) & (sp["support"].astype(bool) | (me["fine"].astype(np.float32) >= 2 * W.HI))
    lab, n = ndi.label(pre, structure=np.ones((3, 3)))
    ln = np.bincount(lab.ravel(), minlength=n + 1)
    ln[0] = 0
    mat29 = pre & (ln >= 10)[lab]
    gw = np.load(Path(cfg["geom"]) / f"{stem}.npz")["w"].astype(np.float32)
    return cfg, img, isd_raw, raw, sm, mat, mat29, gw, MB.geom_regions(gw)


def _phase1(stem):
    """All arms but loosen-alpha; H35 diagnostics; SM contour features for the alpha calibration."""
    cv2.setNumThreads(1)
    import armb2 as AB
    import importance as IM
    import study1c as S1C
    cfg, img, isd_raw, raw, sm, mat, mat29, gw, regions = load_image(stem)
    H, Wd = img.shape[:2]
    desc = {r["t"]: r for r in json.loads((W.OUT / "desc_glossy.json").read_text())["recs"] if r["image"] == stem}
    pairs = {str(q["t"]): q for q in cfg["pairs"] if str(q["t"]) in desc}
    h29 = raw & ~(C.dist_to(mat29) <= 2)
    masks, rel_px, surfs = {"SM": sm, "H29": h29}, {}, {}
    for bn, base, bmat in (("SM", sm, mat), ("H29", h29, mat29)):
        m35, released, sf = h35_full(img, isd_raw, raw, bmat, regions)
        masks[f"{bn} + H35"] = raw & ~(C.dist_to(m35) <= 2)
        rel_px[bn], surfs[bn] = released, sf
    assert (masks["SM + H35"] | ~sm).all() and (masks["H29 + H35"] | ~h29).all(), "H35 must only add step pixels"
    cells = {nm: AB.cells_of(m, desc, pairs, gw)[0] for nm, m in masks.items()}
    # released material pixels near each pair (zone dilated by 2 px, or a patch) for the misfire check
    import validation as V
    rel_near = {}
    for bn, R in rel_px.items():
        for t, r in desc.items():
            q = pairs[t]
            zr, zc, _, _ = V.band(q, (H, Wd), r["edge_pos"])
            m_ = np.zeros((H, Wd), bool)
            m_[zr, zc] = True
            for e in ("a", "b"):
                h = int(float(q[f"half_{e}"]))
                rr_, cc_ = int(float(q[f"{e}_row"])), int(float(q[f"{e}_col"]))
                m_[max(rr_ - h, 0):rr_ + h + 1, max(cc_ - h, 0):cc_ + h + 1] = True
            m_ = cv2.dilate(m_.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            rel_near.setdefault(bn, {})[t] = int((R & m_).sum())
    # SM contour features (>= 16 px) for the loosen-alpha calibration
    ctx = AB.cont_ctx(img, C.unit(isd_raw.astype(np.float64)), raw, mat, C.log_rgb(img).astype(np.float64), IM.smooth(IM.lum(img), 2.0).astype(np.float64))
    gy, gx = np.gradient(IM.smooth(IM.lum(img), 2.0).astype(np.float64))
    g = np.hypot(gy, gx) + 1e-12
    ny, nx = gy / g, gx / g
    lp = C.log_rgb(img).astype(np.float64)
    rr, cc = np.nonzero(raw)
    side = {}
    for sgn in (1, -1):
        acc = 0
        for d in (2, 3, 4, 5):
            acc = acc + np.stack([ndi.map_coordinates(lp[..., k], [rr + sgn * d * ny[rr, cc], cc + sgn * d * nx[rr, cc]], order=1, mode="nearest") for k in range(3)], 1)
        side[sgn] = acc / 4
    sidev = np.full((H, Wd, 3), np.nan)
    sidev[rr, cc] = side[1] - side[-1]
    ctx.update(sidev=sidev, isd=C.unit(isd_raw.astype(np.float64)), lab_cache={})
    lab, n = ndi.label(sm, structure=np.ones((3, 3)))
    ids = [k for k in np.flatnonzero(np.bincount(lab.ravel()) >= 16) if k > 0]
    ctx["lab_cache"][id(sm)] = lab
    feats, _ = S1C.contour_features(sm, ids, ctx)
    px = {nm: int(m.sum()) for nm, m in masks.items()}
    return stem, cells, rel_near, surfs, {str(k): v for k, v in feats.items()}, px


def _phase2(job):
    cv2.setNumThreads(1)
    import armb2 as AB
    stem, alpha = job
    cfg, img, isd_raw, raw, sm, mat, mat29, gw, regions = load_image(stem)
    desc = {r["t"]: r for r in json.loads((W.OUT / "desc_glossy.json").read_text())["recs"] if r["image"] == stem}
    pairs = {str(q["t"]): q for q in cfg["pairs"] if str(q["t"]) in desc}
    if abs(alpha - 0.06) < 1e-12:
        m_a = sm
    else:
        m_a = raw & ~(C.dist_to(C.ME.detect(img, isd_raw, alpha=alpha)["edges"].astype(bool)) <= 2)
    return stem, AB.cells_of(m_a, desc, pairs, gw)[0], int(m_a.sum())


def cmd_compute(a):
    import study1d as S1D
    F = verify_frozen()
    OUT.mkdir(parents=True, exist_ok=True)
    stems = W.set_config("glossy")["stems"]
    ctxm = multiprocessing.get_context("spawn")
    res = dict(cells={}, rel_near={}, surfs={}, px={}, alpha={}, frozen=F["json_sha256"])
    Z = {}
    with ProcessPoolExecutor(a.workers, mp_context=ctxm) as ex:
        for stem, cells, rn, sf, feats, px in ex.map(_phase1, stems):
            for nm, c in cells.items():
                res["cells"].setdefault(nm, {}).update(c)
            res["rel_near"][stem], res["surfs"][stem], res["px"][stem] = rn, sf, px
            Z[stem] = {"arms": {"SM": {"feats": feats}}}
            print("phase 1", stem, flush=True)
    cal, pooled = S1D.calibrate(Z)
    for s in stems:
        sig = cal[s]["sigma"]
        res["alpha"][s] = dict(sigma_deg=float(np.degrees(sig)), src=cal[s]["src"], n=cal[s]["n"],
                               alpha_img=float(np.clip(np.tan(sig), 0.04, 0.09)), alpha=float(max(np.clip(np.tan(sig), 0.04, 0.09), 0.06)))
    with ProcessPoolExecutor(a.workers, mp_context=ctxm) as ex:
        for stem, c, n in ex.map(_phase2, [(s, res["alpha"][s]["alpha"]) for s in stems]):
            res["cells"].setdefault(ARMS[4], {}).update(c)
            res["px"][stem][ARMS[4]] = n
            print("phase 2", stem, f"alpha {res['alpha'][stem]['alpha']:.4f}", flush=True)
    (OUT / "data.json").write_text(json.dumps(res))


# ---------------------------------------------------------------- report
def cmd_report(a):
    import glossy_strata as GS
    import study1c as S1C
    import study1d as S1D
    import candidates as CA
    F = verify_frozen()
    X = json.loads((OUT / "data.json").read_text())
    if X["frozen"] != F["json_sha256"]:
        raise SystemExit("data.json was computed on another labels file")
    cells = X["cells"]
    D = {r["t"]: r for r in json.loads((W.OUT / "desc_glossy.json").read_text())["recs"]}
    cfg = W.set_config("glossy")
    Q = {str(q["t"]): q for q in cfg["pairs"]}
    stems = cfg["stems"]
    # sky rule
    sky_drop = set()
    for s in stems:
        img = C.load_rgb(cfg["img"][s])
        sky = CA.load_geom(cfg["geom"], s, img.shape[:2])[1]
        for t, q in Q.items():
            if q["image"] != s or sky is None:
                continue
            for e in ("a", "b"):
                h = int(float(q[f"half_{e}"]))
                r_, c_ = int(float(q[f"{e}_row"])), int(float(q[f"{e}_col"]))
                if sky[max(r_ - h, 0):r_ + h + 1, max(c_ - h, 0):c_ + h + 1].any():
                    sky_drop.add(t)
    S = {n: {str(r["t"]) for r in json.loads((STRATA / f"{n}.json").read_text())["pairs"]} for n in ("glass_over_backing", "glass_side", "bare_metal")}
    kept30 = {str(t) for t in json.loads((STRATA / "thinning_kept.json").read_text())["30"]}
    G = lambda t: Q[t].get("glossy") in ("1", 1, True, "True")
    allp = [t for t in Q if t not in sky_drop]
    main = [t for t in allp if not any(t in v for v in S.values())]
    rows = lambda ts: [dict(t=t, image=D[t]["image"], type=D[t]["type"], w4=D[t]["w4"]) for t in ts]
    fm = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]{' ✓' if t[1] > 0 else ''}"

    def wshare(ts, arm, f):
        w = sum(D[t]["w4"] for t in ts)
        return (sum(D[t]["w4"] for t in ts if cells[arm][t][f]) / w, len(ts)) if w else (float("nan"), 0)

    L = ["# Glossy dev subset: evaluation (DEV_EVAL_PLAN.md; development data; descriptive)", "",
         f"Frozen labels `{F['json']}` (SHA-256 {F['json_sha256'][:16]}…, verified). Definitions: `glossy_eval.py` docstring. "
         f"Pairs: {len(Q)}; sky rule drops {len(sky_drop)}; main set (no stratum) {len(main)}; main G set {sum(G(t) for t in main)}. "
         "**Thinned (30 px) is primary; all pairs secondary.** |s(4)|-weighted throughout.", ""]
    L += ["## Loosen-only α (k = 1), per image", "", "| image | calibration contours | σ_ISD (°) | α_img | α used |", "|---|---|---|---|---|"]
    for s in stems:
        x = X["alpha"][s]
        L.append(f"| {s} | {x['n']} ({x['src']}) | {x['sigma_deg']:.2f} | {x['alpha_img']:.4f} | {x['alpha']:.4f} |")
    for tag, sel in (("thinned (30 px), primary", lambda t: t in kept30), ("all pairs, secondary", lambda t: True)):
        M = [t for t in main if sel(t)]
        Gib = [t for t in M if G(t) and D[t]["type"] != "m"]
        Gm = [t for t in M if G(t) and D[t]["type"] == "m"]
        Mib = [t for t in M if not G(t) and D[t]["type"] != "m"]
        B097 = [t for t in Gm if D[t]["image"] == G097]
        L += ["", f"## Absolute measures, main set, {tag}", "",
              f"| arm | G i/b recall (n {len(Gib)}) | matte i/b recall (n {len(Mib)}) | G m conf_long (n {len(Gm)}) | G m conf_long excl. 097 bands (n {len(Gm) - len(B097)}) | 097 bands conf_long (n {len(B097)}) | G i/b mean relaxation | G m mean relaxation (long) |",
              "|---|---|---|---|---|---|---|---|"]
        for arm in ARMS:
            ws = lambda ts, f: f"{wshare(ts, arm, f)[0]:.3f}"
            rel = lambda ts, f: f"{sum(D[t]['w4'] * cells[arm][t][f] for t in ts) / max(sum(D[t]['w4'] for t in ts), 1e-12):.3f}"
            L.append(f"| {arm} | {ws(Gib, 'wrel')} | {ws(Mib, 'wrel')} | {ws(Gm, 'wrel_long')} | {ws([t for t in Gm if t not in B097], 'wrel_long')} | "
                     f"{ws(B097, 'wrel_long')} | {rel(Gib, 'relax')} | {rel(Gm, 'relax_long')} |")
        # D statistics on the main G set and on the whole main set
        for setname, TS in (("main G set (G i/b recall, G m confusion)", [t for t in M if G(t)]), ("whole main set", M)):
            R = rows(TS)
            by = defaultdict(list)
            for r in R:
                by[r["image"]].append(r)
            ks = sorted(by)
            L += ["", f"### D(λ) on the {setname}, {tag}; image bootstrap 2000 / seed 0; LOO range", "",
                  "| arm | vs | Δrecall | Δconf_long | D(0.25) [CI]; LOO | D(0.5) [CI]; LOO | continuous D(0.25) | continuous D(0.5) |", "|---|---|---|---|---|---|---|---|"]
            import precision_char as PC
            for arm, ref in [(k, v) for k, v in BASE.items()] + [("H29 + H35", "SM")]:
                o = S1C.stats(R, cells[arm], cells[ref], ks)
                l25, l5 = S1D.loo(by, ks, cells[arm], cells[ref], 0.25), S1D.loo(by, ks, cells[arm], cells[ref], 0.5)
                co = PC.cstats(by, ks, cells[arm], cells[ref])
                L.append(f"| {arm} | {ref} | {o['dr']:+.4f} | {o['dc']:+.4f} | {fm(o[0.25])}; {l25[0]:+.4f} to {l25[1]:+.4f} | "
                         f"{fm(o[0.5])}; {l5[0]:+.4f} to {l5[1]:+.4f} | {fm(co[0.25])} | {fm(co[0.5])} |")
        # per image
        L += ["", f"### Per image, {tag}: G i/b recall / G m conf_long per arm (n G i/b, n G m)", "",
              "| image | n | " + " | ".join(ARMS) + " |", "|---|---|" + "---|" * len(ARMS)]
        for s in stems:
            gi = [t for t in Gib if D[t]["image"] == s]
            gm = [t for t in Gm if D[t]["image"] == s]
            cell = lambda arm: (f"{wshare(gi, arm, 'wrel')[0]:.2f}" if gi else "–") + " / " + (f"{wshare(gm, arm, 'wrel_long')[0]:.2f}" if gm else "–")
            L.append(f"| {s} | {len(gi)}, {len(gm)} | " + " | ".join(cell(arm) for arm in ARMS) + " |")
        # strata
        L += ["", f"### Strata, {tag}", "", "| stratum | arm | i/b recall (n) | m conf_long (n) | m any-zone relaxed (n) |", "|---|---|---|---|---|"]
        for n in ("glass_over_backing", "glass_side", "bare_metal"):
            ts = [t for t in allp if t in S[n] and sel(t)]
            ib, mm = [t for t in ts if D[t]["type"] != "m"], [t for t in ts if D[t]["type"] == "m"]
            for arm in ARMS:
                f = lambda T, k: f"{wshare(T, arm, k)[0]:.3f} ({len(T)})" if T else "–"
                L.append(f"| {n.replace('_', '-')} | {arm} | {f(ib, 'wrel')} | {f(mm, 'wrel_long')} | {f(mm, 'wrel')} |")
    # H35 diagnostics
    L += ["", "## H35 diagnostics", "", "### Bare-metal misfire check (all bare-metal pairs, sky rule applied)", "",
          "| base | pairs with released material pixels near them (zone or patch, + 2 px) | released pixels near them | m pairs newly relaxed (any zone pixel) | i/b pairs newly relaxed |",
          "|---|---|---|---|---|"]
    BM = [t for t in allp if t in S["bare_metal"]]
    for bn in ("SM", "H29"):
        near = [X["rel_near"][D[t]["image"]][bn][t] for t in BM]
        newm = sum(1 for t in BM if D[t]["type"] == "m" and cells[f"{bn} + H35"][t]["wrel"] and not cells[bn][t]["wrel"])
        newi = sum(1 for t in BM if D[t]["type"] != "m" and cells[f"{bn} + H35"][t]["wrel"] and not cells[bn][t]["wrel"])
        L.append(f"| {bn} | {sum(1 for x in near if x)} of {len(BM)} | {sum(near)} | {newm} of {sum(1 for t in BM if D[t]['type'] == 'm')} | "
                 f"{newi} of {sum(1 for t in BM if D[t]['type'] != 'm')} |")
    L += ["", "### Per-image fitted S: surfaces, releases and bound hits (H35 on each base)", "",
          "| image | SM: surfaces / with releases / bound hit (share) | SM: released px | H29: surfaces / with releases / bound hit (share) | H29: released px |",
          "|---|---|---|---|---|"]
    for s in stems:
        cellz = []
        for bn in ("SM", "H29"):
            sf = X["surfs"][s][bn]
            nb = sum(x["bound_hit"] for x in sf)
            cellz += [f"{len(sf)} / {sum(1 for x in sf if x['n_rel'])} / {nb} ({nb / max(len(sf), 1):.2f})", str(sum(x["n_rel"] for x in sf))]
        L.append(f"| {s} | " + " | ".join(cellz) + " |")
    # per-pair lists with crops (main set, all pairs; marked if thinned out)
    PAGE = C.OUT / "glossy_eval" / "lists"
    (PAGE / "crops").mkdir(parents=True, exist_ok=True)
    html, tone = [], {}
    L += ["", "## Per-pair lists (main set; all pairs, thinned-out ones marked): crops in `outputs/glossy_eval/lists/index.html`", ""]
    for arm, ref in (("SM + H35", "SM"), ("H29 + H35", "H29")):
        for kind, typ, f, txt in (("a1", "ib", "wrel", "G i/b pairs newly relaxed"), ("a2", "m", "wrel_long", "G m pairs newly confused (long)")):
            ts = [t for t in main if G(t) and ((D[t]["type"] != "m") if typ == "ib" else D[t]["type"] == "m") and cells[arm][t][f] and not cells[ref][t][f]]
            L += [f"### ({kind}) {arm} vs {ref}: {txt}: {len(ts)} (|s|-weighted {sum(D[t]['w4'] for t in ts):.2f})", ""]
            if ts:
                L += ["| image | t | type | |s(4)| | |dpar| | pair D | thinned in |", "|---|---|---|---|---|---|---|"]
            html.append(f"<h2>({kind}) {arm} vs {ref}: {txt} ({len(ts)})</h2><div class='g'>")
            for t in sorted(ts, key=lambda t: (D[t]["image"], t)):
                r, q = D[t], Q[t]
                L.append(f"| {r['image']} | {t} | {r['type']} | {r['w4']:.2f} | {abs(r['dpar']):.2f} | {r['D_pair']:.1f} | {'yes' if t in kept30 else 'no'} |")
                if r["image"] not in tone:
                    tone[r["image"]] = cv2.cvtColor(C.tone(C.load_rgb(cfg["img"][r["image"]])), cv2.COLOR_RGB2BGR)
                qq = dict(a_row=int(float(q["a_row"])), a_col=int(float(q["a_col"])), b_row=int(float(q["b_row"])), b_col=int(float(q["b_col"])),
                          half=int(float(q["half_a"])), half_a=int(float(q["half_a"])), half_b=int(float(q["half_b"])))
                GS.crops(tone[r["image"]], qq, PAGE / "crops" / f"{t}_ctx.jpg", PAGE / "crops" / f"{t}_close.jpg")
                html.append(f"<div class='it'><img src='crops/{t}_ctx.jpg' width='160'><img src='crops/{t}_close.jpg' width='160'><div>{r['image']} {r['type']} t={t}"
                            f"<br>|s| {r['w4']:.2f}, |dpar| {abs(r['dpar']):.2f}, D {r['D_pair']:.1f}</div></div>")
            html.append("</div>")
            L.append("")
    (PAGE / "index.html").write_text("<!doctype html><meta charset='utf-8'><title>Glossy H35 lists</title><style>body{background:#141414;color:#e6e6e6;"
                                     "font:13px system-ui;margin:16px}h2{color:#ffcc00;font-size:15px}.g{display:flex;flex-wrap:wrap;gap:10px}.it{background:#1f1f1f;padding:4px;"
                                     "border:1px solid #333}.it img{margin-right:2px;image-rendering:pixelated}</style><h1>Glossy dev: H35 per-pair lists</h1>"
                                     "<p>Tonemapped image with the pair drawn (A green, B magenta); no detector output.</p>" + "".join(html), encoding="utf-8")
    # baseline G i/b misses: walkthrough recall taxonomy
    L += ["## Baseline (step − material) G i/b misses, walkthrough recall taxonomy (main set)", ""]
    for tag, sel in (("thinned (30 px)", lambda t: t in kept30), ("all pairs", lambda t: True)):
        Gib = [t for t in main if sel(t) and G(t) and D[t]["type"] != "m"]
        miss = [t for t in Gib if D[t].get("failure") == "recall"]
        wtot, wm = sum(D[t]["w4"] for t in Gib), sum(D[t]["w4"] for t in miss)
        c = Counter(D[t].get("class") or "–" for t in miss)
        fl = Counter(f for t in miss for f in (D[t].get("flags") or []))
        L += [f"**{tag}:** {len(miss)} of {len(Gib)} G i/b pairs missed by step − material (centre rule, as the walkthrough), "
              f"|s|-weighted {wm / max(wtot, 1e-12):.3f} of G i/b weight.", "",
              "| primary class | misses | |s|-weighted share of the misses | share of all G i/b weight |", "|---|---|---|---|"]
        for k, n in c.most_common():
            w = sum(D[t]["w4"] for t in miss if (D[t].get("class") or "–") == k)
            L.append(f"| {k} | {n} | {w / max(wm, 1e-12):.3f} | {w / max(wtot, 1e-12):.3f} |")
        L += ["", "Flags (any, counts): " + ", ".join(f"{k} {n}" for k, n in fl.most_common()) + ".", ""]
    L += ["## Step-mask pixels per arm (all images)", "", "| arm | pixels |", "|---|---|"]
    for arm in ARMS:
        L.append(f"| {arm} | {sum(X['px'][s].get(arm, 0) for s in stems)} |")
    rd = DOC / "dev_eval.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "dev_eval.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["compute", "report"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    {"compute": cmd_compute, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
