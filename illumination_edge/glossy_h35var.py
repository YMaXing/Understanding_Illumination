#!/usr/bin/env python3
"""Glossy dev subset: H35 bound variants (owner, 2026-11-15; declared in DECISIONS.md before running; development data;
descriptive; no freeze, no tuning).

    illumination_edge/run.sh glossy_h35var.py compute [--workers 6]   # glossy dev + synthetic -> outputs/glossy_h35var/
    illumination_edge/run.sh glossy_h35var.py report                  # -> walkthrough/study2/h35_variants.md

Every variant keeps H35's surfaces (walkthrough_h35.surfaces), surface-shared S (argmin of mean(min(D, 8)) over a
grid), the direction test (cos >= 0.5) and the release threshold D < 2; only the bound on S changes:
  H35-SB surface bound (candidate)        neutral S <= 5th percentile over the surface's candidate pixels of
                                      0.95 min(A, B) (smallest channel)
  H35-RP region 2nd-percentile (candidate) neutral S <= min over channels of the geom region's 2nd percentile of valid
                                      5 x 5 means (H35: the minimum)
  H35-CS coloured S, surface bound      3-vector S (8 levels per channel), channel c <= 5th percentile over the surface of
     (descriptive only)               0.95 min(A, B)_c
Bases: step - material (frozen material edges) and H29. Synthetic (frozen material edges, as walkthrough_h35's
synthetic check): glossy shadow recall, lightness-only and glossy lightness-only illumination rates.
"""

import argparse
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
OUT = C.OUT / "glossy_h35var"
DOC = HERE / "walkthrough" / "study2"
VARS = ["H35-SB surface bound", "H35-RP region p2 bound", "H35-CS coloured S (descriptive)"]
CAND = VARS[:2]
P_SURF, P_REG = 5.0, 2.0
CEIL = {"SM": (0.796, 0.938), "H29": (0.789, 0.938)}        # thinned main G i/b recall: base, unconstrained (h35_audit.md)


def region_dark_p(img, regions, pct):
    I = img.astype(np.float32)
    valid = np.all((I > 0) & (I < 65000), -1).astype(np.float32)
    v5 = cv2.blur(valid, (5, 5)) >= 0.999
    n = int(regions.max()) + 1
    out = np.zeros((n, 3))
    b = [cv2.blur(I[..., c], (5, 5)) for c in range(3)]
    for g in range(n):
        m = (regions == g) & v5
        if m.any():
            out[g] = [np.percentile(b[c][m], pct) for c in range(3)]
    return out


def release_var(P, surf, reg, dark_p2, var):
    import walkthrough_h35 as WH
    n = len(surf)
    rel = np.zeros(n, bool)
    for s_ in np.unique(surf):
        idx = np.flatnonzero(surf == s_)
        if var.startswith("H35-CS"):
            smax = np.array([np.percentile(P["pmax"][idx, c], P_SURF) for c in range(3)])
            grid = [np.maximum(smax[c], 0) * np.arange(WH.NNN) / WH.NNN for c in range(3)]
            combos = np.stack(np.meshgrid(*grid, indexing="ij"), -1).reshape(-1, 3)
            best, bk, bD = np.inf, 0, None
            for j in range(0, len(combos), 64):
                Sv = np.broadcast_to(combos[j:j + 64][None], (len(idx), len(combos[j:j + 64]), 3))
                D = WH.D_of(P, idx, Sv)
                cost = np.minimum(D, WH.CLIP).mean(0)
                kk = int(np.argmin(cost))
                if cost[kk] < best:
                    best, bk, bD = cost[kk], j + kk, D[:, kk]
            Svec, Dk = combos[bk], bD
        else:
            smax = np.percentile(P["pmax"][idx].min(1), P_SURF) if var.startswith("H35-SB") else dark_p2[reg[idx[0]]].min()
            Sk = np.maximum(smax, 0) * np.arange(WH.NS) / WH.NS
            Sv = np.broadcast_to(np.repeat(Sk[:, None], 3, 1)[None], (len(idx), WH.NS, 3))
            D = WH.D_of(P, idx, Sv)
            k = int(np.argmin(np.minimum(D, WH.CLIP).mean(0)))
            Svec, Dk = np.full(3, Sk[k]), D[:, k]
        ok = (Svec.max() > 0) & (Dk < WH.TAU)
        if Svec.max() > 0:
            ok &= WH._cos_rows(P, idx, np.broadcast_to(Svec, (len(idx), 3))) >= WH.COS
        rel[idx] = ok
    return rel


def masks_for(img, isd_raw, raw, material, regions):
    import major_edges as MJ
    import walkthrough_h35 as WH
    cand = material & (C.dist_to(raw) <= 2)
    rr, cc, rec = MJ.me_stats(img, isd_raw, cand)
    P = WH.prep(rec)
    surf, reg = WH.surfaces(P, regions, rr, cc)
    dp2 = region_dark_p(img, regions, P_REG)
    out = {}
    for v in VARS:
        m2 = WH.released_material(material, rr, cc, release_var(P, surf, reg, dp2, v))
        out[v] = (raw & ~(C.dist_to(m2) <= 2), material & ~m2)
    return out


def _image(stem):
    cv2.setNumThreads(1)
    import armb2 as AB
    import glossy_eval as GE
    import validation as V
    cfg, img, isd_raw, raw, sm, mat, mat29, gw, regions = GE.load_image(stem)
    H, Wd = img.shape[:2]
    desc = {r["t"]: r for r in json.loads((W.OUT / "desc_glossy.json").read_text())["recs"] if r["image"] == stem}
    pairs = {str(q["t"]): q for q in cfg["pairs"] if str(q["t"]) in desc}
    near_m = {}
    for t, r in desc.items():
        q = pairs[t]
        zr, zc, _, _ = V.band(q, (H, Wd), r["edge_pos"])
        m_ = np.zeros((H, Wd), bool)
        m_[zr, zc] = True
        for e in ("a", "b"):
            h = int(float(q[f"half_{e}"]))
            r_, c_ = int(float(q[f"{e}_row"])), int(float(q[f"{e}_col"]))
            m_[max(r_ - h, 0):r_ + h + 1, max(c_ - h, 0):c_ + h + 1] = True
        near_m[t] = cv2.dilate(m_.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    cells, rel_near, px = {}, {}, {}
    for bn, bmat in (("SM", mat), ("H29", mat29)):
        for v, (mk, released) in masks_for(img, isd_raw, raw, bmat, regions).items():
            nm = f"{bn} + {v}"
            cells[nm] = AB.cells_of(mk, desc, pairs, gw)[0]
            rel_near[nm] = {t: int((released & m_).sum()) for t, m_ in near_m.items()}
            px[nm] = int(released.sum())
    return stem, cells, rel_near, px


def _syn(job):
    cv2.setNumThreads(1)
    import major_edges as MJ
    import make_benchmark as MB
    setname, name, p, isd_p, st_p, mt_p, ex = job
    img = C.load_rgb(p)
    H, Wd = img.shape[:2]
    isd = cv2.imread(str(isd_p), cv2.IMREAD_UNCHANGED)
    step, _ = MJ.step_load(st_p)
    mat = np.load(mt_p)["edges"].astype(bool)
    d = MJ.load_cache("lightness" if setname == "glossy_lightonly" else setname, ex["src_id"] if setname == "glossy_lightonly" else name)
    w, _ = C.load_geom(ex["stem"], (H, Wd))
    ms = masks_for(img, isd, step, mat, MB.geom_regions(w))
    r, c = d["gt_r"].astype(int), d["gt_c"].astype(int)
    wt = np.abs(d["gt_s4"].astype(np.float64))
    tol = float(d["gt_t"]) if setname == "glossy" else d["gt_tp"].astype(np.float64)
    res = {}
    for k, ill in [("frozen material", step & ~(C.dist_to(mat) <= 2))] + [(v, m[0]) for v, m in ms.items()]:
        hit = C.dist_to(ill)[r, c] <= tol
        res[k] = ((wt * hit).sum(), wt.sum(), int(hit.sum()), len(hit))
    return setname, name, res


def cmd_compute(a):
    import glossy_eval as GE
    import walkthrough_h35 as WH
    GE.verify_frozen()
    OUT.mkdir(parents=True, exist_ok=True)
    ctx = multiprocessing.get_context("spawn")
    res = dict(cells={}, rel_near={}, px={}, syn=[])
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        for stem, cells, rn, px in ex.map(_image, W.set_config("glossy")["stems"]):
            for nm, c in cells.items():
                res["cells"].setdefault(nm, {}).update(c)
            res["rel_near"][stem], res["px"][stem] = rn, px
            print("glossy", stem, flush=True)
        items = WH.syn_items()
        print("synthetic items:", len(items), flush=True)
        for k, (setname, name, r) in enumerate(ex.map(_syn, items, chunksize=4)):
            res["syn"].append([setname, name, r])
            if k % 50 == 0:
                print("synthetic", k, flush=True)
    (OUT / "data.json").write_text(json.dumps(res, default=float))


def cmd_report(a):
    import glossy_eval as GE
    import glossy_strata as GS
    import precision_char as PC
    import study1c as S1C
    F = GE.verify_frozen()
    X = json.loads((OUT / "data.json").read_text())
    Eb = json.loads((GE.OUT / "data.json").read_text())["cells"]
    Au = json.loads((C.OUT / "glossy_h35audit" / "data.json").read_text())["cells"]
    cells = dict(Eb, **Au, **X["cells"])
    D = {r["t"]: r for r in json.loads((W.OUT / "desc_glossy.json").read_text())["recs"]}
    cfg = W.set_config("glossy")
    Q = {str(q["t"]): q for q in cfg["pairs"]}
    S = {n: {str(r["t"]) for r in json.loads((GE.STRATA / f"{n}.json").read_text())["pairs"]} for n in ("glass_over_backing", "glass_side", "bare_metal")}
    kept30 = {str(t) for t in json.loads((GE.STRATA / "thinning_kept.json").read_text())["30"]}
    G = lambda t: Q[t].get("glossy") in ("1", 1, True, "True")
    main = [t for t in Q if not any(t in v for v in S.values())]
    fm = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]{' ✓' if t[1] > 0 else ''}"
    ws = lambda ts, arm, f: sum(D[t]["w4"] for t in ts if cells[arm][t][f]) / max(sum(D[t]["w4"] for t in ts), 1e-12)
    arms_all = ["SM", "SM + unconstrained"] + [f"SM + {v}" for v in VARS] + ["H29", "H29 + unconstrained"] + [f"H29 + {v}" for v in VARS]
    L = ["# Glossy dev subset: H35 bound variants (declared 2026-11-15 before running; development data; descriptive)", "",
         f"Frozen labels verified (SHA-256 {F['json_sha256'][:16]}…). Definitions: `glossy_h35var.py` docstring; selection rule in "
         "DECISIONS.md (2026-11-15). H35-CS is descriptive only. Thinned (30 px) primary, all pairs secondary; |s(4)|-weighted.", ""]
    sel_inputs = {}

    def dstats(TS, arm, ref):
        R = [dict(t=t, image=D[t]["image"], type=D[t]["type"], w4=D[t]["w4"]) for t in TS]
        by = defaultdict(list)
        for r in R:
            by[r["image"]].append(r)
        ks = sorted(by)
        o = S1C.stats(R, cells[arm], cells[ref], ks)
        loo = {lam: [S1C.stats([r for k in ks if k != x for r in by[k]], cells[arm], cells[ref], [k for k in ks if k != x], reps=1)[lam][0] for x in ks] for lam in (0.25, 0.5)}
        no30 = [k for k in ks if k != "baskar_akilan_030"]
        w30 = S1C.stats([r for k in no30 for r in by[k]], cells[arm], cells[ref], no30, reps=1)
        return o, loo, w30
    for tag, sel in (("thinned (30 px), primary", lambda t: t in kept30), ("all pairs, secondary", lambda t: True)):
        M = [t for t in main if sel(t)]
        Gib = [t for t in M if G(t) and D[t]["type"] != "m"]
        Gm = [t for t in M if G(t) and D[t]["type"] == "m"]
        B097 = [t for t in Gm if D[t]["image"] == GE.G097]
        Mm = [t for t in M if D[t]["type"] == "m"]
        L += [f"## Absolute measures, main set, {tag}", "",
              f"| arm | glossy shadow recall (n {len(Gib)}) | main G m conf_long (n {len(Gm)}) | 097 bands conf_long (n {len(B097)}) | whole-main-set m conf_long (n {len(Mm)}) | released material px |",
              "|---|---|---|---|---|---|"]
        for arm in arms_all:
            px = sum(v.get(arm, 0) for v in X["px"].values()) if arm in X["cells"] else "–"
            L.append(f"| {arm} | {ws(Gib, arm, 'wrel'):.3f} | {ws(Gm, arm, 'wrel_long'):.3f} | {ws(B097, arm, 'wrel_long'):.3f} | {ws(Mm, arm, 'wrel_long'):.3f} | {px} |")
        for setname, TS in (("main glossy set", [t for t in M if G(t)]), ("whole main set", M)):
            L += ["", f"### D(λ) on the {setname}, {tag}: each variant vs its base", "",
                  "| arm | Δrecall | Δconf_long | D(0.25) [CI] | LOO range (median) | without 030 | D(0.5) [CI] | LOO range | without 030 | continuous D(0.25) |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
            for bn in ("SM", "H29"):
                for v in ["unconstrained"] + VARS:
                    arm = f"{bn} + {v}"
                    o, loo, w30 = dstats(TS, arm, bn)
                    R = [dict(t=t, image=D[t]["image"], type=D[t]["type"], w4=D[t]["w4"]) for t in TS]
                    by = defaultdict(list)
                    for r in R:
                        by[r["image"]].append(r)
                    co = PC.cstats(by, sorted(by), cells[arm], cells[bn])
                    L.append(f"| {arm} | {o['dr']:+.4f} | {o['dc']:+.4f} | {fm(o[0.25])} | {min(loo[0.25]):+.4f} to {max(loo[0.25]):+.4f} ({np.median(loo[0.25]):+.4f}) | "
                             f"{w30[0.25][0]:+.4f} | {fm(o[0.5])} | {min(loo[0.5]):+.4f} to {max(loo[0.5]):+.4f} | {w30[0.5][0]:+.4f} | {fm(co[0.25])} |")
                    if tag.startswith("thinned") and setname == "whole main set" and v in CAND:
                        sel_inputs[(bn, v)] = dict(med_loo=float(np.median(loo[0.25])), dconf=o["dc"],
                                                   gain=ws(Gib, arm, "wrel") - ws(Gib, bn, "wrel"))
        # per image
        L += ["", f"### Per image, {tag}: glossy shadow recall / main G m conf_long", "",
              "| image | n G i/b, n G m | " + " | ".join(arms_all) + " |", "|---|---|" + "---|" * len(arms_all)]
        for s in cfg["stems"]:
            gi, gm = [t for t in Gib if D[t]["image"] == s], [t for t in Gm if D[t]["image"] == s]
            cell = lambda arm: (f"{ws(gi, arm, 'wrel'):.2f}" if gi else "–") + "/" + (f"{ws(gm, arm, 'wrel_long'):.2f}" if gm else "–")
            L.append(f"| {s} | {len(gi)}, {len(gm)} | " + " | ".join(cell(arm) for arm in arms_all) + " |")
        L.append("")
    # selection
    L += ["## Pre-declared selection (thinned; per base; DECISIONS.md 2026-11-15)", "",
          "| base | candidate | median-LOO whole-main-set D(0.25) | glossy-recall gain / ceiling gain (≥ 0.50) | Δ whole-main-set conf_long (≤ +0.01) | eligible |",
          "|---|---|---|---|---|---|"]
    verdict = {}
    for bn in ("SM", "H29"):
        cg = CEIL[bn][1] - CEIL[bn][0]
        el = []
        for v in CAND:
            x = sel_inputs[(bn, v)]
            ok = x["gain"] / cg >= 0.5 and x["dconf"] <= 0.01
            el.append((x["med_loo"], v, ok))
            L.append(f"| {bn} | {v} | {x['med_loo']:+.4f} | {x['gain']:+.4f} / {cg:+.4f} = {x['gain'] / cg:.2f} | {x['dconf']:+.4f} | {'yes' if ok else 'no'} |")
        best = max(el)
        verdict[bn] = best[1] if best[2] else "none"
    L += ["", "**Selection:** " + "; ".join(f"{bn} base: **{verdict[bn]}**" for bn in ("SM", "H29")) +
          " (the rule picks the higher median-LOO candidate and selects it only if that candidate meets both conditions).", ""]
    # bare-metal misfire
    BM = [t for t in Q if t in S["bare_metal"]]
    L += ["## Bare-metal misfire check (all bare-metal pairs)", "", "| arm | pairs with released pixels near them | released px near them | m newly relaxed | i/b newly relaxed |",
          "|---|---|---|---|---|"]
    for bn in ("SM", "H29"):
        for v in VARS:
            arm = f"{bn} + {v}"
            near = [X["rel_near"][D[t]["image"]][arm][t] for t in BM]
            L.append(f"| {arm} | {sum(1 for x in near if x)} of {len(BM)} | {sum(near)} | "
                     f"{sum(1 for t in BM if D[t]['type'] == 'm' and cells[arm][t]['wrel'] and not cells[bn][t]['wrel'])} | "
                     f"{sum(1 for t in BM if D[t]['type'] != 'm' and cells[arm][t]['wrel'] and not cells[bn][t]['wrel'])} |")
    # synthetic
    sets = [("glossy", "glossy: shadow recall (want ↑)"), ("lightness", "lightness-only: illumination rate (want ~0)"),
            ("glossy_lightonly", "glossy lightness-only: illumination rate (want ~0)")]
    L += ["", "## Synthetic (frozen material edges; |s(4)|-weighted, unweighted in brackets)", "",
          "| variant | " + " | ".join(f"{t} (n {sum(1 for s in X['syn'] if s[0] == k)})" for k, t in sets) + " |", "|---|" + "---|" * len(sets)]
    for v in ["frozen material"] + VARS:
        cl = []
        for k, _ in sets:
            R = [s[2][v] for s in X["syn"] if s[0] == k]
            a = np.sum(R, 0) if R else None
            cl.append(f"{a[0] / max(a[1], 1e-12):.3f} ({a[2] / max(a[3], 1):.3f})" if R else "–")
        L.append(f"| {v} | " + " | ".join(cl) + " |")
    h = DOC / "step3" / "H35.md"
    L += ["", "For reference, H35 (all constraints) and unconstrained on the same synthetic sets: `walkthrough/step3/H35.md`."]
    # per-pair lists with crops (main set; all pairs; thinned-out marked)
    PAGE = OUT / "lists"
    (PAGE / "crops").mkdir(parents=True, exist_ok=True)
    html, tone = [], {}
    L += ["", "## Per-pair lists (main set, all pairs; crops: `outputs/glossy_h35var/lists/index.html`)", ""]
    for bn in ("SM", "H29"):
        for v in VARS:
            arm = f"{bn} + {v}"
            for kind, f, filt, txt in (("newly relaxed G i/b", "wrel", lambda t: G(t) and D[t]["type"] != "m", "G i/b"),
                                       ("newly confused m (long)", "wrel_long", lambda t: D[t]["type"] == "m", "m")):
                ts = sorted([t for t in main if filt(t) and cells[arm][t][f] and not cells[bn][t][f]], key=lambda t: (D[t]["image"], t))
                L.append(f"- **{arm}, {kind}:** {len(ts)} (|s|-weighted {sum(D[t]['w4'] for t in ts):.2f}): " +
                         (", ".join(f"{D[t]['image'].split('_')[-1]}/{t}{'' if t in kept30 else '*'}{'G' if G(t) else ''}" for t in ts) or "none"))
                html.append(f"<h2>{arm}: {kind} ({len(ts)})</h2><div class='g'>")
                for t in ts:
                    r, q = D[t], Q[t]
                    if r["image"] not in tone:
                        tone[r["image"]] = cv2.cvtColor(C.tone(C.load_rgb(cfg["img"][r["image"]])), cv2.COLOR_RGB2BGR)
                    qq = dict(a_row=int(float(q["a_row"])), a_col=int(float(q["a_col"])), b_row=int(float(q["b_row"])), b_col=int(float(q["b_col"])),
                              half=int(float(q["half_a"])), half_a=int(float(q["half_a"])), half_b=int(float(q["half_b"])))
                    cx, cl_ = PAGE / "crops" / f"{t}_ctx.jpg", PAGE / "crops" / f"{t}_close.jpg"
                    if not cx.exists():
                        GS.crops(tone[r["image"]], qq, cx, cl_)
                    html.append(f"<div class='it'><img src='crops/{t}_ctx.jpg' width='160'><img src='crops/{t}_close.jpg' width='160'><div>{r['image']} "
                                f"{r['type']}{' G' if G(t) else ''} t={t}{'' if t in kept30 else ' (thinned out)'}<br>|s| {r['w4']:.2f}, |dpar| {abs(r['dpar']):.2f}, D {r['D_pair']:.1f}</div></div>")
                html.append("</div>")
    L.append("")
    L.append("(* = thinned out at 30 px; G = glossy-tagged.)")
    (PAGE / "index.html").write_text("<!doctype html><meta charset='utf-8'><title>Glossy H35 variants</title><style>body{background:#141414;color:#e6e6e6;"
                                     "font:13px system-ui;margin:16px}h2{color:#ffcc00;font-size:15px}.g{display:flex;flex-wrap:wrap;gap:10px}.it{background:#1f1f1f;"
                                     "padding:4px;border:1px solid #333}.it img{margin-right:2px;image-rendering:pixelated}</style><h1>Glossy dev: H35 bound variants, "
                                     "per-pair lists</h1><p>Tonemapped image with the pair drawn (A green, B magenta); no detector output.</p>" + "".join(html), encoding="utf-8")
    rd = DOC / "h35_variants.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "h35_variants.md").write_text("\n".join(L) + "\n")
    json.dump(dict(selection=verdict, inputs={f"{k[0]}|{k[1]}": v for k, v in sel_inputs.items()}), open(OUT / "selection.json", "w"), indent=1)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["compute", "report"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    {"compute": cmd_compute, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
