#!/usr/bin/env python3
"""Glossy dev subset (development data): strata from the final labels, a confirmation page, and the proposed
spacing-thinning rule. Nothing here scores anything; no detector output is shown.

    illumination_edge/run.sh glossy_strata.py build [JSON]   # strata -> glossy_dev/strata/*.json (proposed) + confirmation page
    illumination_edge/run.sh glossy_strata.py thin  [JSON]   # thinning counts (30 px; 20 / 40 sensitivity) -> glossy_dev/strata/thinning.md

JSON defaults to the latest glossy_dev/annotation/pairs_*.json.

Strata (owner, 2026-11-14 / 15; members are PROPOSED until the owner confirms; "candidates" are pairs I found by eye
on the tonemapped images that may belong but are not on the owner's lists):
  glass-over-backing  baskar_akilan_005, the 8 pairs in DECISIONS.md (reported separately)
  glass-side          pairs with a patch on clear glass (visaria_keval_025): kept in general precision data, excluded
                      from H35's glossy risk analysis even if tagged G, reported separately
  bare-metal          acharya_mrudula_113 steel bin pairs (+ any metal / chrome pairs the owner keeps on 113 and
                      visaria_keval_036): excluded from all glossy analyses, H35 misfire check only

Thinning (proposed, owner to approve the distance): within each (image, type), pairs in annotation order (t
ascending); keep a pair if its A-B midpoint is >= D px from every kept pair's midpoint; D = 30 px proposed.
Deterministic; applied to all pairs before strata are split out.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

import common as C

HERE = Path(__file__).resolve().parent
ANN = HERE / "glossy_dev" / "annotation"
STRATA = HERE / "glossy_dev" / "strata"
PAGE = C.OUT / "glossy_dev_annot" / "strata_confirm"
GLOSSY = C.CODEBASE / "image_data" / "glossy"
D_PROPOSED = 30.0


def latest():
    return sorted(ANN.glob("pairs_*.json"))[-1]


def load(path):
    d = json.loads(Path(path).read_text())
    by_img = defaultdict(list)
    for q in d["pairs"]:
        by_img[q["image"]].append(q)
    pos = {q["t"]: n for img, L in by_img.items() for n, q in enumerate(L, 1)}
    return d, by_img, pos, {q["t"]: q for q in d["pairs"]}


def at(by_img, img, ns):
    return [by_img[img][n - 1]["t"] for n in ns]


def define(by_img):
    """Owner's strata decisions (2026-11-15), pair numbers as on the strata_confirm page (1-based positions among the
    image's pairs in the saved order), resolved to t on the labels file. No pairs are deleted."""
    V25, A113, V36, B05 = "visaria_keval_025", "acharya_mrudula_113", "visaria_keval_036", "baskar_akilan_005"
    gob = [1794551037027, 1794551044257, 1794551048695, 1794551052502, 1794712715890, 1794712719156, 1794712722282, 1794712724364]
    bin_ = [1794678060442, 1794678067487, 1794678073179, 1794678088183, 1794678099508, 1794678110694, 1794678124158, 1794678132912,
            1794678136435, 1794678139992, 1794678143473, 1794678150436, 1794678166692, 1794678635974, 1794678640731, 1794679562199,
            1794679566558, 1794679568217, 1794679569721, 1794679578798]
    ex_bin = {1794678635974, 1794678640731}
    facade = at(by_img, V25, [107] + list(range(115, 123)) + [n for n in range(125, 160) if n != 157])
    ex_fac = {1794680914984, 1794681033528, 1794681035845, 1794681038532, 1794681048356, 1794681049525}
    g5464 = at(by_img, V25, range(54, 65))
    ex_54 = {1794680689642, 1794680691231, 1794680692226, 1794680712949, 1794680711716, 1794680709869, 1794680707554, 1794680729781, 1794680726384}
    for name, ex, grp in (("facade", ex_fac, facade), ("54-64", ex_54, g5464), ("bin", ex_bin, bin_)):
        assert ex <= set(grp), f"{name}: an exception t is not in its group"
    return {
        "glass_over_backing": [("all 8 (baskar_akilan_005)", B05, gob, True)],
        "glass_side": [
            ("visaria_keval_025 facade windows (107, 115-122, 125-159 except 157), minus 6 without a glass patch", V25, [t for t in facade if t not in ex_fac], True),
            ("visaria_keval_025 54-64, minus 9 without a glass patch", V25, [t for t in g5464 if t not in ex_54], True),
            ("visaria_keval_025 50-53", V25, at(by_img, V25, range(50, 54)), True),
            ("visaria_keval_025 other facade pairs kept (owner's t list)", V25, [1794680978413, 1794681047034, 1794681052097], True),
            ("acharya_mrudula_113 headlight, clear lens over a chrome reflector (m162-m165, b137)", A113, at(by_img, A113, [162, 163, 164, 165, 137]), True)],
        "bare_metal": [
            ("acharya_mrudula_113 steel bin lid, liner and rim, minus 2", A113, [t for t in bin_ if t not in ex_bin], True),
            ("acharya_mrudula_113 alloy wheel rims (m139-m144)", A113, at(by_img, A113, range(139, 145)), True),
            ("visaria_keval_036 brushed-stainless pillar (m62, m63, m79, m80)", V36, at(by_img, V36, [62, 63, 79, 80]), True),
            ("visaria_keval_036 in-ground light metal ring (m64, m65, m18)", V36, at(by_img, V36, [64, 65, 18]), True)],
    }


DEFS = {"glass_over_backing": "Glass with an opaque backing (fabric / paper behind it) where the cast shadow is clearly visible: a glossy non-metal "
                              "surface (backing = body reflection, glass front surface = additive term, as H35's model). Patches off reflection streaks, tagged G.",
        "glass_side": "Pairs with a patch on clear glass (m pairs: one patch on clear glass, clear material edge, glass patch wholly on one pane without "
                      "sharp reflections or glare), incl. a clear headlight lens over a chrome reflector.",
        "bare_metal": "At least one patch on a metallic-looking finish (bare, polished, chrome, or metallic-finish alloy); opaque paint on metal stays in the main set."}


USE = {"glass_over_backing": "reported separately in any glossy analysis",
       "glass_side": "kept in general precision data; excluded from H35's glossy risk analysis even if tagged G; reported separately",
       "bare_metal": "excluded from all glossy analyses; H35 misfire check only"}


def crops(img, q, out_ctx, out_close):
    a, b = np.array([q["a_row"], q["a_col"]], float), np.array([q["b_row"], q["b_col"]], float)
    ha, hb = q.get("half_a") or q["half"], q.get("half_b") or q["half"]
    H, W = img.shape[:2]
    mid = (a + b) / 2
    for out, S, sc in ((out_ctx, 160, 1), (out_close, 60, 4)):
        r0 = int(np.clip(round(mid[0]) - S // 2, 0, max(H - S, 0)))
        c0 = int(np.clip(round(mid[1]) - S // 2, 0, max(W - S, 0)))
        cr = img[r0:r0 + S, c0:c0 + S].copy()
        cr = cv2.resize(cr, (cr.shape[1] * sc, cr.shape[0] * sc), interpolation=cv2.INTER_NEAREST)
        P = lambda v: (int(round((v[1] - c0 + .5) * sc - .5)), int(round((v[0] - r0 + .5) * sc - .5)))
        cv2.line(cr, P(a), P(b), (255, 255, 255), 1, cv2.LINE_AA)
        for v, h, col, t in ((a, ha, (80, 220, 80), "A"), (b, hb, (220, 80, 220), "B")):
            x, y = P(v)
            cv2.rectangle(cr, (x - h * sc, y - h * sc), (x + h * sc, y + h * sc), col, 2 if sc > 1 else 1)
            fs = 0.5 if sc == 1 else 0.8
            cv2.putText(cr, t, (x + h * sc + 3, y - h * sc + 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(cr, t, (x + h * sc + 3, y - h * sc + 4), cv2.FONT_HERSHEY_SIMPLEX, fs, col, 2, cv2.LINE_AA)
        cv2.imwrite(str(out), cr, [cv2.IMWRITE_JPEG_QUALITY, 92])


def cmd_build(a):
    src = Path(a.json).resolve() if a.json else latest()
    d, by_img, pos, P = load(src)
    STRATA.mkdir(parents=True, exist_ok=True)
    (PAGE / "crops").mkdir(parents=True, exist_ok=True)
    defs = define(by_img)
    tone = {}
    html = []
    for name, groups in defs.items():
        old = STRATA / f"{name}.json"
        prev = json.loads(old.read_text()) if old.exists() else {}
        rows, cands = [], []
        html.append(f"<h2>{name.replace('_', '-')} <small>({USE[name]})</small></h2>")
        for grp, img, ts, member in groups:
            html.append(f"<h3>{'MEMBERS' if member else 'CANDIDATES (not included)'}: {grp}</h3><div class='g'>")
            for t in ts:
                q = P.get(t)
                if q is None:
                    html.append(f"<div class='it miss'>t={t}: not in the final file</div>")
                    continue
                if img not in tone:
                    tone[img] = cv2.cvtColor(C.tone(C.load_rgb(GLOSSY / f"{img}.tif")), cv2.COLOR_RGB2BGR)
                cx, cl = PAGE / "crops" / f"{t}_ctx.jpg", PAGE / "crops" / f"{t}_close.jpg"
                crops(tone[img], q, cx, cl)
                rec = dict(image=img, t=t, type=q["type"], position_in_image=pos[t], glossy_tag=bool(q.get("glossy")), group=grp)
                (rows if member else cands).append(rec)
                html.append(f"<div class='it'><img src='crops/{t}_ctx.jpg' width='160'><img src='crops/{t}_close.jpg' width='160'>"
                            f"<div>{img} #{pos[t]} {q['type']}{' G' if q.get('glossy') else ''}<br>t={t}</div></div>")
            html.append("</div>")
        out = dict(stratum=name.replace("_", "-"), status="owner decisions 2026-11-15; final confirmation pending before the freeze",
                   defined="2026-11-14 / 2026-11-15 (owner)", definition=DEFS[name], use=USE[name],
                   source_file=str(src.relative_to(HERE)), position_note="position_in_image = 1-based index among the image's pairs in the "
                   "saved order (all types); t is the stable id", pairs=rows, candidates_not_included=cands)
        old.write_text(json.dumps(out, indent=1) + "\n")
        print(f"{name}: {len(rows)} members, {len(cands)} candidates -> {old}")
    page = ("<!doctype html><meta charset='utf-8'><title>Glossy strata check</title><style>body{background:#141414;color:#e6e6e6;"
            "font:13px system-ui;margin:16px}h2{color:#ffcc00}h3{color:#8cf;font-size:14px}.g{display:flex;flex-wrap:wrap;gap:10px}"
            ".it{background:#1f1f1f;padding:4px;border:1px solid #333}.it img{display:inline-block;margin-right:2px;image-rendering:pixelated}"
            ".miss{color:#f77}</style><h1>Glossy dev strata: please confirm</h1><p>Source: " + str(src.name) + ". Crops: tonemapped "
            "image with the pair drawn (A green, B magenta); no detector output. Members are proposed; candidates are not included "
            "unless you say so.</p>" + "".join(html))
    (PAGE / "index.html").write_text(page, encoding="utf-8")
    print("confirmation page:", PAGE / "index.html")


def thin(pairs, D):
    keep = []
    for (img, ty), L in sorted(group_by(pairs).items()):
        kept = []
        for q in sorted(L, key=lambda q: q["t"]):
            m = np.array([(q["a_row"] + q["b_row"]) / 2, (q["a_col"] + q["b_col"]) / 2])
            if all(np.hypot(*(m - k)) >= D for k in kept):
                kept.append(m)
                keep.append(q["t"])
    return set(keep)


def group_by(pairs):
    g = defaultdict(list)
    for q in pairs:
        g[(q["image"], q["type"])].append(q)
    return g


def cmd_thin(a):
    src = Path(a.json).resolve() if a.json else latest()
    d, by_img, pos, P = load(src)
    strata = {n: {r["t"] for r in json.loads((STRATA / f"{n}.json").read_text())["pairs"]} for n in ("glass_over_backing", "glass_side", "bare_metal")}
    in_any = set().union(*strata.values())
    res = {D: thin(d["pairs"], D) for D in (20.0, 30.0, 40.0)}
    L = [f"# Glossy dev subset: proposed spacing-thinning rule (source {src.name}; proposal, not applied to any score)", "",
         "**Rule:** within each (image, pair type), take pairs in annotation order (t ascending). Keep a pair if its A–B "
         "midpoint is at least **D px** from every already-kept pair's midpoint. **Proposed D = 30 px**; 20 and 40 px are shown "
         "for sensitivity. The rule is deterministic and applied to all pairs; the strata are then split out of the kept "
         "set. Strata are as proposed in `glossy_dev/strata/*.json` (members only; not yet confirmed).", "",
         "## Kept per image (i / m / b; G i / G m / G b) at D = 30 px", "",
         "| image | all pairs i / m / b | kept i / m / b | kept G i / G m / G b | kept share |", "|---|---|---|---|---|"]
    k30 = res[30.0]
    tot = Counter()
    for img in sorted(by_img):
        Q = by_img[img]
        c = lambda S, f=lambda q: True: "/".join(str(sum(1 for q in S if q["type"] == ty and f(q))) for ty in "imb")
        kept = [q for q in Q if q["t"] in k30]
        L.append(f"| {img} | {c(Q)} | {c(kept)} | {c(kept, lambda q: q.get('glossy'))} | {len(kept) / len(Q):.2f} |")
        tot["all"] += len(Q)
        tot["kept"] += len(kept)
    L.append(f"| **total** | {tot['all']} | {tot['kept']} | | {tot['kept'] / tot['all']:.2f} |")
    L += ["", "## Kept per stratum (members only) and in the main glossy set", "",
          "| set | pairs | kept at 20 / 30 / 40 px | by type at 30 px (i / m / b) |", "|---|---|---|---|"]
    sets = dict(strata)
    sets["main set (not in any stratum)"] = {q["t"] for q in d["pairs"]} - in_any
    sets["main set, tagged G (risk measures)"] = {q["t"] for q in d["pairs"] if q.get("glossy")} - in_any
    for n, S in sets.items():
        L.append(f"| {n.replace('_', '-')} | {len(S)} | {' / '.join(str(len(S & res[D])) for D in (20.0, 30.0, 40.0))} | "
                 f"{'/'.join(str(sum(1 for t in S & k30 if P[t]['type'] == ty)) for ty in 'imb')} |")
    L += ["", "## All images at each D", "", "| D | kept | share |", "|---|---|---|"]
    for D, S in res.items():
        L.append(f"| {D:g} px | {len(S)} | {len(S) / len(d['pairs']):.2f} |")
    STRATA.mkdir(parents=True, exist_ok=True)
    (STRATA / "thinning.md").write_text("\n".join(L) + "\n")
    json.dump({f"{D:g}": sorted(S) for D, S in res.items()}, open(STRATA / "thinning_kept.json", "w"))
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "thin"])
    ap.add_argument("json", nargs="?")
    a = ap.parse_args()
    {"build": cmd_build, "thin": cmd_thin}[a.cmd](a)


if __name__ == "__main__":
    main()
