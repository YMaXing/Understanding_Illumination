#!/usr/bin/env python3
"""Held-out overlays for visual review (after scoring; read-only on every frozen file).

    illumination_edge/run.sh heldout_overlays.py [--root outputs/heldout] [--out R/overlays] [--scale 1.0]

Per scored image, R/overlays/<stem>.png: two panels, step_minus_material (left) and challenger_bc_s4 (right). Each
panel is the tonemapped image (dimmed) with that method's illumination pixels in orange and every scored pair drawn
with its A and B patches and its A-B segment, coloured by outcome under the centre rule (an illumination pixel within
1 px of the segment), as recorded by the frozen scorer in report.json:
  i/b pair hit  green          i/b pair missed  red
  m pair hit (confusion) magenta     m pair not hit (correct)  cyan
  pairs dropped by the sky rule: grey, thin (not scored)
Pairs carry a white tick when tagged M (human 'major'). The header gives the |s|-weighted recall and m-confusion
(contours >= 16 px) on this image. Also writes R/overlays/index.html (both panels per image, in draw order).
"""

import argparse
import csv
import html
import json
from pathlib import Path

import cv2
import numpy as np

import common as C

BASE, CHAL = "step_minus_material", "challenger_bc_s4"
COL = dict(ib_hit=(60, 220, 60), ib_miss=(255, 50, 50), m_hit=(255, 60, 255), m_miss=(0, 220, 255), sky=(150, 150, 150))
ILL = np.array([255, 140, 0], np.float32)


def panel(img8, ill, pairs, hits, sky, title, sub):
    x = img8.astype(np.float32) * 0.6
    x[ill] = 0.25 * x[ill] + 0.75 * ILL
    x = np.ascontiguousarray(x.astype(np.uint8))
    H, W = ill.shape
    lw = max(1, round(max(H, W) / 1500))
    for q in pairs:
        t = q["t"]
        if t in sky:
            c, th = COL["sky"], 1
        elif q["type"] in ("i", "b"):
            c, th = (COL["ib_hit"] if hits[t] else COL["ib_miss"]), lw
        else:
            c, th = (COL["m_hit"] if hits[t] else COL["m_miss"]), lw
        a = (int(q["a_col"]), int(q["a_row"]))
        b = (int(q["b_col"]), int(q["b_row"]))
        cv2.line(x, a, b, c, th, cv2.LINE_AA)
        for (cc, rr), h in ((a, int(q["half_a"])), (b, int(q["half_b"]))):
            cv2.rectangle(x, (cc - h, rr - h), (cc + h, rr + h), c, 1)
        if str(q.get("major", "")).strip() in ("1", "True", "true"):
            m = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
            cv2.circle(x, m, 2 * lw + 1, (255, 255, 255), 1, cv2.LINE_AA)
    bar = np.zeros((64 * lw, W, 3), np.uint8)
    fs = 0.7 * lw
    cv2.putText(bar, title, (10, 26 * lw), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), lw, cv2.LINE_AA)
    cv2.putText(bar, sub, (10, 54 * lw), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, (220, 220, 220), lw, cv2.LINE_AA)
    return np.vstack([bar, x])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=C.OUT / "heldout")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--scale", type=float, default=1.0, help="resize factor of the saved PNG")
    args = ap.parse_args()
    root, out = args.root, args.out or args.root / "overlays"
    out.mkdir(parents=True, exist_ok=True)
    F = json.loads((root / "frozen.json").read_text())
    R = json.loads((root / "report.json").read_text())
    M = {i["stem"]: i for i in json.loads((root / "manifest.json").read_text())["images"]}
    rows = R["rows"]
    with open(F["csv"]) as f:
        allp = [r for r in csv.DictReader(f)]
    for r in allp:
        r["t"] = str(r["t"])
    s4 = {r["t"]: abs(r["s"]) for r in rows if r["kind"] == "pair_s" and r["sigma"] == 4.0}
    sky = {str(t) for r in R["sky"] for t in r["dropped"]}
    cards = []
    for st in F["included"]:
        img = C.load_rgb(M[st]["path"])
        img8 = C.tone(img)
        pairs = [q for q in allp if q["image"] == st]
        panels = []
        for m in (BASE, CHAL):
            ill = np.load(root / "det" / m / f"{st}.npz")["illum"].astype(bool)
            H = {r["t"]: r for r in rows if r["kind"] == "pairhit" and r["method"] == m and r["stem"] == st}
            hits = {t: bool(h["hit"]) for t, h in H.items()}
            rn = sum(s4[t] * h["hit"] for t, h in H.items() if h["type"] in ("i", "b"))
            rd = sum(s4[t] for t, h in H.items() if h["type"] in ("i", "b"))
            cn = sum(s4[t] * h["hit_long"] for t, h in H.items() if h["type"] == "m")
            cd = sum(s4[t] for t, h in H.items() if h["type"] == "m")
            nib = sum(h["type"] in ("i", "b") for h in H.values())
            nm = sum(h["type"] == "m" for h in H.values())
            sub = (f"|s| recall {rn / max(rd, 1e-12):.3f} ({sum(h['hit'] for h in H.values() if h['type'] in ('i', 'b'))}/{nib} i/b hit)   "
                   f"m-conf>=16px {cn / max(cd, 1e-12):.3f} ({sum(h['hit'] for h in H.values() if h['type'] == 'm')}/{nm} m hit, any)")
            panels.append(panel(img8, ill, pairs, hits, sky, f"{st}  {m}", sub))
        gap = np.full((panels[0].shape[0], 12, 3), 255, np.uint8)
        im = np.hstack([panels[0], gap, panels[1]])
        if args.scale != 1.0:
            im = cv2.resize(im, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / f"{st}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
        cards.append(f'<h2>{html.escape(st)}</h2><a href="{st}.png"><img src="{st}.png" style="width:100%"></a>')
        print(st, "ok")
    legend = ("orange = method's illumination pixels; i/b hit green, i/b missed red; m hit (confusion) magenta, m not hit "
              "cyan; grey = dropped by the sky rule; white ring = M tag. Left step_minus_material, right challenger_bc_s4.")
    (out / "index.html").write_text("<!doctype html><meta charset=utf-8><title>Held-out overlays</title>"
                                    "<body style='font-family:sans-serif;background:#fff;color:#111;margin:16px'>"
                                    f"<h1>Held-out overlays</h1><p>{legend}</p>" + "\n".join(cards) + "</body>")


if __name__ == "__main__":
    main()
