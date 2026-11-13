#!/usr/bin/env python3
"""Study 1f: is the frozen V2 gate z discrimination or a blanket down-weighting? (25 development images; descriptive;
nothing fitted except the control's constant, stated below; no tuning).

    illumination_edge/run.sh study1f.py        # -> walkthrough/study1f/report.md

Arms (all with the frozen soft map 2 / 1 and the frozen continuation veto, type M or R; zone-level evaluation as
study1d / bundle_v2.cells_form, which reproduces the frozen runner exactly):
  step - material      frozen baseline
  H29 alone            candidate 1's detections
  bundle (frozen)      H29 + V2: m = 1 / (1 + exp((z - 1) / 6)) on non-vetoed contours with a defined z
  control (z-free)     H29 + constant m = m_c on the same contours (non-vetoed, z defined), ignoring z;
                       m_c = V2's pooled median m over those contours (the H29 contours that relax any edge zone, all
                       25 images; contours, unweighted)
  steep V2 reference   H29 + V2 with t = 1, w = 1 (descriptive only)
Metrics: weight form (w_illum < 0.5 in the edge zone; D(lambda) with image-bootstrap CI and LOO ranges), colour-blind
weight-rule harm removed, recall cost by |dpar| bin and by the measured 10-90 % transition width (study2 d0-mechanism);
and the continuous metric (owner, 2026-11-12): mean relaxation (1 - w_illum) over the edge-zone pixels, |s(4)|-weighted
over pairs, for i+b pairs, P-COLOURBLIND m pairs and other m pairs, with the ratio retained (arm / step - material).
"""

import json
from pathlib import Path

import numpy as np

import common as C
import bundle_v2 as BV
import study1c as S1C
import study1d as S1D

HERE = Path(__file__).resolve().parent
DOC = HERE / "walkthrough" / "study1f"


def eval_arm(d, base, m_fn):
    """Per pair: wrel, wrel_long, harm (weight rule) and mean relaxation over the zone. m_fn(feature) -> m or None (=1)."""
    A = d["arms"][base]
    m_of = {}
    for k, f in A["feats"].items():
        m = 1.0
        if m_fn is not None and f is not None and not (f["cM"] or f["cR"]):
            v = m_fn(k, f)
            m = 1.0 if v is None else v
        m_of[int(k)] = m
    out = {}
    for t, z in A["zones"].items():
        wi = np.array(z["wi"], dtype=np.float32)
        if not len(wi):
            out[t] = dict(wrel=False, wrel_long=False, harm=False, relax=0.0)
            continue
        mm = np.array([m_of.get(int(c), 1.0) for c in z["cid"]])
        wn = np.where(mm >= 1.0, wi, 1.0 - (1.0 - wi.astype(np.float64)) * mm)
        rel = wn < 0.5
        out[t] = dict(wrel=bool(rel.any()), wrel_long=bool((rel & np.array(z["nl"], bool)).any()),
                      harm=bool((rel & np.array(z["gh"], bool)).any()), relax=float(np.mean(1.0 - wn)))
    return out


def main():
    DOC.mkdir(parents=True, exist_ok=True)
    Z, desc, keys, by_img = BV.dev_load()
    cal, _ = S1D.calibrate(Z)
    P = BV.params()
    sig = lambda z, t, w: 1.0 / (1.0 + np.exp((z - t) / w))
    zH = {k: {cid: S1D.z_variant(f, cal[k], "V2") for cid, f in Z[k]["arms"]["H29"]["feats"].items()} for k in keys}
    # m_c: pooled median V2 m over non-vetoed H29 contours with a defined z (zone-relevant contours)
    ms = [sig(zH[k][cid], P["t"], P["w"]) for k in keys for cid, f in Z[k]["arms"]["H29"]["feats"].items()
          if f is not None and not (f["cM"] or f["cR"]) and zH[k][cid] is not None]
    m_c = float(np.median(ms))
    arms = {
        "step − material": ("SM", None),
        "H29 alone": ("H29", None),
        "bundle (frozen V2, t 1, w 6)": ("H29", lambda k, f, key=None: None),
        f"control (z-free, m = {m_c:.3f})": ("H29", None),
        "steep V2 reference (t 1, w 1)": ("H29", None),
    }
    cells = {a: {} for a in arms}
    for k in keys:
        cells["step − material"].update(eval_arm(Z[k], "SM", None))
        cells["H29 alone"].update(eval_arm(Z[k], "H29", None))
        cells["bundle (frozen V2, t 1, w 6)"].update(eval_arm(Z[k], "H29", lambda cid, f, k=k: None if zH[k][cid] is None else sig(zH[k][cid], P["t"], P["w"])))
        cells[f"control (z-free, m = {m_c:.3f})"].update(eval_arm(Z[k], "H29", lambda cid, f, k=k: None if zH[k][cid] is None else m_c))
        cells["steep V2 reference (t 1, w 1)"].update(eval_arm(Z[k], "H29", lambda cid, f, k=k: None if zH[k][cid] is None else sig(zH[k][cid], 1.0, 1.0)))
    # check: the bundle cells reproduce bundle_v2.cells_form (the verified frozen evaluation)
    chk = 0
    for k in keys:
        ref = BV.cells_form(Z[k], "H29", zH[k], P)
        chk += sum(ref[t]["wrel"] != c["wrel"] or ref[t]["wrel_long"] != c["wrel_long"] for t, c in ((t, cells["bundle (frozen V2, t 1, w 6)"][t]) for t in ref))
    widths = json.loads((C.OUT / "study2" / "d0_mechanism.json").read_text())["widths"]
    scopes = (("dev", [k for k in keys if k.startswith("dev|")]), ("the 15", [k for k in keys if k.startswith("heldout|")]), ("pooled", keys))
    fm = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]{' ✓' if t[1] > 0 else ''}"
    gated = [a for a in arms if a not in ("step − material",)]
    L = ["# Study 1f: frozen V2 gate vs a z-free control (25 development images; descriptive)", "",
         f"Definitions: `study1f.py` docstring. Control constant m_c = **{m_c:.3f}** = the pooled median V2 m over {len(ms)} non-vetoed H29 "
         f"contours with a defined z (those relaxing any edge zone). Check: bundle cells vs bundle_v2.cells_form, mismatches {chk}. "
         "Nothing is fitted, so the full-data D is reported (no LOIO).", "",
         "## Decision statistics (weight form; image-bootstrap CI; LOO range)", "",
         "| arm | vs | scope | Δrecall | Δconf_long | D(0.25) [CI]; LOO | D(0.5) [CI]; LOO |", "|---|---|---|---|---|---|---|"]
    for a in gated:
        for refn, ref in (("step − material", cells["step − material"]), ("H29 alone", cells["H29 alone"])):
            if a == "H29 alone" and refn == "H29 alone":
                continue
            for sc, ks in scopes:
                R = [r for k in ks for r in by_img[k]]
                o = S1C.stats(R, cells[a], ref, ks)
                l25, l5 = S1D.loo(by_img, ks, cells[a], ref, 0.25), S1D.loo(by_img, ks, cells[a], ref, 0.5)
                L.append(f"| {a} | {refn} | {sc} | {o['dr']:+.4f} | {o['dc']:+.4f} | {fm(o[0.25])}; {l25[0]:+.4f} to {l25[1]:+.4f} | {fm(o[0.5])}; {l5[0]:+.4f} to {l5[1]:+.4f} |")
    # colour-blind harm removed and recall cost by |dpar| and by width (pooled, vs step - material)
    Rall = [r for k in keys for r in by_img[k]]
    CB = [r for r in Rall if r["type"] == "m" and desc[r["t"]].get("failure") == "precision" and desc[r["t"]].get("class") == "P-COLOURBLIND"]
    hb = [r for r in CB if cells["step − material"][r["t"]]["harm"]]
    IB = [r for r in Rall if r["type"] != "m"]
    L += ["", "## Colour-blind harm removed and recall cost (pooled; vs step − material; weight form)", "",
          "| arm | CB weight-rule harm removed | " + " | ".join(f"\\|dpar\\| {lo}–{hi if hi < 99 else '∞'}" for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 99))) +
          " | width 0–2 | width 2–4 | width 4–8 | i+b total |", "|---|---|" + "---|" * 9]
    cr = cells["step − material"]
    for a in gated:
        ca = cells[a]
        rem = sum(r["w4"] for r in hb if not ca[r["t"]]["harm"]) / max(sum(r["w4"] for r in hb), 1e-12)
        cost = lambda Y: sum(r["w4"] for r in Y if cr[r["t"]]["wrel"] and not ca[r["t"]]["wrel"]) / max(sum(r["w4"] for r in Y), 1e-12)
        db = [cost([r for r in IB if np.isfinite(desc[r["t"]]["dpar"]) and lo <= abs(desc[r["t"]]["dpar"]) < hi]) for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 99))]
        wb = [cost([r for r in IB if r["type"] == "i" and r["t"] in widths and lo <= widths[r["t"]] < hi]) for lo, hi in ((0, 2), (2, 4), (4, 8))]
        L.append(f"| {a} | {rem:.2f} ({len(hb)}) | " + " | ".join(f"{x:.3f}" for x in db) + " | " + " | ".join(f"{x:.3f}" for x in wb) + f" | {cost(IB):.3f} |")
    # continuous metric
    groups = {"i+b": IB, "P-COLOURBLIND m": CB, "other m": [r for r in Rall if r["type"] == "m" and r not in CB]}
    L += ["", "## Continuous metric: mean relaxation (1 − w_illum) over the edge zone, |s|-weighted (pooled; no 0.5 threshold)", "",
          "Retained = arm / step − material. Selective discrimination = colour-blind retained ≪ i+b retained.", "",
          "| arm | " + " | ".join(f"{g} (n {len(Y)}): mean / retained" for g, Y in groups.items()) + " | CB retained ÷ i+b retained |", "|---|" + "---|" * 4]
    base = {g: sum(r["w4"] * cr[r["t"]]["relax"] for r in Y) / max(sum(r["w4"] for r in Y), 1e-12) for g, Y in groups.items()}
    for a in arms:
        ca = cells[a]
        v = {g: sum(r["w4"] * ca[r["t"]]["relax"] for r in Y) / max(sum(r["w4"] for r in Y), 1e-12) for g, Y in groups.items()}
        ret = {g: v[g] / max(base[g], 1e-12) for g in v}
        L.append(f"| {a} | " + " | ".join(f"{v[g]:.3f} / {ret[g]:.2f}" for g in groups) + f" | {ret['P-COLOURBLIND m'] / max(ret['i+b'], 1e-12):.2f} |")
    for sc, ks in scopes[:2]:
        R = [r for k in ks for r in by_img[k]]
        gs = {"i+b": [r for r in R if r["type"] != "m"], "P-COLOURBLIND m": [r for r in R if r in CB], "other m": [r for r in R if r["type"] == "m" and r not in CB]}
        b0 = {g: sum(r["w4"] * cr[r["t"]]["relax"] for r in Y) / max(sum(r["w4"] for r in Y), 1e-12) for g, Y in gs.items()}
        L += ["", f"{sc}: retained (i+b / P-COLOURBLIND m / other m): " + "; ".join(
            f"{a.split(' (')[0]} " + " / ".join(f"{(sum(r['w4'] * cells[a][r['t']]['relax'] for r in Y) / max(sum(r['w4'] for r in Y), 1e-12)) / max(b0[g], 1e-12):.2f}" for g, Y in gs.items())
            for a in gated)]
    rd = DOC / "report.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
