#!/usr/bin/env python3
"""Study 1f: is the frozen V2 gate z discrimination or a blanket down-weighting? (25 development images; descriptive;
nothing fitted except the control's constant, stated below; no tuning).

    illumination_edge/run.sh study1f.py          # -> walkthrough/study1f/report.md
    illumination_edge/run.sh study1f.py --power  # -> walkthrough/study1f/power_h29.md (H29 alone, fresh-set power)

Arms (all with the frozen soft map 2 / 1 and the frozen continuation veto, type M or R; zone-level evaluation as
study1d / bundle_v2.cells_form, which reproduces the frozen runner exactly):
  step - material      frozen baseline
  H29 alone            candidate 1's detections
  bundle (frozen)      H29 + V2: m = 1 / (1 + exp((z - 1) / 6)) on non-vetoed contours with a defined z
  control (z-free)     H29 + constant m = m_c on the same contours (non-vetoed, z defined), ignoring z;
                       m_c = V2's pooled median m over those contours (the H29 contours that relax any edge zone, all
                       25 images; contours, unweighted)
  steep V2 reference   H29 + V2 with t = 1, w = 1 (descriptive only)
  confident gate       POST HOC, declared by the owner 2026-11-12, unfitted: H29 + m = 0 on non-vetoed contours
                       >= 16 px with z >= 2 (V2 z), m = 1 everywhere else
Metrics: weight form (w_illum < 0.5 in the edge zone; D(lambda) with image-bootstrap CI and LOO ranges), colour-blind
weight-rule harm removed, recall cost by |dpar| bin and by the measured 10-90 % transition width (study2 d0-mechanism);
and the continuous metric (owner, 2026-11-12): mean relaxation (1 - w_illum) over the edge-zone pixels, |s(4)|-weighted
over pairs, for i+b pairs, P-COLOURBLIND m pairs and other m pairs, with the ratio retained (arm / step - material).
Continuous D(lambda) (owner rule 2026-11-12; primary for weight-rescaling arms): delta(mean relaxation on i+b) -
lambda * delta(mean relaxation on m pairs counting only zone pixels whose nearest detection is on a contour >= 16 px),
|s|-weighted pooled ratios, image bootstrap (2000, seed 0); break-even lambda = delta_ib / delta_m_long.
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
            out[t] = dict(wrel=False, wrel_long=False, harm=False, relax=0.0, relax_long=0.0)
            continue
        mm = np.array([m_of.get(int(c), 1.0) for c in z["cid"]])
        wn = np.where(mm >= 1.0, wi, 1.0 - (1.0 - wi.astype(np.float64)) * mm)
        rel = wn < 0.5
        out[t] = dict(wrel=bool(rel.any()), wrel_long=bool((rel & np.array(z["nl"], bool)).any()),
                      harm=bool((rel & np.array(z["gh"], bool)).any()), relax=float(np.mean(1.0 - wn)),
                      relax_long=float(np.mean((1.0 - wn) * np.array(z["nl"], bool))))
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
        "confident gate (post hoc; z >= 2 on >= 16 px -> m 0)": ("H29", None),
    }
    cells = {a: {} for a in arms}
    for k in keys:
        cells["step − material"].update(eval_arm(Z[k], "SM", None))
        cells["H29 alone"].update(eval_arm(Z[k], "H29", None))
        cells["bundle (frozen V2, t 1, w 6)"].update(eval_arm(Z[k], "H29", lambda cid, f, k=k: None if zH[k][cid] is None else sig(zH[k][cid], P["t"], P["w"])))
        cells[f"control (z-free, m = {m_c:.3f})"].update(eval_arm(Z[k], "H29", lambda cid, f, k=k: None if zH[k][cid] is None else m_c))
        cells["steep V2 reference (t 1, w 1)"].update(eval_arm(Z[k], "H29", lambda cid, f, k=k: None if zH[k][cid] is None else sig(zH[k][cid], 1.0, 1.0)))
        cells["confident gate (post hoc; z >= 2 on >= 16 px -> m 0)"].update(eval_arm(
            Z[k], "H29", lambda cid, f, k=k: 0.0 if (zH[k][cid] is not None and zH[k][cid] >= 2 and f["n"] >= 16) else None))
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
    # continuous D(lambda) (owner, 2026-11-12): delta mean relaxation on i+b - lambda delta mean relaxation on m pairs
    # counting only relaxation from contours >= 16 px; |s|-weighted pooled ratios; image bootstrap (2000, seed 0)
    def cstats(ks, ca, cr):
        si = {k: i for i, k in enumerate(ks)}
        A = {nm: (np.zeros((len(ks), 2)), np.zeros((len(ks), 2))) for nm in ("a", "r")}
        for k in ks:
            for r in by_img[k]:
                for nm, cl in (("a", ca), ("r", cr)):
                    if r["type"] != "m":
                        A[nm][0][si[k]] += (r["w4"] * cl[r["t"]]["relax"], r["w4"])
                    else:
                        A[nm][1][si[k]] += (r["w4"] * cl[r["t"]]["relax_long"], r["w4"])
        idx = np.random.default_rng(0).integers(0, len(ks), (2000, len(ks)))
        rat = lambda x: x[:, 0].sum() / max(x[:, 1].sum(), 1e-12)
        bs = lambda x: x[idx, 0].sum(1) / np.maximum(x[idx, 1].sum(1), 1e-12)
        dr, dc = rat(A["a"][0]) - rat(A["r"][0]), rat(A["a"][1]) - rat(A["r"][1])
        drb, dcb = bs(A["a"][0]) - bs(A["r"][0]), bs(A["a"][1]) - bs(A["r"][1])
        o = dict(dr=dr, dc=dc)
        for lam in (0.25, 0.5):
            o[lam] = (dr - lam * dc, *np.percentile(drb - lam * dcb, [2.5, 97.5]))
        return o

    def breakeven(dr, dc):
        if dc < 0 and dr < 0:
            return f"{dr / dc:.2f}"
        if dc < 0 <= dr:
            return "any λ ≥ 0"
        if dc >= 0 and dr < 0:
            return "never"
        return "– (no confusion gain)"

    L += ["", "## Continuous D(λ) = Δ mean relaxation (i+b) − λ · Δ mean relaxation (m, contours ≥ 16 px); and pass/fail D for comparison", "",
          "Image bootstrap (2000, seed 0). Break-even λ = the λ at which D = 0 (D > 0 for larger λ).", "",
          "| arm | vs | scope | continuous Δ(i+b) / Δ(m long) | continuous D(0.25) | continuous D(0.5) | break-even λ (continuous) | pass/fail D(0.25) | break-even λ (pass/fail) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for a in gated:
        for refn, ref in (("step − material", cells["step − material"]), ("H29 alone", cells["H29 alone"])):
            if a == "H29 alone" and refn == "H29 alone":
                continue
            for sc, ks in scopes:
                o = cstats(ks, cells[a], ref)
                R = [r for k in ks for r in by_img[k]]
                pf = S1C.stats(R, cells[a], ref, ks)
                L.append(f"| {a} | {refn} | {sc} | {o['dr']:+.4f} / {o['dc']:+.4f} | {fm(o[0.25])} | {fm(o[0.5])} | {breakeven(o['dr'], o['dc'])} | "
                         f"{fm(pf[0.25])} | {breakeven(pf['dr'], pf['dc'])} |")
    rd = DOC / "report.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def power_h29():
    """Fresh-set power for H29 alone vs step - material, 20 i + 20 m per image (b in proportion), N = 20 / 40 / 60 / 80:
    the 25-image development effect and spread (no shrinkage, so the shift is 0), pass/fail and continuous D(0.25) / D(0.5).
    2000 simulated sets (seed 1), each with the protocol's image bootstrap (2000, seed 0)."""
    Z, desc, keys, by_img = BV.dev_load()
    ca, cr = {}, {}
    for k in keys:
        ca.update(eval_arm(Z[k], "H29", None))
        cr.update(eval_arm(Z[k], "SM", None))
    per = []
    for k in keys:
        rows = {"i": [], "b": [], "m": []}
        for r in by_img[k]:
            t, w = r["t"], r["w4"]
            if r["type"] == "m":
                rows["m"].append([0, 0, 0, w * ca[t]["wrel_long"], w, w * cr[t]["wrel_long"], 0, 0, 0, w * ca[t]["relax_long"], w, w * cr[t]["relax_long"]])
            else:
                rows[r["type"]].append([w * ca[t]["wrel"], w, w * cr[t]["wrel"], 0, 0, 0, w * ca[t]["relax"], w, w * cr[t]["relax"], 0, 0, 0])
        per.append({g: np.array(v).reshape(-1, 12) for g, v in rows.items()})
    out = {}
    for n in (20, 40, 60, 80):
        idx = np.random.default_rng(0).integers(0, n, (2000, n))
        rng = np.random.default_rng(1)
        lows = []
        cnt = []
        for _ in range(2000):
            rows_ = []
            for j in rng.integers(0, len(per), n):
                im = per[j]
                ni, nm, nb = len(im["i"]), len(im["m"]), len(im["b"])
                kb = int(round(20 * nb / max(ni, 1)))
                parts = [im[g][rng.choice(nn, min(kk, nn), replace=False)] for g, kk, nn in (("i", 20, ni), ("m", 20, nm), ("b", kb, nb)) if nn]
                X = np.concatenate(parts)
                rows_.append(X.sum(0))
                cnt.append(len(X))
            S_ = np.array(rows_)[idx].sum(1)
            lo = []
            for base in (0, 6):
                dr = (S_[:, base] - S_[:, base + 2]) / np.maximum(S_[:, base + 1], 1e-12)
                dc = (S_[:, base + 3] - S_[:, base + 5]) / np.maximum(S_[:, base + 4], 1e-12)
                lo += [np.percentile(dr - 0.25 * dc, 2.5), np.percentile(dr - 0.5 * dc, 2.5)]
            lows.append(lo)
        out[n] = (np.array(lows), float(np.mean(cnt)) * n)
    Tof = lambda sel: sum(np.concatenate([p_["i"], p_["b"], p_["m"]]).sum(0) for k, p_ in zip(keys, per) if sel(k))
    T, T15 = Tof(lambda k: True), Tof(lambda k: k.startswith("heldout|"))
    effT = lambda T, b0, lam: (T[b0] - T[b0 + 2]) / T[b0 + 1] - lam * (T[b0 + 3] - T[b0 + 5]) / T[b0 + 4]
    eff = lambda b0, lam: effT(T, b0, lam)
    # sensitivity (flagged): the dev 10 are H29's selection set; shift the 25-image spread to the 15-image effect
    shift = np.array([eff(0, 0.25) - effT(T15, 0, 0.25), eff(0, 0.5) - effT(T15, 0, 0.5),
                      eff(6, 0.25) - effT(T15, 6, 0.25), eff(6, 0.5) - effT(T15, 6, 0.5)])
    L = ["", "## Fresh-set power for H29 alone vs step − material (20 i + 20 m per image; 25-image effect and spread, unshrunk)", "",
         f"Development effect: pass/fail D(0.25) {eff(0, 0.25):+.4f}, D(0.5) {eff(0, 0.5):+.4f}; continuous D(0.25) {eff(6, 0.25):+.4f}, D(0.5) {eff(6, 0.5):+.4f}.", "",
         "| N | pairs | pass/fail P(D(0.25) lower > 0) | pass/fail P(D(0.5)) | continuous P(D(0.25) lower > 0) | continuous P(D(0.5)) |", "|---|---|---|---|---|---|"]
    for n, (lw, pairs) in out.items():
        h = (lw > 0).mean(0)
        L.append(f"| {n} | {pairs:.0f} | {h[0]:.3f} | {h[1]:.3f} | {h[2]:.3f} | {h[3]:.3f} |")
    L += ["", "### Planning rows (owner, 2026-11-13): shifted to the 15-image effect (the dev 10 are H29's selection set)", "",
          "Caveat: the 25-image rows above resample dev v2, the set H29 was selected on (dev D(0.25) +0.019 vs +0.006 on the 15); "
          "they overstate power and are not used for planning. No fresh-set work now.", "",
          f"15-image effect: pass/fail D(0.25) {effT(T15, 0, 0.25):+.4f}, D(0.5) {effT(T15, 0, 0.5):+.4f}; continuous D(0.25) "
          f"{effT(T15, 6, 0.25):+.4f}, D(0.5) {effT(T15, 6, 0.5):+.4f}. Every bootstrap D is shifted down by the difference "
          f"({', '.join(f'{x:.4f}' for x in shift)}); the spread stays the 25-image spread.", "",
          "| N | pass/fail P(D(0.25)) | pass/fail P(D(0.5)) | continuous P(D(0.25)) | continuous P(D(0.5)) |", "|---|---|---|---|---|"]
    for n, (lw, pairs) in out.items():
        h = (lw - shift > 0).mean(0)
        L.append(f"| {n} | {h[0]:.3f} | {h[1]:.3f} | {h[2]:.3f} | {h[3]:.3f} |")
    return L


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--power", action="store_true", help="H29-alone fresh-set power (2000 sets, seed 1) instead of the report")
    if ap.parse_args().power:
        L = power_h29()
        with open(DOC / "power_h29.md", "w") as f:
            f.write("# H29 alone: fresh-set power (`study1f.py --power`)\n" + "\n".join(L) + "\n")
        print("\n".join(L))
    else:
        main()
