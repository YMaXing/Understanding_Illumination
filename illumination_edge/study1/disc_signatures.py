#!/usr/bin/env python3
"""Part B: reviewer-judged signature tables and the panel's widths (DISCOVERY, NOT ADOPTION-ELIGIBLE; read-only).

    illumination_edge/run.sh study1/disc_signatures.py   # -> outputs/study1/discovery/partB.md, partB.json (not committed)

Blind sub-deck items only (Phase B's blind set), |s(4)| / pi weights, 95% image bootstrap (2000, seed 0) as phaseb.py.
Groups: i controls; lightness-like m; chromatic m (stratum = export angle <= 15 deg).
4. Signature x raw type x stratum: darker side in direct sun, visible occluder, orientation, repetition, groove, boundary
   sharp / diffuse, same plane.
5. The panel's "band width (fit)" (record band_w_fit) and "transition width (10-90 %)" (record width), as shown on the
   review page (precision_char.item_rows): distributions for groove = yes m, other lightness-like m, i controls (thin
   shadows separately); AUC of band width, groove m vs i controls (P(groove m > i)).
"""

import json
import sys

import s1common as S

import numpy as np

sys.path.insert(0, str(S.IE))
sys.path.insert(0, str(S.IE / "dperp"))

OUT = S.OUT / "discovery"
FIELDS = {"dark_sun": "darker side in direct sun", "occluder": "visible occluder", "orient": "orientation", "repeat": "repetition",
          "groove": "groove", "sharp": "boundary sharp / diffuse", "plane": "same plane"}


def wq(x, w, q):
    o = np.argsort(x)
    xs, ws = x[o], w[o]
    cw = (np.cumsum(ws) - 0.5 * ws) / ws.sum()
    return [float(np.interp(qq / 100, cw, xs)) for qq in q]


def main():
    import phaseb as PB
    import precision_char as PC
    import p1
    OUT.mkdir(parents=True, exist_ok=True)
    items, *_ = PB.load()
    Rr, _, _ = PC.load_all()
    blind = [x for x in items if not x["unblinded"]]
    groups = {"i controls": [x for x in blind if x["type"] == "i"],
              "lightness-like m": [x for x in blind if x["type"] == "m" and x["stratum"] == "lightness"],
              "chromatic m": [x for x in blind if x["type"] == "m" and x["stratum"] == "chromatic"]}
    res = dict(label="discovery, not adoption-eligible (reviewer-judged)", n={g: len(v) for g, v in groups.items()}, signatures={}, widths={})
    for f in FIELDS:
        for x in blind:
            x[f"_{f}"] = x["v"][f] or "(blank)"
        levels = sorted({x[f"_{f}"] for x in blind})
        res["signatures"][f] = {g: PB.shares(v, f"_{f}", levels) for g, v in groups.items()}
    for x in items:
        r = Rr[x["t"]]
        x["band_w_fit"] = r.get("band_w_fit")
        x["width"] = r.get("width")
    wg = {"groove = yes m": [x for x in blind if x["type"] == "m" and x["v"]["groove"] == "yes"],
          "other lightness-like m": [x for x in blind if x["type"] == "m" and x["stratum"] == "lightness" and x["v"]["groove"] != "yes"],
          "i controls, not thin shadow": [x for x in blind if x["type"] == "i" and not x["thin_shadow"]],
          "i controls, thin shadow": [x for x in blind if x["type"] == "i" and x["thin_shadow"]]}
    for k in ("band_w_fit", "width"):
        e = {}
        for g, v in wg.items():
            ok = [x for x in v if x[k] is not None and np.isfinite(float(x[k]))]
            if not ok:
                e[g] = dict(n=len(v), defined=0)
                continue
            vals = np.array([float(x[k]) for x in ok])
            w = np.array([x["wt"] for x in ok])
            e[g] = dict(n=len(v), defined=len(ok), w_p10_25_50_75_90=wq(vals, w, (10, 25, 50, 75, 90)),
                        u_p10_25_50_75_90=np.percentile(vals, [10, 25, 50, 75, 90]).tolist())
        res["widths"][k] = e
    # AUC of band width, groove m vs all i controls (defined values)
    pos = [x for x in wg["groove = yes m"] if x["band_w_fit"] is not None]
    neg = [x for x in groups["i controls"] if x["band_w_fit"] is not None]
    keep = pos + neg
    imgs = sorted({x["image"] for x in keep})
    ix = {s: i for i, s in enumerate(imgs)}
    auc = {}
    for wtd in (True, False):
        w = np.array([x["wt"] if wtd else 1.0 for x in keep])
        Wt = p1.boot_weights(np.array([ix[x["image"]] for x in keep]), len(imgs), w, np.random.default_rng(0))
        isp = np.array([x in pos for x in keep])
        m = p1.Ranked(np.array([float(x["band_w_fit"]) for x in keep]), isp, ~isp).metrics(Wt)
        x_ = m["auc"]
        f_ = x_[1:][np.isfinite(x_[1:])]
        auc["weighted" if wtd else "unweighted"] = [float(x_[0]), float(np.percentile(f_, 2.5)), float(np.percentile(f_, 97.5))]
        auc[("weighted" if wtd else "unweighted") + "_replicates_used"] = int(len(f_))
    res["auc_band_width_groove_m_vs_i"] = dict(n_pos=len(pos), n_neg=len(neg), auc=auc, convention="P(band width of a groove m pair > that of an i control)")
    (OUT / "partB.json").write_text(json.dumps(res, indent=1))
    c3 = lambda x: "—" if x is None or x[1] is None else f"{x[0]:.2f} [{x[1]:.2f}, {x[2]:.2f}]"
    L = ["# Part B: signature tables and the panel's widths (discovery, not adoption-eligible)", "",
         "Reviewer-judged; blind sub-deck items only (" + ", ".join(f"{g} {n}" for g, n in res["n"].items()) + "); |s(4)| / π weights; "
         "95% image bootstrap. Cells: count · weighted share [CI]. Band width 134 px is the fit's upper bound (no attenuation: "
         "not a band), not a measured width.", ""]
    for f, lab in FIELDS.items():
        levels = sorted({lv for g in res["signatures"][f].values() for lv in g.get("counts", {})})
        L += [f"**{lab}**", "", "| value | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups)]
        for lv in levels:
            cells = []
            for g in groups:
                e = res["signatures"][f][g]
                cells.append(f"{e['counts'][lv]} · {c3(e['w_share'][lv])}" if e.get("n") else "—")
            L.append(f"| {lv} | " + " | ".join(cells) + " |")
        L.append("")
    for k, lab in (("band_w_fit", "band width (fit, px)"), ("width", "transition width (10–90 %, px)")):
        L += [f"**{lab}** (the panel's values)", "", "| group | n (defined) | weighted p10 / p25 / p50 / p75 / p90 | unweighted p10 / p25 / p50 / p75 / p90 |", "|---|---|---|---|"]
        for g, e in res["widths"][k].items():
            if not e.get("defined"):
                L.append(f"| {g} | {e['n']} (0) | — | — |")
                continue
            L.append(f"| {g} | {e['n']} ({e['defined']}) | " + " / ".join(f"{v:.1f}" for v in e["w_p10_25_50_75_90"]) + " | " +
                     " / ".join(f"{v:.1f}" for v in e["u_p10_25_50_75_90"]) + " |")
        L.append("")
    a = res["auc_band_width_groove_m_vs_i"]
    L += [f"**AUC of band width, groove m vs i controls** ({a['n_pos']} vs {a['n_neg']}; {a['convention']}): weighted {c3(a['auc']['weighted'])}, "
          f"unweighted {c3(a['auc']['unweighted'])} (bootstrap replicates with both groups present: {a['auc']['weighted_replicates_used']} of 2000)."]
    (OUT / "partB.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[-30:]))


if __name__ == "__main__":
    main()
