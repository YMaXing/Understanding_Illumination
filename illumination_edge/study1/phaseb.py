#!/usr/bin/env python3
"""Dev sub-deck review, Phase B (after the mapping was recorded in DECISIONS.md, 2026-11-24, commit a936bb9).

    illumination_edge/run.sh study1/phaseb.py      # -> outputs/study1/phaseb/ (results.json, labels_v2/), markdown on stdout

Mapping, definitions, weights, extrapolation and metrics: DECISIONS.md 2026-11-24 ("type-conditional mapping").
Items: the 118 sub-deck items with their merged verdicts (verdicts_merged_v2.json). Raw type = frozen v2 labels
(outputs/annotate/frozen_v2_pairs.csv); Study 3 arm / anchor = outputs/precision_char/key.json; sub-deck role =
subdeck_key.json. Weights |s(4)| / pi (pi = 1 for Study 1 targets, 59/320 for sub-deck controls). Image bootstrap over the
10 dev images, 2000 draws, seed 0. Detector cells: the working default (outputs/dperp/pairs.csv def_*).
Variants: primary; S1 (material + geometry -> b, should relax); S2a (R-dev-304 -> b, should relax); S2b (R-dev-304 ->
should not relax).
"""

import csv
import json
import re
import sys
from collections import Counter, defaultdict

import s1common as S

import numpy as np

import common as C

OUT = S.OUT / "phaseb"
NB, SEED = 2000, 0
POOL, NCTRL = 320, 59
STATUSES = ("should relax", "should not relax", "indifferent", "unresolved")
VARIANTS = ("primary", "S1", "S2a", "S2b")
SIGS = {"dark_sun": "darker side in direct sun", "occluder": "visible occluder", "orient": "orientation", "repeat": "repetition"}
NONLOCAL = {"dark_mat_shadow": "darker side's material visible in shadow elsewhere",
            "bright_vs_sun": "brighter side brighter than any sunlit surface of the darker side's material"}


def thin_shadow(d):
    import walkthrough as W
    return bool(W.thin_of(d) and d.get("polarity") == "dark band")


def status(it, var):
    """(status, v2 type, rule) under a variant."""
    raw, lab, rid = it["type"], it["v"]["label"], it["rid"]
    if rid == "R-dev-304":
        if var == "S2a":
            return "should relax", "b", "R-dev-304 sensitivity S2a"
        if var == "S2b":
            return "should not relax", "m", "R-dev-304 sensitivity S2b"
        return "unresolved", raw, "R-dev-304 unresolved (owner)"
    if it["v"]["groove"] == "yes":
        st, ty, rule = "should not relax", "m", "groove (075 ruling)"
    elif it["thin_shadow"]:
        return "indifferent", raw, "thin shadow"
    else:
        mg = lab.startswith("material + geometry")
        if lab.startswith("true material"):
            st, ty, rule = "should not relax", "m", "true material"
        elif mg and it["geom_zone"]:
            return "indifferent", raw, "material + geometry, geometry covers the zone"
        elif mg and var == "S1":
            return "should relax", "b", "material + geometry as b (S1)"
        elif mg:
            st, ty, rule = "should not relax", "m", "material + geometry, not covered"
        elif lab in ("cast shadow", "shading or attached shadow"):
            return "should relax", "i", "cast shadow / shading"
        else:
            return "unresolved", raw, "unsure / blank"
    if st == "should not relax" and it["def_wrel"] == 1 and it["def_wrel_long"] == 0:
        return "indifferent", ty, rule + "; relaxed only by contours < 16 px"
    return st, ty, rule


def load():
    import subdeck_verdicts as SV
    sys.path.insert(0, str(S.IE))
    d = SV.page_data()
    deck = [x["rid"] for x in d["items"]]
    rec = json.loads((S.OUT / "review_subdeck" / "verdicts_merged_v2.json").read_text(encoding="utf-8"))["rec"]
    K = json.loads((C.OUT / "precision_char" / "key.json").read_text())
    ext = json.loads((S.OUT / "review_subdeck" / "key_ext.json").read_text())
    sk = json.loads((S.OUT / "review_subdeck" / "subdeck_key.json").read_text())["key"]
    frozen = {r["t"]: r for r in csv.DictReader(open(S.IE / "outputs" / "annotate" / "frozen_v2_pairs.csv", newline=""))}
    desc = {str(r["t"]): r for r in json.loads((C.OUT / "walkthrough" / "desc_dev.json").read_text())["recs"]}
    pcsv = {r["t"]: r for r in csv.DictReader(open(C.OUT / "dperp" / "pairs.csv", newline="")) if r["set"] == "dev"}
    ub = set()
    for st in ("070", "075", "084"):
        ub |= set(re.findall(r"t=(\d{13})", (S.IE / "walkthrough" / f"taiwei_cui_{st}.md").read_text(encoding="utf-8")))
    ub.add("1794166675999")
    items = []
    for rid in deck:
        kk = K["key"].get(rid) or ext[rid]
        t = str(kk["t"])
        dd, pc = desc[t], pcsv[t]
        a = float(pc["angle_folded"]) if pc["angle_folded"] not in ("", "nan") else float("nan")
        it = dict(rid=rid, t=t, image=kk["image"], type=frozen[t]["type"], arm=kk.get("arm"), role=sk[rid]["role"],
                  anchor=rid in SV.ANCHORS, pi=1.0 if sk[rid]["role"] == "target" else NCTRL / POOL, w4=float(dd["w4"]), v=rec[rid],
                  geom_zone=bool(dd.get("geom_zone")), thin_shadow=thin_shadow(dd),
                  stratum="lightness" if a <= 15 else "chromatic" if a == a else "none",
                  def_wrel=int(pc["def_wrel"]), def_wrel_long=int(pc["def_wrel_long"]), def_hit=int(pc["def_hit"]), def_harm=int(pc["def_harm"]))
        it["unblinded"] = it["anchor"] or t in ub or rid in ("R-dev-254", "R-dev-127", "R-dev-077")
        it["unblinded_reason"] = ("anchor" if it["anchor"] else "walkthrough 070/075/084" if t in ub and t != "1794166675999" else
                                  "diag_076" if t == "1794166675999" else "note shows status" if it["unblinded"] else "")
        it["wt"] = it["w4"] / it["pi"]
        for var in VARIANTS:
            it[f"st_{var}"], it[f"ty_{var}"], it[f"rule_{var}"] = status(it, var)
        items.append(it)
    return items, K, frozen, desc, pcsv


def boot_mult(images, rng):
    u = sorted(set(images))
    ix = {s: i for i, s in enumerate(u)}
    M = np.vstack([np.ones(len(u)), rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=NB)])
    return M[:, [ix[s] for s in images]]


def ci(x):
    x = np.asarray(x, float)
    f = x[1:][np.isfinite(x[1:])]
    return [float(x[0]), float(np.percentile(f, 2.5)) if len(f) else None, float(np.percentile(f, 97.5)) if len(f) else None]


def shares(I, key, levels, wkey="wt"):
    if not I:
        return dict(n=0)
    M = boot_mult([x["image"] for x in I], np.random.default_rng(SEED))
    W = M * np.array([x[wkey] for x in I])[None]
    tot = W.sum(1)
    out = dict(n=len(I), counts={l: sum(1 for x in I if x[key] == l) for l in levels})
    with np.errstate(invalid="ignore", divide="ignore"):
        out["w_share"] = {l: ci((W * np.array([x[key] == l for x in I], float)).sum(1) / tot) for l in levels}
    return out


def metrics(pop, M, typ_of, stat_of, w_of):
    """Weighted recall (wrel, hit) and confusion (wrel_long, harm) over a population with fractional label weights.
    pop rows: w4, cells, and per row a list of (type, status, prob)."""
    res = {}
    for name, cell, cls in (("recall (weight rule, wrel)", "def_wrel", ("i", "b")), ("recall (centre hit)", "def_hit", ("i", "b")),
                            ("confusion (weight rule, wrel_long)", "def_wrel_long", ("m",)), ("confusion (zone rule, harm)", "def_harm", ("m",))):
        num = np.zeros(M.shape[0])
        den = np.zeros(M.shape[0])
        for j, r in enumerate(pop):
            for ty, st, p in r["labels"]:
                if st == "indifferent" or ty not in cls:
                    continue
                den += M[:, j] * r["w4"] * p
                num += M[:, j] * r["w4"] * p * r[cell]
        res[name] = num / np.maximum(den, 1e-300)
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    items, K, frozen, desc, pcsv = load()
    blind = [x for x in items if not x["unblinded"]]
    nonanchor = [x for x in items if not x["anchor"]]
    R = dict(n_items=len(items), types=dict(Counter(x["type"] for x in items)), roles=dict(Counter(f'{x["type"]}|{x["role"]}' for x in items)),
             arms=dict(Counter(f'{x["type"]}|{x["arm"]}' for x in items)), unblinded=dict(Counter(x["unblinded_reason"] for x in items if x["unblinded"])),
             n_blind=len(blind), n_blind_by_type=dict(Counter(x["type"] for x in blind)))
    # ---- step 8 / 9: status shares
    def block(I):
        out = {}
        for var in VARIANTS:
            key = f"st_{var}"
            o = dict(all=shares(I, key, STATUSES),
                     cases_m=shares([x for x in I if x["type"] == "m"], key, STATUSES),
                     controls_i=shares([x for x in I if x["type"] == "i"], key, STATUSES),
                     lightness=shares([x for x in I if x["stratum"] == "lightness"], key, STATUSES),
                     chromatic=shares([x for x in I if x["stratum"] == "chromatic"], key, STATUSES))
            if var == "primary":
                o["by_image"] = {im: shares([x for x in I if x["image"] == im], key, STATUSES) for im in sorted({x["image"] for x in I})}
                o["by_signature"] = {s: {lv: shares([x for x in I if (x["v"][s] or "(blank)") == lv], key, STATUSES)
                                         for lv in sorted({x["v"][s] or "(blank)" for x in I})} for s in SIGS}
                o["by_type_x_stratum"] = {f"{t}|{s}": shares([x for x in I if x["type"] == t and x["stratum"] == s], key, STATUSES)
                                          for t in ("m", "i") for s in ("lightness", "chromatic")}
            out[var] = o
        return out
    R["shares_blind"] = block(blind)
    R["shares_with_unblinded"] = block(items)
    # ---- correction candidates (blind, by raw type)
    def cand(I, var):
        m = [x for x in I if x["type"] == "m"]
        i = [x for x in I if x["type"] == "i"]
        for x in m:
            x["_mi"] = x[f"ty_{var}"] in ("i",) and x[f"st_{var}"] == "should relax"
        for x in i:
            x["_im"] = x[f"ty_{var}"] == "m" and x[f"st_{var}"] == "should not relax"
        return dict(m_to_i=shares(m, "_mi", (True,)), i_to_m=shares(i, "_im", (True,)),
                    m_to_i_ids=[x["rid"] for x in m if x["_mi"]], i_to_m_ids=[x["rid"] for x in i if x["_im"]])
    R["candidates_blind"] = {v: cand(blind, v) for v in VARIANTS}
    R["candidates_with_unblinded"] = {v: cand(items, v) for v in VARIANTS}
    # ---- non-local fields (discovery): by review label x raw type, by label, by stratum
    labs = {"true material": lambda x: x["v"]["label"].startswith("true material"), "material + geometry": lambda x: x["v"]["label"].startswith("material + geometry"),
            "cast shadow": lambda x: x["v"]["label"] == "cast shadow", "shading": lambda x: x["v"]["label"] == "shading or attached shadow"}
    nl = {}
    for fld in NONLOCAL:
        lv = ("yes", "no", "unsure", "(blank)")
        for x in items:
            x[f"_{fld}"] = x["v"][fld] or "(blank)"
        e = {}
        for ln, lf in labs.items():
            e[f"{ln}"] = shares([x for x in blind if lf(x)], f"_{fld}", lv)
            for t in ("m", "i"):
                e[f"{ln}|{t}"] = shares([x for x in blind if lf(x) and x["type"] == t], f"_{fld}", lv)
        for s in ("lightness", "chromatic"):
            e[f"stratum {s}"] = shares([x for x in blind if x["stratum"] == s], f"_{fld}", lv)
            for t in ("m", "i"):
                e[f"stratum {s}|{t}"] = shares([x for x in blind if x["stratum"] == s and x["type"] == t], f"_{fld}", lv)
        nl[fld] = e
    R["nonlocal_discovery"] = nl
    # ---- step 10: corrected recall / confusion on dev v2 (working default cells)
    reviewed = {x["t"]: x for x in items}
    pool_rids = [r for r in K["order"]["dev"] if str(K["key"][r]["t"]) not in {x["t"] for x in items if x["role"] == "target"}]
    pool_t = {str(K["key"][r]["t"]): r for r in pool_rids}
    anchors_all = {str(K["key"][r]["t"]) for r in K["order"]["dev"] if K["key"][r].get("anchor") or K["key"][r].get("arm") == "anchor"}
    def rates(var):
        """HT-weighted status x type distribution among blind non-anchor items, per raw type."""
        out = {}
        for t in ("m", "i"):
            I = [x for x in blind if x["type"] == t]
            w = np.array([x["wt"] for x in I])
            dist = defaultdict(float)
            for x, wx in zip(I, w):
                dist[(x[f"ty_{var}"], x[f"st_{var}"])] += wx / w.sum()
            out[t] = dict(dist)
        return out
    allpairs = [r for r in pcsv.values() if r["type"] in ("i", "b", "m")]
    images = [r["image"] for r in allpairs]
    M = boot_mult(images, np.random.default_rng(SEED))
    corr = {}
    ext_counts = {}
    for var in VARIANTS:
        rt = rates(var)
        pop, n_ext = [], Counter()
        for r in allpairs:
            row = dict(w4=float(r["w4"]), def_wrel=int(r["def_wrel"]), def_hit=int(r["def_hit"]), def_wrel_long=int(r["def_wrel_long"]),
                       def_harm=int(r["def_harm"]))
            ty = r["type"]
            if r["t"] in reviewed:
                x = reviewed[r["t"]]
                st, nt = x[f"st_{var}"], x[f"ty_{var}"]
                row["labels"] = [(ty if st == "unresolved" else nt, st, 1.0)]
                n_ext["reviewed"] += 1
            elif r["t"] in pool_t and r["t"] not in anchors_all and ty in rt:
                row["labels"] = [(nt if st != "unresolved" else ty, st, p) for (nt, st), p in rt[ty].items()]
                n_ext[f"extrapolated {ty}"] += 1
            else:
                row["labels"] = [(ty, "frozen", 1.0)]
                n_ext["frozen (outside the reviewed populations)"] += 1
            pop.append(row)
        frozen_pop = [dict(p, labels=[(r["type"], "frozen", 1.0)]) for p, r in zip(pop, allpairs)]
        m1 = metrics(pop, M, None, None, None)
        m0 = metrics(frozen_pop, M, None, None, None)
        lw = [i for i, r in enumerate(allpairs)]
        e = {}
        for k in m1:
            e[k] = dict(frozen=ci(m0[k]), corrected=ci(m1[k]), delta=ci(m1[k] - m0[k]))
        # colour-blind harm: confusion on lightness-like m only
        light = [j for j, r in enumerate(allpairs) if r["angle_folded"] not in ("", "nan") and float(r["angle_folded"]) <= 15]   # lightness-like: export angle <= 15 deg, any type
        sub = lambda P: [P[j] for j in light]
        Ml = M[:, light]
        for k in ("confusion (weight rule, wrel_long)", "confusion (zone rule, harm)"):
            a0 = metrics(sub(frozen_pop), Ml, None, None, None)[k]
            a1 = metrics(sub(pop), Ml, None, None, None)[k]
            e[f"lightness-like {k}"] = dict(frozen=ci(a0), corrected=ci(a1), delta=ci(a1 - a0))
        corr[var] = e
        ext_counts[var] = dict(n_ext)
        corr[var]["_rates_used"] = {t: {f"{a}|{b}": p for (a, b), p in d.items()} for t, d in rt.items()}
    R["corrected_metrics_dev"] = corr
    R["extrapolation_counts"] = ext_counts
    R["pool"] = dict(size=len(pool_rids), reviewed=sum(1 for t in pool_t if t in reviewed), anchors_in_pool_unreviewed=sum(1 for t in pool_t if t in anchors_all and t not in reviewed))
    # ---- labels_v2 (direct corrections on reviewed items) + diff log
    L2 = OUT / "labels_v2"
    L2.mkdir(exist_ok=True)
    fr = list(csv.DictReader(open(S.IE / "outputs" / "annotate" / "frozen_v2_pairs.csv", newline="")))
    cols = list(fr[0].keys()) + ["v2_status", "v2_rule", "type_S1", "type_S2a", "type_S2b", "status_S1", "status_S2a", "status_S2b"]
    diff = []
    with open(L2 / "frozen_v2_pairs_labels_v2.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in fr:
            o = dict(r)
            x = reviewed.get(r["t"])
            if x is None:
                o.update(v2_status="", v2_rule="not reviewed", type_S1=r["type"], type_S2a=r["type"], type_S2b=r["type"], status_S1="", status_S2a="", status_S2b="")
            else:
                st = x["st_primary"]
                o["type"] = r["type"] if st == "unresolved" else x["ty_primary"]
                o.update(v2_status=st, v2_rule=x["rule_primary"])
                for var in ("S1", "S2a", "S2b"):
                    o[f"type_{var}"] = r["type"] if x[f"st_{var}"] == "unresolved" else x[f"ty_{var}"]
                    o[f"status_{var}"] = x[f"st_{var}"]
                if o["type"] != r["type"] or st == "indifferent" or any(o[f"type_{v}"] != r["type"] for v in ("S1", "S2a", "S2b")):
                    diff.append(dict(rid=x["rid"], image=x["image"], t=r["t"], frozen_type=r["type"], v2_type=o["type"], v2_status=st,
                                     rule=x["rule_primary"], type_S1=o["type_S1"], type_S2a=o["type_S2a"], type_S2b=o["type_S2b"], unblinded=x["unblinded"]))
            w.writerow(o)
    with open(L2 / "diff_log.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(diff[0].keys()))
        w.writeheader()
        w.writerows(diff)
    R["labels_v2"] = dict(path=str(L2 / "frozen_v2_pairs_labels_v2.csv"), diff_rows=len(diff),
                          type_changes_primary=sum(1 for dd in diff if dd["v2_type"] != dd["frozen_type"]),
                          changes=dict(Counter(f"{dd['frozen_type']}->{dd['v2_type']}" for dd in diff if dd["v2_type"] != dd["frozen_type"])),
                          indifferent_primary=sum(1 for dd in diff if dd["v2_status"] == "indifferent"))
    # ---- per-item table (internal; ids with type and status only)
    (OUT / "items.json").write_text(json.dumps([{k: v for k, v in x.items() if not k.startswith("_") and k != "v"} | {"label": x["v"]["label"], "groove": x["v"]["groove"]}
                                                for x in items], indent=1))
    (OUT / "results.json").write_text(json.dumps(R, indent=1, default=str))
    print("written", OUT / "results.json")


if __name__ == "__main__":
    main()
