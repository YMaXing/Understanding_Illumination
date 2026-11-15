#!/usr/bin/env python3
"""Glossy dev subset: H35 constraint audit and the unconstrained ceiling (owner, 2026-11-15; development data,
descriptive; the frozen H35 variant is unchanged; labels frozen).

    illumination_edge/run.sh glossy_h35audit.py compute [--workers 6]   # -> outputs/glossy_h35audit/data.json
    illumination_edge/run.sh glossy_h35audit.py report                  # -> walkthrough/study2/h35_audit.md

Item 1, audit. Population: main-set G i/b pairs that step - material misses (walkthrough centre rule:
pairs_score.near_segment) and that the walkthrough classes R-ADD; thinned (30 px) primary, all pairs secondary.
H35's own release code (walkthrough_h35: prep, surfaces, region_dark, release, released_material) is run on the
frozen step - material material edges with the constraints dropped CUMULATIVELY in the owner's order:
  stage 0  H35 (shared S, darkest-pixel bound, neutral, direction cos >= 0.5, release threshold D < 2)
  stage 1  - surface-shared S   (per-pixel S; H35's own per-pixel path, neutral, bounded)
  stage 2  - darkest-pixel bound (per-pixel, neutral; only the validity S < 0.95 min(A, B))
  stage 3  - neutrality          (per-pixel 3-vector S, 8 levels per channel up to 0.95 min(A, B); implemented here,
                                  same D(S) as H35)
  stage 4  - direction cosine
  stage 5  - release threshold   (D < 2 dropped: released whenever the best S > 0)
After each stage the released material keeps H35's min-length rule (pieces < 10 px dropped), the step mask is rebuilt
(raw & ~(distance <= 2)) and the pair is recovered if a step pixel lies near its segment (centre rule). The first
failing condition = the constraint whose removal first recovers the pair. Terminal categories: "no raw step pixel near
the segment" (nothing to restore) and "not recovered with every constraint dropped" (no positive S improves D at the
subtracting pixels). "No surface" cannot occur (every candidate pixel gets a surface: every pixel has a geom region).
Sole blocker: each constraint dropped ALONE from full H35 (shared S, bound, neutrality, direction: H35's own ablation
configs; threshold: D < 2 replaced by D < inf).
Item 2, ceiling: H35's "unconstrained" ablation (per-pixel neutral S, no bound, no direction, D < 2) on step - material
and on H29: weight-form cells as glossy_eval.py.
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
OUT = C.OUT / "glossy_h35audit"
DOC = HERE / "walkthrough" / "study2"
STAGES = ["H35", "- surface-shared S", "- darkest-pixel bound", "- neutrality", "- direction cosine", "- release threshold (D < 2)"]
SOLE = {"surface-shared S": dict(shared=0, bound=1, neutral=1, direction=1, tau=2.0), "darkest-pixel bound": dict(shared=1, bound=0, neutral=1, direction=1, tau=2.0),
        "neutrality": dict(shared=1, bound=1, neutral=0, direction=1, tau=2.0), "direction cosine": dict(shared=1, bound=1, neutral=1, direction=0, tau=2.0),
        "release threshold (D < 2)": dict(shared=1, bound=1, neutral=1, direction=1, tau=np.inf)}
CUM = [dict(shared=1, bound=1, neutral=1, direction=1, tau=2.0), dict(shared=0, bound=1, neutral=1, direction=1, tau=2.0),
       dict(shared=0, bound=0, neutral=1, direction=1, tau=2.0), dict(shared=0, bound=0, neutral=0, direction=1, tau=2.0),
       dict(shared=0, bound=0, neutral=0, direction=0, tau=2.0), dict(shared=0, bound=0, neutral=0, direction=0, tau=np.inf)]
UNCON = dict(shared=0, bound=0, neutral=1, direction=0, tau=2.0)


def release_cfg(P, surf, reg, dark, cfg):
    """H35's release with a configurable threshold; per-pixel coloured S (shared off, neutral off) implemented here."""
    import walkthrough_h35 as WH
    if cfg["shared"] or cfg["neutral"]:
        old = WH.TAU
        WH.TAU = cfg["tau"]
        try:
            return WH.release(P, surf, reg, dark, dict(shared=cfg["shared"], bound=cfg["bound"], neutral=cfg["neutral"], direction=cfg["direction"]))[0]
        finally:
            WH.TAU = old
    n = len(surf)
    rel = np.zeros(n, bool)
    if not n:
        return rel
    smax = P["pmax"] if not cfg["bound"] else np.minimum(dark[reg], P["pmax"])
    lv = np.arange(WH.NNN) / WH.NNN
    for i0 in range(0, n, 512):
        idx = np.arange(i0, min(i0 + 512, n))
        grids = [np.maximum(smax[idx, c], 0)[:, None] * lv[None] for c in range(3)]
        Sv = np.stack([np.repeat(grids[0], WH.NNN ** 2, 1), np.tile(np.repeat(grids[1], WH.NNN, 1), (1, WH.NNN)), np.tile(grids[2], (1, WH.NNN ** 2))], -1)
        D = WH.D_of(P, idx, Sv)
        k = np.argmin(D, 1)
        S = Sv[np.arange(len(idx)), k]
        ok = (S.max(1) > 0) & (D[np.arange(len(idx)), k] < cfg["tau"])
        if cfg["direction"]:
            ok &= WH._cos_rows(P, idx, S) >= WH.COS
        rel[idx] = ok
    return rel


def _image(job):
    cv2.setNumThreads(1)
    import armb2 as AB
    import glossy_eval as GE
    import major_edges as MJ
    import pairs_score as PS
    import walkthrough_h35 as WH
    stem, audit_ts = job
    cfg, img, isd_raw, raw, sm, mat, mat29, gw, regions = GE.load_image(stem)
    desc = {r["t"]: r for r in json.loads((W.OUT / "desc_glossy.json").read_text())["recs"] if r["image"] == stem}
    pairs = {str(q["t"]): q for q in cfg["pairs"] if str(q["t"]) in desc}
    dark = WH.region_dark(img, regions)
    prep = {}
    for bn, bmat in (("SM", mat), ("H29", mat29)):
        cand = bmat & (C.dist_to(raw) <= 2)
        rr, cc, rec = MJ.me_stats(img, isd_raw, cand)
        P = WH.prep(rec)
        surf, reg = WH.surfaces(P, regions, rr, cc)
        prep[bn] = (bmat, rr, cc, P, surf, reg)

    def mask_of(bn, cfg_):
        bmat, rr, cc, P, surf, reg = prep[bn]
        rel = release_cfg(P, surf, reg, dark, cfg_)
        m2 = WH.released_material(bmat, rr, cc, rel)
        return raw & ~(C.dist_to(m2) <= 2), bmat & ~m2

    # item 1: audit on step - material
    aud = {}
    if audit_ts:
        cum = [mask_of("SM", c)[0] for c in CUM]
        sole = {k: mask_of("SM", c)[0] for k, c in SOLE.items()}
        for t in audit_ts:
            q = pairs[t]
            if not PS.near_segment(q, raw):
                first = "no raw step pixel near the segment"
            else:
                rec_ = [bool(PS.near_segment(q, m)) for m in cum]
                first = next((STAGES[k] for k in range(1, len(CUM)) if rec_[k]), "not recovered with every constraint dropped")
                if rec_[0]:
                    first = "recovered by H35 itself"
            aud[t] = dict(first=first, sole=[k for k, m in sole.items() if PS.near_segment(q, m)])
    # item 2: unconstrained ceiling
    cells, rel_near = {}, {}
    import validation as V
    H, Wd = img.shape[:2]
    for bn in ("SM", "H29"):
        mk, released = mask_of(bn, UNCON)
        cells[f"{bn} + unconstrained"] = AB.cells_of(mk, desc, pairs, gw)[0]
        for t, r in desc.items():
            q = pairs[t]
            zr, zc, _, _ = V.band(q, (H, Wd), r["edge_pos"])
            m_ = np.zeros((H, Wd), bool)
            m_[zr, zc] = True
            for e in ("a", "b"):
                h = int(float(q[f"half_{e}"]))
                r_, c_ = int(float(q[f"{e}_row"])), int(float(q[f"{e}_col"]))
                m_[max(r_ - h, 0):r_ + h + 1, max(c_ - h, 0):c_ + h + 1] = True
            m_ = cv2.dilate(m_.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            rel_near.setdefault(bn, {})[t] = int((released & m_).sum())
        cells.setdefault("px", {})[bn] = int(released.sum())
    return stem, aud, cells, rel_near


def population():
    import glossy_eval as GE
    D = {r["t"]: r for r in json.loads((W.OUT / "desc_glossy.json").read_text())["recs"]}
    cfg = W.set_config("glossy")
    Q = {str(q["t"]): q for q in cfg["pairs"]}
    S = set().union(*({str(r["t"]) for r in json.loads((GE.STRATA / f"{n}.json").read_text())["pairs"]} for n in ("glass_over_backing", "glass_side", "bare_metal")))
    G = lambda t: Q[t].get("glossy") in ("1", 1, True, "True")
    main = [t for t in Q if t not in S]
    aud = [t for t in main if G(t) and D[t]["type"] != "m" and D[t].get("failure") == "recall" and D[t].get("class") == "R-ADD"]
    return D, cfg, Q, S, G, main, aud


def cmd_compute(a):
    import glossy_eval as GE
    GE.verify_frozen()
    OUT.mkdir(parents=True, exist_ok=True)
    D, cfg, Q, S, G, main, aud = population()
    jobs = [(s, [t for t in aud if D[t]["image"] == s]) for s in cfg["stems"]]
    res = dict(audit={}, cells={}, rel_near={}, px={})
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for stem, au, cells, rn in ex.map(_image, jobs):
            res["audit"].update(au)
            res["px"][stem] = cells.pop("px")
            for nm, c in cells.items():
                res["cells"].setdefault(nm, {}).update(c)
            res["rel_near"][stem] = rn
            print("done", stem, len(au), "audited", flush=True)
    (OUT / "data.json").write_text(json.dumps(res))


def cmd_report(a):
    import glossy_eval as GE
    import precision_char as PC
    import study1c as S1C
    import study1d as S1D
    F = GE.verify_frozen()
    X = json.loads((OUT / "data.json").read_text())
    E = json.loads((GE.OUT / "data.json").read_text())["cells"]
    cells = dict(E, **X["cells"])
    D, cfg, Q, S, G, main, aud = population()
    BM = {str(r["t"]) for r in json.loads((GE.STRATA / "bare_metal.json").read_text())["pairs"]}
    kept30 = {str(t) for t in json.loads((GE.STRATA / "thinning_kept.json").read_text())["30"]}
    fm = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]{' ✓' if t[1] > 0 else ''}"
    order = ["recovered by H35 itself"] + STAGES[1:] + ["not recovered with every constraint dropped", "no raw step pixel near the segment"]
    L = ["# Glossy dev subset: H35 constraint audit and unconstrained ceiling (development data; descriptive)", "",
         f"Frozen labels verified (SHA-256 {F['json_sha256'][:16]}…). Definitions: `glossy_h35audit.py` docstring. "
         "Thinned (30 px) primary, all pairs secondary; |s(4)|-weighted.", ""]
    for tag, sel in (("thinned (30 px), primary", lambda t: t in kept30), ("all pairs, secondary", lambda t: True)):
        A = [t for t in aud if sel(t)]
        wt = sum(D[t]["w4"] for t in A)
        L += [f"## Item 1: R-ADD audit, {tag}: {len(A)} main-set G i/b misses classed R-ADD (|s|-weight {wt:.1f})", "",
              "**First failing condition** (constraints dropped cumulatively in this order):", "",
              "| first failing condition | pairs | |s|-weighted share |", "|---|---|---|"]
        c = Counter(X["audit"][t]["first"] for t in A)
        for k in order:
            if c[k]:
                L.append(f"| {k} | {c[k]} | {sum(D[t]['w4'] for t in A if X['audit'][t]['first'] == k) / max(wt, 1e-12):.3f} |")
        L += ["", "**Sole blocker** (the miss is recovered when only that constraint is dropped from full H35):", "",
              "| constraint dropped alone | pairs recovered | |s|-weighted share |", "|---|---|---|"]
        for k in SOLE:
            Y = [t for t in A if k in X["audit"][t]["sole"]]
            L.append(f"| {k} | {len(Y)} | {sum(D[t]['w4'] for t in Y) / max(wt, 1e-12):.3f} |")
        L += ["", "**Per image** (pairs; first failing condition counts):", "", "| image | R-ADD misses | first failing conditions |", "|---|---|---|"]
        for s in cfg["stems"]:
            Y = [t for t in A if D[t]["image"] == s]
            if Y:
                cc = Counter(X["audit"][t]["first"] for t in Y)
                L.append(f"| {s} | {len(Y)} | " + "; ".join(f"{k} {cc[k]}" for k in order if cc[k]) + " |")
        L.append("")
    # item 2
    arms = [("SM + unconstrained", "SM"), ("H29 + unconstrained", "H29"), ("H29 + unconstrained", "SM")]
    for tag, sel in (("thinned (30 px), primary", lambda t: t in kept30), ("all pairs, secondary", lambda t: True)):
        M = [t for t in main if sel(t)]
        Gib = [t for t in M if G(t) and D[t]["type"] != "m"]
        Gm = [t for t in M if G(t) and D[t]["type"] == "m"]
        ws = lambda ts, arm, f: sum(D[t]["w4"] for t in ts if cells[arm][t][f]) / max(sum(D[t]["w4"] for t in ts), 1e-12)
        L += [f"## Item 2: unconstrained ceiling, {tag}", "",
              f"| arm | G i/b recall (n {len(Gib)}) | G m conf_long (n {len(Gm)}) | whole main set: i/b recall / m conf_long | G i/b newly relaxed vs base (n, |s|) | G m newly confused vs base (n, |s|) | main m newly confused vs base (n) |",
              "|---|---|---|---|---|---|---|"]
        IBm = [t for t in M if D[t]["type"] != "m"]
        Mm = [t for t in M if D[t]["type"] == "m"]
        for arm, base in [("SM", None), ("SM + unconstrained", "SM"), ("H29", None), ("H29 + unconstrained", "H29")]:
            nr = [t for t in Gib if base and cells[arm][t]["wrel"] and not cells[base][t]["wrel"]]
            nc = [t for t in Gm if base and cells[arm][t]["wrel_long"] and not cells[base][t]["wrel_long"]]
            nm = [t for t in Mm if base and cells[arm][t]["wrel_long"] and not cells[base][t]["wrel_long"]]
            L.append(f"| {arm} | {ws(Gib, arm, 'wrel'):.3f} | {ws(Gm, arm, 'wrel_long'):.3f} | {ws(IBm, arm, 'wrel'):.3f} / {ws(Mm, arm, 'wrel_long'):.3f} | "
                     + (f"{len(nr)}, {sum(D[t]['w4'] for t in nr):.2f} | {len(nc)}, {sum(D[t]['w4'] for t in nc):.2f} | {len(nm)} |" if base else "– | – | – |"))
        for setname, TS in (("main G set", [t for t in M if G(t)]), ("whole main set", M)):
            R = [dict(t=t, image=D[t]["image"], type=D[t]["type"], w4=D[t]["w4"]) for t in TS]
            by = defaultdict(list)
            for r in R:
                by[r["image"]].append(r)
            ks = sorted(by)
            L += ["", f"D(λ) on the {setname}, {tag}:", "", "| arm | vs | Δrecall | Δconf_long | D(0.25) [CI]; LOO | D(0.5) [CI]; LOO | continuous D(0.25) |",
                  "|---|---|---|---|---|---|---|"]
            for arm, ref in arms:
                o = S1C.stats(R, cells[arm], cells[ref], ks)
                l25, l5 = S1D.loo(by, ks, cells[arm], cells[ref], 0.25), S1D.loo(by, ks, cells[arm], cells[ref], 0.5)
                co = PC.cstats(by, ks, cells[arm], cells[ref])
                L.append(f"| {arm} | {ref} | {o['dr']:+.4f} | {o['dc']:+.4f} | {fm(o[0.25])}; {l25[0]:+.4f} to {l25[1]:+.4f} | "
                         f"{fm(o[0.5])}; {l5[0]:+.4f} to {l5[1]:+.4f} | {fm(co[0.25])} |")
        L.append("")
    L += ["## Item 2: bare-metal misfire check (all bare-metal pairs)", "",
          "| base | pairs with released pixels near them (zone or patch, + 2 px) | released pixels near them | m pairs newly relaxed | i/b pairs newly relaxed |", "|---|---|---|---|---|"]
    for bn in ("SM", "H29"):
        near = [X["rel_near"][D[t]["image"]][bn][t] for t in BM]
        arm = f"{bn} + unconstrained"
        L.append(f"| {bn} | {sum(1 for x in near if x)} of {len(BM)} | {sum(near)} | "
                 f"{sum(1 for t in BM if D[t]['type'] == 'm' and cells[arm][t]['wrel'] and not cells[bn][t]['wrel'])} of {sum(1 for t in BM if D[t]['type'] == 'm')} | "
                 f"{sum(1 for t in BM if D[t]['type'] != 'm' and cells[arm][t]['wrel'] and not cells[bn][t]['wrel'])} of {sum(1 for t in BM if D[t]['type'] != 'm')} |")
    L += ["", "Released material pixels per image (unconstrained): " + "; ".join(f"{s.split('_')[-1]} SM {v['SM']} / H29 {v['H29']}" for s, v in X["px"].items()) + "."]
    rd = DOC / "h35_audit.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "h35_audit.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["compute", "report"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    {"compute": cmd_compute, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
