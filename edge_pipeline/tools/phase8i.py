#!/usr/bin/env python3
"""Phase 8i (parallel; CPU only, Part D may use the GPU when free; train + val only). Definitions: METRICS.md "Phase 8i
(parallel)". Outputs under outputs/phase8i/.

    edge_pipeline/run_cpu.sh tools/phase8i.py h35g    [--workers 20]   # A4 loosened-release cache (label-free; glossy images)
    edge_pipeline/run_cpu.sh tools/phase8i.py gridA   [--workers 24]   # A: every single setting and combination, merged-band sums
    edge_pipeline/run_cpu.sh tools/phase8i.py evalA   [--workers 24]   # A: full tables for the singles and the best combination
    edge_pipeline/run_cpu.sh tools/phase8i.py bundlesA [--workers 20]
"""

import argparse
import dataclasses
import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase8b_regions import labels, pool, sets_of  # noqa: E402
from edge_pipeline import harness as HA  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

OUT = SRC.OUT / "phase8i"
V1B = SRC.OUT / "bundles"
BASE = "illum_only_regions_v1"
CFG_DIR = SRC.ROOT / "configs" / "phase8i"
R8H = SRC.OUT / "phase8h" / "records"
CREATED = "2026-11-29T00:00:00"
A1 = [(1.0, 3.0), (1.0, 4.0), (1.0, 5.0), (2.0, 3.0), (2.0, 4.0), (2.0, 5.0)]      # (r0, cut-off); current (2, 5)
A2 = [0, 8, 16, 32]
A3 = [2.0, 3.0, 4.0, 6.0]
A4 = [None, (6.0, 2.5), (6.0, 3.0), (8.0, 2.5), (8.0, 3.0)]                     # (radius, tau); None = frozen
CUR = dict(a1=(2.0, 5.0), a2=0, a3=2.0, a4=None)


def glossy(stem):
    return bool(SRC.split_table()[stem].get("glossy_pool"))


def name_of(s):
    parts = []
    if s["a1"] != CUR["a1"]:
        parts.append(f"band{s['a1'][0]:g}-{s['a1'][1]:g}")
    if s["a2"] != CUR["a2"]:
        parts.append(f"minlen{s['a2']}")
    if s["a3"] != CUR["a3"]:
        parts.append(f"rsub{s['a3']:g}")
    if s["a4"] is not None:
        parts.append(f"gloss_r{s['a4'][0]:g}_t{s['a4'][1]:g}")
    return "_".join(parts) or "current"


def singles():
    out = [dict(CUR)]
    out += [dict(CUR, a1=v) for v in A1 if v != CUR["a1"]]
    out += [dict(CUR, a2=v) for v in A2 if v != CUR["a2"]]
    out += [dict(CUR, a3=v) for v in A3 if v != CUR["a3"]]
    out += [dict(CUR, a4=v) for v in A4 if v is not None]
    return out


# ---------------------------------------------------------------- A4 cache (label-free)
def release_tau(P, surf, tau):
    """glossy_h35sb.release_sb with the fit tolerance τ as a parameter (bound, grid and cosine check unchanged)."""
    import glossy_h35sb as GS
    import walkthrough_h35 as WH
    rel = np.zeros(len(surf), bool)
    for s_ in np.unique(surf):
        idx = np.flatnonzero(surf == s_)
        smax = np.percentile(P["pmax"][idx].min(1), GS.PARAMS["bound_pct"])
        Sk = np.maximum(smax, 0) * np.arange(WH.NS) / WH.NS
        Sv = np.broadcast_to(np.repeat(Sk[:, None], 3, 1)[None], (len(idx), WH.NS, 3))
        D = WH.D_of(P, idx, Sv)
        k = int(np.argmin(np.minimum(D, WH.CLIP).mean(0)))
        Svec, Dk = np.full(3, Sk[k]), D[:, k]
        ok = (Svec.max() > 0) & (Dk < tau)
        if Svec.max() > 0:
            ok &= WH._cos_rows(P, idx, np.broadcast_to(Svec, (len(idx), 3))) >= WH.COS
        rel[idx] = ok
    return rel


def _h35g_one(job):
    import cv2
    cv2.setNumThreads(1)
    SRC.ie_path()
    import common as C
    import glossy_h35sb as GS
    import major_edges as MJ
    import make_benchmark as MB
    import walkthrough_h35 as WH
    from edge_pipeline import adapters as AD
    setname, stem, settings = job
    paths = AD.image_inputs(setname, stem)
    ev, _, _ = AD.load(setname, stem)
    img = C.load_rgb(paths["image"])
    isd = cv2.imread(str(paths["isd"]), cv2.IMREAD_UNCHANGED)
    raw = np.load(paths["raw"])["illum"].astype(bool)
    gw = np.load(paths["geom"])["w"].astype(np.float32)
    mat29 = ev.get("mat.edges_h29").astype(bool)
    rel_f = ev.get("h35.released").astype(bool)
    final_f = ev.get("h35.material_final").astype(bool)
    regions = MB.geom_regions(gw)
    cand = mat29 & (C.dist_to(raw) <= GS.PARAMS["candidates_px"])
    out = dict(stem=stem)
    for radius, tau in settings:
        rr, cc, rec = MJ.me_stats(img, isd, cand, radius=radius)
        P = WH.prep(rec)
        surf, _ = WH.surfaces(P, regions, rr, cc)
        rel = release_tau(P, surf, tau)
        rl = np.zeros(mat29.shape, bool)
        rl[rr[rel], cc[rel]] = True
        if (radius, tau) == (4.0, 2.0):
            out["frozen_check"] = bool(np.array_equal(rl, rel_f)) and bool(np.array_equal(WH.released_material(mat29, rr, cc, rel), final_f))
            continue
        union = rel_f | rl
        ys, xs = np.nonzero(union)
        fin = WH.released_material(mat29, ys, xs, np.ones(len(ys), bool))
        if (fin & ~final_f).any():
            raise ValueError(f"{stem}: loosened final material not a subset of the frozen one")
        d = OUT / "h35g" / f"r{radius:g}_t{tau:g}"
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"{stem}.npz", material_final=fin, released_union=union)
        out[f"r{radius:g}_t{tau:g}"] = dict(n_released_extra=int((union & ~rel_f).sum()), n_material_removed=int((final_f & ~fin).sum()),
                                            sha=file_sha256(d / f"{stem}.npz"))
    return out


def cmd_h35g(a):
    jobs = [(s, t) for s, t in SRC.jobs_42() + SRC.jobs_38() if glossy(t)]
    settings = [(4.0, 2.0)] + [v for v in A4 if v is not None]
    res = pool(_h35g_one, [(s, t, settings) for s, t in jobs], a.workers)
    S = dict(n_glossy=len(jobs), frozen_check=int(sum(r["frozen_check"] for r in res)))
    for v in A4[1:]:
        k = f"r{v[0]:g}_t{v[1]:g}"
        man = dict(radius=v[0], tau=v[1], npz_sha256={r["stem"]: r[k]["sha"] for r in sorted(res, key=lambda r: r["stem"])})
        (OUT / "h35g" / k / "manifest.json").write_text(json.dumps(man, indent=1))
        S[k] = dict(manifest_sha256=file_sha256(OUT / "h35g" / k / "manifest.json"), extra_released=int(sum(r[k]["n_released_extra"] for r in res)),
                    material_removed=int(sum(r[k]["n_material_removed"] for r in res)))
    (OUT / "h35g.json").write_text(json.dumps(dict(summary=S, per_image=res), indent=1))
    print(json.dumps(S, indent=1))
    if S["frozen_check"] != len(jobs):
        raise SystemExit("the unloosened setting does not reproduce the exported release on every glossy image")


# ---------------------------------------------------------------- per-image weight-level variants
def variant_w(b, g0, base_cfg, s, final_cache):
    """w of setting s on the base bundle's graph: A4 lowers p_mat where the loosened final material drops a node."""
    from edge_pipeline import policy as PO
    g = g0
    if s["a4"] is not None and final_cache.get(s["a4"]) is not None:
        fin = final_cache[s["a4"]]
        cur = g0.raster(g0.labels["p_mat"] >= 0.5, False, bool)
        drop = (cur & ~fin)[g0.rr, g0.cc]
        g = g0.copy()
        g.labels["p_mat"] = np.where(drop, np.float32(0), g0.labels["p_mat"]).astype(np.float32)
    r0, cut = s["a1"]
    cfg = dataclasses.replace(base_cfg, r_sub=float(s["a3"]), min_relax_len=int(s["a2"]),
                              weight=dataclasses.replace(base_cfg.weight, r0=float(r0), sigma=float((cut - r0) / 3.0)))
    out = PO.evaluate(g, b.w_geom_term, cfg)
    return out.w, out.relaxed


def load_image(setname, stem):
    from edge_pipeline import bundle as BU
    b = BU.read(V1B / BASE, stem)
    cfg = HA.policy_config(b)
    fc = {}
    if glossy(stem):
        for v in A4[1:]:
            with np.load(OUT / "h35g" / f"r{v[0]:g}_t{v[1]:g}" / f"{stem}.npz") as z:
                fc[v] = z["material_final"].astype(bool)
    return b, cfg, fc


def all_combos(a4_best):
    return [dict(a1=x, a2=y, a3=z, a4=w) for x, y, z, w in product(A1, A2, A3, [None] + ([a4_best] if a4_best else []))]


def _grid_one(job):
    import cv2
    cv2.setNumThreads(1)
    setname, stem, pairs, combos = job
    b, cfg, fc = load_image(setname, stem)
    w0, _ = variant_w(b, b.graph, cfg, CUR, fc)
    if not np.array_equal(w0, b.w):
        raise ValueError(f"{stem}: the current setting does not reproduce the bundle's w")
    out = {}
    for s in combos:
        if s["a4"] is not None and not fc:
            continue                                               # non-glossy: A4 changes nothing (copied in aggregation)
        w, _ = variant_w(b, b.graph, cfg, s, fc)
        c = HA.combined_cells(w, pairs)
        v = lambda sel, key, wt: float(sum((p["w4"] if wt else 1.0) * c[p["t"]][key] for p in pairs if sel(p)))
        m, ib = (lambda p: p["type"] == "m"), (lambda p: p["type"] in ("i", "b"))
        out[name_of(s)] = [v(m, "wrel_long", True), v(m, "wrel_long", False), v(ib, "wrel", True), v(ib, "wrel", False)]
    den = [float(sum(p["w4"] for p in pairs if p["type"] == "m")), float(sum(1 for p in pairs if p["type"] == "m")),
           float(sum(p["w4"] for p in pairs if p["type"] in ("i", "b"))), float(sum(1 for p in pairs if p["type"] in ("i", "b")))]
    return dict(set=setname, stem=stem, glossy=bool(fc), sums=out, den=den)


def strip_a4(nm):
    if "gloss" not in nm:
        return nm
    head = nm.split("_gloss")[0]
    return head if head and not head.startswith("gloss") else "current"


def select(res, names):
    base = rates_named(res, "current")
    best, best_key = None, None
    rows = {}
    for nm, dist in names:
        r = rates_named(res, nm)
        dc = sum(base[k]["conf_w"] - r[k]["conf_w"] for k in r)
        ok = all(base[k]["recall_w"] - r[k]["recall_w"] <= 0.01 for k in r)
        rows[nm] = dict(rates=r, conf_drop_sum=dc, recall_ok=ok)
        key = (dc, -dist)
        if ok and nm != "current" and dc > 0 and (best_key is None or key > best_key):
            best, best_key = nm, key
    return best, rows


def rates_named(res, nm):
    out = {}
    for k, R in sets_of(res).items():
        num, den = np.zeros(4), np.zeros(4)
        for r in R:
            key = nm if nm in r["sums"] else strip_a4(nm)
            num += np.array(r["sums"][key])
            den += np.array(r["den"])
        out[k] = dict(conf_w=float(num[0] / den[0]), conf_u=float(num[1] / den[1]), recall_w=float(num[2] / den[2]), recall_u=float(num[3] / den[3]))
    return out


def dist_cur(s):
    """Closeness to the current setting (the registered tie-break): the sum over levers of the grid-index distance,
    the same measure the per-lever pick uses."""
    return (abs(A1.index(s["a1"]) - A1.index(CUR["a1"])) + abs(A2.index(s["a2"]) - A2.index(CUR["a2"]))
            + abs(A3.index(s["a3"]) - A3.index(CUR["a3"])) + (s["a4"] is not None))


def cmd_gridA(a):
    T = labels()
    jobs = SRC.jobs_42() + SRC.jobs_38()
    S1 = singles()
    res1 = pool(_grid_one, [(s, t, T[(s, t)], S1) for s, t in jobs], a.workers)
    pick = {}
    for lever, vals in (("a1", A1), ("a2", A2), ("a3", A3), ("a4", A4)):
        cands = [dict(CUR, **{lever: v}) for v in vals]
        nm, _ = select(res1, [(name_of(s), abs(vals.index(s[lever]) - vals.index(CUR[lever]))) for s in cands])
        pick[lever] = nm
    a4b = next((v for v in A4[1:] if name_of(dict(CUR, a4=v)) == pick["a4"]), None)
    combos = all_combos(a4b)
    res2 = pool(_grid_one, [(s, t, T[(s, t)], combos) for s, t in jobs], a.workers)
    best, rows = select(res2, [(name_of(s), dist_cur(s)) for s in combos])
    _, rows1 = select(res1, [(name_of(s), 0) for s in S1])
    S = dict(singles=rows1, pick_single=pick, a4_best=a4b, combos=rows, best_combination=best, per_image=dict(singles=res1, combos=res2),
             rule="largest summed drop in weighted pass/fail confusion (merged band) over the 42 and the 38, weighted pass/fail recall falling ≤ 0.01 on each set")
    OUT.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "gridA.json").write_text(txt)
    L = ["# Phase 8i Part A: grid (merged band, pass/fail, pooled ratios)", "", f"gridA.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.", "",
         "| setting | confusion 42 / 38 (weighted) | recall 42 / 38 (weighted) | summed confusion drop | recall within 0.01 |", "|---|---|---|---|---|"]
    for nm, e in rows1.items():
        r = e["rates"]
        L.append(f"| {nm} | {r['42']['conf_w']:.3f} / {r['38']['conf_w']:.3f} | {r['42']['recall_w']:.3f} / {r['38']['recall_w']:.3f} | {e['conf_drop_sum']:+.4f} | {e['recall_ok']} |")
    L += ["", f"Best single value per lever: {pick}.", f"Best combination ({len(combos)} searched): **{best}**."]
    if best:
        r = rows[best]["rates"]
        L.append(f"  confusion 42 / 38 {r['42']['conf_w']:.3f} / {r['38']['conf_w']:.3f}; recall {r['42']['recall_w']:.3f} / {r['38']['recall_w']:.3f}; summed drop {rows[best]['conf_drop_sum']:+.4f}.")
    top = sorted(((e["conf_drop_sum"], nm) for nm, e in rows.items() if e["recall_ok"]), reverse=True)[:10]
    L += ["", "Top 10 admissible combinations: " + "; ".join(f"{nm} ({d:+.4f})" for d, nm in top)]
    (OUT / "gridA.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- full tables for the chosen settings
def parse(nm):
    s = dict(CUR)
    if nm == "current":
        return s
    head, _, gl = nm.partition("gloss_")
    for tok in [t for t in head.split("_") if t]:
        if tok.startswith("band"):
            x, y = tok[4:].split("-")
            s["a1"] = (float(x), float(y))
        elif tok.startswith("minlen"):
            s["a2"] = int(tok[6:])
        elif tok.startswith("rsub"):
            s["a3"] = float(tok[4:])
    if gl:
        r_, t_ = gl.split("_")
        s["a4"] = (float(r_[1:]), float(t_[1:]))
    return s


def chosen():
    G = json.loads((OUT / "gridA.json").read_text())
    names = sorted({n for n in list(G["pick_single"].values()) + [G["best_combination"]] if n})
    return names, G


def _eval_one(job):
    import cv2
    cv2.setNumThreads(1)
    import phase6_ab as P6
    from edge_pipeline import labels as LB
    from edge_pipeline.hashing import array_sha256
    setname, stem, pairs, names = job
    ang = LB.angle_classes(setname, stem, pairs)
    cls = {p["t"]: ang[p["t"]][1] for p in pairs if p["type"] == "m"}
    R8 = json.loads((R8H / f"{stem}.json").read_text())
    c8 = {r["t"]: r["p4"]["cls"] for r in R8["pairs"] if "p4" in r}
    b, cfg, fc = load_image(setname, stem)
    a0 = HA.illum_node_set(b)
    arms = {}
    for nm in ["current"] + names:
        w, _ = variant_w(b, b.graph, cfg, parse(nm), fc)
        cm = HA.combined_cells(w, pairs)
        arms[nm] = dict(merged=P6.decorate(cm, cls), contour=P6.decorate(HA.combined_cells(w, pairs, long_rule=HA.contour_long_on(w < 0.5, a0)), cls),
                        w_sha256=array_sha256(w),
                        by_class={c: [float(sum(p["w4"] for p in pairs if c8.get(p["t"]) == c and cm[p["t"]]["wrel_long"])),
                                      float(sum(p["w4"] for p in pairs if c8.get(p["t"]) == c))] for c in "ABCDE"},
                        new_relaxed=float(sum(p["w4"] for p in pairs if p["type"] == "m" and p["t"] not in c8 and cm[p["t"]]["wrel_long"])),
                        glossy_missed=float(sum(p["w4"] for p in pairs if p["type"] == "i" and not cm[p["t"]]["wrel"])) if fc else 0.0)
    return dict(set=setname, stem=stem, glossy=bool(fc), arms=arms)


def cmd_evalA(a):
    import phase6_ab as P6
    T = labels()
    names, G = chosen()
    singles_all = [name_of(s) for s in singles() if name_of(s) != "current"]
    names = sorted(set(names) | set(singles_all))
    res = pool(_eval_one, [(s, t, T[(s, t)], names) for s, t in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    forms = P6.forms()
    S = dict(names=names, chosen=G["pick_single"], best_combination=G["best_combination"], per_set={},
             w_sha256={r["stem"]: {nm: r["arms"][nm]["w_sha256"] for nm in names} for r in res})
    for k, R in sets_of(res).items():
        idx = HA.boot_index(len(R))
        E = {}
        for nm in names:
            e = {}
            for rule in ("merged", "contour"):
                Pb = HA.per_image([r["arms"]["current"][rule] for r in R], forms)
                Pn = HA.per_image([r["arms"][nm][rule] for r in R], forms)
                e[rule] = dict(rates=HA.rate_table(Pn, idx), delta=HA.delta_table(Pn, Pb, idx))
            e["by_class"] = {c: [sum(r["arms"][nm]["by_class"][c][0] for r in R), sum(r["arms"]["current"]["by_class"][c][0] for r in R)] for c in "ABCDE"}
            e["new_relaxed_w"] = float(sum(r["arms"][nm]["new_relaxed"] for r in R))
            e["glossy_missed_w"] = [float(sum(r["arms"][nm]["glossy_missed"] for r in R)), float(sum(r["arms"]["current"]["glossy_missed"] for r in R))]
            E[nm] = e
        E["current"] = dict(rates={rule: HA.rate_table(HA.per_image([r["arms"]["current"][rule] for r in R], forms), idx) for rule in ("merged", "contour")})
        S["per_set"][k] = E
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "evalA.json").write_text(txt)
    rows = (("recall_pf", "recall"), ("conf_long_pf", "confusion"), ("recall_cont", "recall (cont.)"), ("conf_long_cont", "confusion (cont.)"),
            ("conf_long_pf_within_lightness", "conf. lightness m"), ("conf_long_pf_within_chromatic", "conf. chromatic m"))
    L = ["# Phase 8i Part A: structural levers (weight level; against illum_only_regions_v1)", "", f"evalA.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.", "",
         f"Best value per lever (registered rule): {G['pick_single']}; best combination: **{G['best_combination']}**.",
         "Δ = setting − current, weighted [paired 95% CI] (unweighted in brackets after). Merged-band rule; the contour rule's confusion Δ in the last column.", ""]
    for k, E in S["per_set"].items():
        cur = E["current"]["rates"]["merged"]
        L += [f"## The {k}", "", f"Current: recall {cur['recall_pf']['w']['value']:.3f}, confusion {cur['conf_long_pf']['w']['value']:.3f}.", "",
              "| setting | " + " | ".join(lab for _, lab in rows) + " | confusion, contour rule |", "|" + "---|" * (len(rows) + 2)]
        for nm in names:
            d = E[nm]["merged"]["delta"]
            dc = E[nm]["contour"]["delta"]["conf_long_pf"]["w"]
            L.append(f"| {nm} | " + " | ".join(f"{d[key]['w']['value']:+.4f} [{d[key]['w']['ci95'][0]:+.4f}, {d[key]['w']['ci95'][1]:+.4f}] ({d[key]['u']['value']:+.4f})" for key, _ in rows)
                     + f" | {dc['value']:+.4f} [{dc['ci95'][0]:+.4f}, {dc['ci95'][1]:+.4f}] |")
        L += ["", "Relaxed m weight by Phase 8h class (setting / current), and m weight newly relaxed:", "",
              "| setting | A hard | B release | C collateral | D offset | E other | new | glossy missed-shadow weight (setting / current) |", "|---|---|---|---|---|---|---|---|"]
        for nm in names:
            e = E[nm]
            L.append(f"| {nm} | " + " | ".join(f"{e['by_class'][c][0]:.1f} / {e['by_class'][c][1]:.1f}" for c in "ABCDE")
                     + f" | {e['new_relaxed_w']:.1f} | {e['glossy_missed_w'][0]:.1f} / {e['glossy_missed_w'][1]:.1f} |")
        L.append("")
    (OUT / "evalA.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- bundles
def config_for(nm):
    from edge_pipeline import config as CF
    s = parse(nm)
    src = (SRC.ROOT / "configs" / f"{BASE}.yaml").read_text().splitlines()
    k = 0
    while k < len(src) and src[k].startswith("#"):
        k += 1
    cname = f"illum_only_regions_v1_{nm}"
    out = [f"# {cname}: {BASE} with Phase 8i Part A setting {nm} (parallel; weight level; regions v1 unchanged). Not adopted."]
    for ln in src[k:]:
        st = ln.strip()
        if st.startswith("name:") and not ln.startswith(" "):
            ln = f"name: {cname}"
        elif st.startswith("r_sub:") and ln.startswith("  r_sub"):
            ln = f"  r_sub: {s['a3']}"
        elif st.startswith("r0:") and ln.startswith("    r0"):
            ln = f"    r0: {s['a1'][0]}"
        elif st.startswith("sigma:") and ln.startswith("    sigma"):
            ln = f"    sigma: {(s['a1'][1] - s['a1'][0]) / 3.0!r}"
        if ln.startswith("# reserved slots") and s["a4"] is not None:
            from edge_pipeline.resolvers.h35sb_glossy import cache_dir
            sha = file_sha256(cache_dir(*s["a4"]) / "manifest.json")
            out += ["  - name: h35sb_glossy          # Phase 8i A4: glossy-only loosened release (weight only)", "    enabled: true", "    params:",
                    f"      radius: {s['a4'][0]}", f"      tau: {s['a4'][1]}", f"      cache_sha256: \"{sha}\"", ""]
        out.append(ln)
        if st.startswith("r_sub:") and ln.startswith("  r_sub") and s["a2"]:
            out.append(f"  min_relax_len: {s['a2']}                    # Phase 8i A2")
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    (CFG_DIR / f"{cname}.yaml").write_text("\n".join(out) + "\n")
    cfg = CF.load(CFG_DIR / f"{cname}.yaml")
    assert cfg.policy.r_sub == s["a3"] and cfg.policy.min_relax_len == s["a2"] and cfg.policy.weight.r0 == s["a1"][0]
    return cname, CF.config_hash(cfg)


def _bundle_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import writer as WR
    from edge_pipeline.hashing import array_sha256
    from edge_pipeline.provenance import LOCK
    cname, setname, stem, out_dir = job
    cfg = CF.load(CFG_DIR / f"{cname}.yaml")
    run = PL.run(cfg, setname, stem)
    b = WR.bundle_from_run(run, cfg, created=CREATED)
    b.write(out_dir)
    lock = file_sha256(LOCK)
    r = BR.read_bundle(out_dir, stem, expect_env_hash=lock)
    with np.load(Path(out_dir) / f"{stem}.npz") as z:
        na = {k: z[k] for k in z.files}
    with np.load(V1B / BASE / f"{stem}.npz") as z:
        oa = {k: z[k] for k in z.files}
    keys = sorted(k for k in oa if k.startswith("region/")) + ["group_ids", "isd", "w_geom_term"]
    same = all(k in na and na[k].dtype == oa[k].dtype and na[k].shape == oa[k].shape and na[k].tobytes() == oa[k].tobytes() for k in keys)
    return dict(config=cname, stem=stem, content_hash=b.content_hash(), w_sha256=array_sha256(b.w), reader_ok=r["content_hash"] == b.content_hash(),
                env_hash_is_lock=b.provenance["env"]["env_hash"] == lock, base_arrays_identical=bool(same))


def cmd_bundlesA(a):
    names, G = chosen()
    E = json.loads((OUT / "evalA.json").read_text())["w_sha256"]
    hs = dict(config_for(nm) for nm in names)
    cmap = {f"illum_only_regions_v1_{nm}": nm for nm in names}
    jobs = SRC.jobs_42() + SRC.jobs_38()
    r1 = pool(_bundle_one, [(c, s, t, str(OUT / "bundles" / c)) for c in hs for s, t in jobs], a.workers)
    keys = ("reader_ok", "env_hash_is_lock", "base_arrays_identical", "w_equals_eval")
    for r in r1:
        r["w_equals_eval"] = E[r["stem"]][cmap[r["config"]]] == r["w_sha256"]
    S = {c: dict(n=sum(1 for r in r1 if r["config"] == c), config_hash=hs[c], **{k: sum(r[k] for r in r1 if r["config"] == c) for k in keys},
                 sha256_sorted_content_hashes=hashlib.sha256("\n".join(sorted(f"{r['stem']}:{r['content_hash']}" for r in r1 if r["config"] == c)).encode()).hexdigest())
         for c in hs}
    S["pass"] = all(S[c][k] == len(jobs) for c in hs for k in keys)
    (OUT / "bundlesA.json").write_text(json.dumps(dict(summary=S, run1=r1), indent=1))
    print(json.dumps(S, indent=1))


# ---------------------------------------------------------------- Part B
F8F = SRC.OUT / "phase8f" / "score" / "features"
R8G = SRC.OUT / "phase8g" / "records"
CUES_FIXED = {"margin": 1, "match": 1, "xjunction": 1, "combined": 1}
CUES_TRAIN = ("r42", "r82", "peak", "normal_change", "theta")


def _b_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import adapters as AD
    from edge_pipeline import bundle as BU
    from edge_pipeline import cues as CU
    from edge_pipeline import labels as LB
    setname, stem, pairs = job
    ev, _, _ = AD.load(setname, stem)
    isd = BU.read(V1B / BASE, stem).isd.astype(np.float64)
    raw, mat = ev.get("step.raw").astype(bool), ev.get("mat.edges_h29").astype(bool)
    lab, ids = CU.contours(raw)
    xv = CU.crossing_values(lab, ids, mat, CU.s_par_map(ev.get("step.dlogrgb4"), isd))
    ang = LB.angle_classes(setname, stem, pairs)
    g8 = {r["t"]: r for r in json.loads((R8G / f"{stem}.json").read_text())["pairs"]}
    return dict(stem=stem, theta={p["t"]: ang[p["t"]][0] for p in pairs},
                xj={p["t"]: (xv[g8[p["t"]]["cid"]][0] if g8[p["t"]]["cid"] in xv else None) for p in pairs})


def cue_table():
    """Per pair (stem, t): every Part B cue, plus type, weight, split, set, hard flag."""
    import phase8f as P8F
    from edge_pipeline import shadow_score as SS
    T = labels()
    jobs = SRC.jobs_42() + SRC.jobs_38()
    F = {st: json.loads((F8F / f"{st}.json").read_text()) for _, st in jobs}
    _, sc = P8F.cv(F, "gbt", SS.FEATURES)
    ext = {r["stem"]: r for r in pool(_b_one, [(s, t, T[(s, t)]) for s, t in jobs], 24)}
    rows = []
    for s, st in jobs:
        h8 = {r["t"]: r.get("p4", {}).get("cls") for r in json.loads((R8H / f"{st}.json").read_text())["pairs"]}
        for r in F[st]["pairs"]:
            f = r.get("f", {}) if r.get("valid") else {}
            th = ext[st]["theta"][r["t"]]
            rows.append(dict(stem=st, set="38" if s == SRC.FRESH_SET else "42", split=F[st]["split"], t=r["t"], type=r["type"], w4=r["w4"],
                             hard=h8.get(r["t"]) == "A", cls=r["cls"],
                             cue=dict(margin=f.get("margin"), match=f.get("match"), r42=f.get("r42"), r82=f.get("r82"), peak=f.get("peak"),
                                      normal_change=f.get("normal_change"), theta=th if th is not None and np.isfinite(th) else None,
                                      xjunction=ext[st]["xj"][r["t"]], combined=sc.get((st, r["t"])))))
    return rows


def fin(v):
    return v is not None and np.isfinite(v)


def cmd_partB(a):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import phase8e as P8E
    from edge_pipeline import cues as CU
    rows = cue_table()
    cues = list(CUES_FIXED) + list(CUES_TRAIN)
    tr = [r for r in rows if r["split"] == "train"]
    direction = dict(CUES_FIXED)
    for c in CUES_TRAIN:
        pos = [r["cue"][c] for r in tr if r["hard"] and fin(r["cue"][c])]
        neg = [r["cue"][c] for r in tr if r["type"] == "i" and fin(r["cue"][c])]
        direction[c] = 1 if CU.auc(pos, neg) >= 0.5 else -1
    val_i = [r for r in rows if r["split"] == "val" and r["type"] == "i"]
    thr = {}
    for c in cues:
        v = np.array([direction[c] * r["cue"][c] for r in val_i if fin(r["cue"][c])])
        thr[c] = {f"{f:g}": float(np.quantile(v, 1 - f)) for f in (0.01, 0.05)}
    caught = lambda r, c, f: fin(r["cue"][c]) and direction[c] * r["cue"][c] > thr[c][f"{f:g}"]
    S = dict(direction=direction, thresholds=thr, per_set={})
    L = ["# Phase 8i Part B: built-but-unused cues on the hard material edges", "",
         "Hard material edges (Phase 8h class A) vs all shadow pairs. AUC in the material direction [95% image-bootstrap CI]; recall on the hard edges at "
         "thresholds whose shadow false-positive rate on the val shadow pairs is 1% / 5%. Missing = not caught.", "",
         "Directions (+1 = higher is material): " + ", ".join(f"{c} {d:+d}" for c, d in direction.items()) + "."]
    for k in ("42", "38"):
        R = [r for r in rows if r["set"] == k]
        stems = sorted({r["stem"] for r in R})
        si = {s: i for i, s in enumerate(stems)}
        H = [r for r in R if r["hard"]]
        E = {}
        for c in cues:
            pos = [(si[r["stem"]], direction[c] * r["cue"][c]) for r in H if fin(r["cue"][c])]
            neg = [(si[r["stem"]], direction[c] * r["cue"][c]) for r in R if r["type"] == "i" and fin(r["cue"][c])]
            E[c] = dict(auc=P8E._auc_ci(pos, neg, len(stems)), coverage=len(pos) / max(len(H), 1),
                        recall={f"{f:g}": dict(n=sum(1 for r in H if caught(r, c, f)), w=float(sum(r["w4"] for r in H if caught(r, c, f)))) for f in (0.01, 0.05)})
        comb = {(r["stem"], r["t"]) for r in H if caught(r, "combined", 0.05)}
        ov = {}
        for c in cues:
            if c == "combined":
                continue
            only = [r for r in H if caught(r, c, 0.05) and (r["stem"], r["t"]) not in comb]
            ov[c] = dict(n=len(only), w=float(sum(r["w4"] for r in only)))
        un = [r for r in H if any(caught(r, c, 0.05) for c in cues if c != "combined")]
        uo = [r for r in un if (r["stem"], r["t"]) not in comb]
        Ish = [r for r in R if r["type"] == "i"]
        anyc = lambda r: any(caught(r, c, 0.05) for c in cues if c != "combined")
        E["_union_fpr"] = dict(shadows_this_set=sum(1 for r in Ish if anyc(r)) / max(len(Ish), 1),
                               val_shadows=sum(1 for r in val_i if anyc(r)) / max(len(val_i), 1),
                               combined_or_any_this_set=sum(1 for r in Ish if anyc(r) or caught(r, "combined", 0.05)) / max(len(Ish), 1))
        E["_overlap"] = dict(only_cue=ov, union_single=dict(n=len(un), w=float(sum(r["w4"] for r in un))),
                             union_not_combined=dict(n=len(uo), w=float(sum(r["w4"] for r in uo))),
                             combined=dict(n=len(comb), w=float(sum(r["w4"] for r in H if (r["stem"], r["t"]) in comb))))
        S["per_set"][k] = dict(n_hard=len(H), w_hard=float(sum(r["w4"] for r in H)), n_i=sum(1 for r in R if r["type"] == "i"), cues=E)
        L += ["", f"## The {k}", "", f"Hard material edges: {len(H)} (weight {S['per_set'][k]['w_hard']:.1f}); shadow pairs: {S['per_set'][k]['n_i']}.", "",
              "| cue | AUC [CI] | coverage | recall @1% (count / weight) | recall @5% (count / weight) | caught at 5% and not by the combined score |", "|---|---|---|---|---|---|"]
        for c in cues:
            e = E[c]
            L.append(f"| {c} | {e['auc']['value']:.3f} [{e['auc']['ci95'][0]:.3f}, {e['auc']['ci95'][1]:.3f}] | {e['coverage']:.2f} | "
                     f"{e['recall']['0.01']['n']} / {e['recall']['0.01']['w']:.1f} | {e['recall']['0.05']['n']} / {e['recall']['0.05']['w']:.1f} | "
                     + (f"{E['_overlap']['only_cue'][c]['n']} / {E['_overlap']['only_cue'][c]['w']:.1f}" if c != "combined" else "—") + " |")
        o = E["_overlap"]
        L += ["", f"At 5%: the combined score catches {o['combined']['n']} (weight {o['combined']['w']:.1f}); the single cues together {o['union_single']['n']} "
              f"({o['union_single']['w']:.1f}), of which {o['union_not_combined']['n']} ({o['union_not_combined']['w']:.1f}) the combined score misses.",
              f"Shadow false-positive rate of \"any single cue at 5%\" (descriptive, not registered): this set's shadow pairs {E['_union_fpr']['shadows_this_set']:.3f}, "
              f"val shadow pairs {E['_union_fpr']['val_shadows']:.3f}; with the combined score added {E['_union_fpr']['combined_or_any_this_set']:.3f}."]
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "partB.json").write_text(txt)
    L.insert(1, "")
    L.insert(2, f"partB.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.")
    (OUT / "partB.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- Part C
def up(a, H, W):
    h, w = a.shape[:2]
    return a[(np.arange(H) * h // H)][:, (np.arange(W) * w // W)]


def sh9(n):
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    return np.stack([np.ones_like(x), x, y, z, x * y, y * z, x * z, x * x - y * y, 3 * z * z - 1], -1)


def segments(M):
    from scipy import ndimage as ndi
    lab, _ = ndi.label(M, structure=np.ones((3, 3), bool))
    h, w = M.shape
    cell = (np.arange(h)[:, None] // 16) * ((w + 15) // 16) + (np.arange(w)[None, :] // 16)
    key = np.where(M, lab.astype(np.int64) * (cell.max() + 1) + cell, -1)
    u, inv = np.unique(key[M], return_inverse=True)
    seg = np.full(M.shape, -1, np.int64)
    seg[M] = inv
    return seg, len(u)


def _c_one(job):
    import cv2
    cv2.setNumThreads(1)
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    SRC.ie_path()
    import annotate_pairs as AP
    import common as C
    from edge_pipeline import adapters as AD
    from edge_pipeline import bundle as BU
    from edge_pipeline import regions_v4 as R4
    from edge_pipeline.policy import dist_to
    setname, stem = job
    ev, _, _ = AD.load(setname, stem)
    img = C.load_rgb(AD.image_inputs(setname, stem)["image"])
    p, valid = C.log_rgb(img), C.valid_mask(img)
    H, W = valid.shape
    b = BU.read(V1B / BASE, stem)
    isd, s2 = b.isd.astype(np.float64), b.region["arrays"]["s2"]
    rho = R4.load_rho(stem)["rho"]
    n_med = np.array(json.loads((R4.RHO_DIR / f"{stem}.json").read_text())["n_med"], float)
    n_med /= np.linalg.norm(n_med)
    fits = json.loads((R8G / f"{stem}.json").read_text())["fits"]
    D = ev.get("geom.D").astype(np.float64)
    nh = ev.get("geom.n_hat").astype(np.float64)
    nv = ev.get("geom.normal_valid").astype(bool)
    nn = nh / np.maximum(np.linalg.norm(nh, axis=-1, keepdims=True), 1e-12)
    h, w = D.shape
    bad = np.zeros(valid.shape, bool)
    ch = dict(occlusion=ev.get("geom.depth_edge_mask").astype(bool), fold=ev.get("geom.fold_w_net") < 0.5)
    typed, info = {}, {}
    full = lambda y, x: (int(np.clip((y + 0.5) * H / h, 0, H - 1)), int(np.clip((x + 0.5) * W / w, 0, W - 1)))
    for name, M in ch.items():
        seg, nseg = segments(M)
        tmap = np.zeros(M.shape, np.int8)                   # 1 = material, 2 = shadow / shading
        n_bad_pred = n_pred = 0
        ys_all, xs_all = np.nonzero(M)
        segv = seg[ys_all, xs_all]
        order = np.argsort(segv, kind="stable")
        bnd = np.searchsorted(segv[order], np.arange(nseg + 1))
        for k in range(nseg):
            idx = order[bnd[k]:bnd[k + 1]]
            ys, xs = ys_all[idx], xs_all[idx]
            pts = np.c_[ys, xs].astype(float)
            tree = cKDTree(pts)
            vals = []
            for j in range(len(ys)):
                nb = tree.query_ball_point(pts[j], 3.0)
                if len(nb) < 3:
                    continue
                Q = pts[nb] - pts[nb].mean(0)
                _, V_ = np.linalg.eigh(Q.T @ Q)
                nrm = V_[:, 0]
                s1 = (pts[j] + 3 * nrm).round().astype(int)
                s2_ = (pts[j] - 3 * nrm).round().astype(int)
                if not (0 <= s1[0] < h and 0 <= s1[1] < w and 0 <= s2_[0] < h and 0 <= s2_[1] < w):
                    continue
                f1, f2 = full(*s1), full(*s2_)
                m1, m2 = AP.patch_stats(p, valid, bad, *f1, 4)[0], AP.patch_stats(p, valid, bad, *f2, 4)[0]
                i1, i2 = AP.patch_stats(isd, valid, bad, *f1, 4)[0], AP.patch_stats(isd, valid, bad, *f2, 4)[0]
                if not all(np.all(np.isfinite(x)) for x in (m1, m2, i1, i2)):
                    continue
                if name == "occlusion":
                    far1 = D[tuple(s1)] >= D[tuple(s2_)]
                    far, near, fi, ni = (m1, m2, i1, i2) if far1 else (m2, m1, i2, i1)
                    nb_ = fi / np.linalg.norm(fi) + ni / np.linalg.norm(ni)
                    vals.append(float((far - near) @ (nb_ / np.linalg.norm(nb_))))
                else:
                    r1, r2 = str(int(s2[f1])), str(int(s2[f2]))
                    cand = [r for r in (r1, r2) if r in fits]
                    if not cand or not (nv[tuple(s1)] and nv[tuple(s2_)]):
                        vals.append((float((m1 - m2) @ n_med), None))
                        continue
                    r = max(cand, key=lambda r_: fits[r_]["area"])
                    beta = np.array(fits[r]["beta"])
                    vals.append((float((m1 - m2) @ n_med), float(sh9(nn[tuple(s1)]) @ beta - sh9(nn[tuple(s2_)]) @ beta)))
            if name == "occlusion":
                dl = float(np.median(vals)) if vals else float("nan")
                shadow = bool(np.isfinite(dl) and np.isfinite(rho) and dl < 0 and abs(dl - rho) <= 0.5)
            else:
                pv = [v for v in vals if v[1] is not None]
                shadow = False
                if pv:
                    obs, pred = float(np.median([v[0] for v in pv])), float(np.median([v[1] for v in pv]))
                    n_pred += 1
                    n_bad_pred += abs(pred) > 2.0
                    shadow = abs(obs - pred) <= 0.3
            tmap[ys, xs] = 2 if shadow else 1
        typed[name] = tmap
        info[name] = dict(n_segments=int(nseg), n_shadow=int(sum(1 for k in range(nseg) if tmap[ys_all[order[bnd[k]]], xs_all[order[bnd[k]]]] == 2)) if nseg else 0,
                          n_pred=int(n_pred), n_implausible_pred=int(n_bad_pred))
    # per pair
    R8 = json.loads((R8H / f"{stem}.json").read_text())
    pre = {}
    for name in ch:
        T_ = up(typed[name], H, W)
        dm = {tv: (dist_to(T_ == tv) if (T_ == tv).any() else None) for tv in (1, 2)}
        if (T_ > 0).any():
            d, (ir, ic) = ndi.distance_transform_edt(~(T_ > 0), return_indices=True)
        else:
            d, ir, ic = None, None, None
        pre[name] = (T_, dm, d, ir, ic)
    out = []
    for r in R8["pairs"]:
        e = (int(np.clip(round(r["e"][0]), 0, H - 1)), int(np.clip(round(r["e"][1]), 0, W - 1)))
        rec = dict(t=r["t"], type=r["type"], w4=r["w4"], cls=r["cls"], wrel=r["wrel"], wrel_long=r["wrel_long"], mat_near3=r["mat_near3"],
                   hard=r.get("p4", {}).get("cls") == "A")
        for name in ch:
            T_, dm, d, ir, ic = pre[name]
            rec[f"{name}_material"] = bool(dm[1] is not None and dm[1][e] <= 3.0)
            rec[f"{name}_shadow"] = bool(dm[2] is not None and dm[2][e] <= 3.0)
            rec[f"{name}_near"] = int(T_[ir[e], ic[e]]) if d is not None and d[e] <= 3.0 else 0
        out.append(rec)
    return dict(set=setname, stem=stem, info=info, pairs=out)


def cmd_partC(a):
    res = pool(_c_one, SRC.jobs_42() + SRC.jobs_38(), a.workers)
    P5 = json.loads((SRC.OUT / "phase8h" / "part5.json").read_text())["per_set"]
    S, L = dict(per_set={}), ["# Phase 8i Part C: typed geometric evidence", "",
                              "Coincidence within 3 px of the edge point. Untyped = Phase 8h Part 5 (the whole channel)."]
    for k, R in sets_of(res).items():
        P = [r for x in R for r in x["pairs"]]
        tot = lambda f: (sum(1 for r in P if f(r)), float(sum(r["w4"] for r in P if f(r))))
        und_m = lambda r: r["type"] == "m" and not r["mat_near3"]
        E = dict(info={ch: {kk: int(sum(x["info"][ch][kk] for x in R)) for kk in ("n_segments", "n_shadow", "n_pred", "n_implausible_pred")} for ch in ("occlusion", "fold")})
        for ch in ("occlusion", "fold"):
            E[f"{ch}_material_as_evidence"] = dict(added=tot(lambda r, ch=ch: und_m(r) and r[f"{ch}_material"]),
                                                   shadows_marked=tot(lambda r, ch=ch: r["type"] == "i" and r[f"{ch}_material"]),
                                                   relaxed_shadows_lost=tot(lambda r, ch=ch: r["type"] == "i" and r["wrel"] and r[f"{ch}_material"]))
        E["fold_shading_as_illumination"] = dict(added=tot(lambda r: r["type"] == "i" and not r["wrel"] and r["fold_shadow"]),
                                                 m_newly_relaxed=tot(lambda r: r["type"] == "m" and not r["wrel_long"] and r["fold_shadow"]))
        E["occlusion_shadow_as_illumination"] = dict(added=tot(lambda r: r["type"] == "i" and not r["wrel"] and r["occlusion_shadow"]),
                                                     m_newly_relaxed=tot(lambda r: r["type"] == "m" and not r["wrel_long"] and r["occlusion_shadow"]))
        acc = {}
        for ch in ("occlusion", "fold"):
            for grp, sel in (("shadow pairs", lambda r: r["type"] == "i"), ("m pairs", lambda r: r["type"] == "m"), ("hard material edges", lambda r: r["hard"])):
                X = [r for r in P if sel(r) and r[f"{ch}_near"] > 0]
                ok = [r for r in X if (r[f"{ch}_near"] == 2) == (r["type"] == "i")]
                acc[f"{ch}|{grp}"] = dict(n=len(X), w=float(sum(r["w4"] for r in X)), n_correct=len(ok), w_correct=float(sum(r["w4"] for r in ok)))
        E["accuracy"] = acc
        S["per_set"][k] = E
        u = P5[k]
        L += ["", f"## The {k}", "", "Segments: " + "; ".join(f"{ch} {E['info'][ch]['n_segments']} ({E['info'][ch]['n_shadow']} typed shadow/shading)" for ch in ("occlusion", "fold"))
              + f". Fold segments with a shading prediction: {E['info']['fold']['n_pred']}, of which |predicted| > 2 log units: {E['info']['fold']['n_implausible_pred']}.", "",
              "| evidence | added (count / weight) | harm (count / weight) | untyped (Phase 8h): added / harm (weights) |", "|---|---|---|---|"]
        for ch in ("occlusion", "fold"):
            e = E[f"{ch}_material_as_evidence"]
            uu = u[ch]["as_material"]
            L.append(f"| {ch} typed material, as material evidence | {e['added'][0]} / {e['added'][1]:.1f} | shadows marked {e['shadows_marked'][0]} / {e['shadows_marked'][1]:.1f} "
                     f"(now relaxed, lost {e['relaxed_shadows_lost'][0]} / {e['relaxed_shadows_lost'][1]:.1f}) | {uu['added']['w']:.1f} / {uu['shadows_marked']['w']:.1f} |")
        for ch, key in (("fold", "fold_shading_as_illumination"), ("occlusion", "occlusion_shadow_as_illumination")):
            e = E[key]
            uu = u[ch]["as_illumination"]
            L.append(f"| {ch} typed shading/shadow, as an illumination candidate | missed shadows {e['added'][0]} / {e['added'][1]:.1f} | m newly relaxed {e['m_newly_relaxed'][0]} / "
                     f"{e['m_newly_relaxed'][1]:.1f} | {uu['added']['w']:.1f} / {uu['m_newly_relaxed']['w']:.1f} |")
        L += ["", "Typing accuracy on annotated crossings (the nearest channel pixel within 3 px; shadow pairs correct if typed shadow/shading, m pairs if typed material):", "",
              "| channel | group | pairs (count / weight) | correct (count / weight) | accuracy (weighted) |", "|---|---|---|---|---|"]
        for key, e in acc.items():
            ch, grp = key.split("|")
            L.append(f"| {ch} | {grp} | {e['n']} / {e['w']:.1f} | {e['n_correct']} / {e['w_correct']:.1f} | {e['w_correct'] / max(e['w'], 1e-12):.3f} |")
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "partC.json").write_text(txt)
    L.insert(1, "")
    L.insert(2, f"partC.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.")
    (OUT / "partC.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- Part D
SAM = OUT / "sam"


def _png_one(job):
    import cv2
    cv2.setNumThreads(1)
    SRC.ie_path()
    import common as C
    from edge_pipeline import adapters as AD
    setname, stem = job
    img = C.load_rgb(AD.image_inputs(setname, stem)["image"]).astype(np.float64)
    valid = C.valid_mask(img)
    s = np.percentile(img[valid].max(-1), 99.5) if valid.any() else img.max()
    v = np.clip(img / max(s, 1e-9), 0, 1) ** (1 / 2.2)
    (SAM / "png").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(SAM / "png" / f"{stem}.png"), (v[..., ::-1] * 255 + 0.5).astype(np.uint8))
    return stem


def cmd_samprep(a):
    res = pool(_png_one, SRC.jobs_42() + SRC.jobs_38(), a.workers)
    (SAM / "masks").mkdir(parents=True, exist_ok=True)
    jobs = [dict(stem=st, png=str(SAM / "png" / f"{st}.png"), out=str(SAM / "masks" / f"{st}.npz")) for st in res]
    (SAM / "jobs.json").write_text(json.dumps(jobs, indent=1))
    print(len(jobs))


def _d_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import adapters as AD
    from edge_pipeline import cues as CU
    from edge_pipeline import regions_v4 as R4
    from edge_pipeline.policy import dist_to
    setname, stem, pairs = job
    ev, _, _ = AD.load(setname, stem)
    raw = ev.get("step.raw").astype(bool)
    H, W = raw.shape
    with np.load(SAM / "masks" / f"{stem}.npz") as z:
        lab = z["label"]
    if lab.shape != (H, W):
        raise ValueError(f"{stem}: mask label map {lab.shape} differs from {(H, W)}")
    bnd = np.zeros((H, W), bool)
    bnd[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    bnd[:, :-1] |= lab[:, 1:] != lab[:, :-1]
    bnd[1:] |= lab[1:] != lab[:-1]
    bnd[:-1] |= lab[1:] != lab[:-1]
    near = dist_to(bnd) <= 2.0 if bnd.any() else np.zeros((H, W), bool)
    clab, ids = CU.contours(raw)
    flat = clab.ravel()
    bshare = {int(k): float(v) for k, v in zip(ids, np.bincount(flat, weights=near.ravel().astype(float), minlength=flat.max() + 1)[ids]
                                               / np.maximum(np.bincount(flat, minlength=flat.max() + 1)[ids], 1))}
    P = R4.load_rho(stem)["pts"]
    qd = {}
    for r0, c0, cid, dr, dc in zip(P["pr"], P["pc"], P["contour"], P["dark_r"], P["dark_c"]):
        br, bc = int(np.clip(2 * r0 - dr, 0, H - 1)), int(np.clip(2 * c0 - dc, 0, W - 1))
        la, lb = lab[int(dr), int(dc)], lab[br, bc]
        if la and lb:
            qd.setdefault(int(cid), []).append(la != lb)
    qdiff = {k: float(np.mean(v)) for k, v in qd.items()}
    g8 = {r["t"]: r["cid"] for r in json.loads((R8G / f"{stem}.json").read_text())["pairs"]}
    out = {}
    for p in pairs:
        q = p["q"]
        a = lab[int(round(float(q["a_row"]))), int(round(float(q["a_col"])))]
        b = lab[int(round(float(q["b_row"]))), int(round(float(q["b_col"])))]
        cid = g8[p["t"]]
        out[p["t"]] = dict(sam_bshare=bshare.get(cid, float("nan")) if cid else float("nan"),
                           sam_qdiff=qdiff.get(cid, float("nan")) if cid else float("nan"),
                           sam_ends=float(a != b) if (a and b) else float("nan"))
    info = json.loads((SAM / "masks" / f"{stem}.npz.json").read_text())
    return dict(stem=stem, pairs=out, n_masks=int(lab.max()), unlabelled=float((lab == 0).mean()), seconds=info["seconds"])


def cmd_partD(a):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import phase8e as P8E
    import phase8f as P8F
    from edge_pipeline import shadow_score as SS
    T = labels()
    jobs = SRC.jobs_42() + SRC.jobs_38()
    D = {r["stem"]: r for r in pool(_d_one, [(s, t, T[(s, t)]) for s, t in jobs], a.workers)}
    F = {st: json.loads((F8F / f"{st}.json").read_text()) for _, st in jobs}
    for st, x in F.items():
        for r in x["pairs"]:
            if r.get("valid"):
                r["f"] = dict(r["f"], **D[st]["pairs"][r["t"]])
    names_d = SS.FEATURES + ("sam_bshare", "sam_qdiff", "sam_ends")
    S = dict(model=json.loads((SRC.ROOT.parent / "segmodel" / "model_record.json").read_text()),
             masks=dict(n_masks_median=float(np.median([r["n_masks"] for r in D.values()])), unlabelled_median=float(np.median([r["unlabelled"] for r in D.values()])),
                        seconds_median=float(np.median([r["seconds"] for r in D.values()]))), per_set={}, refit={})
    # cues on the hard edges vs shadows (Part B procedure)
    h8 = {}
    for _, st in jobs:
        for r in json.loads((R8H / f"{st}.json").read_text())["pairs"]:
            h8[(st, r["t"])] = r.get("p4", {}).get("cls") == "A"
    rows = [dict(stem=st, set="38" if s == SRC.FRESH_SET else "42", split=F[st]["split"], t=r["t"], type=r["type"], cls=r["cls"], w4=r["w4"],
                 hard=h8[(st, r["t"])], **D[st]["pairs"][r["t"]]) for s, st in jobs for r in F[st]["pairs"]]
    val_i = [r for r in rows if r["split"] == "val" and r["type"] == "i"]
    thr = {f"{f:g}": float(np.quantile([r["sam_bshare"] for r in val_i if fin(r["sam_bshare"])], 1 - f)) for f in (0.01, 0.05)}
    S["thresholds_bshare"] = thr
    L = ["# Phase 8i Part D: a class-agnostic segmentation model (SAM 2.1 hiera-small, CPU)", "",
         f"Model {S['model']['repo']} @ {S['model']['revision'][:12]}, licence {S['model']['license']}, weights SHA-256 `{S['model']['files']['model.safetensors'][:16]}…`. "
         f"Median masks per image {S['masks']['n_masks_median']:.0f}; median unlabelled share {S['masks']['unlabelled_median']:.3f}; median {S['masks']['seconds_median']:.0f} s per image on CPU."]
    for k in ("42", "38"):
        R = [r for r in rows if r["set"] == k]
        stems = sorted({r["stem"] for r in R})
        si = {s: i for i, s in enumerate(stems)}
        H_ = [r for r in R if r["hard"]]
        pos = [(si[r["stem"]], r["sam_bshare"]) for r in H_ if fin(r["sam_bshare"])]
        neg = [(si[r["stem"]], r["sam_bshare"]) for r in R if r["type"] == "i" and fin(r["sam_bshare"])]
        rec = {f: dict(n=sum(1 for r in H_ if fin(r["sam_bshare"]) and r["sam_bshare"] > t), w=float(sum(r["w4"] for r in H_ if fin(r["sam_bshare"]) and r["sam_bshare"] > t))) for f, t in thr.items()}
        ends = {}
        for grp, sel in (("shadow pairs", lambda r: r["type"] == "i"), ("chromatic m", lambda r: r["type"] == "m" and r["cls"] == "chromatic"),
                         ("lightness-like m", lambda r: r["type"] == "m" and r["cls"] == "lightness"), ("b pairs", lambda r: r["type"] == "b"),
                         ("hard material edges", lambda r: r["hard"])):
            X = [r for r in R if sel(r) and fin(r["sam_ends"])]
            n_all = sum(1 for r in R if sel(r))
            ends[grp] = dict(n=len(X), n_all=n_all, share=sum(r["sam_ends"] for r in X) / max(len(X), 1),
                             share_w=sum(r["w4"] * r["sam_ends"] for r in X) / max(sum(r["w4"] for r in X), 1e-12))
        S["per_set"][k] = dict(auc_bshare=P8E._auc_ci(pos, neg, len(stems)), coverage=len(pos) / max(len(H_), 1), recall=rec, ends=ends,
                               n_hard=len(H_), w_hard=float(sum(r["w4"] for r in H_)))
        e = S["per_set"][k]
        L += ["", f"## The {k}", "",
              f"Boundary share of the crossing contour, hard material edges ({len(H_)}) vs shadow pairs: AUC {e['auc_bshare']['value']:.3f} "
              f"[{e['auc_bshare']['ci95'][0]:.3f}, {e['auc_bshare']['ci95'][1]:.3f}] (coverage {e['coverage']:.2f}); recall at validated shadow FPR 1% / 5%: "
              f"{rec['0.01']['n']} ({rec['0.01']['w']:.1f}) / {rec['0.05']['n']} ({rec['0.05']['w']:.1f}) of weight {e['w_hard']:.1f}.", "",
              "| pairs | ends in different masks (count share) | weighted | pairs with both ends labelled |", "|---|---|---|---|"]
        for grp, x in ends.items():
            L.append(f"| {grp} | {x['share']:.3f} | {x['share_w']:.3f} | {x['n']} of {x['n_all']} |")
    # refit
    for kind in ("gbt", "lr"):
        for ver, names in (("v1", SS.FEATURES), ("v1+seg", names_d)):
            m, sc = P8F.cv(F, kind, names)
            tr, _ = P8F.folds_of(F)
            va = sorted(s for s, x in F.items() if x["split"] == "val")
            S["refit"][f"{ver}_{kind}"] = dict(train_oof=P8F.report(F, sc, tr, m["thresholds"]), val=P8F.report(F, sc, va, m["thresholds"]),
                                               importances=SS.importances(m["full"]))
    L += ["", "## Score refit (5-fold by image on train; val by the full model). Lightness-like m vs shadow pairs.", "",
          "| model | train out-of-fold AUC [CI] | val AUC [CI] | val recall @1 / 5 / 10% |", "|---|---|---|---|"]
    for key, e in S["refit"].items():
        L.append(f"| {key} | {e['train_oof']['auc']['value']:.3f} [{e['train_oof']['auc']['ci95'][0]:.3f}, {e['train_oof']['auc']['ci95'][1]:.3f}] | "
                 f"{e['val']['auc']['value']:.3f} [{e['val']['auc']['ci95'][0]:.3f}, {e['val']['auc']['ci95'][1]:.3f}] | "
                 + " / ".join(f"{e['val']['recall'][f]:.3f}" for f in ("0.01", "0.05", "0.1")) + " |")
    imp = S["refit"]["v1+seg_gbt"]["importances"]
    L += ["", "Trees importances with the segmentation features: " + ", ".join(f"{n} {v:.3f}" for n, v in sorted(imp.items(), key=lambda kv: -kv[1]))]
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "partD.json").write_text(txt)
    L.insert(1, "")
    L.insert(2, f"partD.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.")
    (OUT / "partD.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n, wk in (("h35g", 20), ("gridA", 24), ("evalA", 24), ("bundlesA", 20)):
        p = sub.add_parser(n)
        p.add_argument("--workers", type=int, default=wk)
    for n in ("partB",):
        sub.add_parser(n)
    for n in ("partC", "samprep", "partD"):
        p = sub.add_parser(n)
        p.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    dict(h35g=cmd_h35g, gridA=cmd_gridA, evalA=cmd_evalA, bundlesA=cmd_bundlesA, partB=cmd_partB, partC=cmd_partC, samprep=cmd_samprep, partD=cmd_partD)[a.cmd](a)


if __name__ == "__main__":
    main()
