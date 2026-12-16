#!/usr/bin/env python3
"""Check of taiwei_cui_084's shadow pairs by group (METRICS.md "Check of taiwei_cui_084's shadow pairs by group";
read-only; grader env, CPU).

    taskset -c 0-3 training/grade.sh tools/check084_groups.py [check]   # items 1-3
    taskset -c 0-3 training/grade.sh tools/check084_groups.py material  # follow-up: the dark end and the material term
    taskset -c 0-3 training/grade.sh tools/check084_groups.py material --config cfg3   # Part L2: configuration 3's optimum
                                       # (cap 20,000, the iterations study's snapshot) on configuration 3's loss inputs

Item 1: the upper-rail-line pairs' ends, patch footprints, pixel classes and patch medians against local ledge /
lit-paint / dark-blue references. Item 2: the minimum relaxation weight and detected-illumination-edge crossings along
the segments of the upper line, the lower band and the wall cast shadow, in the first run's bundle. Item 3: the median
share of the step left in R per group, for the network (step 14,000) and the per-image optimum.
Writes outputs/check084/ (check.json, pairs_upper.csv, segments.csv).
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
import phase7l as P7  # noqa: E402
import phase7m_part0 as P0  # noqa: E402

STEM = "taiwei_cui_084"
TS = 0.30
ARM = "illum_only_regions_v1"
OUT = CM.OUT / "check084"
ANN = CM.CODEBASE / "metrics" / "annotations" / f"{STEM}.json"
DIAG = PP.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs" / "phase8n" / "diag084" / "pairs.csv"

# ---- copied verbatim from prep-8n edge_pipeline/tools/phase8n_084.py (group rule and rail mask)
GROUPS = ("upper rail line", "lower rail band", "wall cast shadow", "steps")
OWNER_COUNTS = {"upper rail line": 51, "lower rail band": 33, "wall cast shadow": 6, "steps": 7}
RAIL = {"upper": dict(x=[0, 70, 530, 950, 1023], top=[-10, 0, 62, 126, 137], bot=[5, 15, 85, 146, 157]),
        "lower": dict(x=[0, 70, 530, 950, 1023], top=[161, 163, 181, 192, 194], bot=[200, 200, 205, 205, 205])}


def group_of(mx, my):
    if my < 0.129 * mx + 55:
        return GROUPS[0]
    if my < 230:
        return GROUPS[1]
    if mx >= 700 and my < 360:
        return GROUPS[2]
    return GROUPS[3]


def rail_mask(shape):
    H, W = shape
    yy = np.arange(H)[:, None]
    m = np.zeros(shape, bool)
    for r in RAIL.values():
        x = np.arange(W)
        top, bot = np.interp(x, r["x"], r["top"]), np.interp(x, r["x"], r["bot"])
        m |= (yy >= top[None, :]) & (yy <= bot[None, :])
    return m
# ---- end of the verbatim copy


GREY_BR = 0.8
DARK_BELOW = 0.5
WIN = 41
CLASSES = ("ledge", "rail_tube", "lit_paint", "dark_blue")


def classes(lI, rail, cx, cy):
    """Class map for the WIN × WIN window at (cx, cy): returns (window slice, labels dict of bool maps over the image
    window, m_blue)."""
    H, W = lI.shape[:2]
    h = WIN // 2
    y0, y1, x0, x1 = max(0, cy - h), min(H, cy + h + 1), max(0, cx - h), min(W, cx + h + 1)
    L = lI[y0:y1, x0:x1]
    grey = (L[..., 2] - L[..., 0]) < GREY_BR
    mean = L.mean(-1)
    m_blue = float(np.median(mean[~grey])) if (~grey).any() else float("nan")
    rl = rail[y0:y1, x0:x1]
    lab = dict(ledge=grey & ~rl, rail_tube=grey & rl, lit_paint=~grey & (mean >= m_blue - DARK_BELOW),
               dark_blue=~grey & (mean < m_blue - DARK_BELOW))
    return (y0, x0), L, lab, m_blue


def pixel_class(lI, rail, m_blue, rr, cc):
    L = lI[rr, cc]
    grey = (L[:, 2] - L[:, 0]) < GREY_BR
    mean = L.mean(-1)
    rl = rail[rr, cc]
    return dict(ledge=int((grey & ~rl).sum()), rail_tube=int((grey & rl).sum()),
                lit_paint=int((~grey & (mean >= m_blue - DARK_BELOW)).sum()), dark_blue=int((~grey & (mean < m_blue - DARK_BELOW)).sum()))


def seg_pixels(rec, H, W):
    T = float(np.hypot(rec["bx"] - rec["ax"], rec["by"] - rec["ay"]))
    m = max(int(np.ceil(2 * T)) + 1, 2)
    t = np.linspace(0, 1, m)
    xs = np.clip(np.rint(rec["ax"] + t * (rec["bx"] - rec["ax"])).astype(int), 0, W - 1)
    ys = np.clip(np.rint(rec["ay"] + t * (rec["by"] - rec["ay"])).astype(int), 0, H - 1)
    return ys, xs


def crossing(node_mask_img, ys, xs):
    H, W = node_mask_img.shape
    hit = np.zeros(len(ys), bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            hit |= node_mask_img[np.clip(ys + dy, 0, H - 1), np.clip(xs + dx, 0, W - 1)]
    return bool(hit.any())


def cmd_check():
    if str(CM.EDGE) not in sys.path:
        sys.path.insert(0, str(CM.EDGE))
    g = P7.grader("val", P0.TAUS, images=[STEM])
    from core import patches as PT  # the metrics package, on sys.path once the grader is built
    from edge_pipeline import config as CF
    from edge_pipeline import graph as GR
    from edge_pipeline import policy as PO
    Pcfg = g.cfg["patch"]
    valid = g.images[STEM]["valid"]
    lI = g.log_I[STEM].astype(np.float64)
    H, W = lI.shape[:2]
    rows = {}
    for nm, m in (("network", "unet_s14000"), ("optimum", "optimum")):
        rows[nm] = {r["rec"]["id"]: r for r in P0.tidy(g.grade({STEM: P0.log_R(m, STEM, g)})) if r["rec"]["kind"] == "i"}
    num = json.loads((CM.OUT / "report_first_run" / "numbers.json").read_text())["per_image"][STEM]
    for nm in rows:                                   # reproduction against the first-run report
        el = [r for r in rows[nm].values() if not r["J"][TS]["exclusions"]]
        got = dict(n=len(el), fail=sum(not r["J"][TS]["pass_wide"] for r in el))
        if got != {k: num[nm]["i"][k] for k in ("n", "fail")}:
            raise SystemExit(f"reproduction mismatch {nm}: {got}")
    AJ = json.loads(ANN.read_text())
    if (AJ["width"], AJ["height"]) != (W, H):
        raise SystemExit(f"annotation frame {AJ['width']}x{AJ['height']} differs from the grader image {W}x{H}")
    ann = {p["id"]: p for p in AJ["pairs"] if p.get("type") == "i"}
    diag = {r["pair_id"]: r["group"] for r in csv.DictReader(open(DIAG))}
    grp, coord_ok = {}, 0
    for pid, r in rows["network"].items():
        q = r["rec"]
        a = ann[pid]
        same = (a["A"]["x"], a["A"]["y"], a["B"]["x"], a["B"]["y"], a["A"]["r"], a["B"]["r"], a["lit_end"]) == \
            (q["ax"], q["ay"], q["bx"], q["by"], q["ar"], q["br"], q.get("lit_end"))
        coord_ok += same
        grp[pid] = group_of((q["ax"] + q["bx"]) / 2, (q["ay"] + q["by"]) / 2)
    counts = {G: sum(v == G for v in grp.values()) for G in GROUPS}
    if counts != OWNER_COUNTS:
        raise SystemExit(f"group counts {counts}")
    if any(diag.get(pid) != gname for pid, gname in grp.items()):
        raise SystemExit("group labels differ from diag084's pairs.csv")
    rail = rail_mask((H, W))

    # ---- item 1
    upper = []
    for pid in sorted(p for p in grp if grp[p] == GROUPS[0]):
        q = rows["network"][pid]["rec"]
        cx, cy = int(round((q["ax"] + q["bx"]) / 2)), int(round((q["ay"] + q["by"]) / 2))
        (y0, x0), L, lab, m_blue = classes(lI, rail, cx, cy)
        ref = {c: (np.median(L[lab[c]], axis=0).tolist() if lab[c].any() else None) for c in ("ledge", "lit_paint", "dark_blue")}
        ref_n = {c: int(lab[c].sum()) for c in ("ledge", "lit_paint", "dark_blue")}
        rec = dict(id=pid, lit_end=q.get("lit_end"), m_blue=m_blue, ref=ref, ref_n=ref_n, ends={})
        for e, (x, y, rad) in (("A", (q["ax"], q["ay"], q["ar"])), ("B", (q["bx"], q["by"], q["br"]))):
            rr, cc, n_total, n_inb = PT.patch_index(valid, x, y, rad, Pcfg)
            med = np.median(lI[rr, cc], axis=0)
            d = {c: (float(np.linalg.norm(med - np.asarray(ref[c]))) if ref[c] is not None else None) for c in ref}
            near = min((c for c in d if d[c] is not None), key=lambda c: d[c])
            rec["ends"][e] = dict(x=float(x), y=float(y), r=int(rad), size=f"{2 * int(rad) + 1}x{2 * int(rad) + 1}",
                                  centre=[int(x), int(y)], offset=[int(x) - float(x), int(y) - float(y)],
                                  n_valid=int(len(rr)), n_total=int(n_total), counts=pixel_class(lI, rail, m_blue, rr, cc),
                                  median=med.tolist(), dist=d, nearest=near)
        upper.append(rec)

    # ---- item 2
    z = np.load(CM.BUNDLES / ARM / f"{STEM}.npz")
    CM.read_bundle(ARM, STEM)                                   # content-hash check
    G = GR.EdgeGraph.from_arrays(z)
    cfg = CF.load(CM.EDGE / "configs" / f"{ARM}.yaml")
    if cfg.policy.band != "fixed" or cfg.policy.extra_material:
        raise SystemExit("this policy needs aux inputs; not handled")
    a, sup = PO.illum_a(G, cfg.policy, None)
    w = z["w"].astype(np.float64)
    if not np.all(w[G.rr[a > 0], G.cc[a > 0]] < 1):
        raise SystemExit("a relaxing node has w = 1")
    img = lambda sel: G.raster(sel, False, bool)
    M_ill = img(a > 0)
    M_sup = img(sup)
    M_mat = img(G.labels["p_mat"] >= 0.5)
    segs = []
    for pid in sorted(grp):
        if grp[pid] == GROUPS[3]:
            continue
        q = rows["network"][pid]["rec"]
        ys, xs = seg_pixels(q, H, W)
        segs.append(dict(id=pid, group=grp[pid], n_samples=len(ys), w_min=float(w[ys, xs].min()),
                         illum_edge_crosses=crossing(M_ill, ys, xs), suppressed_step_crosses=crossing(M_sup, ys, xs),
                         material_node_crosses=crossing(M_mat, ys, xs)))

    # ---- item 3
    share = {}
    for gname in GROUPS:
        share[gname] = {}
        for nm in ("network", "optimum"):
            v = [1.0 - r["rec"]["alpha"] for pid, r in rows[nm].items() if grp[pid] == gname and np.isfinite(r["rec"]["alpha"])]
            share[gname][nm] = dict(n=len(v), median=float(np.median(v)) if v else None,
                                    q25=float(np.percentile(v, 25)) if v else None, q75=float(np.percentile(v, 75)) if v else None)

    seg_sum = {}
    for gname in GROUPS[:3]:
        S = [s for s in segs if s["group"] == gname]
        wm = np.array([s["w_min"] for s in S])
        seg_sum[gname] = dict(n=len(S), w_min_median=float(np.median(wm)), w_min_min=float(wm.min()), w_min_max=float(wm.max()),
                              n_w_min_below_0_5=int((wm < 0.5).sum()), n_w_min_eq_1=int((wm >= 1).sum()),
                              n_illum_edge_crosses=sum(s["illum_edge_crosses"] for s in S),
                              n_suppressed_step_crosses=sum(s["suppressed_step_crosses"] for s in S),
                              n_material_node_crosses=sum(s["material_node_crosses"] for s in S))
    up_sum = {}
    for e in ("A", "B"):
        up_sum[e] = dict(nearest={c: sum(u["ends"][e]["nearest"] == c for u in upper) for c in ("ledge", "lit_paint", "dark_blue")},
                         patches_with_ledge=sum(u["ends"][e]["counts"]["ledge"] > 0 for u in upper),
                         ledge_pixels_total=sum(u["ends"][e]["counts"]["ledge"] for u in upper),
                         patches_with_rail_tube=sum(u["ends"][e]["counts"]["rail_tube"] > 0 for u in upper),
                         offsets_nonzero=sum(any(o != 0 for o in u["ends"][e]["offset"]) for u in upper),
                         sizes=sorted({u["ends"][e]["size"] for u in upper}),
                         n_valid_min=min(u["ends"][e]["n_valid"] for u in upper))
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(stem=STEM, coords_equal_annotation=f"{coord_ok}/{len(grp)}", group_counts=counts, upper_summary=up_sum,
               segment_summary=seg_sum, share_left_in_R=share, upper=upper, segments=segs,
               params=dict(grey_BR=GREY_BR, dark_below=DARK_BELOW, window=WIN))
    (OUT / "check.json").write_text(json.dumps(res, indent=1, default=float))
    with open(OUT / "pairs_upper.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "lit_end", "end", "x", "y", "r", "patch", "offset", "n_valid", "ledge_px", "rail_tube_px", "lit_paint_px",
                     "dark_blue_px", "median_logR", "median_logG", "median_logB", "d_ledge", "d_lit_paint", "d_dark_blue", "nearest",
                     "ref_ledge", "ref_lit_paint", "ref_dark_blue"])
        f3 = lambda v: "" if v is None else " ".join(f"{x:.2f}" for x in v)
        f1 = lambda v: "" if v is None else f"{v:.2f}"
        for u in upper:
            for e in ("A", "B"):
                E = u["ends"][e]
                wr.writerow([u["id"], u["lit_end"], e, E["x"], E["y"], E["r"], E["size"], f"{E['offset'][0]:g},{E['offset'][1]:g}", E["n_valid"],
                             *[E["counts"][c] for c in CLASSES], *[f"{v:.2f}" for v in E["median"]],
                             *[f1(E["dist"][c]) for c in ("ledge", "lit_paint", "dark_blue")], E["nearest"],
                             f3(u["ref"]["ledge"]), f3(u["ref"]["lit_paint"]), f3(u["ref"]["dark_blue"])])
    with open(OUT / "segments.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(segs[0]))
        wr.writeheader()
        wr.writerows(segs)
    print(json.dumps({k: v for k, v in res.items() if k not in ("upper", "segments")}, indent=1, default=float), flush=True)
    for f in ("check.json", "pairs_upper.csv", "segments.csv"):
        print(f, CM.sha256(OUT / f), flush=True)


def region_of(lab, rr, cc, cx, cy):
    ids, cnt = np.unique(lab[rr, cc], return_counts=True)
    top = ids[cnt == cnt.max()]
    return int(top[0]) if len(top) == 1 else int(lab[cy, cx])


C3B = CM.EDGE / "outputs" / "phase7m" / "bundles" / "illum_only_regions_v3_soft_b4_g0.5"
C3X = CM.OUT / "phase7m" / "M" / "iters_cfg3" / "cap_20000"


def cmd_material(config="base"):
    """Follow-up: the dark end and the material term (METRICS.md, same section, "Follow-up"); with config cfg3, Part L2's
    first item: configuration 3's optimum at cap 20,000 on configuration 3's loss inputs (no network: it was trained on
    the base)."""
    g = P7.grader("val", P0.TAUS, images=[STEM])
    from core import patches as PT
    Pcfg, valid = g.cfg["patch"], g.images[STEM]["valid"]
    rows = {}
    if config == "cfg3":
        li = CM.loss_inputs(str(C3B), STEM)
        x = np.load(C3X / f"{STEM}.npz")["x"].astype(np.float64)
        lR = g.log_I[STEM] - (x[0][..., None] * li["n"].astype(np.float64) + x[1][..., None] * (np.ones(3) / np.sqrt(3)))
        rows["optimum"] = {r["rec"]["id"]: r for r in P0.tidy(g.grade({STEM: lR})) if r["rec"]["kind"] == "i"}
    else:
        for nm, m in (("network", "unet_s14000"), ("optimum", "optimum")):
            rows[nm] = {r["rec"]["id"]: r for r in P0.tidy(g.grade({STEM: P0.log_R(m, STEM, g)})) if r["rec"]["kind"] == "i"}
        num = json.loads((CM.OUT / "report_first_run" / "numbers.json").read_text())["per_image"][STEM]
        for nm in rows:
            el = [r for r in rows[nm].values() if not r["J"][TS]["exclusions"]]
            if dict(n=len(el), fail=sum(not r["J"][TS]["pass_wide"] for r in el)) != {k: num[nm]["i"][k] for k in ("n", "fail")}:
                raise SystemExit(f"reproduction mismatch {nm}")
        li = CM.loss_inputs(ARM, STEM)
    lab, el = li["regions"], li["eligible"]
    n_el = np.bincount(lab[el].ravel(), minlength=int(lab.max()) + 1)
    out = []
    first = next(iter(rows))
    for pid in sorted(rows[first]):
        q = rows[first][pid]["rec"]
        gname = group_of((q["ax"] + q["bx"]) / 2, (q["ay"] + q["by"]) / 2)
        lit = q.get("lit_end")
        if lit not in ("A", "B"):
            raise SystemExit(f"{pid}: lit end {lit!r}")
        ends = {}
        for e, (x, y, rad) in (("A", (q["ax"], q["ay"], q["ar"])), ("B", (q["bx"], q["by"], q["br"]))):
            rr, cc, _, _ = PT.patch_index(valid, x, y, rad, Pcfg)
            ends[e] = dict(rr=rr, cc=cc, region=region_of(lab, rr, cc, int(x), int(y)))
        dk = "B" if lit == "A" else "A"
        D, Lt = ends[dk], ends[lit]
        rr, cc = D["rr"], D["cc"]
        n = len(rr)
        cnt = {k: int(li[k][rr, cc].sum()) for k in ("band", "sky", "saturated", "small")}
        n_elig = int(el[rr, cc].sum())
        reg_in = bool(n_el[D["region"]] > 0)
        own = reg_in and D["region"] != Lt["region"]
        if n - n_elig > n / 2:
            cls = "dark end excluded"
        elif D["region"] != Lt["region"] and reg_in:
            cls = "own anchored region"
        elif D["region"] == Lt["region"]:
            cls = "lit end's region, included"
        else:
            cls = "other"
        out.append(dict(id=pid, group=gname, lit_end=lit, dark_patch_px=n, dark_in_strip=cnt["band"],
                        dark_in_sky=cnt["sky"], dark_in_saturated=cnt["saturated"], dark_in_small=cnt["small"],
                        dark_eligible=n_elig, dark_region=D["region"], lit_region=Lt["region"],
                        dark_region_in_term=reg_in, dark_region_eligible_px=int(n_el[D["region"]]), dark_own_anchor=own, cls=cls,
                        **{f"left_in_R_{nm}": (1.0 - rows[nm][pid]["rec"]["alpha"]) for nm in rows},
                        **{f"pass_tstar_{nm}": (None if rows[nm][pid]["J"][TS]["exclusions"] else bool(rows[nm][pid]["J"][TS]["pass_wide"]))
                           for nm in rows}))
    CLS = ("dark end excluded", "own anchored region", "lit end's region, included", "other")
    med = lambda v: float(np.median(v)) if v else None
    summ = {}
    for gname in GROUPS + ("all",):
        R = [o for o in out if gname == "all" or o["group"] == gname]
        summ[gname] = dict(n=len(R), dark_patches_with_strip_px=sum(o["dark_in_strip"] > 0 for o in R),
                           dark_strip_px_median=med([o["dark_in_strip"] for o in R]),
                           dark_region_in_term=sum(o["dark_region_in_term"] for o in R), dark_own_anchor=sum(o["dark_own_anchor"] for o in R),
                           by_class={c: dict(n=sum(o["cls"] == c for o in R),
                                             **{f"median_left_in_R_{nm}": med([o[f"left_in_R_{nm}"] for o in R if o["cls"] == c
                                                                               and np.isfinite(o[f"left_in_R_{nm}"])]) for nm in rows},
                                             **{f"fail_tstar_{nm}": sum(o["cls"] == c and o[f"pass_tstar_{nm}"] is False for o in R) for nm in rows})
                                     for c in CLS})
    OUT.mkdir(parents=True, exist_ok=True)
    sfx = "" if config == "base" else f"_{config}"
    (OUT / f"material{sfx}.json").write_text(json.dumps(dict(stem=STEM, arm=ARM if config == "base" else str(C3B), config=config,
                                                             loss_inputs_content_hash=li["content_hash"], summary=summ, pairs=out),
                                                        indent=1, default=float))
    with open(OUT / f"material{sfx}.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    print(json.dumps(summ, indent=1, default=float), flush=True)
    for f in (f"material{sfx}.json", f"material{sfx}.csv"):
        print(f, CM.sha256(OUT / f), flush=True)


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="check", choices=("check", "material"))
    ap.add_argument("--config", default="base", choices=("base", "cfg3"))
    a = ap.parse_args()
    cmd_check() if a.cmd == "check" else cmd_material(a.config)


if __name__ == "__main__":
    main()
