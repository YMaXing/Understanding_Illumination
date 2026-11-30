#!/usr/bin/env python3
"""Phase 7g Part D grading (grader env; METRICS.md "Phase 7g").

    taskset -c 0-3 training/grade.sh tools/phase7g_grade.py six       # the 8 configurations on the 6 images; positive signal
    taskset -c 0-3 training/grade.sh tools/phase7g_grade.py all80     # the confirmation run (if it ran)

Per configuration (Phase 7f items, plus): shadow-pair failures split into fallback (ends in different S2 regions) /
unrelaxed (min w on the segment ≥ 0.5) / residual; the share of shadow pairs whose nearest used sample within 3 px used the
patch fallback, and the share with none within 3 px. Against trivial, the Phase 7f stage-1 best and the old term.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
from training import grade as GR  # noqa: E402
import phase7d_grade as PG  # noqa: E402
import phase7f_grade as FG  # noqa: E402

OUT = CM.OUT / "phase7g"
SIX = FG.SIX
ORDER = ["Va16", "Va", "Vb16", "Vb", "illum_only"]           # addendum 4 tie rule: cap 16 over cap 30, then V-a over V-b


def shadow_breakdown(rule, X, stems, G, st, run_dir):
    from scipy.spatial import cKDTree
    imgs = {s: FG.Img(rule, s, G.log_I[s]) for s in stems}
    res = G.grade({s: G.log_I[s] - imgs[s].logL(X[s]) for s in stems})
    rows = [r for r in PG.compact(res) if r["eligible"] and r["kind"] == "i"]
    cls = {"fallback": 0, "unrelaxed": 0, "residual": 0}
    near = {"fallback": 0, "strip": 0, "none": 0}
    for s in stems:
        z = np.load(run_dir / f"{s}_samples.npz")
        used = z["omega"] > 0
        tree = cKDTree(np.c_[z["cy"][used], z["cx"][used]]) if used.any() else None
        kinds = z["kind"][used]
        for r in [r for r in rows if r["image"] == s]:
            px, py, xs, ys = imgs[s].seg(r)
            if r["fail"]:
                if not st[(r["image"], r["id"])]:
                    cls["fallback"] += 1
                elif imgs[s].w[ys, xs].min() >= 0.5:
                    cls["unrelaxed"] += 1
                else:
                    cls["residual"] += 1
            if tree is None:
                near["none"] += 1
                continue
            dd, ii = tree.query(np.c_[ys, xs])
            j = int(np.argmin(dd))
            if dd[j] > 3.0:
                near["none"] += 1
            else:
                near["fallback" if kinds[ii[j]] == "fallback" else "strip"] += 1
    n = max(len(rows), 1)
    nf = max(sum(cls.values()), 1)
    return dict(failures=cls, failure_shares={k: v / nf for k, v in cls.items()}, n_pairs=len(rows),
                nearest_sample=near, share_fell_back=near["fallback"] / n, share_no_sample=near["none"] / n)


def band16_collateral(rule, X, stems, G, st):
    """Addendum: share of eligible m pairs whose crossing (the Part D edge point) lies within 18 px of a relaxed node of a
    σ* = 16 contour (from the σ sidecar), and those pairs' failure rate. 0 for the reference band."""
    from scipy.ndimage import distance_transform_edt
    from training import matinputs as MI
    SIDE = {"Va": "illum_only_regions_v1_adaptive", "Vb": "illum_only_regions_v1_scorerelax_fpr0.1_adaptive",
            "Va16": "illum_only_regions_v1_adaptive_cap16", "Vb16": "illum_only_regions_v1_scorerelax_fpr0.1_adaptive_cap16"}
    imgs = {s: FG.Img(rule, s, G.log_I[s]) for s in stems}
    res = G.grade({s: G.log_I[s] - imgs[s].logL(X[s]) for s in stems})
    rows = [r for r in PG.compact(res) if r["eligible"] and r["kind"] == "m"]
    inside, fail_in = 0, 0
    for s in stems:
        if rule not in SIDE:
            continue
        rr_c = {int(k): float(v) for k, v in json.loads((CM.EDGE / "outputs" / "phase7g" / "sigma" / SIDE[rule] / f"{s}.json").read_text())["r"].items()}
        b = MI.read(rule, s)
        g = b["graph"]
        H, W = b["w"].shape
        pm = np.zeros((H, W), bool)
        mm = g["p_mat"] >= 0.5
        pm[g["rr"][mm], g["cc"][mm]] = True
        dmat = distance_transform_edt(~pm) if pm.any() else np.full((H, W), np.inf)
        rel_all = (g["p_illum"] >= 0.5) & ~(dmat[g["rr"], g["cc"]] <= 2.0)
        inside_map = np.zeros((H, W), bool)                     # addendum 4: within r + 2 of a relaxed node of a contour with r ≥ 16
        for rv in sorted({v for v in rr_c.values() if v >= 16}):
            sel = rel_all & np.isin(g["step_contour_id"], [c for c, v in rr_c.items() if v == rv])
            if sel.any():
                m_ = np.zeros((H, W), bool)
                m_[g["rr"][sel], g["cc"][sel]] = True
                inside_map |= distance_transform_edt(~m_) <= rv + 2
        d16 = np.where(inside_map, 0.0, np.inf)
        for r in [r for r in rows if r["image"] == s]:
            x, y = imgs[s].crossing(r)
            if d16[int(np.clip(round(y), 0, H - 1)), int(np.clip(round(x), 0, W - 1))] <= 18.0:
                inside += 1
                fail_in += int(r["fail"])
    return dict(n_m=len(rows), inside_16px_band=inside, share=inside / max(len(rows), 1), fail_rate_inside=(fail_in / inside) if inside else None)


def reach_and_bands(rule, run_dir, D):
    """Addendum 3: the strip reach (mean depth, share reaching D) and the fallback share; addendum 2 item 5: the band-width
    distribution and the share of pixels with w < 1 against the reference, on the 6 images."""
    from training import matinputs as MI
    dep, full, used_n, fb = [], [], 0, 0
    for s in SIX:
        z = np.load(run_dir / f"{s}_samples.npz")
        used = z["omega"] > 0
        st_ = used & (z["kind"] == "strip")
        used_n += int(used.sum())
        fb += int((used & (z["kind"] == "fallback")).sum())
        if "depth_plus" in z.files:
            dep += list((z["depth_plus"][st_] + z["depth_minus"][st_]) / 2.0)
            full += list((z["depth_plus"][st_] >= D) & (z["depth_minus"][st_] >= D))
    rhist, w_new, w_ref = {}, [], []
    SIDE = {"Va": "illum_only_regions_v1_adaptive", "Vb": "illum_only_regions_v1_scorerelax_fpr0.1_adaptive",
            "Va16": "illum_only_regions_v1_adaptive_cap16", "Vb16": "illum_only_regions_v1_scorerelax_fpr0.1_adaptive_cap16"}
    for s in SIX:
        if rule in SIDE:
            for v in json.loads((CM.EDGE / "outputs" / "phase7g" / "sigma" / SIDE[rule] / f"{s}.json").read_text())["r"].values():
                rhist[int(v)] = rhist.get(int(v), 0) + 1
        w_new.append(float((MI.read(rule, s)["w"] < 1).mean()))
        w_ref.append(float((MI.read("illum_only", s)["w"] < 1).mean()))
    return dict(strip_mean_depth=float(np.mean(dep)) if dep else None, strip_share_reaching_D=float(np.mean(full)) if full else None,
                fallback_share=fb / max(used_n, 1), used_samples=used_n, band_r_hist=dict(sorted(rhist.items())),
                relaxed_pixel_share=float(np.mean(w_new)), relaxed_pixel_share_reference=float(np.mean(w_ref)))


def name_key(nm, split):
    rule, D, mode = nm.split("__")
    cap = 0 if rule.endswith("16") else 1
    rel = 0 if rule.startswith("Va") else (1 if rule.startswith("Vb") else 2)
    return (split, cap, rel, int(D[1:]), 0 if mode == "clip" else 1)


def cmd_six(a):
    st = PG.region_status()
    classes, metal = GR.m_classes_and_metal(CM.OUT / "phase7" / "m_classes_metal.json")
    G = FG.grader(SIX)
    triv = G.grade({s: G.log_I[s] for s in SIX})
    S1 = json.loads((CM.OUT / "phase7f" / "stage1.json").read_text())
    E7 = json.loads((CM.OUT / "phase7e" / "grade.json").read_text())["runs"]
    out = dict(trivial=dict(headline=GR.headline(triv), E=PG.d1(PG.compact(triv))),
               phase7f_best=dict(name=S1["top3"][0], headline=S1["configs"][S1["top3"][0]]["headline"], E=S1["configs"][S1["top3"][0]]["E"]),
               old_term={f"lam{l}": dict(headline=E7[f"an_bg__lam{l}__i"]["headline"]) for l in (3, 10)}, configs={})
    for d in sorted((OUT / "runs").glob("*")):
        if not d.is_dir() or not all((d / f"{s}.json").exists() for s in SIX):
            continue
        rule = d.name.split("__")[0]
        X, recs = FG.load_run(d, SIX)
        ev = FG.evaluate(rule, X, SIX, {"six": (G, SIX)}, st, classes, metal)["six"]
        ev["shadow"] = shadow_breakdown(rule, X, SIX, G, st, d)
        ev["band16_collateral_m"] = band16_collateral(rule, X, SIX, G, st)
        ev["reach_bands"] = reach_and_bands(rule, d, int(d.name.split("__")[1][1:]))
        ev["convergence"] = dict(FG.conv({s: dict(r, samples=dict(used=r["samples"]["used"], fallback=r["samples"]["fallback"],
                                                                  points=r["samples"]["total"]), normal_angle_cached_vs_fitted=dict(share_gt45=None))
                                          for s, r in recs.items()}), samples={k: int(sum(r["samples"][k] for r in recs.values()))
                                                                                for k in ("total", "used", "strip", "fallback", "dropped")})
        ev["trajectory"] = FG.trajectory(d, rule, SIX, G, recs)
        out["configs"][d.name] = ev
        h = ev["headline"]
        print(d.name, "Split %.3f ER_i %.3f ER_m %.3f leak %.3f | E_i med %.3f | fail split %s | fell back %.2f none %.2f | tol %d/6 | reach %s" % (
            h["split"]["value"], h["ER_i"]["value"], h["ER_m"]["value"], h["leak"]["value"], ev["E"]["E_i"]["median"],
            ev["shadow"]["failures"], ev["shadow"]["share_fell_back"], ev["shadow"]["share_no_sample"], ev["convergence"]["tol_met"],
            {k: (round(v, 3) if isinstance(v, float) else v) for k, v in ev["reach_bands"].items() if k != "band_r_hist"}), flush=True)
    best = min(out["configs"], key=lambda k: name_key(k, out["configs"][k]["headline"]["split"]["value"]))
    out["best"] = best
    out["positive_signal"] = bool(out["configs"][best]["headline"]["split"]["value"] < 0.50)
    (OUT / "six.json").write_text(json.dumps(out, indent=1, default=float))
    print("best", best, out["configs"][best]["headline"]["split"]["value"], "positive signal", out["positive_signal"],
          "| trivial", out["trivial"]["headline"]["split"]["value"], "| 7f best", out["phase7f_best"]["headline"]["split"]["value"])


def cmd_all80(a):
    six = json.loads((OUT / "six.json").read_text())
    FG.OUT = OUT                                                    # stage2_eval reads runs from OUT / "runs"
    out = FG.stage2_eval([six["best"]], "phase7g-80")
    (OUT / "all80.json").write_text(json.dumps(out, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["six", "all80"])
    a = ap.parse_args()
    {"six": cmd_six, "all80": cmd_all80}[a.cmd](a)


if __name__ == "__main__":
    main()
