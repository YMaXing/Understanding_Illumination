#!/usr/bin/env python3
"""Phase 8r (parallel; CPU only; no decomposition): why Phase 8o's θ beats θ on Phase 8p's step. Definitions: METRICS.md
"Phase 8r (parallel)". Outputs under outputs/phase8r/.

    edge_pipeline/run_cpu.sh tools/phase8r.py feat [--workers 12]   # θ under every recipe for Phase 8p's 144 contours
    edge_pipeline/run_cpu.sh tools/phase8r.py run                   # gates, cells, contour-set component, report
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase8b_regions import pool  # noqa: E402
import phase8p as P8P  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

OUT = SRC.OUT / "phase8r"
FEAT = OUT / "theta"
L8P = SRC.OUT / "phase8p" / "labelled.csv"
L8P_SHA = "0ba2756e808c0d1bac2e33067259e720fb7afa445aa6b3367dc9ad59558c7de8"
F8O = SRC.OUT / "phase8o" / "features"
V1 = SRC.OUT / "bundles" / "working_default_regions_v1"
GEOMS = ("pf_m", "pf_g", "pn_m", "pn_g", "sf", "sn", "pf_m_dark")
CELLS = {
    "8p": "pf_m|mean|img",
    "F_N": "pf_m|mean|local", "F_STAT": "pf_m|median|img", "F_DIST": "pn_m|mean|img", "F_SHAPE": "sf|mean|img",
    "F_SIDE": "pf_g|mean|img", "F_DISTxSHAPE": "sn|mean|img",
    "8o": "sn|median|local",
    "R_N": "sn|median|img", "R_STAT": "sn|mean|local", "R_DIST": "sf|median|local", "R_SHAPE": "pn_g|median|local",
    "R_DISTxSHAPE": "pf_g|median|local",
    "DARK": "pf_m_dark|mean|img",
}
FORWARD = ("F_N", "F_STAT", "F_DIST", "F_SHAPE", "F_SIDE", "F_DISTxSHAPE")
REVERSE = ("R_N", "R_STAT", "R_DIST", "R_SHAPE", "R_DISTxSHAPE")


def read_8p():
    if file_sha256(L8P) != L8P_SHA:
        raise SystemExit("phase8p labelled.csv differs from its recorded SHA-256")
    with open(L8P, newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        if r["evaluated"] != "True":
            continue
        out.append(dict(stem=r["stem"], cid=int(r["cid"]), label=r["label"], grp=r["grp"], cluttered=r["cluttered"] == "True",
                        theta_8p=float(r["theta"]), theta_8o_cached=float(r["theta_8o"]),
                        combined=float(r["combined"]), abs_z_c=float(r["abs_z_c"]), m_sector=float(r["m_sector"])))
    return out


# ---------------------------------------------------------------- label-free θ under every recipe
def _feat_one(job):
    import cv2
    cv2.setNumThreads(1)
    SRC.ie_path()
    import common as C
    import importance as IM
    from edge_pipeline import adapters as AD
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import cues as CU
    from edge_pipeline import regions_v4 as R4
    from edge_pipeline import theta_recipes_8r as TR
    from edge_pipeline.provenance import LOCK
    setname, stem, cids = job
    ev, _, _ = AD.load(setname, stem)
    img = C.load_rgb(AD.image_inputs(setname, stem)["image"])
    p, valid = C.log_rgb(img), C.valid_mask(img)
    isd = BR.read_bundle(V1, stem, expect_env_hash=file_sha256(LOCK))["isd"].astype(np.float64)
    lab, _ = CU.contours(ev.get("step.raw"))
    L4 = IM.smooth(IM.lum(img), 4)
    gy, gx = np.gradient(L4.astype(np.float64))
    n_img = np.array(json.loads((P8P.FEAT / f"{stem}.json").read_text())["image"]["n"])
    n_loc = TR.local_n(lab, isd, cids)
    Pq = R4.load_rho(stem)["pts"]
    sides = {g: {} for g in GEOMS}
    gate = dict(points=0, dark_mismatch=0)
    for c in cids:
        m = Pq["contour"] == c
        pts = list(zip(Pq["pr"][m].tolist(), Pq["pc"][m].tolist()))
        dark = Pq["depth"][m] < 0
        for g, o, sd in (("pf_m", 12.0, "median"), ("pf_g", 12.0, "gradient"), ("pn_m", 7.5, "median"), ("pn_g", 7.5, "gradient")):
            B, D, k, dks = TR.patch_sides(p, valid, gy, gx, pts, o, sd)
            sides[g][c] = (B, D) if k and len(B) >= TR.PATCH_MIN_PX and len(D) >= TR.PATCH_MIN_PX else None
            if g == "pf_m":
                stored = list(zip(Pq["dark_r"][m].tolist(), Pq["dark_c"][m].tolist()))
                gate["points"] += len(stored)
                gate["dark_mismatch"] += sum(1 for a, b in zip(dks, stored) if a is None or tuple(a) != tuple(b))
        pd_ = [q for q, f in zip(pts, dark) if f]
        B, D, k, _ = TR.patch_sides(p, valid, gy, gx, pd_, 12.0, "median") if pd_ else (None, None, 0, [])
        sides["pf_m_dark"][c] = (B, D) if k and len(B) >= TR.PATCH_MIN_PX and len(D) >= TR.PATCH_MIN_PX else None
        sides.setdefault("_pts", {})[c] = dict(n_pts=len(pts), n_dark_pts=int(dark.sum()))
    counts = {}
    for g, (a, b) in (("sf", (8.0, 16.0)), ("sn", (3.0, 12.0))):
        s, cnt = TR.strip_sides(p, valid, lab, cids, L4, a, b)
        sides[g] = s
        counts[g] = cnt
    out = {}
    for c in cids:
        rec = dict(n_pts=sides["_pts"][c]["n_pts"], n_dark_pts=sides["_pts"][c]["n_dark_pts"],
                   strip_px={g: list(counts[g].get(c, (0, 0))) for g in ("sf", "sn")})
        for g in GEOMS:
            for stat in ("mean", "median"):
                for nn, nv in (("img", n_img), ("local", n_loc.get(c))):
                    k = f"{g}|{stat}|{nn}"
                    sd = sides[g].get(c)
                    rec[k] = TR.theta(TR.step(sd[0], sd[1], stat), nv) if sd is not None and nv is not None else float("nan")
        out[str(c)] = rec
    FEAT.mkdir(parents=True, exist_ok=True)
    (FEAT / f"{stem}.json").write_text(json.dumps(dict(stem=stem, gate=gate, contours=out), default=float))
    return dict(stem=stem, **gate)


def cmd_feat(a):
    rows = read_8p()
    by = {}
    for r in rows:
        by.setdefault(r["stem"], []).append(r["cid"])
    sets = {st: s for s, st in SRC.jobs_42() + SRC.jobs_38()}
    res = pool(_feat_one, [(sets[st], st, sorted(c)) for st, c in sorted(by.items())], a.workers)
    man = {r["stem"]: file_sha256(FEAT / f"{r['stem']}.json") for r in sorted(res, key=lambda r: r["stem"])}
    (FEAT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(dict(images=len(res), points=sum(r["points"] for r in res), dark_mismatch=sum(r["dark_mismatch"] for r in res),
                          manifest_sha256=file_sha256(FEAT / "manifest.json")), indent=1))


# ---------------------------------------------------------------- analysis
def load_rows():
    man = json.loads((FEAT / "manifest.json").read_text())
    T = {}
    for st, sha in man.items():
        if file_sha256(FEAT / f"{st}.json") != sha:
            raise SystemExit(f"{st}: θ file differs from its manifest")
        T[st] = json.loads((FEAT / f"{st}.json").read_text())
    rows = read_8p()
    for r in rows:
        t = T[r["stem"]]["contours"][str(r["cid"])]
        r |= {k: t[v] for k, v in CELLS.items()}
        r["n_pts"], r["n_dark_pts"], r["strip_px"] = t["n_pts"], t["n_dark_pts"], t["strip_px"]
        r["in132"] = bool(np.isfinite(r["theta_8o_cached"]))
    gate = dict(points=sum(x["gate"]["points"] for x in T.values()), dark_mismatch=sum(x["gate"]["dark_mismatch"] for x in T.values()))
    return rows, gate


SUBS = {
    "not cluttered": lambda r: not r["cluttered"],
    "cluttered": lambda r: r["cluttered"],
    "all": lambda r: True,
    "the 42, not cluttered": lambda r: not r["cluttered"] and r["grp"] == "42",
    "the 38, not cluttered": lambda r: not r["cluttered"] and r["grp"] == "38",
}


def cell_table(R, keys, ref="8p"):
    out = {}
    for k in keys:
        out[k] = {}
        for nm, sel in SUBS.items():
            X = [r for r in R if sel(r)]
            Xd = [r for r in X if np.isfinite(r[k]) and np.isfinite(r[ref])]
            e = dict(auc=P8P.auc_ci(Xd, k), n_undefined=len(X) - len(Xd))
            if k != ref:
                e["vs_ref"] = P8P.diff_ci(Xd, k, ref)
            out[k][nm] = e
    return out


def cmd_run(a):
    rows, pgate = load_rows()
    R132 = [r for r in rows if r["in132"]]
    # parity gates
    d8o = max(abs(r["8o"] - r["theta_8o_cached"]) for r in R132)
    d8p = max(abs(r["8p"] - r["theta_8p"]) for r in rows)
    a8o = P8P.auc_ci([r for r in R132 if not r["cluttered"]], "8o")
    a8p = P8P.auc_ci([r for r in rows if not r["cluttered"]], "8p")
    G = dict(theta_8o_max_abs_diff=d8o, theta_8p_max_abs_diff=d8p, auc_8o_121=a8o["value"], n_121=[a8o["n_pos"], a8o["n_neg"]],
             auc_8p_144_nc=a8p["value"], n_144_nc=[a8p["n_pos"], a8p["n_neg"]], patch_centres=pgate,
             pass_=bool(d8o <= 1e-9 and d8p <= 1e-9 and round(a8o["value"], 3) == 0.674 and round(a8p["value"], 3) == 0.570
                        and pgate["dark_mismatch"] == 0))
    (OUT).mkdir(parents=True, exist_ok=True)
    if not G["pass_"]:
        (OUT / "gates.json").write_text(json.dumps(G, indent=1, default=float))
        print(json.dumps(G, indent=1, default=float))
        raise SystemExit("parity gate failed: stop and report")
    # contour-set component
    cs = {nm: dict(on_144=P8P.auc_ci([r for r in rows if sel(r)], "theta_8p"), on_132=P8P.auc_ci([r for r in R132 if sel(r)], "theta_8p"))
          for nm, sel in SUBS.items()}
    excl = [dict(stem=r["stem"], cid=r["cid"], label=r["label"], grp=r["grp"], cluttered=r["cluttered"], strip_px_3_12=r["strip_px"]["sn"])
            for r in rows if not r["in132"]]
    T = cell_table(R132, ["8p", "8o"] + list(FORWARD) + list(REVERSE))
    gap = T["8o"]["not cluttered"]["vs_ref"]
    rec = {}
    for k in FORWARD:
        e = T[k]
        elig = all(e[nm]["n_undefined"] == 0 for nm in ("not cluttered",)) and all(np.isfinite(r[k]) for r in R132)
        g = e["not cluttered"]["vs_ref"]["value"]
        rec[k] = dict(recovery=g, share=g / gap["value"], recovery_42=e["the 42, not cluttered"]["vs_ref"]["value"],
                      recovery_38=e["the 38, not cluttered"]["vs_ref"]["value"], eligible=elig,
                      lever=bool(elig and g >= 0.05 and e["the 42, not cluttered"]["vs_ref"]["value"] > 0 and e["the 38, not cluttered"]["vs_ref"]["value"] > 0))
    for k in REVERSE:
        T[k]["loss_vs_8o"] = P8P.diff_ci([r for r in R132 if not r["cluttered"] and np.isfinite(r[k])], k, "8o")
    levers = [k for k, v in rec.items() if v["lever"]]
    singles = [k for k in FORWARD if k != "F_DISTxSHAPE"]
    pred_best = max(singles, key=lambda k: rec[k]["recovery"])
    # darkening filter (report only): on the 144 and the 132
    dk = {}
    for nm, X in (("144", rows), ("132", R132)):
        ch = [r for r in X if r["n_dark_pts"] < r["n_pts"]]
        und = [r for r in X if not np.isfinite(r["DARK"])]
        Xd = [r for r in X if np.isfinite(r["DARK"])]
        dk[nm] = dict(n=len(X), point_set_changes=len(ch), changed_by_label={lb: sum(r["label"] == lb for r in ch) for lb in ("material", "shadow")},
                      undefined=len(und), auc_nc=P8P.auc_ci([r for r in Xd if not r["cluttered"]], "DARK"),
                      auc_8p_nc_same=P8P.auc_ci([r for r in Xd if not r["cluttered"]], "8p"),
                      diff_nc=P8P.diff_ci([r for r in Xd if not r["cluttered"]], "DARK", "8p"),
                      auc_all=P8P.auc_ci(Xd, "DARK"), diff_all=P8P.diff_ci(Xd, "DARK", "8p"))
    p8p = {k: {nm: P8P.auc_ci([r for r in R132 if sel(r)], k) for nm, sel in SUBS.items()} for k in ("combined", "abs_z_c", "m_sector")}
    # step 4 add-on (label-free; Phase 8p images.json)
    im = json.loads((SRC.OUT / "phase8p" / "images.json").read_text())
    addon = {g: dict(phi_lit_median=im[g]["phi_lit"]["median"], alpha_minus_phi_lit_median=im[g]["gap_lit"]["median"],
                     sigma_n_median=im[g]["sigma_n"]["median"]) for g in ("42", "38", "all")}
    V = dict(verdict="MEASUREMENT LEVER" if levers else "NO LEVER", levers=levers, gap=gap, recovery=rec,
             prediction=dict(claim="N recovers the largest share among single factors", largest=pred_best, holds=pred_best == "F_N"))
    Rz = dict(gates=G, contour_set=cs, excluded=excl, cells=T, verdict=V, darkening=dk, p8p_scores_132=p8p, addon_8p=addon)
    (OUT / "results.json").write_text(json.dumps(Rz, indent=1, default=float))
    with open(OUT / "rows.csv", "w", newline="") as f:
        keys = ["stem", "cid", "label", "grp", "cluttered", "in132", "n_pts", "n_dark_pts"] + list(CELLS)
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (OUT / "results.md").write_text(render(Rz))
    print(render(Rz))
    print(json.dumps({k: file_sha256(OUT / k) for k in ("results.json", "results.md", "rows.csv")}, indent=1))


def f3(d):
    return f"{d['value']:.3f} [{d['ci'][0]:.3f}, {d['ci'][1]:.3f}]"


def s3(d):
    return f"{d['value']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]"


NAMES = {"8p": "8p recipe (image n, mean, far, patch, median-compare)", "8o": "8o recipe (local n, median, near, strip, gradient)",
         "F_N": "8p + N (local n)", "F_STAT": "8p + STAT (median)", "F_DIST": "8p + DIST (near patches)", "F_SHAPE": "8p + SHAPE (far strips)",
         "F_SIDE": "8p + SIDE (gradient)", "F_DISTxSHAPE": "8p + DIST × SHAPE (near strips)",
         "R_N": "8o − N (image n)", "R_STAT": "8o − STAT (mean)", "R_DIST": "8o − DIST (far strips)", "R_SHAPE": "8o − SHAPE (near patches, gradient)",
         "R_DISTxSHAPE": "8o − DIST × SHAPE (far patches, gradient)"}


def render(R):
    G, V = R["gates"], R["verdict"]
    L = ["# Phase 8r: why Phase 8o's θ beats θ on Phase 8p's step", "",
         f"Parity: 8o recipe vs cached θ_8o max |Δ| {G['theta_8o_max_abs_diff']:.1e}, AUC on the 121 {G['auc_8o_121']:.4f} "
         f"({G['n_121'][0]} / {G['n_121'][1]}); 8p recipe vs 8p θ max |Δ| {G['theta_8p_max_abs_diff']:.1e}, AUC on the 144's not cluttered "
         f"{G['auc_8p_144_nc']:.4f} ({G['n_144_nc'][0]} / {G['n_144_nc'][1]}); patch dark centres {G['patch_centres']['dark_mismatch']} mismatches "
         f"of {G['patch_centres']['points']} points. **{'pass' if G['pass_'] else 'FAIL'}**", "",
         "## Contour-set component (8p θ on the 144 vs the 132)", "", "| Subset | on the 144 | on the 132 |", "|---|---|---|"]
    for nm, v in R["contour_set"].items():
        L.append(f"| {nm} | {f3(v['on_144'])} ({v['on_144']['n_pos']}/{v['on_144']['n_neg']}) | {f3(v['on_132'])} ({v['on_132']['n_pos']}/{v['on_132']['n_neg']}) |")
    L += ["", "Excluded 12 (no θ_8o): " + "; ".join(f"{e['stem']} c{e['cid']} {e['label']} {e['grp']}{' cluttered' if e['cluttered'] else ''} strip px {e['strip_px_3_12']}" for e in R["excluded"]),
          "", "## Cells on the 132 (AUC, 90% CI; difference vs the 8p recipe, paired)", "",
          "| Cell | not cluttered (121) | Δ vs 8p | cluttered | all 132 | the 42 nc | Δ 42 | the 38 nc | Δ 38 | undefined |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, e in R["cells"].items():
        if k == "8p" or k.startswith(("F_", "R_")) or k == "8o":
            nc = e["not cluttered"]
            vs = lambda nm: s3(e[nm]["vs_ref"]) if "vs_ref" in e[nm] else "—"
            L.append(f"| {NAMES[k]} | {f3(nc['auc'])} | {vs('not cluttered')} | {f3(e['cluttered']['auc'])} | {f3(e['all']['auc'])} | "
                     f"{f3(e['the 42, not cluttered']['auc'])} | {vs('the 42, not cluttered')} | {f3(e['the 38, not cluttered']['auc'])} | "
                     f"{vs('the 38, not cluttered')} | {e['all']['n_undefined']} |")
    L += ["", f"Gap (8o − 8p, not cluttered): {s3(V['gap'])}", "",
          "| Forward cell | recovery | share of gap | the 42 | the 38 | eligible | lever |", "|---|---|---|---|---|---|---|"]
    for k, v in V["recovery"].items():
        L.append(f"| {NAMES[k]} | {v['recovery']:+.3f} | {v['share']:.2f} | {v['recovery_42']:+.3f} | {v['recovery_38']:+.3f} | {v['eligible']} | {v['lever']} |")
    L += ["", "Reverse cells, loss vs 8o (not cluttered): " + "; ".join(f"{NAMES[k]} {s3(R['cells'][k]['loss_vs_8o'])}" for k in REVERSE),
          "", f"Prediction (report only): N recovers the largest share. Largest single factor: {NAMES[V['prediction']['largest']]}; "
          f"holds: {V['prediction']['holds']}", "", f"**{V['verdict']}**" + (f" ({', '.join(V['levers'])})" if V["levers"] else ""), "",
          "## Darkening filter (8p recipe, points with cached depth < 0; report only)", ""]
    for nm, d in R["darkening"].items():
        L.append(f"- the {nm}: point set changes on {d['point_set_changes']} ({d['changed_by_label']}), undefined {d['undefined']}; "
                 f"not cluttered AUC {f3(d['auc_nc'])} vs 8p {d['auc_8p_nc_same']['value']:.3f} on the same contours, Δ {s3(d['diff_nc'])}; "
                 f"all Δ {s3(d['diff_all'])}")
    L += ["", "## Phase 8p scores on the 132 (report only; the 8p verdict is unchanged)", "",
          "| Score | " + " | ".join(SUBS) + " |", "|---|" + "---|" * len(SUBS)]
    for k, v in R["p8p_scores_132"].items():
        L.append(f"| {k} | " + " | ".join(f"{f3(v[nm])} ({v[nm]['n_pos']}/{v[nm]['n_neg']})" for nm in SUBS) + " |")
    L += ["", "## Add-on to the Phase 8p report (per image, degrees)", ""]
    L += [f"- {g}: median φ_lit {v['phi_lit_median']:.2f} (the grey margin); median α − φ_lit {v['alpha_minus_phi_lit_median']:.2f} "
          f"(lit tangent to chord n); median σ_n {v['sigma_n_median']:.2f}" for g, v in R["addon_8p"].items()]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("feat")
    f.add_argument("--workers", type=int, default=12)
    sp.add_parser("run")
    a = ap.parse_args()
    dict(feat=cmd_feat, run=cmd_run)[a.cmd](a)


if __name__ == "__main__":
    main()
