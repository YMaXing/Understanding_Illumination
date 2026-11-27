#!/usr/bin/env python3
"""Phase 3 gate (the 42 only; DECISIONS.md 2026-11-27, Phase 2 review rulings): working_default = H35-SB resolver +
policy, against the frozen detector.

    edge_pipeline/run.sh tools/phase3_gate.py [--workers 8]          # after tools/phase3_refs.py

Per image, through edge_pipeline.pipeline.run(working_default); the 4 network-test images are never read:
  material   {p_mat >= 0.5} after the H35-SB deltas == export_fields h35.material_final; dev and the 15 also ==
             export_verify_default/<set>/frozen_runner/h29_h35sb/<stem>.npz material (glossy_h35sb.py run)
  relaxed    the policy's relaxed set {a = 1} == h35.illum_final, == the reference's illum, and (dev, the 15) == the
             frozen runner's illum
  w          w (gamma = 1) == reference w_union bit for bit; w_illum_term == reference w_illum. References: dev / the 15
             = export_verify_default/<set>/export/default, the 17 glossy = export_weights_glossy17/<set>/default
  paths      R_i by the general dilation path vs the EDT path on this image's binary a: max abs diff
  determinism graph, delta and w hashes identical in a second, independent process pool
Reported:
  deltas      per image, release and piece_drop node counts
  unresolved  per image, node count and share of step nodes (it must equal the suppressed set: ruling 3)
  attribution w recomputed with no H35-SB deltas (off), release only, piece_drop only, all. Pixels where w changes
              (any; crossing 0.5) for all vs off, release vs off, piece_drop vs off; with two disjoint tags,
              all minus release = piece_drop only and all minus piece_drop = release only. Interaction = all vs off minus
              the two per-tag counts.
  projection  ruling 1 diagnostic, as declared in DECISIONS.md 2026-11-27 before running: per frozen-label pair (all
              types), p = A + te u (te from importance.pair_s at sigma 4), g = grad L_4 at p (np.gradient, order-1
              sampling), proj = |s(4)|_pixel(p) |cos(u, g)| from the exported map, proj_lin = 4 sigma |g . u|; residual
              w4 - proj and (w4 - proj) / w4, quantiles, overall and by |cos| >= 0.95 / < 0.95, weighted and unweighted.
Writes edge_pipeline/outputs/phase3/gate.json and gate.md.
"""

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import config as CF  # noqa: E402
from edge_pipeline import pipeline as PL  # noqa: E402
from edge_pipeline import policy as PO  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import array_sha256, file_sha256  # noqa: E402

OUT = SRC.OUT / "phase3"
WD = SRC.ROOT / "configs" / "working_default.yaml"
EXISTING = SRC.IE_OUT / "export_verify_default"
GLOSSY17 = SRC.IE_OUT / "export_weights_glossy17"
SET_REF = {"dev": "dev", "heldout": "heldout"}


def ref_paths(setname, stem):
    if setname in SET_REF:
        d = EXISTING / SET_REF[setname]
        return d / "export" / "default" / f"{stem}.npz", d / "frozen_runner" / "h29_h35sb" / f"{stem}.npz"
    return GLOSSY17 / setname / "default" / f"{stem}.npz", None


def hashes_only(job):
    import cv2
    cv2.setNumThreads(1)
    setname, stem = job
    return stem, PL.run(CF.load(WD), setname, stem).hashes()


def n_changed(a, b):
    return dict(any=int((a != b).sum()), cross_0_5=int(((a < 0.5) != (b < 0.5)).sum()))


def projection_rows(setname, stem, ev, img_path):
    from scipy import ndimage as ndi
    SRC.ie_path()
    import common as C
    import importance as IM
    L4 = IM.smooth(IM.lum(C.load_rgb(img_path)), 4.0)
    gy, gx = np.gradient(L4)
    s4m = ev.get("step.abs_s4")
    desc = {str(d["t"]): d for d in json.loads((SRC.IE_OUT / "walkthrough" / f"desc_{setname}.json").read_text())["recs"]
            if d["image"] == stem}
    rows = []
    for q in SRC.set_config(setname)["pairs"]:
        t = str(q["t"])
        if q["image"] != stem or t not in desc:
            continue
        _, te, _ = IM.pair_s(L4, q, 4.0)
        a = np.array([float(q["a_row"]), float(q["a_col"])])
        b = np.array([float(q["b_row"]), float(q["b_col"])])
        u = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
        p = a + te * u
        at = lambda F: float(ndi.map_coordinates(F, [[p[0]], [p[1]]], order=1, mode="nearest")[0])
        g = np.array([at(gy), at(gx)])
        cosu = float(abs(g @ u) / max(np.linalg.norm(g), 1e-12))
        s4p = at(s4m)
        rows.append(dict(t=t, type=q["type"], w4=float(desc[t]["w4"]), s4_pix=s4p, cos=cosu, proj=s4p * cosu,
                         proj_lin=16.0 * float(abs(g @ u))))
    return rows


def _one(job):
    import cv2
    cv2.setNumThreads(1)
    setname, stem = job
    from edge_pipeline import adapters as AD
    cfg = CF.load(WD)
    run = PL.run(cfg, setname, stem)
    ev, _, _ = AD.load(setname, stem)
    o, g = run.out, run.graph
    r = dict(set=setname, stem=stem, hashes=run.hashes(), config_hash=run.config_hash)
    ref_p, fr_p = ref_paths(setname, stem)
    ref = np.load(ref_p)
    mat = g.raster(g.labels["p_mat"] >= 0.5, False, bool)
    chk = dict(material_eq_export=bool(np.array_equal(mat, ev.get("h35.material_final"))),
               relaxed_eq_export_illum=bool(np.array_equal(o.relaxed, ev.get("h35.illum_final"))),
               relaxed_eq_ref_illum=bool(np.array_equal(o.relaxed, ref["illum"].astype(bool))),
               w_eq_ref_w_union=bool(o.w.dtype == ref["w_union"].dtype and np.array_equal(o.w, ref["w_union"])),
               w_illum_term_eq_ref_w_illum=bool(np.array_equal(o.w_illum_term, ref["w_illum"])),
               ref_arm=str(ref["arm"]), ref_width=[float(ref["soft_r0"]), float(ref["soft_sigma"])], path=o.path)
    if fr_p is not None:
        fr = np.load(fr_p)
        chk |= dict(material_eq_frozen_runner=bool(np.array_equal(mat, fr["material"].astype(bool))),
                    relaxed_eq_frozen_runner=bool(np.array_equal(o.relaxed, fr["illum"].astype(bool))),
                    w_illum_term_eq_frozen_runner=bool(np.array_equal(o.w_illum_term, fr["w_illum"])))
    r["checks"] = chk
    r["ref_sha256"] = file_sha256(ref_p)
    wc = cfg.policy.weight
    a_map = g.raster(o.a)
    R_d = PO.illum_relaxation_dilation(a_map, wc.r0, wc.sigma)
    r["paths_max_abs_diff"] = float(np.abs(R_d - o.R_i).max())
    r["paths_w_equal"] = bool(np.array_equal(PO.transfer(R_d, 1.0, wc.w_min), o.w_illum_term))
    tags = {d.tag: len(d.idx) for d in run.deltas}
    n_step = int(g.src["step"].sum())
    un = o.masks["unresolved"]
    r["deltas"] = dict(release=tags.get("release", 0), piece_drop=tags.get("piece_drop", 0),
                       examined=int(len(run.steps[0].result.examined)), n_contours_logged=len(run.steps[0].result.log))
    r["unresolved"] = dict(nodes=int(un.sum()), n_step_nodes=n_step, share_of_step=float(un.sum() / max(n_step, 1)),
                           equals_suppressed=bool(np.array_equal(un, g.raster(o.suppressed, False, bool))),
                           n_suppressed=int(o.suppressed.sum()))
    off = run.variant(lambda m, t: False, cfg)
    rel = run.variant(lambda m, t: t == "release", cfg)
    drop = run.variant(lambda m, t: t == "piece_drop", cfg)
    full = run.variant(lambda m, t: True, cfg)
    r["variant_full_eq_run"] = bool(np.array_equal(full.w, o.w))
    A = dict(all_vs_off=n_changed(o.w, off.w), release_vs_off=n_changed(rel.w, off.w), piece_drop_vs_off=n_changed(drop.w, off.w),
             all_vs_all_minus_release=n_changed(o.w, drop.w), all_vs_all_minus_piece_drop=n_changed(o.w, rel.w),
             relaxed_nodes=dict(off=int(off.relaxed.sum()), release=int(rel.relaxed.sum()), piece_drop=int(drop.relaxed.sum()),
                                all=int(o.relaxed.sum())))
    A["interaction"] = {k: A["all_vs_off"][k] - A["release_vs_off"][k] - A["piece_drop_vs_off"][k] for k in ("any", "cross_0_5")}
    # added after the first run (descriptive): the same counts on the illumination term T(R_i) alone, and how many of the
    # T(R_i) changes the geometry term hides (w unchanged there)
    ti = lambda v: v.w_illum_term
    A["illum_term"] = dict(all_vs_off=n_changed(ti(o), ti(off)), release_vs_off=n_changed(ti(rel), ti(off)),
                           piece_drop_vs_off=n_changed(ti(drop), ti(off)))
    chg = ti(o) != ti(off)
    A["illum_term"]["hidden_by_geometry"] = int((chg & (o.w == off.w)).sum())
    r["attribution"] = A
    r["w_sha256"] = array_sha256(o.w)
    from edge_pipeline import adapters as AD2
    r["projection"] = projection_rows(setname, stem, ev, AD2.image_inputs(setname, stem)["image"])
    return r


def q(x, w=None):
    x = np.asarray(x, float)
    if not len(x):
        return None
    out = {f"p{p}": float(np.percentile(x, p)) for p in (5, 25, 50, 75, 95)}
    out["mean"] = float(x.mean())
    if w is not None:
        w = np.asarray(w, float)
        o = np.argsort(x)
        cw = np.cumsum(w[o]) / w.sum()
        out |= {f"w_p{p}": float(x[o][np.searchsorted(cw, p / 100)]) for p in (5, 25, 50, 75, 95)}
        out["w_mean"] = float((w * x).sum() / w.sum())
    return out


def summarise(res, h2):
    n = len(res)
    keys = ["material_eq_export", "relaxed_eq_export_illum", "relaxed_eq_ref_illum", "w_eq_ref_w_union", "w_illum_term_eq_ref_w_illum"]
    fr_keys = ["material_eq_frozen_runner", "relaxed_eq_frozen_runner", "w_illum_term_eq_frozen_runner"]
    S = dict(images=n, by_set={s: sum(r["set"] == s for r in res) for s in SRC.IE_SETS})
    S["checks"] = {k: sum(r["checks"][k] for r in res) for k in keys}
    S["checks_frozen_runner"] = {k: sum(r["checks"].get(k, False) for r in res) for k in fr_keys}
    S["n_frozen_runner"] = sum("material_eq_frozen_runner" in r["checks"] for r in res)
    S["w_by_set"] = {s: [sum(r["checks"]["w_eq_ref_w_union"] for r in res if r["set"] == s), sum(r["set"] == s for r in res)]
                     for s in SRC.IE_SETS}
    S["paths"] = dict(max_abs_diff=max(r["paths_max_abs_diff"] for r in res), w_equal=sum(r["paths_w_equal"] for r in res),
                      edt_used=sum(r["checks"]["path"] == "edt" for r in res))
    S["determinism"] = {k: sum(r["hashes"][k] == h2[r["stem"]][k] for r in res) for k in ("graph", "deltas", "w")}
    S["config_hash"] = sorted({r["config_hash"] for r in res})
    S["variant_full_eq_run"] = sum(r["variant_full_eq_run"] for r in res)
    S["deltas"] = {k: sum(r["deltas"][k] for r in res) for k in ("release", "piece_drop", "examined")}
    S["unresolved"] = dict(nodes=sum(r["unresolved"]["nodes"] for r in res), step_nodes=sum(r["unresolved"]["n_step_nodes"] for r in res),
                           equals_suppressed=sum(r["unresolved"]["equals_suppressed"] for r in res),
                           share_median=float(np.median([r["unresolved"]["share_of_step"] for r in res])),
                           share_min=min(r["unresolved"]["share_of_step"] for r in res),
                           share_max=max(r["unresolved"]["share_of_step"] for r in res))
    S["unresolved"]["share_pooled"] = S["unresolved"]["nodes"] / S["unresolved"]["step_nodes"]
    AK = ["all_vs_off", "release_vs_off", "piece_drop_vs_off", "all_vs_all_minus_release", "all_vs_all_minus_piece_drop", "interaction"]
    S["attribution"] = {k: {m: sum(r["attribution"][k][m] for r in res) for m in ("any", "cross_0_5")} for k in AK}
    S["attribution"]["images_any_change"] = sum(r["attribution"]["all_vs_off"]["any"] > 0 for r in res)
    S["attribution"]["illum_term"] = {k: {m: sum(r["attribution"]["illum_term"][k][m] for r in res) for m in ("any", "cross_0_5")}
                                      for k in ("all_vs_off", "release_vs_off", "piece_drop_vs_off")}
    S["attribution"]["illum_term"]["hidden_by_geometry"] = sum(r["attribution"]["illum_term"]["hidden_by_geometry"] for r in res)
    S["attribution"]["illum_term"]["images_any_change"] = sum(r["attribution"]["illum_term"]["all_vs_off"]["any"] > 0 for r in res)
    P = [p for r in res for p in r["projection"]]
    w4 = np.array([p["w4"] for p in P])
    cs = np.array([p["cos"] for p in P])
    blocks = {}
    for nm, m in (("all", np.ones(len(P), bool)), ("cos_ge_0_95", cs >= 0.95), ("cos_lt_0_95", cs < 0.95)):
        b = dict(n=int(m.sum()))
        for k in ("proj", "proj_lin", "s4_pix"):
            x = np.array([p[k] for p in P])
            b[k] = dict(residual=q((w4 - x)[m], w4[m]), rel_residual=q(((w4 - x) / np.maximum(w4, 1e-12))[m], w4[m]),
                        share_abs_rel_lt_10pct=float((np.abs((w4 - x) / np.maximum(w4, 1e-12))[m] < 0.1).mean()) if m.any() else None,
                        weighted_share_abs_rel_lt_10pct=float((w4[m] * (np.abs((w4 - x) / np.maximum(w4, 1e-12))[m] < 0.1)).sum() / w4[m].sum())
                        if m.any() else None)
        blocks[nm] = b
    S["projection"] = blocks
    S["pass"] = dict(material=S["checks"]["material_eq_export"] == n and S["checks_frozen_runner"]["material_eq_frozen_runner"] == S["n_frozen_runner"],
                     relaxed=all(S["checks"][k] == n for k in ("relaxed_eq_export_illum", "relaxed_eq_ref_illum"))
                     and S["checks_frozen_runner"]["relaxed_eq_frozen_runner"] == S["n_frozen_runner"],
                     w=S["checks"]["w_eq_ref_w_union"] == n, determinism=all(v == n for v in S["determinism"].values()),
                     unresolved_equals_suppressed=S["unresolved"]["equals_suppressed"] == n)
    return S


def render(G):
    S = G["summary"]
    n = S["images"]
    f = lambda x, k=3: "-" if x is None else f"{x:.{k}f}"
    c, cf = S["checks"], S["checks_frozen_runner"]
    nf = S["n_frozen_runner"]
    L = ["# Phase 3 gate: working_default (H35-SB resolver + policy) vs the frozen detector (the 42)", "",
         f"Source: `gate.json` (SHA-256 `{G['gate_json_sha256']}`), written by `tools/phase3_gate.py` (checks and the projection "
         f"diagnostic declared in its docstring and in DECISIONS.md 2026-11-27 before the run). Config hash: `{S['config_hash'][0]}`. "
         f"Images by set: {S['by_set']}.", "",
         "| check | result |", "|---|---|",
         f"| final material after the H35-SB deltas == export_fields h35.material_final | {c['material_eq_export']} / {n} |",
         f"| final material == frozen runner (glossy_h35sb.py run) material, dev + the 15 | {cf['material_eq_frozen_runner']} / {nf} |",
         f"| policy relaxed set == frozen illum (h35.illum_final) | {c['relaxed_eq_export_illum']} / {n} |",
         f"| policy relaxed set == reference illum (export_weights default) | {c['relaxed_eq_ref_illum']} / {n} |",
         f"| policy relaxed set == frozen runner illum, dev + the 15 | {cf['relaxed_eq_frozen_runner']} / {nf} |",
         f"| w (gamma 1) == reference w_union bit for bit | {c['w_eq_ref_w_union']} / {n} (" +
         ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in S["w_by_set"].items()) + ") |",
         f"| w_illum_term == reference w_illum | {c['w_illum_term_eq_ref_w_illum']} / {n} |",
         f"| general dilation path vs EDT path on binary a (this image's a) | max abs diff {S['paths']['max_abs_diff']:.3g}; "
         f"T(R) equal {S['paths']['w_equal']} / {n} |",
         f"| determinism: graph / delta / w hashes identical in a second process pool | {S['determinism']['graph']} / "
         f"{S['determinism']['deltas']} / {S['determinism']['w']} of {n} |",
         f"| unresolved == suppressed step nodes (ruling 3) | {S['unresolved']['equals_suppressed']} / {n} |", "",
         "## Deltas and unresolved per image", "",
         "| set | image | release | piece_drop | examined | unresolved nodes | step nodes | unresolved share |", "|---|---|---|---|---|---|---|---|"]
    for r in G["per_image"]:
        d, u = r["deltas"], r["unresolved"]
        L.append(f"| {r['set']} | {r['stem']} | {d['release']} | {d['piece_drop']} | {d['examined']} | {u['nodes']} | {u['n_step_nodes']} | "
                 f"{u['share_of_step']:.4f} |")
    U = S["unresolved"]
    L += [f"| **all** | | **{S['deltas']['release']}** | **{S['deltas']['piece_drop']}** | **{S['deltas']['examined']}** | "
          f"**{U['nodes']}** | **{U['step_nodes']}** | **{U['share_pooled']:.4f}** |", "",
          f"Unresolved share of step nodes per image: median {U['share_median']:.4f}, range {U['share_min']:.4f}–{U['share_max']:.4f}.", "",
          "## Attribution: w pixels H35-SB changes (sums over the 42)", "",
          "| comparison | pixels where w changes | pixels crossing 0.5 |", "|---|---|---|"]
    A = S["attribution"]
    for k, nm in (("all_vs_off", "all deltas vs off"), ("release_vs_off", "release only vs off"), ("piece_drop_vs_off", "piece_drop only vs off"),
                  ("all_vs_all_minus_release", "all vs all minus release"), ("all_vs_all_minus_piece_drop", "all vs all minus piece_drop"),
                  ("interaction", "interaction (all vs off − the two per-tag counts)")):
        L.append(f"| {nm} | {A[k]['any']} | {A[k]['cross_0_5']} |")
    T = A["illum_term"]
    L += ["", f"Images where H35-SB changes w at all: {A['images_any_change']} / {n}.", "",
          "Added after the first run (descriptive): the same counts on the illumination term T(R_i) alone. Where the stored "
          "geometry w is already at or below the new T(R_i), w does not move.", "",
          "| comparison (illumination term) | pixels where T(R_i) changes | pixels crossing 0.5 |", "|---|---|---|",
          f"| all deltas vs off | {T['all_vs_off']['any']} | {T['all_vs_off']['cross_0_5']} |",
          f"| release only vs off | {T['release_vs_off']['any']} | {T['release_vs_off']['cross_0_5']} |",
          f"| piece_drop only vs off | {T['piece_drop_vs_off']['any']} | {T['piece_drop_vs_off']['cross_0_5']} |", "",
          f"T(R_i) changes hidden by geometry (w unchanged): {T['hidden_by_geometry']} of {T['all_vs_off']['any']}. Images where "
          f"T(R_i) changes: {T['images_any_change']} / {n}.", "",
          "| set | image | w: all vs off (any / crossing 0.5) | w: release vs off | w: piece_drop vs off | T(R_i): all vs off | relaxed nodes off → all |",
          "|---|---|---|---|---|---|---|"]
    for r in G["per_image"]:
        a = r["attribution"]
        L.append(f"| {r['set']} | {r['stem']} | {a['all_vs_off']['any']} / {a['all_vs_off']['cross_0_5']} | {a['release_vs_off']['any']} / "
                 f"{a['release_vs_off']['cross_0_5']} | {a['piece_drop_vs_off']['any']} / {a['piece_drop_vs_off']['cross_0_5']} | "
                 f"{a['illum_term']['all_vs_off']['any']} / {a['illum_term']['all_vs_off']['cross_0_5']} | "
                 f"{a['relaxed_nodes']['off']} → {a['relaxed_nodes']['all']} |")
    L += ["", "## Projection diagnostic (ruling 1; frozen-label pairs on the 42, all types; neither quantity changed)", "",
          "proj = |s(4)|_pixel(p) · |cos(u, ∇L₄)|; proj_lin = 4σ · |∇L₄ · u| (σ = 4); s4_pix = the unprojected Phase 2 comparison. "
          "Relative residual = (w4 − x) / w4. Quantiles unweighted / |s(4)|-weighted.", "",
          "| pairs | x | n | rel residual p5 / p25 / p50 / p75 / p95 | weighted p50 | share \\|rel\\| < 10% (weighted) | residual p50 |",
          "|---|---|---|---|---|---|---|"]
    for nm, k in (("all", "all"), ("\\|cos\\| ≥ 0.95", "cos_ge_0_95"), ("\\|cos\\| < 0.95", "cos_lt_0_95")):
        b = S["projection"][k]
        for x in ("proj", "proj_lin", "s4_pix"):
            rr = b[x]["rel_residual"]
            L.append(f"| {nm} | {x} | {b['n']} | {f(rr['p5'])} / {f(rr['p25'])} / {f(rr['p50'], 4)} / {f(rr['p75'])} / {f(rr['p95'])} | "
                     f"{f(rr['w_p50'], 4)} | {f(b[x]['share_abs_rel_lt_10pct'])} ({f(b[x]['weighted_share_abs_rel_lt_10pct'])}) | "
                     f"{f(b[x]['residual']['p50'], 4)} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs = SRC.jobs_42()
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        res = list(ex.map(_one, jobs))
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:            # second, independent run for determinism
        h2 = dict(ex.map(hashes_only, jobs))
    S = summarise(res, h2)
    OUT.mkdir(parents=True, exist_ok=True)
    G = dict(summary=S, refs=dict(refs_json_sha256=file_sha256(OUT / "refs.json")), per_image=res)
    (OUT / "gate.json").write_text(json.dumps(G, indent=1))
    G["gate_json_sha256"] = file_sha256(OUT / "gate.json")
    (OUT / "gate.md").write_text(render(G))
    print(json.dumps({k: S[k] for k in ("checks", "checks_frozen_runner", "w_by_set", "paths", "determinism", "deltas", "unresolved",
                                        "attribution", "pass")}, indent=1))


if __name__ == "__main__":
    main()
