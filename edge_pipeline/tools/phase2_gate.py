#!/usr/bin/env python3
"""Phase 2 gate (the 42 only; DECISIONS.md 2026-11-27): export_fields + adapters -> evidence and edge graph.

    edge_pipeline/run.sh tools/phase2_gate.py [--workers 8]

Checks, per image (all through edge_pipeline.adapters; the 4 network-test images are never read):
  A export_fields  its recorded per-image gate passed (illum and material equal glossy_h35sb.run_image bit for bit, ...)
                   and the npz is the file that gate was recorded for (SHA-256)
  B material       each float32 field vs the float16 mirror in illumination_edge/outputs/walkthrough/cache/me/:
                   fine_D ~ _me fine, coarse_D ~ _me coarse, fine_Dmu / fine_Dtex / coarse_Dmu / coarse_Dtex ~ _comp.
                   Pass = float16(float32 field) == cached float16 at every pixel (agreement to float16 rounding).
                   Reported: max |float32 - float16| per field and the number of pixels that round differently.
  C step           DECLARED BEFORE RUNNING; the sampling is not adjusted to fit:
                   per pair (frozen labels, every type), te = importance.pair_s(L_4, q, 4)[1], the descriptor's own
                   located edge for w4 (walkthrough.py:391), and p = A + te u on the A-B segment (u = unit A->B). The
                   exported per-pixel |s(4)| map is sampled at p with the descriptor's sampler (map_coordinates,
                   order 1, mode nearest) and compared with the descriptor's w4 (desc_<set>.json).
                   The exported sigma-4 log-RGB map (bright minus dark side along the L_4 gradient) is sampled at p
                   the same way and compared with sign(s4) * (dR, dG, dB) from illumination_edge/outputs/dperp/
                   pairs.csv (A minus B along the segment; sign(s4) turns it into bright minus dark).
                   Control: |pair_s| recomputed from L_4 must equal w4 (it checks the inputs, not the export).
                   Expected source of mismatch: the per-pixel s(4) differences along the gradient normal, the pair's
                   along the segment; reported by |cos(angle between u and the L_4 gradient at p)|.
  D H35-SB         h35.released (rule) and h35.dropped_short (< 10 px piece drop) vs H29 & ~material_final:
                   released | dropped_short must equal it exactly; released alone is compared and its gap reported.
  E geometry       the adapter's geom.w equals the stored full-resolution w (float16 file, exact cast) exactly;
                   geom.attribution_net is flagged diagnostic-only in the evidence spec
  F graph          node set == raw | H29 exactly; p_illum == 1 exactly at raw, p_mat == 1 exactly at H29, 0 elsewhere;
                   step contour length >= 16 equals major_edges.long_only(raw, 16); the graph content hash is
                   identical across two independent runs (two process pools)
Writes edge_pipeline/outputs/phase2/gate.json and gate.md.
"""

import argparse
import csv
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import adapters as AD  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.evidence import EVIDENCE  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

OUT = SRC.OUT / "phase2"
ME_CACHE = SRC.IE_OUT / "walkthrough" / "cache" / "me"
PAIRS = SRC.IE_OUT / "dperp" / "pairs.csv"
MAT_FIELDS = {"mat.fine_D": ("me", "fine"), "mat.coarse_D": ("me", "coarse"), "mat.fine_Dmu": ("comp", "fine_mu"),
              "mat.fine_Dtex": ("comp", "fine_tex"), "mat.coarse_Dmu": ("comp", "coarse_mu"), "mat.coarse_Dtex": ("comp", "coarse_tex")}


def graph_only(job):
    import cv2
    cv2.setNumThreads(1)
    setname, stem = job
    _, g, _ = AD.load(setname, stem)
    return stem, g.content_hash()


def _one(job):
    import cv2
    cv2.setNumThreads(1)
    from scipy import ndimage as ndi
    setname, stem, rows = job
    SRC.ie_path()
    import importance as IM
    import major_edges as MJ
    paths = AD.image_inputs(setname, stem)
    ev, g, prov = AD.load(setname, stem)
    r = dict(set=setname, stem=stem)
    # A
    info = json.loads(paths["export_info"].read_text())
    r["A_export_gate"] = bool(info["gate_pass"] and all(info["gate"].values()) and file_sha256(paths["export"]) == info["npz_sha256"])
    # B
    me = np.load(ME_CACHE / f"{stem}_me.npz")
    comp = np.load(ME_CACHE / f"{stem}_comp.npz")
    B = {}
    for f, (src, key) in MAT_FIELDS.items():
        x = ev.get(f)
        y = (me if src == "me" else comp)[key]
        fin = np.isfinite(y) & np.isfinite(x)
        B[f] = dict(max_abs_diff=float(np.abs(x[fin].astype(np.float64) - y[fin].astype(np.float64)).max()) if fin.any() else 0.0,
                    n_round_mismatch=int((x.astype(np.float16) != y).sum()), n_px=int(x.size),
                    n_nonfinite_cache=int((~np.isfinite(y)).sum()))
    r["B_material"] = B
    # C
    img = __import__("common").load_rgb(paths["image"])
    L4 = IM.smooth(IM.lum(img), 4.0)
    gy, gx = np.gradient(L4)
    s4m, dl = ev.get("step.abs_s4"), ev.get("step.dlogrgb4")
    desc = {str(d["t"]): d for d in json.loads((SRC.IE_OUT / "walkthrough" / f"desc_{setname}.json").read_text())["recs"] if d["image"] == stem}
    cfg_pairs = {str(q["t"]): q for q in SRC.set_config(setname)["pairs"] if q["image"] == stem}
    C = []
    for t, q in cfg_pairs.items():
        if t not in desc:
            continue
        s, te, _ = IM.pair_s(L4, q, 4.0)
        a = np.array([float(q["a_row"]), float(q["a_col"])])
        b = np.array([float(q["b_row"]), float(q["b_col"])])
        u = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
        p = a + te * u
        at = lambda F: float(ndi.map_coordinates(F, [[p[0]], [p[1]]], order=1, mode="nearest")[0])
        grad = np.array([at(gy), at(gx)])
        cosu = float(abs(grad @ u) / max(np.linalg.norm(grad), 1e-12))
        row = dict(t=t, type=q["type"], w4=float(desc[t]["w4"]), ctrl_abs_pair_s=abs(float(s)), s4_pix=at(s4m), cos_u_grad=cosu)
        pr = rows.get(t)
        if pr is not None:
            sg = np.sign(float(pr["s4"]))
            row["delta_pair_bd"] = [sg * float(pr[k]) for k in ("dR", "dG", "dB")]
            row["delta_pix"] = [at(dl[..., c]) for c in range(3)]
            row["te_pairs_csv"] = float(pr["te"])
            row["te"] = float(te)
        C.append(row)
    r["C_step"] = C
    # D
    m29, fin = ev.get("mat.edges_h29"), ev.get("h35.material_final")
    rel, drop = ev.get("h35.released"), ev.get("h35.dropped_short")
    gone = m29 & ~fin
    r["D_h35"] = dict(released_or_dropped_equals=bool(np.array_equal(rel | drop, gone)), released_alone_equals=bool(np.array_equal(rel, gone)),
                      n_gone=int(gone.sum()), n_released=int(rel.sum()), n_dropped_short=int(drop.sum()),
                      released_and_dropped_disjoint=bool(not (rel & drop).any()))
    # E
    gw = np.load(paths["geom"])["w"]
    r["E_geom"] = dict(w_equal=bool(np.array_equal(ev.get("geom.w"), gw.astype(np.float32))) and ev.get("geom.w").dtype == np.float32,
                       stored_dtype=str(gw.dtype), attribution_diagnostic=bool(EVIDENCE["geom.attribution_net"].diagnostic_only))
    # F
    raw = ev.get("step.raw")
    longg = g.raster(g.node_len("step") >= 16, False, bool)
    pi, pm = g.label_map("p_illum"), g.label_map("p_mat")
    r["F_graph"] = dict(nodes_equal_union=bool(np.array_equal(g.mask(), raw | m29)),
                        p_illum_indicator=bool(np.array_equal(pi == 1, raw) and np.all((pi == 0) | (pi == 1))),
                        p_mat_indicator=bool(np.array_equal(pm == 1, m29) and np.all((pm == 0) | (pm == 1))),
                        p_refl_zero=bool(np.all(g.labels["p_refl"] == 0)),
                        step_long_equals_long_only=bool(np.array_equal(longg, MJ.long_only(raw, 16))),
                        n_nodes=g.n, n_step=int(g.src["step"].sum()), n_mat=int(g.src["mat"].sum()),
                        n_both=int((g.src["step"] & g.src["mat"]).sum()), hash=g.content_hash())
    return r


def summarise(res, hashes2):
    S = dict(images=len(res))
    S["A_export_gate_pass"] = sum(r["A_export_gate"] for r in res)
    B = {}
    for f in MAT_FIELDS:
        B[f] = dict(max_abs_diff=max(r["B_material"][f]["max_abs_diff"] for r in res),
                    n_round_mismatch=sum(r["B_material"][f]["n_round_mismatch"] for r in res),
                    n_px=sum(r["B_material"][f]["n_px"] for r in res),
                    images_with_mismatch=sum(r["B_material"][f]["n_round_mismatch"] > 0 for r in res))
    S["B_material"] = B
    C = [c for r in res for c in r["C_step"]]
    w4 = np.array([c["w4"] for c in C])
    sp = np.array([c["s4_pix"] for c in C])
    ctrl = np.array([c["ctrl_abs_pair_s"] for c in C])
    cu = np.array([c["cos_u_grad"] for c in C])
    ad = np.abs(sp - w4)
    rd = ad / np.maximum(w4, 1e-12)
    def block(m):
        return dict(n=int(m.sum()), max_abs=float(ad[m].max()) if m.any() else None, median_rel=float(np.median(rd[m])) if m.any() else None,
                    p90_rel=float(np.percentile(rd[m], 90)) if m.any() else None,
                    share_abs_lt_1e_4=float((ad[m] < 1e-4).mean()) if m.any() else None,
                    share_rel_lt_1pct=float((rd[m] < 0.01).mean()) if m.any() else None,
                    share_rel_lt_10pct=float((rd[m] < 0.10).mean()) if m.any() else None,
                    weighted_share_rel_lt_10pct=float((w4[m] * (rd[m] < 0.10)).sum() / w4[m].sum()) if m.any() else None)
    S["C_step_s4"] = dict(all=block(np.ones(len(C), bool)), cos_ge_0_95=block(cu >= 0.95), cos_lt_0_95=block(cu < 0.95),
                          control_max_abs_pair_s_minus_w4=float(np.abs(ctrl - w4).max()),
                          exact_matches=int((ad == 0).sum()))
    D = [c for c in C if "delta_pix" in c]
    dp = np.array([c["delta_pix"] for c in D])
    dq = np.array([c["delta_pair_bd"] for c in D])
    cuD = np.array([c["cos_u_grad"] for c in D])
    dd = np.abs(dp - dq).max(1)
    cosang = (dp * dq).sum(1) / np.maximum(np.linalg.norm(dp, axis=1) * np.linalg.norm(dq, axis=1), 1e-12)
    te_d = np.array([abs(c["te"] - c["te_pairs_csv"]) for c in D])
    def dblock(m):
        return dict(n=int(m.sum()), max_abs_component=float(dd[m].max()) if m.any() else None,
                    median_abs_component=float(np.median(dd[m])) if m.any() else None,
                    share_max_component_lt_0_01=float((dd[m] < 0.01).mean()) if m.any() else None,
                    median_cos_angle=float(np.median(cosang[m])) if m.any() else None)
    S["C_step_dlogrgb4"] = dict(all=dblock(np.ones(len(D), bool)), cos_ge_0_95=dblock(cuD >= 0.95), cos_lt_0_95=dblock(cuD < 0.95),
                                max_te_vs_pairs_csv=float(te_d.max()) if len(te_d) else None, n_pairs_csv_rows=len(D))
    S["D_h35"] = dict(released_or_dropped_equals=sum(r["D_h35"]["released_or_dropped_equals"] for r in res),
                      released_alone_equals=sum(r["D_h35"]["released_alone_equals"] for r in res),
                      disjoint=sum(r["D_h35"]["released_and_dropped_disjoint"] for r in res),
                      n_gone=sum(r["D_h35"]["n_gone"] for r in res), n_released=sum(r["D_h35"]["n_released"] for r in res),
                      n_dropped_short=sum(r["D_h35"]["n_dropped_short"] for r in res))
    S["E_geom"] = dict(w_equal=sum(r["E_geom"]["w_equal"] for r in res), stored_dtypes=sorted({r["E_geom"]["stored_dtype"] for r in res}),
                       attribution_diagnostic=all(r["E_geom"]["attribution_diagnostic"] for r in res))
    F = {k: sum(bool(r["F_graph"][k]) for r in res) for k in ("nodes_equal_union", "p_illum_indicator", "p_mat_indicator",
                                                              "p_refl_zero", "step_long_equals_long_only")}
    F["hash_identical_two_runs"] = sum(r["F_graph"]["hash"] == hashes2[r["stem"]] for r in res)
    F["n_nodes"] = sum(r["F_graph"]["n_nodes"] for r in res)
    F["n_step"] = sum(r["F_graph"]["n_step"] for r in res)
    F["n_mat"] = sum(r["F_graph"]["n_mat"] for r in res)
    F["n_both"] = sum(r["F_graph"]["n_both"] for r in res)
    S["F_graph"] = F
    n = len(res)
    S["pass"] = dict(A=S["A_export_gate_pass"] == n, B=all(v["n_round_mismatch"] == 0 for v in B.values()),
                     C_control=S["C_step_s4"]["control_max_abs_pair_s_minus_w4"] == 0.0,
                     D=S["D_h35"]["released_or_dropped_equals"] == n, E=S["E_geom"]["w_equal"] == n and S["E_geom"]["attribution_diagnostic"],
                     F=all(F[k] == n for k in ("nodes_equal_union", "p_illum_indicator", "p_mat_indicator", "p_refl_zero",
                                               "step_long_equals_long_only", "hash_identical_two_runs")))
    return S


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    with open(PAIRS, newline="") as f:
        rows, refused = SRC.admit_rows(csv.DictReader(f))
    by = {}
    for r in rows:
        by.setdefault(r["image"], {})[str(r["t"])] = r
    jobs = SRC.jobs_42()
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        res = list(ex.map(_one, [(s, st, by.get(st, {})) for s, st in jobs]))
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:            # second, independent run for determinism
        hashes2 = dict(ex.map(graph_only, jobs))
    S = summarise(res, hashes2)
    OUT.mkdir(parents=True, exist_ok=True)
    out = dict(summary=S, refused_test_stems=refused, inputs=dict(pairs_csv=file_sha256(PAIRS)), per_image=res)
    (OUT / "gate.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
