"""SAM 3 outline follow-up, Step 1: weight attribution near the four instances' outlines (owner 2026-12-15; registered in
METRICS.md, Diagnostics, "SAM 3 outline follow-up"; read-only; no solve; val only; edge_pipeline env):

    <Project>/codebase/edge_pipeline/run.sh <abs path of this file>

Configuration 3 (edge_pipeline/policy.py evaluate, geometry_term false): w = clip(min(T_i, T_g), 0.05, 1), T_g = 1,
T_i = 1 - 0.95 R_i, R_i = k(d), d = Euclidean distance to the relaxed node set (step nodes with p_illum >= 0.5 and no
p_mat >= 0.5 node within r_sub = 2 px; policy.effective_suppressed / illum_a with the stored config's options), k(d) = 1 for
d <= 2, exp(-(d - 2)^2 / 2) for 2 < d <= 5, else 0. The relaxed set and R_i are rebuilt here from the bundle graph with
policy.py's own functions and checked against the stored w_illum_term (<= 1e-6) and w_geom_term (== 1).
Pixel set: w < 1 and |signed distance to the SAM 3 outline| <= 10 px. Per pixel: source (illumination detector; each
geometric channel through T_g; remap floor = w at 0.05, i.e. d <= 2), setting node = the nearest relaxed node; on the
outline when that node is within 2 px of the outline, else a separate parallel edge; side = the side of the pixel's
nearest outline pixel (objmask_segments). Per contour (graph step_contour_id): the share of its relaxed nodes within 2 px
of the outline. Writes OUT/objmask/followup/attrib.json, attrib.md and <stem>_<object>_attrib.png.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402
import objmask_profiles as PR  # noqa: E402

ON_TOL = 2.0
NEAR = 10.0


def main():
    import cv2
    from scipy import ndimage as ndi
    import stairs023_regions  # noqa: F401  (puts the training checkout's edge_pipeline on the path)
    from edge_pipeline import policy as PO
    od = MT.OUT / "objmask" / "followup"
    od.mkdir(parents=True, exist_ok=True)
    res = {}
    for stem, obj in PR.OBJS:
        MT.split_guard(stem)
        m, valid, C, k = PR.object_setup(stem, obj)
        b = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
        H, W = b["w"].shape
        rr, cc = b["graph/rr"], b["graph/cc"]
        p_illum, p_mat = b["graph/p_illum"], b["graph/p_mat"]
        # relaxed set: p_illum >= 0.5 and no p_mat >= 0.5 node within r_sub = 2 (policy.suppressed, cv2 precise distance)
        matr = np.zeros((H, W), bool)
        matr[rr[p_mat >= 0.5], cc[p_mat >= 0.5]] = True
        dmat = PO.dist_to(matr) if matr.any() else np.full((H, W), np.inf, np.float32)
        sup = (p_illum >= 0.5) & (dmat[rr, cc] <= 2.0)
        a = np.clip(np.where(sup, 0.0, p_illum), 0, 1).astype(np.float32)
        binary = bool(np.all((a == 0) | (a == 1)))
        relaxed = np.zeros((H, W), bool)
        relaxed[rr[a == 1], cc[a == 1]] = True
        R_i = PO.kernel(PO.dist_to(relaxed), 2.0, 1.0) if binary else None
        T_i = (1 - 0.95 * R_i).astype(np.float32) if R_i is not None else None
        chk = dict(a_binary=binary, max_abs_T_i_minus_stored=float(np.abs(T_i - b["w_illum_term"]).max()) if T_i is not None else None,
                   w_geom_term_all_one=bool(np.all(b["w_geom_term"] == 1)), w_equals_T_i=bool(np.array_equal(b["w"], b["w_illum_term"])))
        # attribution
        sel = (b["w"] < 1) & (np.abs(C["sd"]) <= NEAR)
        d, (nr, nc) = ndi.distance_transform_edt(~relaxed, return_indices=True)
        on_node = ndi.distance_transform_edt(~C["ol"]) <= ON_TOL                     # node pixels within 2 px of the outline
        py, px = np.nonzero(sel)
        node_on = on_node[nr[py, px], nc[py, px]]
        floor = d[py, px] <= 2.0 + 1e-9
        side = C["shadow"][C["ir"][py, px], C["ic"][py, px]]
        e = dict(instance=k, check=chk, n_px=int(sel.sum()), sides={})
        for sname, sv in (("lit", False), ("shadow", True)):
            s_ = side == sv
            n = int(s_.sum())
            e["sides"][sname] = dict(n_px=n, **{f"{fl}_{on}": (int((s_ & (floor == (fl == "floor")) & (node_on == (on == "on"))).sum()))
                                                for fl in ("floor", "ramp") for on in ("on", "parallel")},
                                     geometric_px=0, w_floor_px=int((s_ & floor).sum()))
        # contours of the setting nodes
        cid = b["graph/step_contour_id"]
        node_idx = -np.ones((H, W), np.int64)
        node_idx[rr, cc] = np.arange(len(rr))
        setting = node_idx[nr[py, px], nc[py, px]]
        cs = {}
        for c in np.unique(cid[setting]):
            if c < 0:
                continue
            members = np.flatnonzero((cid == c) & (a == 1))
            cs[int(c)] = dict(relaxed_nodes=int(len(members)), share_on_outline=float(on_node[rr[members], cc[members]].mean()) if len(members) else None,
                              pixels_set=int((cid[setting] == c).sum()))
        e["contours"] = cs
        res[f"{stem}/{obj}"] = e
        # picture: crop, floor / ramp pixels coloured by on-outline (magenta) vs parallel (cyan), outline lit green / shadow red
        lin = MT.load_linear(stem)
        img = (np.clip(lin / np.percentile(lin, 99.5), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
        ys, xs = np.nonzero(m)
        r0, r1 = max(0, ys.min() - 25), min(H, ys.max() + 26)
        c0, c1 = max(0, xs.min() - 25), min(W, xs.max() + 26)
        o = img.copy()
        lay = np.zeros((H, W, 3), np.uint8)
        q = np.zeros((H, W), np.int8)
        q[py, px] = np.where(node_on, 1, 2)
        lay[q == 1] = (255, 0, 255)
        lay[q == 2] = (0, 255, 255)
        o = np.where(q[..., None] > 0, (0.45 * o + 0.55 * lay).astype(np.uint8), o)
        o[C["ol"] & ~C["shadow"]] = (0, 255, 0)
        o[C["ol"] & C["shadow"]] = (255, 0, 0)
        t = o[r0:r1, c0:c1]
        t = cv2.resize(t, (t.shape[1] * 2, t.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(od / f"{stem}_{obj}_attrib.png"), t[..., ::-1])
    (od / "attrib.json").write_text(json.dumps(res, indent=1, default=float))
    L = ["# Step 1: what sets w < 1 within 10 px of the SAM 3 outlines (stored configuration 3 = split alone's w; val; information only)", "",
         "Floor = w at 0.05 (within 2 px of a relaxed illumination node); ramp = 2-5 px. On outline = the setting node lies within 2 px of the outline;"
         " parallel = a separate edge farther away. Geometric channels: 0 px (T_g = 1 in configuration 3).", ""]
    for k2, e in res.items():
        c = e["check"]
        L.append(f"- {k2}: reconstruction max |T_i - stored| {c['max_abs_T_i_minus_stored']}, a binary {c['a_binary']}, w_geom_term == 1 {c['w_geom_term_all_one']}, w == T_i {c['w_equals_T_i']}")
    L += ["", "| instance | side | px with w < 1 | floor, on outline | floor, parallel | ramp, on outline | ramp, parallel | geometric |", "|---|---|---|---|---|---|---|---|"]
    for k2, e in res.items():
        for s, x in e["sides"].items():
            n = max(x["n_px"], 1)
            L.append(f"| {k2} | {s} | {x['n_px']} | {x['floor_on']} ({x['floor_on'] / n:.2f}) | {x['floor_parallel']} ({x['floor_parallel'] / n:.2f}) | "
                     f"{x['ramp_on']} ({x['ramp_on'] / n:.2f}) | {x['ramp_parallel']} ({x['ramp_parallel'] / n:.2f}) | 0 |")
    L += ["", "Contours that set these pixels (relaxed nodes; share within 2 px of the outline; pixels set), largest first:", ""]
    for k2, e in res.items():
        top = sorted(e["contours"].items(), key=lambda t: -t[1]["pixels_set"])[:8]
        L.append(f"- {k2}: " + "; ".join(f"#{c} {v['relaxed_nodes']} nodes, {v['share_on_outline']:.2f} on, {v['pixels_set']} px" for c, v in top))
    (od / "attrib.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
