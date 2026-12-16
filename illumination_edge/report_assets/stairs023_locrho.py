"""Stairs follow-up, item 4: ratio-gated linking with a LOCAL shadow ratio, on configuration 3's regions for
amir_adnan_023 (edge_pipeline env; linking test only, no solve):

    <Project>/codebase/edge_pipeline/run.sh <abs path of this file>

Everything is regions_v5.ratio_link (Phase 8e Part D, policy defaults tau_c 2.0, same-light tolerance 0.1, average linkage,
the material-boundary guard) except the shadow-ratio branch of the light term:
    light = min(|dpar| / 0.1, |s - rho_local(R_a, R_b)| / delta)
where s = (darker − brighter unit level) along the pair's mean ISD (ratio_link's s), R_a / R_b the S2 regions of the two
units, and rho_local the median along-ISD log step of the step detector's illumination edges within W px of either region
(an undefined rho_local, no edge within W, fails the shadow branch). W in {50, 100, 200}, delta in {0.2, 0.3, 0.5}; the
image-wide rho (−4.45) with the same deltas is the control.
Illumination edges: configuration 3's relaxed illumination nodes (run.out.relaxed: step detector nodes not covered by
material, the set the soft step score uses). Per edge pixel, with the step detector's convention (sigma 4, d = 3a = 12 px):
log RGB and log luma Gaussian-smoothed at sigma 4, normal = the smoothed log-luma gradient direction, the smoothed log RGB
sampled bilinearly at p ± 12 n; step = unit ISD(p) . (l_darker side − l_brighter side) (≤ 0 for a shadow).
Gate: with rho_local = the image rho everywhere and delta 0.5 the groups equal ratio_link's exactly.
Reads only; writes OUT/followup/.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stairs023_common as SC  # noqa: E402
import stairs023_regions as SR  # noqa: E402  (shadow workdir, the redirect and the configuration-3 run)

from edge_pipeline import config as CF  # noqa: E402
from edge_pipeline import linking as LK  # noqa: E402
from edge_pipeline import pipeline as PL  # noqa: E402
from edge_pipeline import region_eval as RV  # noqa: E402
from edge_pipeline import regions as RE  # noqa: E402
from edge_pipeline import regions_v5 as R5  # noqa: E402
from edge_pipeline.policy import dist_to  # noqa: E402

WS = (50, 100, 200)
DELTAS = (0.2, 0.3, 0.5)
SIGMA, DSTEP = 4.0, 12.0
PURE, MIN_REF = 0.8, 200
OUTF = SC.OUT / "followup"


def edge_steps(I, isd_unit, edges):
    """Along-ISD log step (darker − brighter) at every edge pixel, the step detector's sigma 4 / d 12 convention."""
    l = np.log(np.maximum(I, 1.0))
    Y = 0.2126 * I[..., 0] + 0.7152 * I[..., 1] + 0.0722 * I[..., 2]
    ly = ndi.gaussian_filter(np.log(np.maximum(Y, 1.0)), SIGMA)
    ls = np.stack([ndi.gaussian_filter(l[..., c], SIGMA) for c in range(3)], -1)
    gr, gc = np.gradient(ly)
    rr, cc = np.nonzero(edges)
    g = np.hypot(gr[rr, cc], gc[rr, cc]) + 1e-12
    nr, nc = gr[rr, cc] / g, gc[rr, cc] / g
    samp = lambda sgn: np.stack([ndi.map_coordinates(ls[..., c], [rr + sgn * DSTEP * nr, cc + sgn * DSTEP * nc], order=1, mode="nearest")
                                 for c in range(3)], -1)
    P, Q = samp(1.0), samp(-1.0)
    yp = ndi.map_coordinates(ly, [rr + DSTEP * nr, cc + DSTEP * nc], order=1, mode="nearest")
    yq = ndi.map_coordinates(ly, [rr - DSTEP * nr, cc - DSTEP * nc], order=1, mode="nearest")
    dark_minus_bright = np.where((yp >= yq)[:, None], Q - P, P - Q)
    u = isd_unit[rr, cc]
    return rr * I.shape[1] + cc, (u * dark_minus_bright).sum(-1)


def main():
    SC.split_guard()
    OUTF.mkdir(parents=True, exist_ok=True)
    before = SR.listing(SC.WORK)
    S = SR.shadow()
    P = SR.E2E.paths(S, SC.STEM, "cfg3")
    from edge_pipeline.aux_inputs import set_of
    setname = set_of(SC.STEM)
    SR.E2E.redirect(P, SC.STEM, setname)
    import cv2
    cv2.setNumThreads(1)
    cfg = CF.load(SR.E2E.CONFIG_C3)
    run = PL.run(cfg, setname, SC.STEM)
    o = run.regions
    units, s2 = o.s1, o.s2
    saved = np.load(SC.OUT / "work" / "regions.npz")
    assert np.array_equal(s2, saved["s2"]) and np.array_equal(units, saved["s1"]), "configuration 3's regions differ from the first run"
    prm = cfg.policy.regions.builder
    from edge_pipeline import adapters as AD
    ev, _, _ = AD.load(setname, SC.STEM, w_min=cfg.policy.weight.w_min)
    im, mat, occ, sky = PL.region_inputs(setname, SC.STEM, ev, run.graph, prm)
    from edge_pipeline.regions_v4 import load_rho
    rho_img = float(load_rho(SC.STEM)["rho"])
    base = RE.prepare(units, mat, occ, im, prm, False, None)["base"]
    nreg = int(s2.max())

    # unit-level terms, exactly as ratio_link forms them
    N = LK.nodes(units, im, prm, base, {k: base[k].idx for k in base})
    ids = np.flatnonzero(N.linkable)
    U, L = N.isd[ids], N.level[ids]
    nn = U[:, None, :] + U[None, :, :]
    nn = nn / np.maximum(np.linalg.norm(nn, axis=-1, keepdims=True), 1e-12)
    dpar = (nn * (L[:, None, :] - L[None, :, :])).sum(-1)
    s = np.where(L.mean(1)[:, None] <= L.mean(1)[None, :], dpar, -dpar)
    base_term = np.maximum(LK.pairwise_dmu(N, ids, prm), LK.pairwise_dtg(N, ids, prm.floor)) / prm.link_tau_c
    reg_u = SR.region_of_units(units, s2)
    rid = reg_u[ids]
    cannot = LK.cannot_regions(o.rag, reg_u)
    K = int(units.max())

    def groups(rho_mat, delta):
        rho_uv = rho_mat[rid[:, None], rid[None, :]]
        sh = np.where(np.isfinite(rho_uv), np.abs(s - rho_uv) / delta, np.inf)
        d = np.maximum(base_term, np.minimum(np.abs(dpar) / prm.link_dpar_same, sh))
        d = np.maximum(d, d.T)
        np.fill_diagonal(d, 0.0)
        ug = LK.cluster(ids, d, K, prm.link_method, 1.0)
        links = LK.region_links(ids, d, ug, reg_u)
        rg, info = LK.guarded_groups(nreg, links, 1, cannot)
        groups.last = dict(d=d, sh=sh, ug=ug)
        return rg, info, links

    # gate: constant image rho, delta 0.5 = ratio_link
    import dataclasses
    rg_ref, _ = R5.ratio_link(units, s2, o.rag, im, dataclasses.replace(prm, link=True), base, rho_img)
    rg_gate, _, _ = groups(np.full((nreg + 1, nreg + 1), rho_img), prm.link_delta)
    assert np.array_equal(rg_ref, rg_gate), "the local-rho linking does not reduce to ratio_link"
    print("gate: constant rho reproduces ratio_link")

    # edge steps and local rho per region pair
    I = np.exp(im.p.reshape(im.H, im.W, 3))
    edges = run.out.relaxed.astype(bool)
    eidx, est = edge_steps(I, im.u.reshape(im.H, im.W, 3), edges)
    regs = np.unique(rid)
    rho_W = {}
    for W in WS:
        near = {}
        for r in regs:
            dr = ndi.distance_transform_edt(s2 != r)
            near[r] = dr.ravel()[eidx] <= W
        M = np.full((nreg + 1, nreg + 1), np.nan)
        for i, a in enumerate(regs):
            for b in regs[i:]:
                sel = near[a] | near[b]
                if sel.any():
                    M[a, b] = M[b, a] = float(np.median(est[sel]))
        rho_W[W] = M
        print(f"W {W}: local rho defined for {np.isfinite(M[np.ix_(regs, regs)]).mean():.3f} of region pairs", flush=True)

    # pairs, tread classes
    rows = [dict(t=p["pair_id"], type=p["type_code"],
                 ra=RV.end_label(s2, int(round(float(p["A_y"]))), int(round(float(p["A_x"]))), int(p["A_r"])),
                 rb=RV.end_label(s2, int(round(float(p["B_y"]))), int(round(float(p["B_x"]))), int(p["B_r"]))) for p in SC.pairs()]
    tread = [int(x) for x in saved["tread"]]
    ref = np.load(SC.OUT / "step4_masks_input_reference.npz")
    litI, shdI = ref["lit_tread_input"], ref["shaded_tread_input"]
    nl = np.bincount(s2.ravel(), weights=litI.ravel().astype(float), minlength=nreg + 1)
    ns = np.bincount(s2.ravel(), weights=shdI.ravel().astype(float), minlength=nreg + 1)
    cls = {}
    for r in tread:
        tot = nl[r] + ns[r]
        cls[r] = ("none" if tot < MIN_REF else "lit" if nl[r] >= PURE * tot else "shaded" if ns[r] >= PURE * tot else "mixed")
    # stairs' local rho, descriptive: over pairs of one lit and one shaded tread region
    lit_r = [r for r in tread if cls[r] == "lit"]
    shd_r = [r for r in tread if cls[r] == "shaded"]
    stairs_mask = saved["stairs"].ravel()[eidx]

    # unit-level classes on the stairs: linkable units of tread regions, by the input-reference masks
    nlu = np.bincount(units.ravel(), weights=litI.ravel().astype(float), minlength=K + 1)[ids]
    nsu = np.bincount(units.ravel(), weights=shdI.ravel().astype(float), minlength=K + 1)[ids]
    in_tread = np.isin(rid, tread)
    tu = nlu + nsu
    ucls = np.where(~in_tread | (tu < 30), 0, np.where(nlu >= PURE * tu, 1, np.where(nsu >= PURE * tu, 2, 0)))   # 1 lit, 2 shaded
    LS = (ucls[:, None] == 1) & (ucls[None, :] == 2)
    s_ls = np.abs(s[LS])
    res_unit = dict(n_lit_units=int((ucls == 1).sum()), n_shaded_units=int((ucls == 2).sum()), n_lit_x_shaded_pairs=int(LS.sum()),
                    s_lit_x_shaded=dict(median=float(-np.median(s_ls)), p10=float(-np.percentile(s_ls, 90)), p90=float(-np.percentile(s_ls, 10))),
                    dpar_same_light_passing=int((np.abs(dpar[LS]) <= prm.link_dpar_same).sum()),
                    base_term_passing=int((base_term[LS] <= 1.0).sum()))

    def unit_view():
        L_ = groups.last
        same = np.abs(dpar) / prm.link_dpar_same <= 1.0
        shad = L_["sh"] <= 1.0
        ok = L_["d"] <= 1.0
        ug = L_["ug"][ids]
        clus = ug[:, None] == ug[None, :]
        return dict(lit_x_shaded_pass_d=int((LS & ok).sum()), via_shadow_branch=int((LS & ok & shad).sum()),
                    via_same_light_branch_only=int((LS & ok & same & ~shad).sum()),
                    shadow_branch_passing_ignoring_other_terms=int((LS & shad).sum()),
                    lit_x_shaded_pass_d_and_same_cluster=int((LS & ok & clus).sum()))

    def summary(rg, info, links):
        mem = {}
        for r in tread:
            mem.setdefault(int(rg[r]), []).append(r)
        comp = {g: dict(n=len(v), lit=sum(cls[r] == "lit" for r in v), shaded=sum(cls[r] == "shaded" for r in v),
                        lit_px=int(sum(nl[r] for r in v)), shaded_px=int(sum(ns[r] for r in v)), regions=v) for g, v in mem.items()}
        big = max(comp.values(), key=lambda c: c["n"])
        span = [c for c in comp.values() if c["lit"] and c["shaded"]]
        joined = [r for r in rows if r["ra"] > 0 and r["rb"] > 0 and r["ra"] != r["rb"] and rg[r["ra"]] == rg[r["rb"]]]
        cnt = lambda k: [r["t"] for r in joined if r["type"] == k]
        direct = [dict(a=a, b=b, unit_links=c, same_group=bool(rg[a] == rg[b])) for (a, b), c in links.items()
                  if {cls.get(a), cls.get(b)} == {"lit", "shaded"}]
        tot = nl[tread].sum() + ns[tread].sum()
        return dict(unit_level=unit_view(), info=info, largest=big,
                    largest_share_of_tread_ref_px=float((big["lit_px"] + big["shaded_px"]) / max(tot, 1)),
                    direct_lit_shaded_region_links=direct, largest_spans_both=bool(big["lit"] and big["shaded"]),
                    n_groups_spanning_both=len(span), spanning=sorted(span, key=lambda c: -c["n"])[:3],
                    share_lit_px_in_a_spanning_group=float(sum(c["lit_px"] for c in span) / max(nl[tread].sum(), 1)),
                    share_shaded_px_in_a_spanning_group=float(sum(c["shaded_px"] for c in span) / max(ns[tread].sum(), 1)),
                    false_links_m=cnt("m"), joined_b=cnt("b"), joined_i=cnt("i"), joined_dR=cnt("d_R"),
                    joined_s=[r["t"] for r in joined if r["type"].startswith("s")])

    res = dict(unit_level_stairs=res_unit, rho_image=rho_img, n_edge_px=int(len(eidx)), edge_step_median_all=float(np.median(est)),
               edge_step_median_on_stairs=float(np.median(est[stairs_mask])) if stairs_mask.any() else None,
               n_edge_px_on_stairs=int(stairs_mask.sum()), tread_classes={k: sum(v == k for v in cls.values()) for k in ("lit", "shaded", "mixed", "none")},
               tread_class_of=cls, settings={})
    for W in WS:
        sub = rho_W[W][np.ix_(lit_r, shd_r)]
        res[f"stairs_rho_local_W{W}"] = dict(median_lit_x_shaded=float(np.nanmedian(sub)) if np.isfinite(sub).any() else None,
                                             p10=float(np.nanpercentile(sub, 10)) if np.isfinite(sub).any() else None,
                                             p90=float(np.nanpercentile(sub, 90)) if np.isfinite(sub).any() else None)
    gmaps = {}
    for W in ("image",) + WS:
        for dl in DELTAS:
            M = np.full((nreg + 1, nreg + 1), rho_img) if W == "image" else rho_W[W]
            rg, info, links = groups(M, dl)
            key = f"W{W}_d{dl:g}"
            res["settings"][key] = summary(rg, info, links)
            gmaps[key] = rg[s2].astype(np.int32)
            x = res["settings"][key]
            print(f"{key:14s} links {info['links_used']:4d} | largest tread group {x['largest']['n']:3d} (lit {x['largest']['lit']}, shaded "
                  f"{x['largest']['shaded']}) spans both {x['largest_spans_both']} | groups spanning both {x['n_groups_spanning_both']} | "
                  f"false m {len(x['false_links_m'])} b {len(x['joined_b'])} | i {len(x['joined_i'])} dR {len(x['joined_dR'])} | "
                  f"unit lit x shaded: pass {x['unit_level']['lit_x_shaded_pass_d']} (shadow {x['unit_level']['via_shadow_branch']}, same-light {x['unit_level']['via_same_light_branch_only']}) | largest px share {x['largest_share_of_tread_ref_px']:.2f} | "
                  f"lit/shaded px in spanning groups {x['share_lit_px_in_a_spanning_group']:.2f}/{x['share_shaded_px_in_a_spanning_group']:.2f}", flush=True)
    np.savez_compressed(OUTF / "locrho_groups.npz", **gmaps)
    (OUTF / "locrho.json").write_text(json.dumps(res, indent=1, default=float))
    after = SR.listing(SC.WORK)
    print("stored workdir unchanged:", before == after)
    if before != after:
        raise SystemExit("the stored workdir changed")


if __name__ == "__main__":
    main()
