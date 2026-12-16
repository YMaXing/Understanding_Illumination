"""Stairs follow-up: the image-wide ratio linking control (ratio_link with rho = −4.45, delta 0.2 / 0.3 / 0.5) on
configuration 3's regions for amir_adnan_023, read-only, no solve (edge_pipeline env):

    <Project>/codebase/edge_pipeline/run.sh <abs path of this file>

1. Largest tread group (of the 99 tread / riser regions) and the number of groups holding tread regions.
2. Sunlit x shaded tread unit pairs (unit classes as stairs023_locrho.py: linkable units of tread regions, >= 80 % of their
   input-reference tread pixels sunlit / shaded, >= 30 reference pixels) that do NOT end in one group, by the first
   failing condition, in this order:
     ratio          light > 1: both branches fail (|dpar| > 0.1 and |s − rho| > delta)
     perpendicular  D_mu / tau_c > 1 (the in-plane, i.e. off-ISD / chromatic, level distance)
     texture        D_tg / tau_c > 1
     linkage        d <= 1 but the two units are in different average-linkage clusters (cut at 1)
     other          d <= 1, same cluster, but the regions stay apart (the material-boundary guard skipped the union)
   plus, for each condition, how many of these pairs fail it at all (conditions overlap).
3. The sunlit x shaded unit pairs that pass d <= 1: fully sunlit / fully shaded units against units in the soft shadow edge.
   Soft-edge pixel: Gaussian(sigma 2)-smoothed mean log I between 20 % and 80 % of the way from the shaded-tread median to
   the sunlit-tread median (input-reference masks). A unit is "in the soft edge" when >= 20 % of its stair pixels are soft-
   edge pixels (counts at 10 % and 30 % too). Orientation (tread / riser by the geometry normal) is added for context.
Gate: the largest tread group and the passing pair counts must equal locrho.json's control rows. Writes
OUT/followup/control.json and control_pairs.csv.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stairs023_common as SC  # noqa: E402
import stairs023_regions as SR  # noqa: E402

from edge_pipeline import config as CF  # noqa: E402
from edge_pipeline import linking as LK  # noqa: E402
from edge_pipeline import pipeline as PL  # noqa: E402
from edge_pipeline import regions as RE  # noqa: E402

DELTAS = (0.2, 0.3, 0.5)
PURE, MIN_REF = 0.8, 30
EDGE_LO, EDGE_HI, EDGE_SIGMA = 0.2, 0.8, 2.0
EDGE_SHARES = (0.1, 0.2, 0.3)
OUTF = SC.OUT / "followup"


def main():
    SC.split_guard()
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
    assert np.array_equal(s2, saved["s2"]) and np.array_equal(units, saved["s1"])
    prm = cfg.policy.regions.builder
    from edge_pipeline import adapters as AD
    ev, _, _ = AD.load(setname, SC.STEM, w_min=cfg.policy.weight.w_min)
    im, mat, occ, sky = PL.region_inputs(setname, SC.STEM, ev, run.graph, prm)
    from edge_pipeline.regions_v4 import load_rho
    rho = float(load_rho(SC.STEM)["rho"])
    base = RE.prepare(units, mat, occ, im, prm, False, None)["base"]
    nreg, K = int(s2.max()), int(units.max())

    N = LK.nodes(units, im, prm, base, {k: base[k].idx for k in base})
    ids = np.flatnonzero(N.linkable)
    U, L = N.isd[ids], N.level[ids]
    nn = U[:, None, :] + U[None, :, :]
    nn = nn / np.maximum(np.linalg.norm(nn, axis=-1, keepdims=True), 1e-12)
    dpar = (nn * (L[:, None, :] - L[None, :, :])).sum(-1)
    s = np.where(L.mean(1)[:, None] <= L.mean(1)[None, :], dpar, -dpar)
    dmu = LK.pairwise_dmu(N, ids, prm)
    dtg = LK.pairwise_dtg(N, ids, prm.floor)
    sym = lambda m: np.maximum(m, m.T)
    reg_u = SR.region_of_units(units, s2)
    rid = reg_u[ids]
    cannot = LK.cannot_regions(o.rag, reg_u)
    tread = [int(x) for x in saved["tread"]]

    # unit classes (as stairs023_locrho.py)
    ref = np.load(SC.OUT / "step4_masks_input_reference.npz")
    litI, shdI = ref["lit_tread_input"], ref["shaded_tread_input"]
    nlu = np.bincount(units.ravel(), weights=litI.ravel().astype(float), minlength=K + 1)[ids]
    nsu = np.bincount(units.ravel(), weights=shdI.ravel().astype(float), minlength=K + 1)[ids]
    tu = nlu + nsu
    in_tread = np.isin(rid, tread)
    ucls = np.where(~in_tread | (tu < MIN_REF), 0, np.where(nlu >= PURE * tu, 1, np.where(nsu >= PURE * tu, 2, 0)))
    LS = (ucls[:, None] == 1) & (ucls[None, :] == 2)
    li, si = np.nonzero(LS)

    # soft shadow edge, per unit
    I = np.exp(im.p.reshape(im.H, im.W, 3))
    mI = np.log(np.maximum(I, 1.0)).mean(-1)
    m_lit, m_shd = float(np.median(mI[litI])), float(np.median(mI[shdI]))
    f = (ndi.gaussian_filter(mI, EDGE_SIGMA) - m_shd) / (m_lit - m_shd)
    soft = (f > EDGE_LO) & (f < EDGE_HI)
    stairs = saved["stairs"]
    n_st = np.bincount(units.ravel(), weights=stairs.ravel().astype(float), minlength=K + 1)[ids]
    n_soft = np.bincount(units.ravel(), weights=(stairs & soft).ravel().astype(float), minlength=K + 1)[ids]
    soft_share = n_soft / np.maximum(n_st, 1)
    # orientation, for context: share of the unit's stair pixels that face up (geometry normal n_y < −0.9)
    geo = np.load(SC.WORK / "geom" / "stage_b" / "geom_v1_1" / f"{SC.STEM}.npz")
    nh, nv = geo["n_hat"], geo["normal_valid"]
    h, w_ = nv.shape
    ri, ci = np.arange(im.H) * h // im.H, np.arange(im.W) * w_ // im.W
    up = (nv[ri][:, ci] & (np.nan_to_num(nh[ri][:, ci][..., 1], nan=0.0) < -0.9)) & stairs
    up_share = np.bincount(units.ravel(), weights=up.ravel().astype(float), minlength=K + 1)[ids] / np.maximum(n_st, 1)
    orient = np.where(up_share >= 0.7, "tread", np.where(up_share <= 0.3, "riser", "mixed"))

    lrec = json.loads((OUTF / "locrho.json").read_text())
    res = dict(rho=rho, n_lit_units=int((ucls == 1).sum()), n_shaded_units=int((ucls == 2).sum()), n_lit_x_shaded=int(LS.sum()),
               soft_edge=dict(definition=f"smoothed (sigma {EDGE_SIGMA}) mean log I between {EDGE_LO} and {EDGE_HI} of the way from the "
                                         "shaded-tread median to the sunlit-tread median (input-reference masks)",
                              median_logI_lit=m_lit, median_logI_shaded=m_shd,
                              lit_units_soft_share=dict(zip(("p50", "p90"), np.percentile(soft_share[ucls == 1], [50, 90]).tolist())),
                              shaded_units_soft_share=dict(zip(("p50", "p90"), np.percentile(soft_share[ucls == 2], [50, 90]).tolist()))),
               deltas={})
    rows = []
    for dl in DELTAS:
        same = np.abs(dpar) / prm.link_dpar_same
        shadow = np.abs(s - rho) / dl
        light = np.minimum(same, shadow)
        d = sym(np.maximum(np.maximum(dmu, dtg) / prm.link_tau_c, light))
        np.fill_diagonal(d, 0.0)
        ug = LK.cluster(ids, d, K, prm.link_method, 1.0)[ids]
        rg, info = LK.guarded_groups(nreg, LK.region_links(ids, d, LK.cluster(ids, d, K, prm.link_method, 1.0), reg_u), 1, cannot)
        # 1. tread groups
        g_of = {r: int(rg[r]) for r in tread}
        sizes = {}
        for r, g in g_of.items():
            sizes[g] = sizes.get(g, 0) + 1
        largest = max(sizes.values())
        ctl = lrec["settings"][f"Wimage_d{dl:g}"]
        # 2. pairs not in one group, by first failing condition
        fail_ratio = sym(light) > 1.0
        fail_perp = sym(dmu) / prm.link_tau_c > 1.0
        fail_tex = sym(dtg) / prm.link_tau_c > 1.0
        ok = d <= 1.0
        same_cl = ug[:, None] == ug[None, :]
        sep = rg[rid[li]] != rg[rid[si]]
        first = {}
        anyf = dict(ratio=0, perpendicular=0, texture=0)
        for a, b, sp in zip(li, si, sep):
            if not sp:
                continue
            if fail_ratio[a, b]:
                c = "ratio"
            elif fail_perp[a, b]:
                c = "perpendicular"
            elif fail_tex[a, b]:
                c = "texture"
            elif not same_cl[a, b]:
                c = "linkage"
            else:
                c = "other (guard)"
            first[c] = first.get(c, 0) + 1
            anyf["ratio"] += int(fail_ratio[a, b])
            anyf["perpendicular"] += int(fail_perp[a, b])
            anyf["texture"] += int(fail_tex[a, b])
        # the ratio failures split by which side of rho the pair's s lies
        rat = [(a, b) for a, b, sp in zip(li, si, sep) if sp and fail_ratio[a, b]]
        s_rat = np.array([s[a, b] for a, b in rat])
        # 3. passing pairs: fully sunlit / fully shaded vs soft edge
        pas = [(a, b) for a, b in zip(li, si) if ok[a, b]]
        n_pass = len(pas)
        if n_pass != ctl["unit_level"]["lit_x_shaded_pass_d"] or largest != ctl["largest"]["n"]:
            raise SystemExit(f"delta {dl}: gate failed ({n_pass} vs {ctl['unit_level']['lit_x_shaded_pass_d']}, {largest} vs {ctl['largest']['n']})")
        edge3 = {}
        for th in EDGE_SHARES:
            e = soft_share >= th
            edge3[f"share>={th:g}"] = dict(both_full=sum(1 for a, b in pas if not e[a] and not e[b]),
                                          sunlit_unit_in_edge=sum(1 for a, b in pas if e[a] and not e[b]),
                                          shaded_unit_in_edge=sum(1 for a, b in pas if not e[a] and e[b]),
                                          both_in_edge=sum(1 for a, b in pas if e[a] and e[b]))
        e20 = soft_share >= 0.2
        orient_pass = {}
        for a, b in pas:
            k = f"{orient[a]}-{orient[b]}"
            orient_pass[k] = orient_pass.get(k, 0) + 1
        res["deltas"][f"{dl:g}"] = dict(
            largest_tread_group=largest, n_tread_groups=len(sizes), links_used=info["links_used"],
            not_in_one_group=int(sep.sum()), in_one_group=int((~sep).sum()),
            first_failing=first, fails_at_all=anyf,
            ratio_failures_s=dict(n=len(s_rat), deeper_than_rho=int((s_rat < rho).sum()), shallower_than_rho=int((s_rat >= rho).sum()),
                                  median_s=float(np.median(s_rat)) if len(s_rat) else None),
            passing=n_pass, passing_in_one_group=sum(1 for a, b in pas if rg[rid[a]] == rg[rid[b]]),
            passing_by_soft_edge=edge3, passing_s_median=float(np.median([s[a, b] for a, b in pas])) if pas else None,
            passing_orientation_sunlit_shaded=orient_pass)
        for a, b in zip(li, si):
            rows.append(dict(delta=dl, unit_sunlit=int(ids[a]), unit_shaded=int(ids[b]), region_sunlit=int(rid[a]), region_shaded=int(rid[b]),
                             s=round(float(s[a, b]), 4), light=round(float(light[a, b]), 4), D_mu_over_tau=round(float(dmu[a, b] / prm.link_tau_c), 4),
                             D_tg_over_tau=round(float(dtg[a, b] / prm.link_tau_c), 4), d=round(float(d[a, b]), 4), same_cluster=bool(same_cl[a, b]),
                             same_group=bool(rg[rid[a]] == rg[rid[b]]), soft_share_sunlit=round(float(soft_share[a]), 3),
                             soft_share_shaded=round(float(soft_share[b]), 3), orient_sunlit=orient[a], orient_shaded=orient[b],
                             soft_edge_unit_sunlit=bool(e20[a]), soft_edge_unit_shaded=bool(e20[b])))
        x = res["deltas"][f"{dl:g}"]
        print(f"delta {dl}: largest {largest} / 99, tread groups {len(sizes)} | apart {x['not_in_one_group']}: first {first} any {anyf} "
              f"| ratio s: {x['ratio_failures_s']} | pass {n_pass} (in one group {x['passing_in_one_group']}) {edge3['share>=0.2']} {orient_pass}", flush=True)
    with open(OUTF / "control_pairs.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    (OUTF / "control.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["soft_edge"], indent=1))
    after = SR.listing(SC.WORK)
    print("stored workdir unchanged:", before == after)
    if before != after:
        raise SystemExit("the stored workdir changed")


if __name__ == "__main__":
    main()
