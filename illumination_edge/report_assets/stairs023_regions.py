"""Stairs diagnostic on amir_adnan_023, region side (edge_pipeline env, the training checkout's code):

    <Project>/codebase/edge_pipeline/run.sh <abs path of this file>

1. Rebuilds configuration 3's bundle in memory from a shadow workdir (read-only symlinks to the stored workdir's stage
   folders; the redirect of tools/e2e_optimum.py) and stops unless its content hash and every array equal the stored
   bundle's. The stored workdir's file listing (path, size, mtime) is compared before and after.
2. Per S2 region pair that shares a boundary: |Γ| and the builder's own merge terms summed over the unit edges between the
   two regions (A attraction, R covered material length, T soft step score; c = A − beta·R − gamma·T must be ≤ 0, else stop),
   plus the share of Γ within r_b of an occlusion (depth) edge and within 2 px of a relaxed illumination node.
3. Ratio-gated linking (regions_v5.ratio_link, Phase 8e Part D, the policy's link defaults) on configuration 3's regions,
   with its thresholds (link_tau_c, link_delta, link_dpar_same) scaled by k in {1, 1.5, 2, 3}; per stair region pair the
   region-level statistics and the unit-level minimum d; false links at annotated material pairs.
4. The loss inputs of counterfactuals (b) all stair tread / riser regions in one group and (c) S2 rebuilt on the S1
   units without depth-edge ridges (stairs023_s1.py).
Writes under OUT only.
"""
import csv
import dataclasses
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stairs023_common as SC  # noqa: E402

TOOLS = SC.CB / "edge_pipeline" / "tools"
sys.path.insert(0, str(SC.CB / "edge_pipeline"))
sys.path.insert(0, str(TOOLS))
import e2e_optimum as E2E  # noqa: E402
from edge_pipeline import config as CF  # noqa: E402
from edge_pipeline import linking as LK  # noqa: E402
from edge_pipeline import pipeline as PL  # noqa: E402
from edge_pipeline import region_eval as RV  # noqa: E402
from edge_pipeline import regions as RE  # noqa: E402
from edge_pipeline import regions_v5 as R5  # noqa: E402
from edge_pipeline import writer as WR  # noqa: E402
from edge_pipeline.policy import dist_to  # noqa: E402

KS = (1.0, 1.5, 2.0, 3.0)
STAGES = ("images", "isd", "det", "probe", "geom", "export", "bundle_v1", "rho", "cscores", "regions")


def listing(root):
    out = {}
    for dp, dn, fn in os.walk(root, followlinks=False):
        for f in fn:
            p = Path(dp) / f
            st = p.lstat()
            out[str(p.relative_to(root))] = (st.st_size, st.st_mtime_ns)
    return out


def shadow():
    S = SC.OUT / "work" / "shadow"
    if S.exists():
        shutil.rmtree(S)
    S.mkdir(parents=True)
    for k in STAGES:
        (S / k).symlink_to(SC.WORK / k)
    return S


def region_of_units(units, s2):
    reg = np.zeros(int(units.max()) + 1, np.int64)
    reg[units.ravel()] = s2.ravel()
    return reg


def boundary_table(units, s2, R, AR, prm, occ, relaxed):
    """Per region pair (a < b) with a shared boundary: summed |Γ|, covered, A, R, T, net c, depth share, step share."""
    T3 = RE.gamma_triples(units)
    reg = region_of_units(units, s2)
    occ_near = (dist_to(occ) <= prm.r_b).ravel() if occ.any() else np.zeros(units.size, bool)
    step_near = (dist_to(relaxed) <= 2.0).ravel() if relaxed.any() else np.zeros(units.size, bool)
    ra, rb = reg[T3[:, 0]], reg[T3[:, 1]]
    cross = ra != rb
    key = np.c_[np.minimum(ra, rb), np.maximum(ra, rb)][cross]
    pix = T3[cross, 2]
    out = {}
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    occ_n = np.bincount(inv, weights=occ_near[pix].astype(float), minlength=len(uk))
    stp_n = np.bincount(inv, weights=step_near[pix].astype(float), minlength=len(uk))
    for (a, b), o, s in zip(uk, occ_n, stp_n):
        out[(int(a), int(b))] = dict(gamma=0, covered=0, A=0.0, R=0.0, T=0.0, occ_px=int(o), step_px=int(s))
    rr_a, rr_b = reg[R[:, 0]], reg[R[:, 1]]
    for i in np.flatnonzero(rr_a != rr_b):
        k = (int(min(rr_a[i], rr_b[i])), int(max(rr_a[i], rr_b[i])))
        e = out[k]
        e["gamma"] += int(R[i, 2])
        e["covered"] += int(R[i, 3])
        e["A"] += float(AR[i, 0])
        e["R"] += float(AR[i, 1])
        e["T"] += float(AR[i, 2]) if AR.shape[1] > 2 else 0.0
    for k, e in out.items():
        e["c"] = e["A"] - prm.beta * e["R"] - prm.score_gamma * e["T"]
        e["occ_share"] = e["occ_px"] / max(e["gamma"], 1)
        e["step_share"] = e["step_px"] / max(e["gamma"], 1)
        # what holds the boundary, from the builder's own terms (c <= 0 means beta R + gamma T >= A)
        if e["A"] <= 0:
            cause = "appearance"            # no attraction at all: every unit pair across it is at d >= lo
        elif prm.beta * e["R"] >= e["A"]:
            cause = "material"              # the covered material length alone outweighs the attraction
        else:
            cause = "step_score"            # the soft step score term is needed to keep it
        e["cause"] = cause
        e["type"] = ("material edge" if cause == "material" else
                     "depth-edge bound" if e["occ_share"] >= 0.5 else f"other ({cause.replace('_', ' ')})")
    return out


def unit_d(units, im, prm, base, rho):
    """The unit-level link distance d exactly as regions_v5.ratio_link forms it (thresholds at scale 1)."""
    core = {k: base[k].idx for k in base}
    N = LK.nodes(units, im, prm, base, core)
    ids = np.flatnonzero(N.linkable)
    U, L = N.isd[ids], N.level[ids]
    n = U[:, None, :] + U[None, :, :]
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    D = L[:, None, :] - L[None, :, :]
    dpar = (n * D).sum(-1)
    darker_u = L.mean(1)[:, None] <= L.mean(1)[None, :]
    s = np.where(darker_u, dpar, -dpar)
    light = np.minimum(np.abs(dpar) / prm.link_dpar_same, np.abs(s - rho) / prm.link_delta)
    dmu = LK.pairwise_dmu(N, ids, prm)
    dtg = LK.pairwise_dtg(N, ids, prm.floor)
    d = np.maximum(np.maximum(dmu, dtg) / prm.link_tau_c, light)
    d = np.maximum(d, d.T)
    np.fill_diagonal(d, 0.0)
    return N, ids, d, dict(dpar=dpar, light=light, dmu=dmu, dtg=dtg)


def region_stats(units, s2, im, prm, base, rho, regs):
    """Region-level link statistics on each region's pooled unit cores (descriptive; the test itself is unit-level)."""
    reg = region_of_units(units, s2)
    st, tg = {}, {}
    for r in regs:
        us = np.flatnonzero(reg == r)
        idx = np.concatenate([base[int(u)].idx for u in us if u > 0]) if len(us) else np.zeros(0, np.int64)
        st[r] = RE.stats_of(im, idx)
        tg[r] = LK.grad_energy(im, {r: idx})[r][3] if len(idx) else float("nan")
    out = {}
    for i, a in enumerate(regs):
        for b in regs[i + 1:]:
            A, B = st[a], st[b]
            if A.n == 0 or B.n == 0:
                continue
            n = A.isd + B.isd
            n = n / max(np.linalg.norm(n), 1e-12)
            dm = A.level - B.level
            dpar = float(n @ dm)
            s = dpar if A.level.mean() <= B.level.mean() else -dpar
            light = min(abs(dpar) / prm.link_dpar_same, abs(s - rho) / prm.link_delta)
            dperp = float(np.sqrt(max(dm @ dm - dpar * dpar, 0.0)))
            dmu = RE.region_distance(A, B, prm)
            ta, tb = tg[a] / 4 + prm.floor ** 2, tg[b] / 4 + prm.floor ** 2
            dtg = 0.5 * abs(np.log(ta / tb)) if np.isfinite(ta) and np.isfinite(tb) else float("nan")
            d = max(max(dmu, dtg) / prm.link_tau_c, light)
            out[(a, b)] = dict(dpar=dpar, s_minus_rho=s - rho, dperp=dperp, light=light, dmu=dmu, dtg=dtg, d_region=d)
    return out


def main():
    SC.split_guard()
    SC.OUT.mkdir(parents=True, exist_ok=True)
    before = listing(SC.WORK)
    S = shadow()
    P = E2E.paths(S, SC.STEM, "cfg3")
    try:
        from edge_pipeline.aux_inputs import set_of
        setname = set_of(SC.STEM)
    except KeyError:
        setname = "e2e"
    E2E.redirect(P, SC.STEM, setname)
    import cv2
    cv2.setNumThreads(1)
    cfg = CF.load(E2E.CONFIG_C3)
    run = PL.run(cfg, setname, SC.STEM)
    rb = SC.OUT / "work" / "bundle_rebuild"
    if rb.exists():
        shutil.rmtree(rb)
    WR.bundle_from_run(run, cfg, created=E2E.CREATED_C3).write(rb)
    jn = json.loads((rb / f"{SC.STEM}.json").read_text())
    js = json.loads((SC.WORK / "bundle" / f"{SC.STEM}.json").read_text())
    zs, zn = np.load(SC.WORK / "bundle" / f"{SC.STEM}.npz"), np.load(rb / f"{SC.STEM}.npz")
    diff = [k for k in zs.files if k not in zn.files or not np.array_equal(zs[k], zn[k])]
    gate = dict(set=setname, content_hash_stored=js["content_hash"], content_hash_rebuilt=jn["content_hash"], arrays_differing=diff)
    print("bundle gate", gate)
    if diff or jn["content_hash"] != js["content_hash"]:
        raise SystemExit("configuration 3's bundle does not reproduce: stop")

    prm = cfg.policy.regions.builder
    o = run.regions
    units, s2 = o.s1, o.s2
    from edge_pipeline import adapters as AD
    ev, _, prov = AD.load(setname, SC.STEM, w_min=cfg.policy.weight.w_min)
    im, mat, occ, sky = PL.region_inputs(setname, SC.STEM, ev, run.graph, prm)
    from edge_pipeline.regions_v4 import load_rho
    extra = dict(relaxed=run.out.relaxed, h29=ev.get("mat.edges_h29"), rho=load_rho(SC.STEM), ev=ev, stem=SC.STEM)
    rho = float(extra["rho"]["rho"])
    prep = RE.prepare(units, mat, occ, im, prm, False, None)
    R = prep["R"]
    Tsc, _ = R5.step_logit_term(units, R, extra, prm.score_cache_sha256)
    AR = RE.gaec_weights(R, prep["base"], prm, Tsc)
    # region pipeline check: the direct build on the stored units equals the run's regions
    o2 = RE.build(units, mat, occ, sky, im, prm, False, o.s1_key, prep, extra=extra)
    assert np.array_equal(o2.s2, s2) and all(np.array_equal(o2.masks[k], o.masks[k]) for k in o.masks), "direct build differs"

    stairs, rail = SC.stair_masks()
    nreg = int(s2.max())
    area = np.bincount(s2.ravel(), minlength=nreg + 1)
    st_px = np.bincount(s2.ravel(), weights=stairs.ravel().astype(float), minlength=nreg + 1).astype(int)
    rail_px = np.bincount(s2.ravel(), weights=rail.ravel().astype(float), minlength=nreg + 1).astype(int)
    touch = [r for r in range(1, nreg + 1) if st_px[r] > 0]
    tread = [r for r in touch if st_px[r] >= 0.5 * area[r]]
    print(f"regions touching the stairs {len(touch)}; tread / riser regions (>= 50% stair pixels) {len(tread)}")

    B = boundary_table(units, s2, R, AR, prm, occ, run.out.relaxed)
    bad = [k for k, e in B.items() if e["c"] > 1e-9]
    if bad:
        raise SystemExit(f"{len(bad)} region pairs with a positive net cost: the merge reconstruction is wrong")
    with open(SC.OUT / "boundaries.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["region_a", "region_b", "a_touches_stairs", "b_touches_stairs", "gamma_px", "covered_px", "A_attraction", "R_covered",
                    "T_step_score", "net_cost_c", "occlusion_share", "step_evidence_share", "held_by", "edge_type"])
        for (a, b), e in sorted(B.items()):
            if a in touch or b in touch:
                w.writerow([a, b, int(a in touch), int(b in touch), e["gamma"], e["covered"], f"{e['A']:.3f}", f"{e['R']:.1f}",
                            f"{e['T']:.3f}", f"{e['c']:.3f}", f"{e['occ_share']:.3f}", f"{e['step_share']:.3f}", e["cause"], e["type"]])

    # ---- linking (step 3)
    N, ids, d1, parts = unit_d(units, im, prm, prep["base"], rho)
    reg_u = region_of_units(units, s2)
    rid = reg_u[ids]
    base_prm = dataclasses.replace(prm, link=True)
    defaults = dict(link_tau_c=base_prm.link_tau_c, link_delta=base_prm.link_delta, link_dpar_same=base_prm.link_dpar_same,
                    link_method=base_prm.link_method)
    rows = [dict(t=p["pair_id"], type=p["type_code"], A=(int(round(float(p["A_y"]))), int(round(float(p["A_x"]))), int(p["A_r"])),
                 B=(int(round(float(p["B_y"]))), int(round(float(p["B_x"]))), int(p["B_r"]))) for p in SC.pairs()]
    for r in rows:
        r["ra"] = RV.end_label(s2, *r["A"])
        r["rb"] = RV.end_label(s2, *r["B"])
    link = dict(defaults=defaults, rho=rho, n_linkable_units=int(len(ids)), per_k={})
    groups_k = {}
    for k in KS:
        pk = dataclasses.replace(base_prm, link_tau_c=defaults["link_tau_c"] * k, link_delta=defaults["link_delta"] * k,
                                 link_dpar_same=defaults["link_dpar_same"] * k)
        rg, inf = R5.ratio_link(units, s2, o.rag, im, pk, prep["base"], rho)
        groups_k[k] = rg
        if k == 1.0:   # check the re-formed d against the real function: same unit clustering and region links
            ug = LK.cluster(ids, d1, int(units.max()), pk.link_method, 1.0)
            rg_mine, _ = LK.guarded_groups(nreg, LK.region_links(ids, d1, ug, reg_u), 1, LK.cannot_regions(o.rag, reg_u))
            assert np.array_equal(rg_mine, rg), "unit d re-formation differs from ratio_link"
        multi = {}
        for r in tread:
            multi.setdefault(int(rg[r]), []).append(r)
        stair_groups = [v for v in multi.values() if len(v) > 1]
        joined = lambda r: r["ra"] > 0 and r["rb"] > 0 and r["ra"] != r["rb"] and rg[r["ra"]] == rg[r["rb"]]
        new = [dict(t=r["t"], type=r["type"], ra=r["ra"], rb=r["rb"]) for r in rows if joined(r)]
        link["per_k"][str(k)] = dict(info=inf, thresholds=dict(link_tau_c=pk.link_tau_c, link_delta=pk.link_delta, link_dpar_same=pk.link_dpar_same),
                                     tread_groups_linked=stair_groups,
                                     tread_regions_in_largest_group=max((len(v) for v in multi.values()), default=0),
                                     n_tread_groups=len(multi),
                                     false_links_m=sum(1 for x in new if x["type"] == "m"), false_links_b=sum(1 for x in new if x["type"] == "b"),
                                     joined_i=sum(1 for x in new if x["type"] == "i"), joined_dR=sum(1 for x in new if x["type"] == "d_R"),
                                     joined_s=sum(1 for x in new if x["type"].startswith("s")), joined_pairs=new,
                                     multi_region_groups_imagewide=int(inf.get("n_multi_region_groups", 0)))
        print(f"k {k}: links used {inf.get('links_used')}, tread groups {len(multi)} (largest {link['per_k'][str(k)]['tread_regions_in_largest_group']}), "
              f"false links m {link['per_k'][str(k)]['false_links_m']} b {link['per_k'][str(k)]['false_links_b']}")
    (SC.OUT / "linking.json").write_text(json.dumps(link, indent=1, default=float))
    # per stair region pair: region-level statistics and the unit-level minimum d (the quantity the test thresholds)
    RS = region_stats(units, s2, im, prm, prep["base"], rho, touch)
    with open(SC.OUT / "link_pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group_a", "group_b", "both_tread_riser", "adjacent", "dpar_along_isd", "s_minus_rho", "dperp_in_plane", "light_term",
                    "D_mu_in_plane", "D_tg_texture", "d_region", "n_unit_pairs", "min_unit_d", "min_unit_dpar", "min_unit_light",
                    "min_unit_D_mu", "min_unit_D_tg", "threshold_d", "linked_k1", "linked_k1.5", "linked_k2", "linked_k3"])
        pos = {int(u): i for i, u in enumerate(ids)}
        by_reg = {}
        for i, r in enumerate(rid):
            by_reg.setdefault(int(r), []).append(i)
        for (a, b), e in sorted(RS.items()):
            ia, ib = by_reg.get(a, []), by_reg.get(b, [])
            if ia and ib:
                sub = d1[np.ix_(ia, ib)]
                j = np.unravel_index(int(np.argmin(sub)), sub.shape)
                u, v = ia[j[0]], ib[j[1]]
                mu = [float(sub[j]), float(parts["dpar"][u, v]), float(parts["light"][u, v]), float(parts["dmu"][u, v]), float(parts["dtg"][u, v])]
                npairs = len(ia) * len(ib)
            else:
                mu, npairs = [float("nan")] * 5, 0
            w.writerow([a, b, int(a in tread and b in tread), int((min(a, b), max(a, b)) in B),
                        *(f"{e[k]:.4f}" for k in ("dpar", "s_minus_rho", "dperp", "light", "dmu", "dtg", "d_region")),
                        npairs, *(f"{x:.4f}" for x in mu), "1.0 x k",
                        *(int(groups_k[k][a] == groups_k[k][b]) for k in KS)])

    # ---- counterfactual loss inputs (step 4)
    elig = ~(o.masks["band"] | o.masks["sky"] | o.masks["saturated"] | o.masks["small"])
    gb = s2.copy()
    tgt = min(tread)
    gb[np.isin(s2, tread)] = tgt
    units_c = np.load(SC.OUT / "work" / "s1_nodepth" / "s1" / "h0.5_a16" / f"{SC.STEM}.npz")["units"]
    oc = RE.build(units_c, mat, occ, sky, im, prm, False, {}, None, extra=extra)
    elig_c = ~(oc.masks["band"] | oc.masks["sky"] | oc.masks["saturated"] | oc.masks["small"])
    print("(c) regions", nreg, "->", int(oc.s2.max()), "| eligible px", int(elig.sum()), "->", int(elig_c.sum()))
    np.savez_compressed(SC.OUT / "work" / "cf_inputs.npz", regions_a=s2.astype(np.int64), eligible_a=elig, regions_b=gb.astype(np.int64),
                        eligible_b=elig, regions_c=oc.s2.astype(np.int64), eligible_c=elig_c, units_c=units_c)
    pc = RE.prepare(units_c, mat, occ, im, prm, False, None)
    ARc = RE.gaec_weights(pc["R"], pc["base"], prm, R5.step_logit_term(units_c, pc["R"], extra, prm.score_cache_sha256)[0])
    Bc = boundary_table(units_c, oc.s2, pc["R"], ARc, prm, occ, run.out.relaxed)
    np.savez_compressed(SC.OUT / "work" / "regions.npz", s1=units, s2=s2, stairs=stairs, rail=rail, eligible=elig, occ=occ, mat=mat,
                        relaxed=run.out.relaxed, band=o.masks["band"], small=o.masks["small"], s2_c=oc.s2, touch=np.array(touch),
                        tread=np.array(tread), area=area, stair_px=st_px, rail_px=rail_px,
                        **{f"groups_k{k:g}": groups_k[k][s2] for k in KS})
    reg_info = {str(r): dict(area=int(area[r]), stair_px=int(st_px[r]), rail_px=int(rail_px[r]), tread=r in tread) for r in touch}
    bsum = {}
    for (a, b), e in B.items():
        for r, nb in ((a, b), (b, a)):
            if str(r) in reg_info:
                bsum.setdefault(str(r), []).append(dict(nb=nb, gamma=e["gamma"], type=e["type"], cause=e["cause"], occ_share=e["occ_share"]))
    stairs_c = sorted({int(x) for x in np.unique(oc.s2[stairs])})
    tread_c = [r for r in stairs_c if (stairs & (oc.s2 == r)).sum() >= 0.5 * (oc.s2 == r).sum()]
    meta = dict(gate=gate, rho=rho, n_regions=nreg, n_regions_c=int(oc.s2.max()), n_units=int(units.max()), n_units_c=int(units_c.max()),
                touch=touch, tread=tread, tread_group_b=tgt, regions=reg_info, boundaries=bsum, tread_c=tread_c,
                prm=dict(beta=prm.beta, score_gamma=prm.score_gamma, r_b=prm.r_b, veto_threshold=prm.veto_threshold, L_min=prm.L_min, phi=prm.phi),
                occ_px=int(occ.sum()), occ_px_on_stairs=int((occ & stairs).sum()),
                types_c={k: sum(1 for e in Bc.values() if e["type"] == k) for k in sorted({e["type"] for e in Bc.values()})},
                types={k: sum(1 for e in B.values() if e["type"] == k) for k in sorted({e["type"] for e in B.values()})})
    (SC.OUT / "work" / "regions_meta.json").write_text(json.dumps(meta, indent=1, default=float))
    after = listing(SC.WORK)
    print("stored workdir unchanged:", before == after)
    if before != after:
        raise SystemExit("the stored workdir changed")


if __name__ == "__main__":
    main()
