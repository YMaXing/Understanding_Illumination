"""Material term, part B1 (edge_pipeline env, the training checkout's code; read-only on stored results):

    <Project>/codebase/edge_pipeline/run.sh <abs path of this file>

For amir_adnan_023 and adke_neel_083 (val):
1. Rebuilds configuration 3's bundle in memory from a shadow workdir (read-only symlinks to the stored stage folders, the
   redirect of tools/e2e_optimum.py; as stairs023_regions.py) and stops unless the content hash and every array equal the
   stored bundle's; the stored workdir's file listing is compared before and after.
2. Thin-gap region pairs: every pair of S2 regions that is not 4-adjacent anywhere and whose nearest pixels are closer than
   13 px centre to centre (gap = distance - 1 < 12 px). For each: the gap (px), what lies on the straight segment between
   the two nearest pixels (regions, band / small / sky / saturated pixels), the material class of each side (023: tread /
   riser of the stairs diagnostic's hand mask, rail; 083: hand polygons slab / paver), region-level link statistics
   (stairs023_regions.region_stats) and the unit-level minimum d over the two regions' linkable S1 units with its terms
   (the quantity regions_v5.ratio_link thresholds), the number of linkable units each side, whether the pair's units fall
   in one average-linkage unit group, and whether ratio_link links the two regions at threshold x k, k in {1, 1.5, 2, 3}.
3. Full-resolution crops: input, region map (ids), configuration 3's group map (= the region map: no linking), the
   ratio_link groups at x1 (reference only), and the thin-gap pairs drawn as segments.
Writes OUT/B1/ and OUT/work/B/<stem>_regions.npz (inputs for B2).
"""
import csv
import dataclasses
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402
import stairs023_common as SC  # noqa: E402
import stairs023_regions as SR  # noqa: E402  (imports the training checkout's edge_pipeline; functions reused as is)

E2E, CF, LK, PL, RV, RE, R5, WR = SR.E2E, SR.CF, SR.LK, SR.PL, SR.RV, SR.RE, SR.R5, SR.WR
KS = (1.0, 1.5, 2.0, 3.0)
GAP_MAX = 12
OUTB = MT.OUT / "B1"
WORKB = MT.OUT / "work" / "B"

# adke_neel_083: hand polygon of the concrete slabs (upper left); the rest of the image is the paver field. Drawn from the
# gridded full-resolution input (x = column, y = row) along the slab / paver joint.
SLAB_083 = [(0, 0), (767, 0), (767, 182), (680, 275), (590, 365), (505, 440), (430, 492), (300, 625), (200, 715), (0, 893)]
CROPS = {"amir_adnan_023": (slice(600, 1023), slice(0, 768)), "adke_neel_083": (slice(0, 1023), slice(0, 768))}


def material_classes(stem, s2):
    """Per region: class label. 023: 'tread' (>= 50 % stair pixels, as the stairs diagnostic), 'rail' (>= 30 % rail
    pixels), 'stairs_other' (touches the stairs), '' otherwise. 083: 'slab' / 'paver' by >= 50 % of pixels in the slab
    polygon / outside it."""
    n = int(s2.max())
    area = np.bincount(s2.ravel(), minlength=n + 1)
    cls = [""] * (n + 1)
    if stem == "amir_adnan_023":
        stairs, rail = SC.stair_masks()
        st = np.bincount(s2.ravel(), weights=stairs.ravel().astype(float), minlength=n + 1)
        rl = np.bincount(s2.ravel(), weights=rail.ravel().astype(float), minlength=n + 1)
        for r in range(1, n + 1):
            cls[r] = ("rail" if rl[r] >= 0.3 * area[r] else "tread" if st[r] >= 0.5 * area[r] else
                      "stairs_other" if st[r] > 0 else "")
        masks = dict(stairs=stairs, rail=rail)
    else:
        slab = MT.poly_mask(s2.shape, [SLAB_083])
        sl = np.bincount(s2.ravel(), weights=slab.ravel().astype(float), minlength=n + 1)
        for r in range(1, n + 1):
            cls[r] = "slab" if sl[r] >= 0.5 * area[r] else "paver"
        masks = dict(slab=slab)
    return cls, masks


def adjacency(s2):
    a = np.r_[s2[:, 1:].ravel(), s2[1:, :].ravel()]
    b = np.r_[s2[:, :-1].ravel(), s2[:-1, :].ravel()]
    k = a != b
    return {(int(min(x, y)), int(max(x, y))) for x, y in zip(a[k], b[k])}


def thin_gap_pairs(s2, gap_max=GAP_MAX):
    """{(a, b): (dist, (ya, xa), (yb, xb))} for non-adjacent region pairs with nearest-pixel distance < gap_max + 1."""
    from scipy import ndimage as ndi
    H, W = s2.shape
    adj = adjacency(s2)
    R = int(s2.max())
    sl = ndi.find_objects(s2)
    pad = gap_max + 2
    out = {}
    for a in range(1, R + 1):
        if sl[a - 1] is None:
            continue
        ys, xs = sl[a - 1]
        y0, y1 = max(ys.start - pad, 0), min(ys.stop + pad, H)
        x0, x1 = max(xs.start - pad, 0), min(xs.stop + pad, W)
        sub = s2[y0:y1, x0:x1]
        dist, (iy, ix) = ndi.distance_transform_edt(sub != a, return_indices=True)
        near = dist < gap_max + 1
        for b in np.unique(sub[near]):
            b = int(b)
            if b <= a or (a, b) in adj:
                continue
            m = near & (sub == b)
            j = np.flatnonzero(m.ravel())
            k = j[np.argmin(dist.ravel()[j])]
            yb, xb = divmod(int(k), sub.shape[1])
            out[(a, b)] = (float(dist.ravel()[k]), (int(iy[yb, xb]) + y0, int(ix[yb, xb]) + x0), (yb + y0, xb + x0))
    return out


def guard_replay(n_regions, links, cannot):
    """linking.guarded_groups (k = 1) replayed, returning the set of region links whose union the guard skipped."""
    parent = list(range(n_regions + 1))
    members = {r: {r} for r in range(1, n_regions + 1)}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    skipped = set()
    for (a, b), c in sorted(links.items(), key=lambda kv: (-kv[1], kv[0])):
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        small, big = (ra, rb) if len(members[ra]) <= len(members[rb]) else (rb, ra)
        if any(cannot.get(r, set()) & members[big] for r in members[small]):
            skipped.add((a, b))
            continue
        parent[small] = big
        members[big] |= members.pop(small)
    return skipped


def segment(p, q):
    n = int(np.ceil(max(abs(p[0] - q[0]), abs(p[1] - q[1])))) + 1
    t = np.linspace(0, 1, n)
    return np.rint(p[0] + t * (q[0] - p[0])).astype(int), np.rint(p[1] + t * (q[1] - p[1])).astype(int)


def rebuild(stem):
    """Configuration 3's run for one image, rebuilt from read-only symlinks; gate on the stored bundle."""
    work = MT.work(stem)
    S = WORKB / "shadow" / stem
    if S.exists():
        shutil.rmtree(S)
    S.mkdir(parents=True)
    for k in SR.STAGES:
        (S / k).symlink_to(work / k)
    P = E2E.paths(S, stem, "cfg3")
    try:
        from edge_pipeline.aux_inputs import set_of
        setname = set_of(stem)
    except KeyError:
        setname = "e2e"
    E2E.redirect(P, stem, setname)
    cfg = CF.load(E2E.CONFIG_C3)
    run = PL.run(cfg, setname, stem)
    rb = WORKB / "bundle_rebuild" / stem
    if rb.exists():
        shutil.rmtree(rb)
    WR.bundle_from_run(run, cfg, created=E2E.CREATED_C3).write(rb)
    jn = json.loads((rb / f"{stem}.json").read_text())
    js = json.loads((work / "bundle" / f"{stem}.json").read_text())
    zs, zn = np.load(work / "bundle" / f"{stem}.npz"), np.load(rb / f"{stem}.npz")
    diff = [k for k in zs.files if k not in zn.files or not np.array_equal(zs[k], zn[k])]
    gate = dict(set=setname, content_hash_stored=js["content_hash"], content_hash_rebuilt=jn["content_hash"], arrays_differing=diff)
    print(stem, "bundle gate", gate, flush=True)
    if diff or jn["content_hash"] != js["content_hash"]:
        raise SystemExit(f"{stem}: configuration 3's bundle does not reproduce: stop")
    shutil.rmtree(rb)
    return cfg, run, setname, gate, zs


def main():
    import cv2
    cv2.setNumThreads(1)
    OUTB.mkdir(parents=True, exist_ok=True)
    WORKB.mkdir(parents=True, exist_ok=True)
    summary = {}
    for stem in MT.B_STEMS:
        MT.split_guard(stem)
        before = SR.listing(MT.work(stem))
        cfg, run, setname, gate, zs = rebuild(stem)
        prm = cfg.policy.regions.builder
        o = run.regions
        units, s2 = o.s1, o.s2
        assert np.array_equal(zs["group_ids"], s2), f"{stem}: configuration 3's groups differ from its regions"
        from edge_pipeline import adapters as AD
        from edge_pipeline.regions_v4 import load_rho
        ev, _, _ = AD.load(setname, stem, w_min=cfg.policy.weight.w_min)
        im, mat, occ, sky = PL.region_inputs(setname, stem, ev, run.graph, prm)
        extra = dict(relaxed=run.out.relaxed, h29=ev.get("mat.edges_h29"), rho=load_rho(stem), ev=ev, stem=stem)
        rho = float(extra["rho"]["rho"])
        prep = RE.prepare(units, mat, occ, im, prm, False, None)
        base = prep["base"]
        N, ids, d1, parts = SR.unit_d(units, im, prm, base, rho)
        reg_u = SR.region_of_units(units, s2)
        rid = reg_u[ids]
        nreg = int(s2.max())
        area = np.bincount(s2.ravel(), minlength=nreg + 1)
        base_prm = dataclasses.replace(prm, link=True)
        dflt = dict(link_tau_c=base_prm.link_tau_c, link_delta=base_prm.link_delta, link_dpar_same=base_prm.link_dpar_same,
                    link_method=base_prm.link_method, A_min_frac=prm.A_min_frac, A_min_px=prm.A_min_frac * units.size)
        groups_k, info_k = {}, {}
        for k in KS:
            pk = dataclasses.replace(base_prm, link_tau_c=dflt["link_tau_c"] * k, link_delta=dflt["link_delta"] * k,
                                     link_dpar_same=dflt["link_dpar_same"] * k)
            groups_k[k], info_k[k] = R5.ratio_link(units, s2, o.rag, im, pk, base, rho)
        ug1 = LK.cluster(ids, d1, int(units.max()), base_prm.link_method, 1.0)
        rg1, _ = LK.guarded_groups(nreg, LK.region_links(ids, d1, ug1, reg_u), 1, LK.cannot_regions(o.rag, reg_u))
        assert np.array_equal(rg1, groups_k[1.0]), "unit d re-formation differs from ratio_link"
        cannot = LK.cannot_regions(o.rag, reg_u)
        links1 = LK.region_links(ids, d1, ug1, reg_u)
        skipped1 = guard_replay(nreg, links1, cannot)
        cls, cmasks = material_classes(stem, s2)
        masks = {k: o.masks[k] for k in ("band", "small", "sky", "saturated")}
        elig = ~(masks["band"] | masks["small"] | masks["sky"] | masks["saturated"])
        assert np.array_equal(elig, ~(zs["region/mask/band"] | zs["region/mask/small"] | zs["region/mask/sky"] | zs["region/mask/saturated"]).astype(bool))
        gaps = thin_gap_pairs(s2)
        same = {(a, b): v for (a, b), v in gaps.items()
                if cls[a] and cls[a] == cls[b] and cls[a] in ("tread", "slab", "paver")}
        RS = SR.region_stats(units, s2, im, prm, base, rho, sorted({r for k in same for r in k}))
        by_reg = {}
        for i, r in enumerate(rid):
            by_reg.setdefault(int(r), []).append(i)
        rows = []
        for (a, b), (dist, pa, pb) in sorted(same.items()):
            yy, xx = segment(pa, pb)
            inner = [(y, x) for y, x in zip(yy, xx) if s2[y, x] not in (a, b)]
            between = sorted({int(s2[y, x]) for y, x in inner})
            ia, ib = by_reg.get(a, []), by_reg.get(b, [])
            if ia and ib:
                sub = d1[np.ix_(ia, ib)]
                j = np.unravel_index(int(np.argmin(sub)), sub.shape)
                u, v = ia[j[0]], ib[j[1]]
                mu = dict(min_unit_d=float(sub[j]), min_unit_dpar=float(parts["dpar"][u, v]), min_unit_light=float(parts["light"][u, v]),
                          min_unit_D_mu=float(parts["dmu"][u, v]), min_unit_D_tg=float(parts["dtg"][u, v]),
                          one_unit_group=bool(ug1[ids[u]] == ug1[ids[v]]),
                          n_unit_pairs_d_le_1=int((sub <= 1.0).sum()),
                          n_unit_pairs_d_le_1_same_group=int(((sub <= 1.0) & (ug1[ids[ia]][:, None] == ug1[ids[ib]][None, :])).sum()))
            else:
                mu = dict(min_unit_d=float("nan"), min_unit_dpar=float("nan"), min_unit_light=float("nan"), min_unit_D_mu=float("nan"),
                          min_unit_D_tg=float("nan"), one_unit_group=False, n_unit_pairs_d_le_1=0, n_unit_pairs_d_le_1_same_group=0)
            e = RS.get((a, b), {})
            if groups_k[1.0][a] == groups_k[1.0][b]:
                why = "linked (direct region link)" if (a, b) in links1 and (a, b) not in skipped1 else "linked (through other regions)"
            elif not (ia and ib):
                why = "no linkable unit on " + ("both sides" if not (ia or ib) else "one side")
            elif mu["min_unit_d"] > 1:
                why = "test fails (min unit d > 1)"
            elif (a, b) not in links1:
                why = "test passes, but no passing unit pair in one average-linkage unit group"
            elif (a, b) in skipped1:
                why = "region link skipped by the material-boundary guard"
            else:
                why = "?"
            rows.append(dict(region_a=a, region_b=b, cls=cls[a], area_a=int(area[a]), area_b=int(area[b]),
                             gap_px=round(dist - 1, 2), point_a=f"{pa[1]},{pa[0]}", point_b=f"{pb[1]},{pb[0]}",
                             between_regions=" ".join(map(str, between)),
                             between_classes=" ".join(sorted({cls[r] or "-" for r in between})),
                             between_band_px=int(sum(masks["band"][y, x] for y, x in inner)),
                             between_small_px=int(sum(masks["small"][y, x] for y, x in inner)), between_px=len(inner),
                             linkable_units_a=len(ia), linkable_units_b=len(ib),
                             cannot_link_guard=bool(b in cannot.get(a, set())),
                             **{k: e.get(k, float("nan")) for k in ("dpar", "s_minus_rho", "dperp", "light", "dmu", "dtg", "d_region")},
                             **mu, threshold="d <= 1 x k",
                             **{f"linked_k{k:g}": bool(groups_k[k][a] == groups_k[k][b]) for k in KS}, why_x1=why))
        with open(OUTB / f"{stem}_thin_gap_pairs.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["region_a"])
            w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
        np.savez_compressed(WORKB / f"{stem}_regions.npz", s1=units, s2=s2, eligible=elig, rho=rho,
                            cls=np.array(cls), **{f"mask_{k}": v for k, v in masks.items()}, **{f"cmask_{k}": v for k, v in cmasks.items()},
                            **{f"groups_k{k:g}": groups_k[k] for k in KS}, rag=o.rag)
        # ---- crops
        crop = CROPS[stem]
        rgb = MT.load_linear(stem)
        base_img = MT.tone(rgb)
        cv2.imwrite(str(OUTB / f"{stem}_input.png"), base_img[crop])
        cv2.imwrite(str(OUTB / f"{stem}_regions.png"), MT.label_map(s2, base_img, crop))
        cv2.imwrite(str(OUTB / f"{stem}_groups_cfg3.png"), MT.label_map(zs["group_ids"].astype(np.int64), base_img, crop))
        cv2.imwrite(str(OUTB / f"{stem}_groups_ratio_link_x1.png"), MT.label_map(groups_k[1.0][s2], base_img, crop))
        g = MT.label_map(s2, base_img, crop, ids=False)
        oy, ox = crop[0].start, crop[1].start
        for r in rows:
            pa = tuple(int(v) for v in r["point_a"].split(","))
            pb = tuple(int(v) for v in r["point_b"].split(","))
            col = (0, 255, 0) if r["linked_k1"] else (0, 0, 255)
            cv2.line(g, (pa[0] - ox, pa[1] - oy), (pb[0] - ox, pb[1] - oy), col, 2)
        cv2.imwrite(str(OUTB / f"{stem}_thin_gap_pairs.png"), g)
        cl = np.zeros(s2.shape + (3,), np.uint8)
        pal = {"tread": (60, 180, 60), "rail": (40, 40, 220), "stairs_other": (200, 160, 40), "slab": (60, 180, 220), "paver": (200, 120, 60)}
        for r in range(1, nreg + 1):
            if cls[r] in pal:
                cl[s2 == r] = pal[cls[r]]
        ov = (0.5 * cl + 0.5 * base_img).astype(np.uint8)
        ov[MT.crack(s2)] = 0
        cv2.imwrite(str(OUTB / f"{stem}_classes.png"), ov[crop])
        after = SR.listing(MT.work(stem))
        if before != after:
            raise SystemExit(f"{stem}: the stored workdir changed")
        cnt = lambda key: sum(1 for r in rows if r[key])
        summary[stem] = dict(gate=gate, rho=rho, n_regions=nreg, n_units=int(units.max()), n_linkable_units=int(len(ids)),
                             thresholds_x1=dflt, info_k={str(k): info_k[k] for k in KS},
                             n_thin_gap_pairs_all=len(gaps), n_thin_gap_pairs_same_class=len(rows),
                             by_class={c: sum(1 for r in rows if r["cls"] == c) for c in sorted({r["cls"] for r in rows})},
                             with_linkable_units_both=sum(1 for r in rows if r["linkable_units_a"] and r["linkable_units_b"]),
                             min_unit_d_le_1=sum(1 for r in rows if r["min_unit_d"] <= 1),
                             linked={f"k{k:g}": cnt(f"linked_k{k:g}") for k in KS},
                             why_x1={w_: sum(1 for r in rows if r["why_x1"] == w_) for w_ in sorted({r["why_x1"] for r in rows})},
                             why_x1_both_linkable={w_: sum(1 for r in rows if r["why_x1"] == w_ and r["linkable_units_a"] and r["linkable_units_b"])
                                                   for w_ in sorted({r["why_x1"] for r in rows})},
                             class_counts={c: cls.count(c) for c in sorted(set(cls)) if c}, stored_workdir_unchanged=True)
        print(stem, json.dumps({k: v for k, v in summary[stem].items() if k not in ("gate", "info_k")}, default=float), flush=True)
    (OUTB / "summary.json").write_text(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
