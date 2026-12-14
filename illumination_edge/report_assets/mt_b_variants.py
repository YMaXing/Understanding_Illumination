"""Material term, part B2 groupings (edge_pipeline env; no solve; read-only on stored results):

    <Project>/codebase/edge_pipeline/run.sh <abs path of this file>

Rebuilds configuration 3's run per image (mt_b_regions.rebuild, bundle gate) and forms the group maps of every B2
variant, so that the solve plan can count distinct groupings:
  k1, k1.5, k2, k3   regions_v5.ratio_link at threshold x k (tau_c, delta_link, same-light tolerance scaled together)
  bridge readings, for w in {3, 6, 10}: region pairs that are not 4-adjacent and whose nearest pixels are < w + 1 px apart
  (gap < w) get a direct region link if the same unit test passes at x1 (min unit d <= 1) between their units, added to
  ratio_link's x1 region links before the guarded union (the material-boundary guard still applies):
     u<w>  only linkable units (area >= A_min), i.e. ratio_link's own candidates without the average-linkage condition
     a<w>  every unit with statistics (core pixels and texture energy), any area, so thin-side regions can bridge
  oracle             023: every tread / riser region (mt_b_regions class 'tread'; the rail-class regions are left out)
                     in one group. 083: PROPOSED tile groups (thick paver regions in one group, thick slab regions in
                     another), for the owner to confirm.
Per variant: false links (annotated m / b pairs whose two patch regions differ and end up in one group), handrail check
(023: rail-class regions in a multi-region group; rail-mask pixels in groups holding a tread region), links added, and a
hash of the grouping (identical groupings are solved once).
Writes OUT/work/B/<stem>_variants.npz, OUT/B2/plan.json and OUT/B2/<stem>_oracle_proposal.png.
"""
import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402
import mt_b_regions as MB  # noqa: E402

SR, LK, RE, R5, RV = MB.SR, MB.LK, MB.RE, MB.R5, MB.RV
WS = (3, 6, 10)
THICK_PX = 12          # a tile = inscribed radius >= 12 px (seams and specks are thinner)
TILE_MIN_PX = 2000


def unit_d_sub(N, sub, prm, rho):
    """ratio_link's unit d at x1 among the units `sub` (any units with statistics)."""
    U, L = N.isd[sub], N.level[sub]
    n = U[:, None, :] + U[None, :, :]
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    dpar = (n * (L[:, None, :] - L[None, :, :])).sum(-1)
    darker = L.mean(1)[:, None] <= L.mean(1)[None, :]
    s = np.where(darker, dpar, -dpar)
    light = np.minimum(np.abs(dpar) / prm.link_dpar_same, np.abs(s - rho) / prm.link_delta)
    d = np.maximum(np.maximum(LK.pairwise_dmu(N, sub, prm), LK.pairwise_dtg(N, sub, prm.floor)) / prm.link_tau_c, light)
    return np.maximum(d, d.T)


def ghash(g):
    return hashlib.sha256(np.ascontiguousarray(g.astype(np.int64)).tobytes()).hexdigest()[:16]


def canon(g):
    """Group map relabelled by first appearance (so equal partitions hash equally)."""
    _, inv = np.unique(g.ravel(), return_inverse=True)
    first = {}
    out = np.empty(inv.size, np.int64)
    for i, v in enumerate(inv):
        out[i] = first.setdefault(int(v), len(first) + 1)
    return out.reshape(g.shape)


def main():
    import cv2
    (MT.OUT / "B2").mkdir(parents=True, exist_ok=True)
    plan = {}
    for stem in MT.B_STEMS:
        MT.split_guard(stem)
        before = SR.listing(MT.work(stem))
        cfg, run, setname, gate, zs = MB.rebuild(stem)
        prm = cfg.policy.regions.builder
        o = run.regions
        units, s2 = o.s1, o.s2
        from edge_pipeline import adapters as AD
        from edge_pipeline.regions_v4 import load_rho
        ev, _, _ = AD.load(setname, stem, w_min=cfg.policy.weight.w_min)
        im, mat, occ, sky = MB.PL.region_inputs(setname, stem, ev, run.graph, prm)
        rho = float(load_rho(stem)["rho"])
        prep = RE.prepare(units, mat, occ, im, prm, False, None)
        base = prep["base"]
        N, ids, d1, _ = SR.unit_d(units, im, prm, base, rho)
        reg_u = SR.region_of_units(units, s2)
        nreg = int(s2.max())
        bprm = dataclasses.replace(prm, link=True)
        cannot = LK.cannot_regions(o.rag, reg_u)
        ug1 = LK.cluster(ids, d1, int(units.max()), bprm.link_method, 1.0)
        links1 = LK.region_links(ids, d1, ug1, reg_u)
        cls, cm = MB.material_classes(stem, s2)
        gaps = MB.thin_gap_pairs(s2, gap_max=max(WS))
        stat_units = np.flatnonzero((N.core_n > 0) & np.isfinite(N.tg) & (np.arange(len(N.core_n)) > 0))
        var = {}           # name -> region-level group array (R + 1,)
        info = {}
        for k in MB.KS:
            pk = dataclasses.replace(bprm, link_tau_c=bprm.link_tau_c * k, link_delta=bprm.link_delta * k, link_dpar_same=bprm.link_dpar_same * k)
            var[f"k{k:g}"], info[f"k{k:g}"] = R5.ratio_link(units, s2, o.rag, im, pk, base, rho)
        for kind, pool in (("u", ids), ("a", stat_units)):
            for w in WS:
                add = {}
                for (a, b), (dist, _, _) in gaps.items():
                    if dist - 1 >= w:
                        continue
                    ua = pool[reg_u[pool] == a]
                    ub = pool[reg_u[pool] == b]
                    if not len(ua) or not len(ub):
                        continue
                    sub = np.r_[ua, ub]
                    dd = unit_d_sub(N, sub, bprm, rho)[: len(ua), len(ua):]
                    npass = int((dd <= 1.0).sum())
                    if npass and (a, b) not in links1:
                        add[(a, b)] = npass
                L2 = dict(links1)
                L2.update(add)
                g, inf = LK.guarded_groups(nreg, L2, 1, cannot)
                var[f"{kind}{w}"] = g
                info[f"{kind}{w}"] = dict(inf, bridge_links_added=len(add), bridge_pairs=sorted(add))
        # oracle
        from scipy import ndimage as ndi
        g = np.arange(nreg + 1)
        if stem == "amir_adnan_023":
            tread = [r for r in range(1, nreg + 1) if cls[r] == "tread"]
            g[tread] = min(tread)
            oracle_sets = {"treads_risers": tread}
        else:
            area = np.bincount(s2.ravel(), minlength=nreg + 1)
            thick = np.zeros(nreg + 1)
            for r, sl in enumerate(ndi.find_objects(s2), start=1):
                if sl is not None:
                    m = np.pad(s2[sl] == r, 1)
                    thick[r] = ndi.distance_transform_edt(m).max()
            oracle_sets = {c: [r for r in range(1, nreg + 1) if cls[r] == c and thick[r] >= THICK_PX and area[r] >= TILE_MIN_PX]
                           for c in ("paver", "slab")}
            for c, lst in oracle_sets.items():
                if lst:
                    g[lst] = min(lst)
        var["oracle"] = g
        info["oracle"] = dict(sets=oracle_sets)
        # checks per variant
        pairs = MT.pairs(stem)
        ends = [(p["pair_id"], p["type_code"], RV.end_label(s2, int(round(float(p["A_y"]))), int(round(float(p["A_x"]))), int(p["A_r"])),
                 RV.end_label(s2, int(round(float(p["B_y"]))), int(round(float(p["B_x"]))), int(p["B_r"]))) for p in pairs]
        rail = cm.get("rail")
        maps, hashes = {}, {}
        for nm, rg in var.items():
            gm = rg[s2]
            cg = canon(gm)
            hashes[nm] = ghash(cg)
            maps[nm] = gm
            j = [dict(t=t, type=ty, ra=int(a), rb=int(b)) for t, ty, a, b in ends if a > 0 and b > 0 and a != b and rg[a] == rg[b]]
            sizes = np.bincount(rg[1:])
            multi = {int(x) for x in np.flatnonzero(sizes > 1)}
            ent = dict(n_groups=int(len(np.unique(rg[1:]))), n_multi_region_groups=len(multi),
                       false_links_m=[x["t"] for x in j if x["type"] == "m"], false_links_b=[x["t"] for x in j if x["type"] == "b"],
                       joined_i=[x["t"] for x in j if x["type"] == "i"], joined_dR=[x["t"] for x in j if x["type"] == "d_R"],
                       joined_s=[x["t"] for x in j if x["type"].startswith("s")], grouping_hash=hashes[nm])
            if rail is not None:
                tread_groups = {int(rg[r]) for r in range(1, nreg + 1) if cls[r] == "tread"}
                ent["rail_regions_in_multi_region_groups"] = [r for r in range(1, nreg + 1) if cls[r] == "rail" and int(rg[r]) in multi]
                ent["rail_mask_px_in_multi_region_tread_groups"] = int(sum(rail[gm == t].sum() for t in tread_groups if t in multi))
                ent["tread_groups"] = len(tread_groups)
            info[nm] = dict(info.get(nm, {}), **ent)
        # dedupe and the reference groupings
        ref = dict(stored=ghash(canon(s2)))
        np.savez_compressed(MB.WORKB / f"{stem}_variants.npz", s2=s2, **{f"groups_{k}": v.astype(np.int64) for k, v in maps.items()})
        distinct = {}
        for nm in var:
            distinct.setdefault(hashes[nm], []).append(nm)
        plan[stem] = dict(gate=gate, rho=rho, stored_hash=ref["stored"], variants=info,
                          distinct_groupings=list(distinct.values()),
                          identical_to_stored=[nm for nm in var if hashes[nm] == ref["stored"]])
        # oracle proposal picture
        rgb = MT.load_linear(stem)
        bimg = MT.tone(rgb)
        ov = bimg.copy()
        cols = [(60, 220, 60), (220, 120, 60)]
        for (c, lst), col in zip(oracle_sets.items(), cols):
            m = np.isin(s2, lst)
            ov[m] = (0.5 * ov[m] + 0.5 * np.array(col)).astype(np.uint8)
        ov[MT.crack(s2)] = 0
        crop = MB.CROPS[stem]
        o2 = np.ascontiguousarray(ov[crop])
        oy, ox = crop[0].start, crop[1].start
        for lst in oracle_sets.values():
            for r in lst:
                yy, xx = np.nonzero(s2 == r)
                cy, cx = int(np.median(yy)) - oy, int(np.median(xx)) - ox
                cv2.putText(o2, str(r), (cx - 8, cy + 4), 0, 0.4, (255, 255, 255), 2)
                cv2.putText(o2, str(r), (cx - 8, cy + 4), 0, 0.4, (0, 0, 0), 1)
        cv2.imwrite(str(MT.OUT / "B2" / f"{stem}_oracle_proposal.png"), o2)
        if SR.listing(MT.work(stem)) != before:
            raise SystemExit(f"{stem}: the stored workdir changed")
        print(stem, "distinct groupings:", plan[stem]["distinct_groupings"], "| identical to stored:", plan[stem]["identical_to_stored"], flush=True)
        for nm in var:
            e = info[nm]
            print(f"  {nm}: groups {e['n_groups']} multi {e['n_multi_region_groups']} m {len(e['false_links_m'])} b {len(e['false_links_b'])}"
                  + (f" rail regions {e['rail_regions_in_multi_region_groups']} rail px {e['rail_mask_px_in_multi_region_tread_groups']} tread groups {e['tread_groups']}" if rail is not None else "")
                  + (f" bridges +{e['bridge_links_added']}" if "bridge_links_added" in e else ""), flush=True)
    (MT.OUT / "B2" / "plan.json").write_text(json.dumps(plan, indent=1, default=float))


if __name__ == "__main__":
    main()
