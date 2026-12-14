"""Region-linking sizing, step 1 (edge_pipeline env; read-only on stored results; no solves):

    <Project>/codebase/edge_pipeline/run.sh <abs path of this file>

For the 19 val images (the 20 with review CSVs, taiwei_cui_084 excluded; every stem passes the split guard):
- Rebuilds configuration 3's run from read-only symlinks (mt_b_regions.rebuild: bundle content hash and every array
  must equal the stored bundle's; the stored workdir's file listing is compared before and after).
- Checks that configuration 3's, d's and c's bundles share the same regions and groups (r_frozen; no linking).
- The B2 automatic linking test: regions_v5.ratio_link on configuration 3's regions at threshold x k, k in
  {1, 1.5, 2, 3} (tau_c, delta_link and the same-light tolerance scaled together), region-level groups.
- Study 1 class of every m pair (labels.angle_classes: folded QC angle <= 15 deg = lightness-like), keyed by pair id;
  the pair geometry (patch centres, half sizes) comes from the review CSV, the only fields angle_classes reads.
Writes OUT/sizing/work/<stem>_link.npz and OUT/sizing/work/link.json.
"""
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402
import mt_b_regions as MB  # noqa: E402

KS = (1.0, 1.5, 2.0, 3.0)
ARM_BUNDLES = {"d": "d_soft_conf.g_none.r_frozen", "c": "c_disc_conf.g_none.r_frozen"}


def stems():
    out = sorted(p.name[:-len("_pairs.csv")] for p in MT.REVIEW.glob("*_pairs.csv"))
    out = [s for s in out if s != "taiwei_cui_084"]
    for s in out:
        MT.split_guard(s)
    return out


def main():
    from edge_pipeline import labels as LB
    wd = MT.OUT / "sizing" / "work"
    wd.mkdir(parents=True, exist_ok=True)
    rec = {}
    for stem in stems():
        before = MB.SR.listing(MT.work(stem))
        cfg, run, setname, gate, zs = MB.rebuild(stem)
        prm = cfg.policy.regions.builder
        o = run.regions
        s2 = o.s2
        assert np.array_equal(zs["group_ids"], s2), f"{stem}: configuration 3 has linking"
        for arm, b in ARM_BUNDLES.items():
            zb = np.load(MT.PS / "bundles" / b / f"{stem}.npz")
            assert np.array_equal(zb["group_ids"], s2), f"{stem}: {arm}'s groups differ from configuration 3's regions"
        from edge_pipeline import adapters as AD
        from edge_pipeline.regions_v4 import load_rho
        ev, _, _ = AD.load(setname, stem, w_min=cfg.policy.weight.w_min)
        im, mat, occ, sky = MB.PL.region_inputs(setname, stem, ev, run.graph, prm)
        rho = float(load_rho(stem)["rho"])
        prep = MB.RE.prepare(o.s1, mat, occ, im, prm, False, None)
        b = dataclasses.replace(prm, link=True)
        groups, info = {}, {}
        for k in KS:
            pk = dataclasses.replace(b, link_tau_c=b.link_tau_c * k, link_delta=b.link_delta * k, link_dpar_same=b.link_dpar_same * k)
            groups[k], info[k] = MB.R5.ratio_link(o.s1, s2, o.rag, im, pk, prep["base"], rho)
        np.savez_compressed(wd / f"{stem}_link.npz", s2=s2, **{f"groups_k{k:g}": groups[k] for k in KS})
        # angle_classes reads only q's patch centres and half sizes: give it the review CSV's pair geometry
        rows = MT.pairs(stem)
        pairs = [dict(t=p["pair_id"], q=dict(a_row=float(p["A_y"]), a_col=float(p["A_x"]), b_row=float(p["B_y"]),
                                            b_col=float(p["B_x"]), half_a=int(p["A_r"]), half_b=int(p["B_r"])))
                 for p in rows if p["type_code"] == "m"]
        ang = LB.angle_classes(setname, stem, pairs)
        csv_ids = {p["pair_id"] for p in rows if p["type_code"] == "m"}
        ang = {str(t): dict(folded=f, cls=c) for t, (f, c) in ang.items()}
        if MB.SR.listing(MT.work(stem)) != before:
            raise SystemExit(f"{stem}: the stored workdir changed")
        rec[stem] = dict(gate=gate, setname=setname, rho=rho, n_regions=int(s2.max()),
                         links={f"k{k:g}": info[k] for k in KS}, angle=ang,
                         angle_ids_matching_csv=len(set(ang) & csv_ids), csv_pairs=len(csv_ids))
        print(stem, "regions", int(s2.max()), "links used", [info[k].get("links_used") for k in KS],
              "angle ids matching csv", rec[stem]["angle_ids_matching_csv"], "/", len(csv_ids), flush=True)
    (wd / "link.json").write_text(json.dumps(rec, indent=1, default=float))


if __name__ == "__main__":
    main()
