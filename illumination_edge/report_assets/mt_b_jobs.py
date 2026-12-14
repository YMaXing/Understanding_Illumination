"""Material term, B2 job list (any numpy env; no solve). Owner choices 2026-12-14: bridge reading "u", the 93-region stairs
oracle on amir_adnan_023, and the owner's adke_neel_083 tile sets as a pixel-level oracle with core erosion k in {0, 3, 6}.

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

adke_neel_083 oracle (owner's sets; region ids = configuration 3's S2 regions = its groups):
  slab  = region 1, and region 5 minus its paver piece
  light = regions 56, 71
  dark  = regions 19, 33, 49, 72, 90, 92, 119, 126, 129, 138, 152, and region 5's paver piece
  region 5's paver piece = region 5's pixels outside the slab polygon (mt_b_regions.SLAB_083) inside x 357-586, y 471-668
  (the shaded paver between 49 and 72). Seam regions 87 and 55 stay out.
  Core: each member (each listed region; region 5's slab part and its paver piece as separate members) eroded by k px
  (pixels whose Euclidean distance to the member's outside is > k; k = 0 is the whole member). Core pixels take the set's
  group id (new ids after the image's largest); every other pixel keeps its stored group. Eligible mask unchanged.
Distinct groupings (mt_b_variants.py, B2/plan.json; u3 = k1 on 023): 023 k1, k1.5, k2, k3, u6, u10, oracle (93 tread /
riser regions, rail-class regions out); 083 k1, k1.5, k2, k3, u3, u6, u10, oracle_k0, oracle_k3, oracle_k6. Each for
configuration 3 (mt_solve.py) and d (mt_solve_d.py): 34 solves.
Writes OUT/work/B/adke_neel_083_oracle_px.npz, OUT/work/B/jobs.json, OUT/work/B/group_maps.json (SHA-256 of every map).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

SETS_083 = {"slab": [1, 5], "light": [56, 71], "dark": [19, 33, 49, 72, 90, 92, 119, 126, 129, 138, 152]}
PAVER_BOX = (357, 586, 471, 668)          # x0, x1, y0, y1 of region 5's paver piece
KS = (0, 3, 6)
VARIANTS = {"amir_adnan_023": ["k1", "k1.5", "k2", "k3", "u6", "u10", "oracle"],
            "adke_neel_083": ["k1", "k1.5", "k2", "k3", "u3", "u6", "u10", "oracle_k0", "oracle_k3", "oracle_k6"]}


def slab_polygon(shape):
    # the same polygon as mt_b_regions.SLAB_083 (copied: mt_b_regions imports the edge_pipeline env)
    poly = [(0, 0), (767, 0), (767, 182), (680, 275), (590, 365), (505, 440), (430, 492), (300, 625), (200, 715), (0, 893)]
    return MT.poly_mask(shape, [poly])


def oracle_083(s2, groups):
    from scipy import ndimage as ndi
    H, W = s2.shape
    slab = slab_polygon((H, W))
    yy, xx = np.mgrid[0:H, 0:W]
    x0, x1, y0, y1 = PAVER_BOX
    paver5 = (s2 == 5) & ~slab & (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
    members = {"slab": [s2 == 1, (s2 == 5) & ~paver5], "light": [s2 == r for r in SETS_083["light"]],
               "dark": [s2 == r for r in SETS_083["dark"]] + [paver5]}
    base_id = int(groups.max())
    gid = {c: base_id + i + 1 for i, c in enumerate(members)}
    maps, info = {}, {}
    for k in KS:
        g = groups.astype(np.int64).copy()
        px = {}
        for c, ms in members.items():
            n = 0
            for m in ms:
                core = m if k == 0 else (ndi.distance_transform_edt(m) > k)
                g[core] = gid[c]
                n += int(core.sum())
            px[c] = n
        maps[k] = g
        info[k] = dict(core_px=px, group_id=gid)
    return maps, info, int(paver5.sum())


def main():
    wd = MT.OUT / "work" / "B"
    rec = dict(sets_083=SETS_083, paver_piece_box_xxyy=PAVER_BOX, maps={})
    jobs = []
    for stem in MT.B_STEMS:
        MT.split_guard(stem)
        v = np.load(wd / f"{stem}_variants.npz")
        groups = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")["group_ids"].astype(np.int64)
        assert np.array_equal(groups, v["s2"]), f"{stem}: stored groups differ from the regions"
        src = {}
        for name in VARIANTS[stem]:
            if not name.startswith("oracle_k"):
                src[name] = (str(wd / f"{stem}_variants.npz"), f"groups_{name}", v[f"groups_{name}"].astype(np.int64))
        if stem == "adke_neel_083":
            maps, info, n5 = oracle_083(v["s2"], groups)
            np.savez_compressed(wd / f"{stem}_oracle_px.npz", **{f"groups_oracle_k{k}": maps[k] for k in KS})
            for k in KS:
                src[f"oracle_k{k}"] = (str(wd / f"{stem}_oracle_px.npz"), f"groups_oracle_k{k}", maps[k])
            rec["oracle_083"] = dict(paver_piece_px=n5, per_k={str(k): info[k] for k in KS})
            print("083 paver piece px", n5, {k: info[k]["core_px"] for k in KS})
        rec["maps"][stem] = {nm: dict(file=f, key=key, sha256=MT.sha_arr(a), n_groups=int(len(np.unique(a)))) for nm, (f, key, a) in src.items()}
        rec["maps"][stem]["stored"] = dict(sha256=MT.sha_arr(groups), n_groups=int(len(np.unique(groups))))
        for nm, (f, key, _) in src.items():
            base = dict(stem=stem, regions=[f, key], eligible=None, w=None, q=0.95, lam=1.0)
            jobs.append(dict(base, name=f"cfg3/{nm}/{stem}", arm="cfg3", out=str(MT.OUT / "solves" / "B" / "cfg3" / nm / stem)))
            jobs.append(dict(base, name=f"d/{nm}/{stem}", arm="d", out=str(MT.OUT / "solves" / "B" / "d" / nm)))
    shas = [m["sha256"] for s in rec["maps"].values() for nm, m in s.items() if nm != "stored"]
    assert len(set(shas)) == len(shas), "two B2 group maps are identical"
    (wd / "group_maps.json").write_text(json.dumps(rec, indent=1))
    (wd / "jobs.json").write_text(json.dumps(jobs, indent=1))
    for s, mm in rec["maps"].items():
        for nm, m in mm.items():
            print(s, nm, m["n_groups"], m["sha256"])
    print(len(jobs), "jobs")


if __name__ == "__main__":
    main()
