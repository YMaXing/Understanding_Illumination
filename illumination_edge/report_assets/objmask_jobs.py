"""Object masks, step 3 job list (owner 2026-12-15; information only; val only; any numpy + scipy env; no solve):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

Masks: SAM 3 (OUT/objmask/masks/sam3/<stem>.npz). Owner's choices:
- instances with score >= t, t in {0.3, 0.5}; SAM 3 instance 2 on acharya_mrudula_094 (the photographer's cast shadow)
  is excluded (manual exclusion after visual inspection); 094 is also solved with it kept, in every cell (sensitivity);
- boundary shift s in {-2, 0, +2} px per instance before assignment: +2 = pixels within 2 px of the mask (Euclidean
  distance transform of the complement <= 2), -2 = pixels more than 2 px inside it (distance to the outside > 2);
- overlaps: the highest-scoring instance wins each pixel;
- split: every stored configuration 3 region (group_ids = regions, r_frozen) is split by instance: the region's pixels
  under instance k form a new region (new ids after the image's largest), unless that piece has < 50 px, in which case it
  stays with its parent. Every other pixel keeps its stored region. The eligible mask is unchanged (as in B2).
- a cell whose split map equals the stored map for an image reuses the stored solve (no job) and is listed.
Writes OUT/objmask/work/<cell>/<stem>_regions.npz, OUT/objmask/work/jobs.json and OUT/objmask/work/plan.json (per cell
and image: identical or not, pieces, pixels moved, new regions, map SHA-256).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

THRS = (0.3, 0.5)
SHIFTS = (-2, 0, 2)
MIN_PIECE = 50
EXCLUDE = {("acharya_mrudula_094", 2)}
SENS_STEM = "acharya_mrudula_094"


def cell_name(t, s, keep=False):
    return f"t{t}_s{s:+d}" + ("_keep094i2" if keep else "")


def instance_map(masks, scores, t, s, excl):
    from scipy import ndimage as ndi
    H, W = masks.shape[1:]
    inst = np.full((H, W), -1, np.int64)
    best = np.full((H, W), -np.inf)
    for k in range(len(scores)):
        if scores[k] < t or k in excl:
            continue
        m = masks[k]
        if s > 0:
            m = ndi.distance_transform_edt(~m) <= s
        elif s < 0:
            m = ndi.distance_transform_edt(m) > -s
        win = m & (scores[k] > best)
        inst[win] = k
        best[win] = scores[k]
    return inst


def split(groups, inst):
    new = groups.copy()
    nid = int(groups.max()) + 1
    pieces, moved = 0, 0
    sel = inst >= 0
    if sel.any():
        pairs, cnt = np.unique(np.stack([groups[sel], inst[sel]], 1), axis=0, return_counts=True)
        for (g, k), n in zip(pairs, cnt):
            if n < MIN_PIECE:
                continue
            new[(groups == g) & (inst == k)] = nid
            nid += 1
            pieces += 1
            moved += int(n)
    return new, pieces, moved


def main():
    S = json.loads((MT.PS / "eval" / "stage6" / "results.json").read_text())["scopes"]["val_without_084"]["images"]
    wd = MT.OUT / "objmask" / "work"
    jobs, plan = [], {}
    for stem in S:
        MT.split_guard(stem)
        z = np.load(MT.OUT / "objmask" / "masks" / "sam3" / f"{stem}.npz")
        groups = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")["group_ids"].astype(np.int64)
        assert groups.shape == z["masks"].shape[1:], stem
        variants = [(t, s, False) for t in THRS for s in SHIFTS]
        if stem == SENS_STEM:
            variants += [(t, s, True) for t in THRS for s in SHIFTS]
        for t, s, keep in variants:
            cn = cell_name(t, s, keep)
            excl = set() if keep else {k for (st, k) in EXCLUDE if st == stem}
            inst = instance_map(z["masks"], z["scores"], t, s, excl)
            new, pieces, moved = split(groups, inst)
            same = bool(np.array_equal(new, groups))
            rec = dict(identical_to_stored=same, pieces=pieces, px_moved=moved, n_regions_stored=int(len(np.unique(groups))),
                       n_regions_new=int(len(np.unique(new))), instances_used=sorted({int(k) for k in np.unique(inst) if k >= 0}),
                       map_sha256=MT.sha_arr(new.astype(np.int32)))
            plan.setdefault(cn, {})[stem] = rec
            if same:
                continue
            (wd / cn).mkdir(parents=True, exist_ok=True)
            f = wd / cn / f"{stem}_regions.npz"
            np.savez_compressed(f, regions=new.astype(np.int32))
            jobs.append(dict(name=f"{cn}/{stem}", stem=stem, arm="cfg3", q=0.95, lam=1.0,
                             out=str(MT.OUT / "objmask" / "solves" / cn / stem), regions=[str(f), "regions"], eligible=None, w=None))
    (wd / "jobs.json").write_text(json.dumps(jobs, indent=1))
    (wd / "plan.json").write_text(json.dumps(plan, indent=1))
    print("jobs", len(jobs))
    for cn, v in plan.items():
        reuse = [s for s, r in v.items() if r["identical_to_stored"]]
        print(cn, "solves", len(v) - len(reuse), "reuse stored", len(reuse), reuse)
    shas = {}
    for cn, v in plan.items():
        for s, r in v.items():
            if not r["identical_to_stored"]:
                shas.setdefault((s, r["map_sha256"]), []).append(cn)
    print("distinct non-stored maps", len(shas), "of", len(jobs))


if __name__ == "__main__":
    main()
