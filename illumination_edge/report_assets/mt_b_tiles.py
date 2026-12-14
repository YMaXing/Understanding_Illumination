"""Material term, B2: the PROPOSED adke_neel_083 oracle tile list, for the owner to confirm (any numpy + cv2 env; no solve):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

The automatic pick in B2/plan.json (thick paver / slab regions: inscribed radius >= 12 px, area >= 2000 px) also took
the seam regions 87 (the long seam strip between slabs and pavers) and 55 (the seam junction); this proposal drops them.
Region ids are configuration 3's S2 regions, which equal its group ids (no linking). Under the oracle every listed region
of a set takes the set's smallest id as its group id.
Writes OUT/B2/adke_neel_083_tile_proposal.json and OUT/B2/adke_neel_083_tile_proposal.png (input | configuration 3's
stored R, same outlines; each tile outlined in its set's colour and numbered with its region id; 2x nearest).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

STEM = "adke_neel_083"
PROPOSAL = {"paver": [19, 33, 49, 56, 71, 72, 90, 92, 119, 126, 129, 138, 152], "slab": [1, 5]}
DROPPED = {"87": "seam strip between the slabs and the pavers", "55": "seam junction at the slab corner"}
COL = {"paver": (0, 220, 255), "slab": (255, 120, 0)}      # BGR: yellow pavers, blue slabs


def main():
    import cv2
    MT.split_guard(STEM)
    z = np.load(MT.bundle_dir("cfg3", STEM) / f"{STEM}.npz")
    s2, groups = z["region/s2"], z["group_ids"]
    assert np.array_equal(s2, groups), "configuration 3's groups differ from its regions"
    area = np.bincount(s2.ravel(), minlength=int(s2.max()) + 1)
    rgb = MT.load_linear(STEM)
    el = ~(z["region/mask/band"] | z["region/mask/sky"] | z["region/mask/saturated"] | z["region/mask/small"]).astype(bool)
    R = np.exp(np.load(MT.stored_run("cfg3", STEM) / f"{STEM}_optimum.npz")["log_R"].astype(np.float64))
    panels = []
    for base in (MT.tone(rgb), MT.tone(R, ref=R[el])):
        o = cv2.resize(base, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        for c, lst in PROPOSAL.items():
            for r in lst:
                m = (s2 == r).astype(np.uint8)
                m2 = cv2.resize(m, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
                cs, _ = cv2.findContours(m2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(o, cs, -1, (0, 0, 0), 5)
                cv2.drawContours(o, cs, -1, COL[c], 2)
                d = cv2.distanceTransform(m2, cv2.DIST_L2, 5)
                cy, cx = np.unravel_index(int(np.argmax(d)), d.shape)
                cx = int(np.clip(cx, 16, o.shape[1] - 50))            # keep the number inside the panel
                cy = int(np.clip(cy, 24, o.shape[0] - 14))
                cv2.putText(o, str(r), (cx - 16, cy + 10), 0, 1.0, (255, 255, 255), 5)
                cv2.putText(o, str(r), (cx - 16, cy + 10), 0, 1.0, (0, 0, 0), 2)
        panels.append(o)
    lab = np.zeros((40, panels[0].shape[1] * 2 + 12, 3), np.uint8)
    cv2.putText(lab, "input", (10, 28), 0, 0.9, (255, 255, 255), 2)
    cv2.putText(lab, "configuration 3 R (stored)", (panels[0].shape[1] + 22, 28), 0, 0.9, (255, 255, 255), 2)
    img = np.concatenate([lab, np.concatenate([panels[0], np.full((panels[0].shape[0], 12, 3), 255, np.uint8), panels[1]], 1)], 0)
    out = MT.OUT / "B2"
    cv2.imwrite(str(out / f"{STEM}_tile_proposal.png"), img)
    rec = dict(stem=STEM, status="PROPOSED, awaiting owner confirmation; B2 not started",
               note="region ids = configuration 3 S2 region ids = its group ids (no linking); under the oracle each set becomes one group "
                    "with the set's smallest id",
               sets={c: [dict(region=r, group_cfg3=int(r), px=int(area[r])) for r in lst] for c, lst in PROPOSAL.items()},
               oracle_group_id={c: min(lst) for c, lst in PROPOSAL.items()},
               dropped_from_automatic_pick=DROPPED, picture=f"{STEM}_tile_proposal.png",
               caveat="region 5 (slab) also holds one paver: 20,809 px (10.3 % of the region) at x 357-586, y 471-668, the shaded "
                      "paver between 49 and 72, merged with the shaded slab by configuration 3's regions; region 1 has 39 px "
                      "outside the slab polygon. A region-level oracle puts that paver in the slab group.")
    (out / f"{STEM}_tile_proposal.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec["sets"]))


if __name__ == "__main__":
    main()
