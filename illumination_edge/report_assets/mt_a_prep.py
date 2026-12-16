"""Material term, part A prep (edge_pipeline / metrics env; read-only on stored results):

    <Project>/codebase/edge_pipeline/run.sh <abs path of this file>

For each part-A image (3 glossy + 2 controls, all val): configuration 3's stored group ids and eligible mask (read from
the stored bundle npz), the stored solve's log R and anchors c; per group and per s in A_S the highlight-candidate mask
(mt_common.highlight_candidates); a gate that the stored c equals the inverted-CDF q 0.95 of log R over each group's
eligible pixels; and gridded zoom crops of the inputs (for drawing glossy-object polygons).
Writes OUT/work/A/<stem>_prep.npz, OUT/work/A/prep.json and OUT/work/preview/<stem>_zoom_*.png.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

ZOOM = {   # (x0, y0, x1, y1) regions of the glossy objects, for polygon drafting only
    "amir_adnan_037": [(360, 470, 768, 610), (90, 465, 200, 510)],
    "acharya_mrudula_079": [(690, 380, 768, 560), (230, 340, 310, 450)],
    "baskar_akilan_004": [(260, 100, 400, 240)],
}


def main():
    import cv2
    out = MT.OUT / "work" / "A"
    out.mkdir(parents=True, exist_ok=True)
    (MT.OUT / "work" / "preview").mkdir(parents=True, exist_ok=True)
    rec = {}
    for stem in MT.A_STEMS:
        MT.split_guard(stem)
        z = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
        groups = z["group_ids"].astype(np.int64)
        band, sky, sat, small = (z[f"region/mask/{k}"].astype(bool) for k in ("band", "sky", "saturated", "small"))
        elig = ~(band | sky | sat | small)
        assert np.array_equal(groups, z["region/s2"]), f"{stem}: group_ids != region/s2 (linking present?)"
        so = np.load(MT.stored_run("cfg3", stem) / f"{stem}_optimum.npz")
        logR, c = so["log_R"].astype(np.float64), so["c"].astype(np.float64)
        uniq = np.unique(groups[elig])
        assert len(uniq) == len(c), (stem, len(uniq), c.shape)
        # gate: stored anchors = inverted-CDF q 0.95 of log R over each group's eligible pixels
        dmax = 0.0
        for i, g in enumerate(uniq):
            m = elig & (groups == g)
            for ch in range(3):
                dmax = max(dmax, abs(MT.inv_cdf_quantile(logR[..., ch][m], 0.95) - c[i, ch]))
        rgb = MT.load_linear(stem)
        hl = {s: MT.highlight_candidates(rgb, groups, elig, s) for s in MT.A_S}
        np.savez_compressed(out / f"{stem}_prep.npz", groups=groups, eligible=elig, uniq=uniq, c=c,
                            **{f"hl_{s}": hl[s] for s in MT.A_S})
        rec[stem] = dict(n_groups=int(groups.max()), n_groups_eligible=int(len(uniq)), eligible_px=int(elig.sum()),
                         anchor_gate_max_abs_diff=dmax, bundle_sha256=MT.sha(MT.bundle_dir("cfg3", stem) / f"{stem}.npz"),
                         solve_sha256=MT.sha(MT.stored_run("cfg3", stem) / f"{stem}_optimum.npz"),
                         hl_px={str(s): int(hl[s].sum()) for s in MT.A_S})
        print(stem, rec[stem], flush=True)
        base = MT.tone(rgb)
        for k, (x0, y0, x1, y1) in enumerate(ZOOM.get(stem, [])):
            crop = base[y0:y1, x0:x1]
            f = 4 if (x1 - x0) <= 200 else 3
            big = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST)
            for xx in range(0, big.shape[1], 10 * f):           # a line every 10 image px, labelled in image coordinates
                cv2.line(big, (xx, 0), (xx, big.shape[0] - 1), (0, 255, 255), 1)
                cv2.putText(big, str(x0 + xx // f), (xx + 2, 10), 0, 0.33, (255, 0, 255), 1)
            for yy in range(0, big.shape[0], 10 * f):
                cv2.line(big, (0, yy), (big.shape[1] - 1, yy), (0, 255, 255), 1)
                cv2.putText(big, str(y0 + yy // f), (2, yy + 10), 0, 0.33, (255, 0, 255), 1)
            cv2.imwrite(str(MT.OUT / "work" / "preview" / f"{stem}_zoom_{k}.png"), big)
    (out / "prep.json").write_text(json.dumps(rec, indent=1, default=float))


if __name__ == "__main__":
    main()
