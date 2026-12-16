"""SAM 3 outline follow-up, Step 1b (static part): anchor exceedance and region composition inside the instance (owner
2026-12-15; registered in METRICS.md, Diagnostics, "SAM 3 outline follow-up"; read-only; val only; any numpy + cv2 env):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

Instances: gade_surabhi_008 dark_grey_car (the subject) and amir_adnan_037 blue_car (control). Solves: the stored
configuration 3 solve (stored regions) and the split-alone solve (t 0.5, shift 0; split regions).
Regions inside the instance: regions with >= 50 eligible pixels inside the instance mask. Per region: anchor c_r (the
solve's c; rows ordered as np.unique(regions[eligible]), checked against c's length), eligible pixels, pixels inside the
instance, and the share of its eligible pixels with mean-channel log R >= mean-channel c_r (exceedance).
Picture: the instance crop with region boundaries (white), region ids at the region's centroid inside the instance, and
the exceedance pixels tinted yellow; one panel per solve. The by-eye reading (window, chrome, paint highlight, body, other)
and the composition (which ids cover windows, tyres, body paint) are added to the report by hand.
Writes OUT/objmask/followup/anchor_diag.json, anchor_diag.md and <stem>_<object>_anchor.png.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402
import objmask_profiles as PR  # noqa: E402

OBJS = [("gade_surabhi_008", "dark_grey_car"), ("amir_adnan_037", "blue_car")]
OM = MT.OUT / "objmask"


def crack(lab):
    b = np.zeros(lab.shape, bool)
    d = lab[:-1] != lab[1:]
    b[:-1] |= d
    b[1:] |= d
    d = lab[:, :-1] != lab[:, 1:]
    b[:, :-1] |= d
    b[:, 1:] |= d
    return b


def main():
    import cv2
    od = OM / "followup"
    od.mkdir(parents=True, exist_ok=True)
    res = {}
    for stem, obj in OBJS:
        MT.split_guard(stem)
        m, valid, C, k = PR.object_setup(stem, obj)
        b = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
        elig = ~(b["region/mask/band"] | b["region/mask/sky"] | b["region/mask/saturated"] | b["region/mask/small"]).astype(bool)
        runs = {"stored": (b["group_ids"].astype(np.int64), MT.stored_run("cfg3", stem)),
                "split": (np.load(OM / "work" / "t0.5_s+0" / f"{stem}_regions.npz")["regions"].astype(np.int64), OM / "solves" / "t0.5_s+0" / stem)}
        lin = MT.load_linear(stem)
        img = (np.clip(lin / np.percentile(lin, 99.5), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
        ys, xs = np.nonzero(m)
        H, W = m.shape
        r0, r1 = max(0, ys.min() - 15), min(H, ys.max() + 16)
        c0, c1 = max(0, xs.min() - 15), min(W, xs.max() + 16)
        e = dict(instance=k, runs={})
        panels = []
        for nm, (reg, d) in runs.items():
            z = np.load(d / f"{stem}_optimum.npz")
            lR, c = z["log_R"].astype(np.float64), z["c"].astype(np.float64)
            uniq = np.unique(reg[elig])
            assert len(uniq) == len(c), (stem, nm, len(uniq), c.shape)
            mR = lR.mean(-1)
            regs = []
            exc = np.zeros((H, W), bool)
            for g in np.unique(reg[m & elig]):
                rm = (reg == g) & elig
                n_in = int((rm & m).sum())
                if n_in < 50:
                    continue
                i = int(np.searchsorted(uniq, g))
                cg = c[i]
                ex = rm & (mR >= cg.mean())
                exc |= ex & m
                regs.append(dict(region=int(g), eligible_px=int(rm.sum()), eligible_inside=n_in, share_inside=n_in / int(rm.sum()),
                                 anchor=cg.tolist(), anchor_mean=float(cg.mean()), exceed_share=float(ex.sum() / rm.sum()),
                                 exceed_share_inside=float((ex & m).sum() / max(n_in, 1)), median_logR=float(np.median(mR[rm]))))
            regs.sort(key=lambda r: -r["eligible_inside"])
            e["runs"][nm] = regs
            o = img.copy()
            o[exc] = (0.4 * o[exc] + 0.6 * np.array([255, 255, 0])).astype(np.uint8)
            cr = crack(np.where(m, reg, -1)) & m
            o[cr] = (255, 255, 255)
            o[C["ol"]] = (255, 0, 255)
            t = o[r0:r1, c0:c1]
            s = 3
            t = cv2.resize(t, (t.shape[1] * s, t.shape[0] * s), interpolation=cv2.INTER_NEAREST)
            for rg in regs:
                yy, xx = np.nonzero((reg == rg["region"]) & m)
                cy, cx = int(np.median(yy)), int(np.median(xx))
                cv2.putText(t, str(rg["region"]), ((cx - c0) * s, (cy - r0) * s), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
                cv2.putText(t, str(rg["region"]), ((cx - c0) * s, (cy - r0) * s), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.putText(t, nm, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            panels.append(t)
        cv2.imwrite(str(od / f"{stem}_{obj}_anchor.png"), np.vstack(panels)[..., ::-1])
        res[f"{stem}/{obj}"] = e
    (od / "anchor_diag.json").write_text(json.dumps(res, indent=1, default=float))
    L = ["# Step 1b: anchor exceedance inside the instance (val; information only)", "",
         "Regions with >= 50 eligible pixels inside the SAM 3 instance. Exceedance = eligible pixels with mean-channel log R >= the region's"
         " mean-channel anchor (share of the region's eligible pixels; and of those inside the instance).", ""]
    for k2, e in res.items():
        for nm, regs in e["runs"].items():
            L += [f"## {k2}, {nm}", "", "| region | eligible px | inside px (share) | anchor (r, g, b) | median log R | exceedance (inside) |", "|---|---|---|---|---|---|"]
            for r in regs:
                L.append(f"| {r['region']} | {r['eligible_px']} | {r['eligible_inside']} ({r['share_inside']:.2f}) | "
                         f"{', '.join(f'{v:.2f}' for v in r['anchor'])} | {r['median_logR']:.2f} | {r['exceed_share']:.3f} ({r['exceed_share_inside']:.3f}) |")
            L.append("")
    (od / "anchor_diag.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
