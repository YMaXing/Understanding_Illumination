"""Material anchor follow-up 2: the shared-region offsets of mt_anchor_followup.py item 2 repeated in the input
(read-only on stored results; val only; any numpy env):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

For each A4 object (mt_common.GLOSS_POLYS) and the stored configuration 3 solve (q 0.95; groups = regions, r_frozen):
object pixels = valid (non-sky, non-saturated) pixels inside the polygon; a shared region = a region with >= 50 valid
pixels outside the polygon (as mt_anchor_followup.py). Per shared region:
- input offset  = 0.95 quantile of mean-channel log I over the region's anchor pixels (the eligible pixels: not band,
                  sky, saturated or small; the set the anchor is solved on) minus the object's median mean-channel log I;
- stored offset = the region's anchor (mean over channels of the stored c) minus the object's median mean-channel log R
                  (mt_anchor_followup.py's number);
- also the 0.95 quantile of mean-channel log R over the same pixels minus the object's median log R (what a q 0.95
  anchor on the solved log R would be), as a check on the stored anchor.
log I = log R + log L of the stored solve (the solver's input by construction), checked against the log of the linear image
(mt_common.load_linear floored at 1e-6; zero-valued pixels hit that floor and differ).
Writes OUT/anchor/followup/inputq.json and inputq.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

MIN_OUT = MT.GLOSS_MIN_OVERLAP_PX
Q = 0.95


def main():
    od = MT.OUT / "anchor" / "followup"
    od.mkdir(parents=True, exist_ok=True)
    res = []
    for stem, objs in MT.GLOSS_POLYS.items():
        MT.split_guard(stem)
        b = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
        groups = b["group_ids"].astype(np.int64)
        masks = {k: b[f"region/mask/{k}"].astype(bool) for k in ("band", "sky", "saturated", "small")}
        elig = ~(masks["band"] | masks["sky"] | masks["saturated"] | masks["small"])
        valid = ~(masks["sky"] | masks["saturated"])
        uniq = np.unique(groups[elig])
        z = np.load(MT.stored_run("cfg3", stem) / f"{stem}_optimum.npz")
        lR, lL, c = z["log_R"].astype(np.float64), z["log_L"].astype(np.float64), z["c"].astype(np.float64)
        lI0 = np.log(np.maximum(MT.load_linear(stem), 1e-6))
        lI = lR + lL                                       # the solver's own log I (log R + log L = log I by construction)
        dev = np.abs(lI - lI0)[valid].max(-1)
        chk = dict(max_abs=float(dev.max()), share_over_1e3=float((dev > 1e-3).mean()), n_over_1e3=int((dev > 1e-3).sum()))
        mR, mI = lR.mean(-1), lI.mean(-1)
        H, W = groups.shape
        for obj, poly in objs.items():
            pm = MT.poly_mask((H, W), [poly])
            inside = pm & valid
            medR, medI = float(np.median(mR[inside])), float(np.median(mI[inside]))
            regs = []
            for g in np.unique(groups[inside]):
                rm = groups == g
                n_in, n_out = int((rm & inside).sum()), int((rm & ~pm & valid).sum())
                if n_out < MIN_OUT:
                    continue
                i = np.searchsorted(uniq, g)
                has = i < len(uniq) and uniq[i] == g
                ae = rm & elig
                regs.append(dict(region=int(g), n_in=n_in, n_out=n_out, share_of_object=n_in / int(inside.sum()),
                                 n_anchor_px=int(ae.sum()),
                                 input_q95_minus_obj_median=float(np.quantile(mI[ae], Q)) - medI if ae.any() else None,
                                 anchor_minus_obj_median=float(c[i].mean()) - medR if has else None,
                                 logR_q95_minus_obj_median=float(np.quantile(mR[ae], Q)) - medR if ae.any() else None))
            regs.sort(key=lambda r: -r["n_in"])
            wa = [r for r in regs if r["anchor_minus_obj_median"] is not None and r["input_q95_minus_obj_median"] is not None]
            wsum = sum(r["n_in"] for r in wa)
            res.append(dict(stem=stem, object=obj, n_obj=int(inside.sum()), obj_median_logI=medI, obj_median_logR=medR,
                            logI_check_max_abs=chk, share_shared=sum(r["share_of_object"] for r in regs),
                            weighted_input_offset=sum(r["input_q95_minus_obj_median"] * r["n_in"] for r in wa) / wsum if wsum else None,
                            weighted_anchor_offset=sum(r["anchor_minus_obj_median"] * r["n_in"] for r in wa) / wsum if wsum else None,
                            regions=regs))
    (od / "inputq.json").write_text(json.dumps(res, indent=1, default=float))
    L = ["# Shared-region offsets in the input beside the stored log R anchors (configuration 3, q 0.95; val; information only)", "",
         f"Shared region: >= {MIN_OUT} valid pixels outside the object polygon. Input offset: q 0.95 of mean-channel log I over the",
         "region's anchor pixels minus the object's median log I. Stored offset: anchor minus the object's median log R.", "",
         "| image | object | share in shared regions | px-weighted input offset | px-weighted stored anchor offset |", "|---|---|---|---|---|"]
    for o in res:
        f = lambda v: "-" if v is None else f"{v:+.2f}"  # noqa: E731
        L.append(f"| {o['stem']} | {o['object']} | {o['share_shared']:.2f} | {f(o['weighted_input_offset'])} | {f(o['weighted_anchor_offset'])} |")
    L += ["", "| image | object | region | px in / out | share of object | input q0.95 - obj median log I | anchor - obj median log R | log R q0.95 - obj median log R |",
          "|---|---|---|---|---|---|---|---|"]
    for o in res:
        for r in o["regions"]:
            f = lambda v: "-" if v is None else f"{v:+.2f}"  # noqa: E731
            L.append(f"| {o['stem']} | {o['object']} | {r['region']} | {r['n_in']} / {r['n_out']} | {r['share_of_object']:.2f} | "
                     f"{f(r['input_q95_minus_obj_median'])} | {f(r['anchor_minus_obj_median'])} | {f(r['logR_q95_minus_obj_median'])} |")
    L += ["", "log I check (|log R + log L - log of the linear image| > 1e-3 over valid pixels): " +
          ", ".join(sorted({f"{o['stem']} {o['logI_check_max_abs']['n_over_1e3']} px ({o['logI_check_max_abs']['share_over_1e3']:.1e})" for o in res}))]
    (od / "inputq.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
