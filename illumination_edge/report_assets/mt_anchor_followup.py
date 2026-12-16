"""Material anchor, variant 1 follow-up (read-only on stored results; val only; any numpy + scipy env):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

1. Stored convergence (configuration 3, d, c; 20 val images) from OUT/work/stored_convergence.json: met tolerance,
   stopped at the 20,000 cap, median / max final relative gap, count above G; also with stage 6's 40k continuations.
2. A4 objects at the stored q 0.95 (configuration 3 stored solve; groups = regions, r_frozen). Object pixels = valid
   (non-sky, non-saturated) pixels inside the polygon. A region "extends outside" when >= 50 of its valid pixels lie
   outside the polygon (mt_common.GLOSS_MIN_OVERLAP_PX; also reported: >= 1 pixel). Per such region: pixels inside and
   outside, its anchor (mean over channels of the stored c) minus the object's median mean-channel log R, and the
   region's own median mean-channel log R inside the object minus the object's median.
3. Material pairs lost at q 0.50 (eligible, passed in the stored solve, failed at q 0.50) on gade_surabhi_008,
   visaria_keval_069, baskar_akilan_005, amir_adnan_023: region of each endpoint (the patch centre's group, and the
   majority group over the patch square), same region or not, and the Study 1 angle class (labels.angle_classes,
   folded QC angle to the ISD <= 15 deg = lightness-like; read from OUT/sizing/work/link.json).
Writes OUT/anchor/followup/followup.json and followup.md.
"""
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

G = 0.0374725623221707
LOST_STEMS = ("gade_surabhi_008", "visaria_keval_069", "baskar_akilan_005", "amir_adnan_023")
MIN_OUT = MT.GLOSS_MIN_OVERLAP_PX


def convergence():
    d = json.loads((MT.OUT / "work" / "stored_convergence.json").read_text())
    out = {}
    for arm, rows in d.items():
        for scope in ("val20", "val_without_084"):
            r = [x for x in rows if scope == "val20" or x["stem"] != "taiwei_cui_084"]
            g = [x["gap"] for x in r]
            # stage 6 scored the 40k continuation where one exists
            g6 = [x["gap40"] if x.get("gap40") is not None else x["gap"] for x in r]
            out[f"{arm}/{scope}"] = dict(
                n=len(r), met=sum(x["conv"] for x in r), met_stems=[(x["stem"], x["it"]) for x in r if x["conv"]],
                at_cap_not_met=sum(x["it"] >= 20000 and not x["conv"] for x in r),
                median=st.median(g), max=max(g), above_G=sum(v > G for v in g),
                median_stage6=st.median(g6), max_stage6=max(g6), above_G_stage6=sum(v > G for v in g6),
                continued=[(x["stem"], x["gap40"], x["conv40"]) for x in r if x.get("gap40") is not None])
    return out


def load(stem):
    MT.split_guard(stem)
    b = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
    groups = b["group_ids"].astype(np.int64)
    masks = {k: b[f"region/mask/{k}"].astype(bool) for k in ("band", "sky", "saturated", "small")}
    z = np.load(MT.stored_run("cfg3", stem) / f"{stem}_optimum.npz")
    elig = ~(masks["band"] | masks["sky"] | masks["saturated"] | masks["small"])
    valid = ~(masks["sky"] | masks["saturated"])
    return dict(groups=groups, valid=valid, uniq=np.unique(groups[elig]), lR=z["log_R"].astype(np.float64),
                c=z["c"].astype(np.float64))


def objects():
    res = []
    for stem, objs in MT.GLOSS_POLYS.items():
        D = load(stem)
        H, W = D["groups"].shape
        mR = D["lR"].mean(-1)
        for obj, poly in objs.items():
            pm = MT.poly_mask((H, W), [poly])
            inside = pm & D["valid"]
            n_obj = int(inside.sum())
            med = float(np.median(mR[inside]))
            gin = D["groups"][inside]
            regs = []
            for g in np.unique(gin):
                rmask = D["groups"] == g
                n_in = int((rmask & inside).sum())
                n_out = int((rmask & ~pm & D["valid"]).sum())
                i = np.searchsorted(D["uniq"], g)
                has = i < len(D["uniq"]) and D["uniq"][i] == g
                anc = float(D["c"][i].mean()) if has else None
                regs.append(dict(region=int(g), n_in=n_in, n_out=n_out, share_of_object=n_in / n_obj,
                                 anchor_minus_obj_median=(anc - med) if has else None,
                                 region_median_in_minus_obj_median=float(np.median(mR[rmask & inside])) - med))
            ext = [r for r in regs if r["n_out"] >= MIN_OUT]
            ext_any = [r for r in regs if r["n_out"] >= 1]
            wa = [r for r in ext if r["anchor_minus_obj_median"] is not None]
            res.append(dict(stem=stem, object=obj, n_obj=n_obj, obj_median_logR=med, n_regions=len(regs),
                            share_ext=sum(r["share_of_object"] for r in ext),
                            share_ext_any=sum(r["share_of_object"] for r in ext_any),
                            weighted_anchor_offset=(sum(r["anchor_minus_obj_median"] * r["n_in"] for r in wa) / sum(r["n_in"] for r in wa)) if wa else None,
                            regions=sorted(regs, key=lambda r: -r["n_in"])))
    return res


def lost_pairs():
    gr = json.loads((MT.OUT / "work" / "grades_anchor.json").read_text())["grades"]
    ang = json.loads((MT.OUT / "sizing" / "work" / "link.json").read_text())
    res = {}
    for stem in LOST_STEMS:
        D = load(stem)
        H, W = D["groups"].shape
        geo = {p["pair_id"]: p for p in MT.pairs(stem)}
        s, q = gr[stem]["stored_cfg3"]["pairs"], gr[stem]["q0.50"]["pairs"]
        rows = []
        for t, p in s.items():
            if p["type"] != "m" or not p["eligible"] or not p["passed"]:
                continue
            if not q[t]["eligible"] or q[t]["passed"]:
                continue
            gp = geo[t]
            ends = []
            for k in ("A", "B"):
                x, y, r = int(gp[f"{k}_x"]), int(gp[f"{k}_y"]), int(gp[f"{k}_r"])
                cen = int(D["groups"][y, x])
                sq = D["groups"][max(0, y - r):min(H, y + r + 1), max(0, x - r):min(W, x + r + 1)].ravel()
                vals, cnt = np.unique(sq, return_counts=True)
                ends.append(dict(centre=cen, majority=int(vals[cnt.argmax()]), majority_share=float(cnt.max() / cnt.sum())))
            a = ang[stem]["angle"].get(t)
            rows.append(dict(pair=t, E_stored=s[t]["E"], E_q050=q[t]["E"], tolE=q[t]["tolE"], ends=ends,
                             same_region_centre=ends[0]["centre"] == ends[1]["centre"],
                             same_region_majority=ends[0]["majority"] == ends[1]["majority"],
                             folded=a["folded"] if a else None, cls=a["cls"] if a else None))
        res[stem] = rows
    return res


def main():
    od = MT.OUT / "anchor" / "followup"
    od.mkdir(parents=True, exist_ok=True)
    conv, objs, lost = convergence(), objects(), lost_pairs()
    (od / "followup.json").write_text(json.dumps(dict(convergence=conv, objects=objs, lost=lost), indent=1, default=float))
    L = ["# Material anchor, variant 1 follow-up (read-only; val; information only)", "",
         "## 1. Stored convergence (tolerance 1e-3, cap 20,000)", "",
         "| arm / scope | met tolerance | stopped at cap, not met | median gap | max gap | above G | stage 6 (40k where continued): median / max / above G |",
         "|---|---|---|---|---|---|---|"]
    for k, v in conv.items():
        L.append(f"| {k} | {v['met']} {v['met_stems']} | {v['at_cap_not_met']} | {v['median']:.4f} | {v['max']:.4f} | {v['above_G']} | "
                 f"{v['median_stage6']:.4f} / {v['max_stage6']:.4f} / {v['above_G_stage6']} |")
    L += ["", "## 2. A4 objects, stored q 0.95: regions extending outside the object", "",
          f"| image | object | object px | regions | share in regions with >= {MIN_OUT} px outside (>= 1 px) | px-weighted anchor - object median |",
          "|---|---|---|---|---|---|"]
    for o in objs:
        w = "-" if o["weighted_anchor_offset"] is None else f"{o['weighted_anchor_offset']:+.2f}"
        L.append(f"| {o['stem']} | {o['object']} | {o['n_obj']} | {o['n_regions']} | {o['share_ext']:.2f} ({o['share_ext_any']:.2f}) | {w} |")
    L += ["", "Per region (share of object >= 0.02): region, px in / out, share of object, anchor - object median, region median in object - object median", ""]
    for o in objs:
        for r in o["regions"]:
            if r["share_of_object"] < 0.02:
                continue
            a = "-" if r["anchor_minus_obj_median"] is None else f"{r['anchor_minus_obj_median']:+.2f}"
            L.append(f"- {o['stem']} {o['object']}: region {r['region']}, {r['n_in']} / {r['n_out']}, {r['share_of_object']:.2f}, "
                     f"anchor {a}, region {r['region_median_in_minus_obj_median']:+.2f}" + ("  (extends outside)" if r["n_out"] >= MIN_OUT else ""))
    L += ["", "## 3. Material pairs lost at q 0.50 (passed stored, failed q 0.50)", "",
          "| image | lost | same region (centre) | same region (patch majority) | lightness-like | other class |", "|---|---|---|---|---|---|"]
    for stem, rows in lost.items():
        L.append(f"| {stem} | {len(rows)} | {sum(r['same_region_centre'] for r in rows)} | {sum(r['same_region_majority'] for r in rows)} | "
                 f"{sum(r['cls'] == 'lightness' for r in rows)} | {sum(r['cls'] not in ('lightness', None) for r in rows)} |")
    L += [""]
    for stem, rows in lost.items():
        for r in rows:
            L.append(f"- {stem} {r['pair']}: regions {r['ends'][0]['centre']} / {r['ends'][1]['centre']} (majority {r['ends'][0]['majority']} / "
                     f"{r['ends'][1]['majority']}), folded {r['folded']}, {r['cls']}, E {r['E_stored']:.3f} -> {r['E_q050']:.3f}")
    (od / "followup.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
