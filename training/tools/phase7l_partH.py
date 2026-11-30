#!/usr/bin/env python3
"""Phase 7l Part H (grader env; METRICS.md "Addendum 2 to Phase 7l"): diagnosis of D2 from saved outputs and grades only.

    taskset -c 0-3 training/grade.sh tools/phase7l_partH.py

Pair ends: S2 region by patch majority (edge_pipeline/region_eval.end_label, loaded by file path), coordinates from the
Phase 7d per-pair rows (the same pairs); outcomes from the Phase 7l grades of D1 and D2 (rows at τ 0.10 and τ*).
Shadowed pixel: the flattening reference's mean-over-channels log L more than τ* below the image's 90th percentile over
eligible pixels. Writes outputs/phase7l/partH.json.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import common as CM  # noqa: E402
from training import matinputs as MI  # noqa: E402

OUT = CM.OUT / "phase7l"
TAU = 0.30
G3 = np.ones(3) / np.sqrt(3)
LINK = CM.EDGE / "outputs" / "phase7l" / "linking"
spec = importlib.util.spec_from_file_location("ep_region_eval", CM.EDGE / "edge_pipeline" / "region_eval.py")
RV = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RV)


def logL(x, n):
    L = x[0][..., None] * n
    if x.shape[0] == 2:
        L = L + x[1][..., None] * G3
    return L


def rate(rows):
    return dict(n=len(rows), fail=(sum(rows) / len(rows)) if rows else None)


def main():
    geo = {(r["image"], r["id"]): r for sp in ("train", "val")
           for r in json.loads((CM.OUT / "phase7d" / "grades" / "illum_only_regions_v1__q0.95__lam1.json").read_text())[sp]["rows"]}
    G1, G2 = json.loads((OUT / "grades" / "D1.json").read_text()), json.loads((OUT / "grades" / "D2.json").read_text())
    stems = CM.stems("train") + CM.stems("val")
    split = {s: sp for sp in ("train", "val") for s in CM.stems(sp)}
    info, regs = {}, []
    for s in stems:
        b = MI.read("Vb", s)
        s2, el = b["s2"].astype(np.int64), b["eligible"]
        rg = np.load(LINK / f"{s}.npz")["region_group"].astype(np.int64)
        lI = CM.log_I(s)
        nI = MI.read("illum_only", s)["n"].astype(np.float64)
        Lref = logL(np.load(OUT / "runs" / "C_an_bg__illum_only__lam1" / f"{s}.npz")["x"].astype(np.float64), nI).mean(-1)
        lit = np.percentile(Lref[el], 90)
        shadow = Lref < lit - TAU
        L1 = logL(np.load(OUT / "runs" / "D1" / f"{s}.npz")["x"].astype(np.float64), b["n"].astype(np.float64))
        z = np.load(OUT / "runs" / "D2" / f"{s}.npz")
        c, gidx = z["c"].astype(np.float64), z["group_index"]
        gpos = {int(g): k for k, g in enumerate(gidx)}
        R = int(s2.max())
        lab = s2[el]
        cnt = np.bincount(lab, minlength=R + 1)
        sh = np.bincount(lab, weights=shadow[el].astype(float), minlength=R + 1)
        gsize = np.bincount(rg[np.arange(1, R + 1)], minlength=rg.max() + 1)
        share = np.where(cnt > 0, sh / np.maximum(cnt, 1), np.nan)
        cls = np.where(share < 0.1, "lit", np.where(share > 0.9, "shadowed", "mixed"))
        anchored = np.zeros(R + 1, bool)
        anchored[1:] = gsize[rg[1:]] > 1
        sumI = np.stack([np.bincount(lab, weights=lI[el][:, ch], minlength=R + 1) for ch in range(3)], 1)
        sumL = np.stack([np.bincount(lab, weights=L1[el][:, ch], minlength=R + 1) for ch in range(3)], 1)
        for r in range(1, R + 1):
            if cnt[r] == 0 or not anchored[r] or int(rg[r]) not in gpos:
                continue
            o = sumI[r] / cnt[r] - c[gpos[int(rg[r])]] - sumL[r] / cnt[r]
            regs.append(dict(image=s, region=r, cls=str(cls[r]), shadowed_share=float(share[r]), core_px=int(cnt[r]),
                             offset=float(np.sqrt(np.mean(o ** 2)))))
        info[s] = dict(s2=s2, rg=rg, cls=cls, anchored=anchored, cnt=cnt)
    # material pairs
    out = dict(tau_star=TAU, by_split={})
    for spn in ("train", "val", "all"):
        res = {}
        for tk, key in (("0.10", "rows_010"), ("0.30", "rows_tau")):
            r1 = {(r["image"], r["id"]): r for sp in ("train", "val") for r in G1[sp][key]}
            r2 = {(r["image"], r["id"]): r for sp in ("train", "val") for r in G2[sp][key]}
            cats = {k: ([], []) for k in ("one_region", "same_group", "different_groups")}
            conc = {}
            for k, a in r2.items():
                if a["kind"] != "m" or not a["eligible"] or (spn != "all" and split[a["image"]] != spn):
                    continue
                g = geo[k]
                I = info[a["image"]]
                ra = RV.end_label(I["s2"], int(round(g["ay"])), int(round(g["ax"])), int(g["ar"]))
                rb = RV.end_label(I["s2"], int(round(g["by"])), int(round(g["bx"])), int(g["br"]))
                if ra <= 0 or rb <= 0:
                    continue
                f1, f2 = bool(r1[k]["fail"]), bool(a["fail"])
                cat = "one_region" if ra == rb else ("same_group" if I["rg"][ra] == I["rg"][rb] else "different_groups")
                cats[cat][0].append(f1)
                cats[cat][1].append(f2)
                if ra != rb:
                    mixed = "mixed" in (I["cls"][ra], I["cls"][rb])
                    anch = bool(I["anchored"][ra] or I["anchored"][rb])
                    for nm, v in (("either_end_mixed", mixed), ("either_end_anchored", anch)):
                        d = conc.setdefault(nm, {True: ([], []), False: ([], [])})
                        d[v][0].append(f1)
                        d[v][1].append(f2)
            res[tk] = dict(categories={c_: dict(D1=rate(v[0]), D2=rate(v[1])) for c_, v in cats.items()},
                           concentration={nm: {str(v): dict(D1=rate(x[0]), D2=rate(x[1]),
                                                            change=(rate(x[1])["fail"] - rate(x[0])["fail"]) if x[0] else None)
                                               for v, x in d.items()} for nm, d in conc.items()})
        out["by_split"][spn] = res
    off = {}
    for cl in ("all", "lit", "mixed", "shadowed"):
        v = [r["offset"] for r in regs if cl == "all" or r["cls"] == cl]
        off[cl] = dict(n=len(v), median=float(np.median(v)) if v else None, p90=float(np.percentile(v, 90)) if v else None)
    out["anchored_regions"] = dict(n=len(regs), classes={cl: sum(r["cls"] == cl for r in regs) for cl in ("lit", "mixed", "shadowed")},
                                   shadowed_share_median=float(np.median([r["shadowed_share"] for r in regs])), offset=off)
    out["per_region"] = regs
    (OUT / "partH.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "per_region"}, indent=1, default=float))


if __name__ == "__main__":
    main()
