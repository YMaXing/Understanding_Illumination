#!/usr/bin/env python3
"""Specular surfaces: DMS46 mask vs reflection labels, log R spread and anchor gap under arm d, and the "one group per
flagged surface" linking proxy (METRICS.md "Specular surfaces ..."; ANALYSIS ONLY; TRAIN ONLY). Grader env:

    training/grade.sh tools/specular_check.py
"""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
import region_failure as RF  # noqa: E402
import region_failure_modes as RFM  # noqa: E402
import region_failure_report as RR  # noqa: E402
import reflection_labels as RL  # noqa: E402
import chroma_drift as CD  # noqa: E402

OUT = CM.OUT / "specular_check"
RUNS = RF.SHARED / "runs" / "d_soft_conf.g_none.r_frozen"
FLAG = {18: "Glass", 22: "Metal", 23: "Mirror"}
DMS46 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 23, 24, 26, 27, 29, 30, 32, 33, 34, 35, 36, 37, 38, 39,
         41, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 56]
TAX = Path.home() / ".cache" / "phase8j_models" / "dms46" / "taxonomy.json"
MIN_COMP = 500


def cname(k, names):
    return names[DMS46[k]] if k is not None and 0 <= k < len(DMS46) else "none"


def stats(y):
    p = np.percentile(y, [10, 25, 50, 75, 90, 95])
    return dict(iqr=float(p[3] - p[1]), p9010=float(p[4] - p[0]), gap=float(p[5] - p[2]))


def one(job):
    import cv2
    cv2.setNumThreads(1)
    s, pairs = job
    with np.load(CD.DMS / f"{s}.npz") as z:
        dms = z["label"].astype(np.int64)
    fr = RFM.read(RF.SHARED / "bundles" / RF.MAPS["frozen"], s)
    s2 = fr["s2"]
    with np.load(RUNS / s / f"{s}_optimum.npz") as z:
        lR = z["log_R"].astype(np.float64)
    img = RFM.ML().load_rgb(RFM.C3 / s / "images" / f"{s}.tif").astype(np.float64)
    valid = np.all((img > 0) & (img < 65000), -1)
    y = lR.mean(-1)
    flag = np.isin(dms, list(FLAG))
    # flagged components, per class
    comp = np.zeros(s2.shape, np.int64)
    nxt = 1
    comps = []
    for k in FLAG:
        n, cc = cv2.connectedComponents((dms == k).astype(np.uint8), connectivity=8)
        for c in range(1, n):
            m = cc == c
            if m.sum() >= MIN_COMP:
                comp[m] = nxt
                v = m & valid
                if v.sum() >= MIN_COMP:
                    comps.append(dict(cls=FLAG[k], area=int(m.sum()), **stats(y[v])))
                nxt += 1
    # regions
    regs = []
    labs, inv, area = np.unique(s2.ravel(), return_inverse=True, return_counts=True)
    fl_share = np.bincount(inv, weights=flag.ravel(), minlength=len(labs)) / area
    order = np.argsort(inv, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(area)])
    yv, vv, fv = y.ravel(), valid.ravel(), flag.ravel()
    assign = {}
    cflat = comp.ravel()
    for i, r in enumerate(labs):
        px = order[bounds[i]:bounds[i + 1]]
        ok = px[vv[px]]
        rec = dict(label=int(r), area=int(area[i]), flag_share=float(fl_share[i]))
        if len(ok) >= MIN_COMP:
            rec.update(stats(yv[ok]))
            if fl_share[i] >= 0.30:
                a_, b_ = ok[fv[ok]], ok[~fv[ok]]
                if len(a_) >= 200 and len(b_) >= 200:
                    rec["gap_flagged_px"] = stats(yv[a_])["gap"]
                    rec["gap_unflagged_px"] = stats(yv[b_])["gap"]
        regs.append(rec)
        cc = cflat[px]
        cc = cc[cc > 0]
        if len(cc):
            u, c = np.unique(cc, return_counts=True)
            if c.max() / len(px) >= 0.70:
                assign[int(r)] = int(u[np.argmax(c)])
    # one group per flagged surface
    lut = {int(r): int(r) for r in labs}
    root = {}
    for r, c in assign.items():
        root.setdefault(c, r)
        lut[r] = root[c]
    lmax = int(labs.max()) + 1
    arr = np.arange(lmax)
    for r, g in lut.items():
        arr[r] = g
    gmap = arr[s2]
    pairs_out = []
    for p in pairs:
        r = dict(id=p["id"], rel_frozen=RF.relation(RF.majority(s2, fr["el"], p["A"]), RF.majority(s2, fr["el"], p["B"])),
                 rel_flaggroup=RF.relation(RF.majority(gmap, fr["el"], p["A"]), RF.majority(gmap, fr["el"], p["B"])),
                 dms_A=RF.majority(dms, None, p["A"]), dms_B=RF.majority(dms, None, p["B"]))
        r["flagged"] = bool(r["dms_A"] in FLAG or r["dms_B"] in FLAG)
        pairs_out.append(r)
    return s, dict(flag_px=int(flag.sum()), px=int(flag.size), comps=comps, regs=regs, n_assigned=len(assign),
                   n_groups_joined=len(set(assign.values())), pairs=pairs_out)


def matched(A, B, key, area_key="area"):
    """Per element of A: its key minus the median key of B elements with area within x1.5; plus image ids."""
    Ba = np.array([b[area_key] for b in B])
    Bk = np.array([b[key] for b in B])
    out = []
    for a in A:
        m = (Ba >= a[area_key] / 1.5) & (Ba <= a[area_key] * 1.5)
        if m.sum() >= 3:
            out.append((a[key], float(np.median(Bk[m])), a["image"]))
    return out


def boot_med(rows, imgs, B=2000):
    pos = {s: i for i, s in enumerate(imgs)}
    d = np.array([a - b for a, b, _ in rows])
    ii = np.array([pos[s] for _, _, s in rows])
    idx = np.random.default_rng(0).integers(0, len(imgs), (B, len(imgs)))
    bs = []
    for r in idx:
        c = np.bincount(r, minlength=len(imgs))[ii]
        bs.append(np.median(np.repeat(d, c)) if c.sum() else np.nan)
    return float(np.median(d)), CD.ci(bs)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    st = CM.split_table()
    names = json.loads(TAX.read_text())["names"]
    train = RF.train_stems()
    by = {s: [] for s in train}
    for p in RF.load_pairs():
        by[p["image"]].append(dict(id=p["id"], A=p["A"], B=p["B"]))
    I = [it for it in RL.labelled_items() if st[it["image"]]["split"] == "train"]
    kit = {(it["image"], it["id"]): it for it in I}
    ann = {}
    have = {(s, q["id"]) for s in by for q in by[s]}
    diff = set()
    for s in train:
        ann[s] = {p["id"]: p for p in json.loads((CM.METRICS / "annotations" / f"{s}.json").read_text())["pairs"]}
        for p in ann[s].values():
            if p["type"] == "d" and p["material"] == "different":
                diff.add((s, p["id"]))
    for (s, pid) in list(kit) + list(diff):
        if (s, pid) not in have:
            p = ann[s][pid]
            by[s].append(dict(id=pid, A=p["A"], B=p["B"]))
            have.add((s, pid))
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(one, sorted(by.items())))
    rel = {(s, r["id"]): r for s, v in res.items() for r in v["pairs"]}
    L = ["# Specular surfaces (train only; DMS46 flagged = Glass, Metal, Mirror)", ""]
    J = {}
    # ---- 1
    L += ["## 1. The DMS46 mask against the reflection labels (kit pairs on the 13 glossy train images)", "",
          "| pairs | label | n | DMS-flagged | share |", "|---|---|---|---|---|"]
    for kind in ("all", "i", "m", "d_R"):
        for labl in ("yes", "no", "unsure"):
            Q = [it for it in I if it["label"] == labl and (kind == "all" or it["kind"] == kind)]
            f = sum(rel[(it["image"], it["id"])]["flagged"] for it in Q)
            if Q:
                L.append(f"| {kind if kind != 'd_R' else 'd'} | {labl} | {len(Q)} | {f} | {100 * f / len(Q):.1f} % |")
                J[f"1|{kind}|{labl}"] = dict(n=len(Q), flagged=f)
    miss = Counter()
    for it in I:
        r = rel[(it["image"], it["id"])]
        if it["label"] == "yes" and not r["flagged"]:
            for k in (r["dms_A"], r["dms_B"]):
                miss[cname(k, names)] += 1
    L += ["", "What the mask misses: DMS classes of both patches of the yes pairs that are not flagged: " + ", ".join(f"{k} {v}" for k, v in miss.most_common()) + ".", ""]
    J["1|missed_classes"] = dict(miss)
    g = [s for s in train if st[s].get("glossy_pool")]
    ng = [s for s in train if not st[s].get("glossy_pool")]
    share = lambda S: (100 * sum(res[s]["flag_px"] for s in S) / sum(res[s]["px"] for s in S), 100 * np.median([res[s]["flag_px"] / res[s]["px"] for s in S]))
    sg, sn = share(g), share(ng)
    L += [f"Flagged pixels: glossy train images ({len(g)}) {sg[0]:.1f} % pooled (median per image {sg[1]:.1f} %); non-glossy ({len(ng)}) {sn[0]:.1f} % (median {sn[1]:.1f} %).", ""]
    J["1|flag_share"] = dict(glossy=sg, nonglossy=sn)
    # ---- 2
    comps = [dict(c, image=s) for s, v in res.items() for c in v["comps"]]
    regs = [dict(r, image=s) for s, v in res.items() for r in v["regs"] if "iqr" in r]
    unf = [r for r in regs if r["flag_share"] < 0.05]
    L += ["## 2. Spread of log R (mean over channels) under arm d's solves (frozen regions)", "",
          f"Flagged components (≥ {MIN_COMP} px): {len(comps)} on {len({c['image'] for c in comps})} images ({dict(Counter(c['cls'] for c in comps))}). "
          f"Unflagged regions (< 5 % flagged, ≥ {MIN_COMP} valid px): {len(unf)}.", "",
          "| statistic | flagged components: median | area-matched unflagged regions: median | median paired difference [95% CI] | n matched |", "|---|---|---|---|---|"]
    for key, nm in (("iqr", "IQR"), ("p9010", "P90 − P10")):
        m = matched(comps, unf, key)
        d, c_ = boot_med(m, train)
        L.append(f"| {nm} | {np.median([a for a, _, _ in m]):.3f} | {np.median([b for _, b, _ in m]):.3f} | {d:+.3f} [{c_[0]:+.3f}, {c_[1]:+.3f}] | {len(m)} |")
        J[f"2a|{key}"] = dict(flagged=float(np.median([a for a, _, _ in m])), matched=float(np.median([b for _, b, _ in m])), diff=d, ci=c_, n=len(m))
    fg = [r for r in regs if r["flag_share"] >= 0.30]
    ug = [r for r in regs if r["flag_share"] < 0.01]
    m = matched(fg, ug, "gap")
    d, c_ = boot_med(m, train)
    L += ["", "| anchor gap P95 − median of log R | flagged groups (≥ 30 % flagged) | area-matched unflagged groups (< 1 %) | median paired difference [95% CI] | n |", "|---|---|---|---|---|",
          f"| per group | {np.median([a for a, _, _ in m]):.3f} | {np.median([b for _, b, _ in m]):.3f} | {d:+.3f} [{c_[0]:+.3f}, {c_[1]:+.3f}] | {len(m)} |"]
    J["2b|gap"] = dict(flagged=float(np.median([a for a, _, _ in m])), matched=float(np.median([b for _, b, _ in m])), diff=d, ci=c_, n=len(m))
    w2 = [r for r in fg if "gap_flagged_px" in r]
    if w2:
        L.append(f"\nWithin flagged groups with ≥ 200 px of each part ({len(w2)}): gap on flagged pixels median {np.median([r['gap_flagged_px'] for r in w2]):.3f}, "
                 f"on unflagged pixels {np.median([r['gap_unflagged_px'] for r in w2]):.3f}.")
        J["2b|within"] = dict(n=len(w2), flagged_px=float(np.median([r['gap_flagged_px'] for r in w2])), unflagged_px=float(np.median([r['gap_unflagged_px'] for r in w2])))
    L.append("")
    # ---- 3
    P, col, dpass, w, n = RR.load()
    for p in P:
        p["rel_flaggroup"] = rel[(p["image"], p["id"])]["rel_flaggroup"]
    a0, a1 = RR.acc(P, "frozen"), RR.acc(P, "flaggroup")
    s0, l0 = RR.est(P, "frozen", "flaggroup", dpass, w)
    ms0 = sum(p["kind"] == "m" and p["rel_frozen"] == "same" for p in P)
    ms1 = sum(p["kind"] == "m" and p["rel_flaggroup"] == "same" for p in P)
    dd0 = sum(rel[k]["rel_frozen"] == "same" for k in diff)
    dd1 = sum(rel[k]["rel_flaggroup"] == "same" for k in diff)
    ry = [it for it in I if it["label"] == "yes"]
    moved = [it for it in ry if rel[(it["image"], it["id"])]["rel_frozen"] != "same" and rel[(it["image"], it["id"])]["rel_flaggroup"] == "same"]
    notsame = [it for it in ry if rel[(it["image"], it["id"])]["rel_frozen"] != "same"]
    na = sum(v["n_assigned"] for v in res.values())
    ng_ = sum(v["n_groups_joined"] for v in res.values())
    L += ["## 3. Linking proxy: one group per flagged surface (frozen regions)", "",
          f"Regions assigned to a flagged component: {na}, into {ng_} surfaces on {sum(v['n_assigned'] > 0 for v in res.values())} images.", "",
          "| map | accuracy i / m / d (%) | m pairs in one group | different-material d in one group (of 40) | est. Δsplit / Δlong-range vs frozen |", "|---|---|---|---|---|",
          f"| frozen | {a0['i']:.1f} / {a0['m']:.1f} / {a0['d_R']:.1f} | {ms0} | {dd0} | – |",
          f"| one group per flagged surface | {a1['i']:.1f} / {a1['m']:.1f} / {a1['d_R']:.1f} | {ms1} ({ms1 - ms0:+d}) | {dd1} | {s0:+.2f} / {l0:+.2f} |", "",
          f"Reflection-labelled (yes) train pairs: {len(ry)}; not in one group under frozen: {len(notsame)}; moved into one group: {len(moved)} "
          f"({', '.join(sorted({it['kind'] for it in moved})) or 'none'}).", ""]
    J["3"] = dict(acc_frozen=a0, acc=a1, m_same=(ms0, ms1), diffmat=(dd0, dd1), ds=s0, dl=l0, refl_yes=len(ry), refl_split=len(notsame), refl_moved=len(moved),
                  assigned=na, surfaces=ng_)
    (OUT / "results.json").write_text(json.dumps(J, indent=1, default=float))
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
