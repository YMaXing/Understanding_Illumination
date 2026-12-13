#!/usr/bin/env python3
"""Reflection labels: the registered comparison (step 1), the d-pair mechanism on the 13 glossy train images (step 2)
and gloss-robust region chromaticity (step 3). METRICS.md "Reflection labels: comparison, mechanism and gloss-robust
chromaticity". ANALYSIS ONLY. Val labels are used only in step 1. Grader env:

    training/grade.sh tools/reflection_labels.py step1
    training/grade.sh tools/reflection_labels.py chroma      # per-pair distances for steps 2-3 (train images only)
    training/grade.sh tools/reflection_labels.py report      # steps 2-3
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
import region_failure as RF  # noqa: E402
import region_failure_modes as RFM  # noqa: E402
import region_failure_report as RR  # noqa: E402
import chroma_drift as CD  # noqa: E402

RSZ = CM.OUT / "reflection_sizing"
OUT = CM.OUT / "reflection_labels"
KINDS = ("i", "m", "d_R")
NAME = {"i": "i", "m": "m", "d_R": "d"}
CVARS = ("now", "img", "top10", "top10_img", "top25", "top25_img", "illum", "illum_img", "sf_img")


def labelled_items():
    S = json.loads((RSZ / "targeted_sample.json").read_text())
    lab = {int(r["item"]): r["label"] for r in csv.DictReader(open(RSZ / "label_kit_targeted" / "labels.csv"))}
    pre = set(S["amendment"]["labelled_before_amendment"])
    out = []
    for n, it in enumerate(S["items"], 1):
        out.append(dict(item=n, image=it["image"], id=it["pair_id"], kind=it["kind"], status=it["status"], label=lab[n], pre=n in pre))
    return out


def boot_rate(items, imgs, B=10000):
    """Failing / passing yes rate and difference (points), unsure as yes and as no; image bootstrap."""
    pos = {s: i for i, s in enumerate(imgs)}
    A = np.zeros((len(imgs), 2, 2, 2))       # image, unsure-as (yes, no), status (fail, pass), (yes, n)
    for it in items:
        i = pos[it["image"]]
        st = 0 if it["status"] == "failing" else 1
        for u, as_yes in enumerate((True, False)):
            y = it["label"] == "yes" or (as_yes and it["label"] == "unsure")
            A[i, u, st, 0] += y
            A[i, u, st, 1] += 1
    idx = np.random.default_rng(0).integers(0, len(imgs), (B, len(imgs)))
    C = np.stack([np.bincount(r, minlength=len(imgs)) for r in idx]).astype(float)
    S0 = A.sum(0)
    Sb = np.einsum("bi,iusk->busk", C, A)
    out = {}
    for u, nm in enumerate(("unsure as yes", "unsure as no")):
        r = lambda S, st: 100 * S[..., u, st, 0] / np.where(S[..., u, st, 1] > 0, S[..., u, st, 1], np.nan)
        f, p = r(S0, 0), r(S0, 1)
        bf, bp = r(Sb, 0), r(Sb, 1)
        ci = lambda x: [float(v) for v in np.nanpercentile(x, [2.5, 97.5])]
        out[nm] = dict(failing=float(f), failing_ci=ci(bf), passing=float(p), passing_ci=ci(bp), diff=float(f - p), diff_ci=ci(bf - bp),
                       n_failing=int(S0[u, 0, 1]), n_passing=int(S0[u, 1, 1]), yes_failing=int(S0[u, 0, 0]), yes_passing=int(S0[u, 1, 0]))
    return out


def cmd_step1(a):
    OUT.mkdir(parents=True, exist_ok=True)
    I = labelled_items()
    imgs = sorted({it["image"] for it in I})
    L = ["# Step 1: registered comparison: reflection visible in either patch, failing vs passing (configuration 3, τ* 0.30)", "",
         f"{len(I)} items on {len(imgs)} glossy images (train + val). Labels: {dict(Counter(it['label'] for it in I))}. "
         "Rates in % [95% bootstrap over the images, 10,000, seed 0].", "",
         "| pairs | unsure counted | failing: yes / n | yes rate failing | passing: yes / n | yes rate passing | failing − passing |", "|---|---|---|---|---|---|---|"]
    J = {}
    f = lambda v, c: f"{v:.1f} [{c[0]:.1f}, {c[1]:.1f}]"
    for nm, sel in (("d", lambda it: it["kind"] == "d_R"), ("d, without the 52 pre-amendment labels", lambda it: it["kind"] == "d_R" and not it["pre"]),
                    ("i", lambda it: it["kind"] == "i"), ("m", lambda it: it["kind"] == "m"), ("all", lambda it: True),
                    ("all, without the 52 pre-amendment labels", lambda it: not it["pre"])):
        Q = [it for it in I if sel(it)]
        r = boot_rate(Q, sorted({it["image"] for it in Q}))
        J[nm] = r
        for u, x in r.items():
            L.append(f"| {nm} | {u} | {x['yes_failing']} / {x['n_failing']} | {f(x['failing'], x['failing_ci'])} | {x['yes_passing']} / {x['n_passing']} | "
                     f"{f(x['passing'], x['passing_ci'])} | {x['diff']:+.1f} [{x['diff_ci'][0]:+.1f}, {x['diff_ci'][1]:+.1f}] |")
    (OUT / "step1.json").write_text(json.dumps(J, indent=1))
    (OUT / "step1.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- per-region chromaticity variants
def region_values(job):
    import cv2
    cv2.setNumThreads(1)
    s, pairs = job
    M_ = RFM.ML()
    ca = RFM.read(RF.SHARED / "bundles" / RF.MAPS["cand"], s)
    L = ca["s2"]
    img = M_.load_rgb(RFM.C3 / s / "images" / f"{s}.tif")
    isd = M_.load_isd(RFM.C3 / s / "isd" / f"{s}_isd.tiff", img.shape)
    I = img.astype(np.float64)
    valid = np.all((I > 0) & (I < 65000), -1)
    setA = M_.interior_mask(L, 2) & valid
    n_img = CD.unit(np.median(isd[valid], 0))
    l = np.log(np.maximum(I, 1.0))
    b = l.mean(-1)
    # illuminant (white patch on the min channel)
    mn = I.min(-1)
    thr = np.percentile(mn[valid], 99.5)
    e = I[valid & (mn >= thr)].mean(0)
    e = e / e.sum()
    le = np.log(e)
    # modified specular-free image
    Ip = I / (3 * e)
    mnp = Ip.min(-1)
    SF = Ip - mnp[..., None] + mnp[valid].mean()
    lsf = np.log(np.maximum(SF, 1e-6))
    proj = lambda x, n: x - (x * n).sum(-1, keepdims=True) * n
    need = {r for p in pairs for r in (p["ra"], p["rb"])}
    V = {}
    for r in need:
        px = np.flatnonzero((L == r).ravel() & setA.ravel())
        if not len(px):
            continue
        lr, nr, br = l.reshape(-1, 3)[px], isd.reshape(-1, 3)[px], b.ravel()[px]
        out = {}
        for mode, n in (("", nr), ("_img", n_img)):
            chi = proj(lr, n)
            out["now" if not mode else "img"] = np.median(chi, 0)
            for q in (10, 25):
                keep = br <= np.percentile(br, 100 - q)
                out[f"top{q}{mode}"] = np.median(chi[keep], 0) if keep.any() else None
            med = np.median(chi, 0)
            le_r = le + (np.median(br) - le.mean())          # illuminant at the region's brightness
            ce = proj(np.broadcast_to(le_r, lr.shape), n)
            dpx = np.linalg.norm(chi - ce, axis=1)
            dmed = np.linalg.norm(med - (ce.mean(0) if mode == "" else ce[0]))
            keep = dpx >= dmed - 0.05
            out[f"illum{mode}"] = np.median(chi[keep], 0) if keep.any() else None
        out["sf_img"] = np.median(proj(lsf.reshape(-1, 3)[px], n_img), 0)
        V[r] = out
    res = []
    for p in pairs:
        d = dict(image=s, id=p["id"], cat=p["cat"])
        A_, B_ = V.get(p["ra"]), V.get(p["rb"])
        for v in CVARS:
            d[v] = float(np.linalg.norm(A_[v] - B_[v])) if (A_ is not None and B_ is not None and A_[v] is not None and B_[v] is not None) else None
        res.append(d)
    return s, dict(illuminant=[float(x) for x in e], pairs=res)


def cmd_chroma(a):
    OUT.mkdir(parents=True, exist_ok=True)
    by, cnt = CD.pairs_by_image()                     # the 322, linked, diffmat, m_adj (train)
    col = json.loads((RF.OUT / "modes_collect.json").read_text())
    feat = {(s, r["id"]): r for s, v in col.items() for r in v["pairs"]}
    st = CM.split_table()
    ann = {}
    for it in labelled_items():
        s = it["image"]
        if st[s]["split"] != "train" or it["kind"] != "d_R":
            continue
        r = feat[(s, it["id"])]
        f = r["feat"]
        if "dchi" not in f:
            continue
        if s not in ann:
            ann[s] = {p["id"]: p for p in json.loads((CM.METRICS / "annotations" / f"{s}.json").read_text())["pairs"]}
        p = ann[s][it["id"]]
        by.setdefault(s, []).append(dict(id=it["id"], A=p["A"], B=p["B"], ra=f["ra"], rb=f["rb"], cat="kit_d"))
    for s in by:
        if st[s]["split"] != "train":
            raise SystemExit(f"{s}: not a train image")
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(region_values, sorted(by.items())))
    (OUT / "chroma.json").write_text(json.dumps(res))
    print({c: sum(1 for v in res.values() for p in v["pairs"] if p["cat"] == c) for c in ("d322", "d_linked", "diffmat", "m_adj", "kit_d")})


# ---------------------------------------------------------------- report (steps 2-3; train only)
def auc_boot(pos_v, pos_i, neg_v, neg_i, n_img, B=2000):
    au = CD.wauc(np.array(pos_v), np.ones(len(pos_v)), np.array(neg_v), np.ones(len(neg_v)))
    idx = np.random.default_rng(0).integers(0, n_img, (B, n_img))
    bs = []
    for r in idx:
        c = np.bincount(r, minlength=n_img).astype(float)
        bs.append(CD.wauc(np.array(pos_v), c[pos_i], np.array(neg_v), c[neg_i]))
    return float(au), CD.ci(bs)


def cmd_report(a):
    st = CM.split_table()
    I = [it for it in labelled_items() if st[it["image"]]["split"] == "train"]
    lab = {(it["image"], it["id"]): it for it in I}
    col = json.loads((RF.OUT / "modes_collect.json").read_text())
    rec = {(s, r["id"]): r for s, v in col.items() for r in v["pairs"]}
    C = json.loads((OUT / "chroma.json").read_text())
    dist = {(s, p["id"], p["cat"]): p for s, v in C.items() for p in v["pairs"]}
    L = ["# Steps 2–3 (train only)", ""]
    J = {}
    # ---- step 2
    D = [it for it in I if it["kind"] == "d_R"]
    imgs = sorted({it["image"] for it in D})
    L += [f"## Step 2: kit d pairs on the {len(imgs)} glossy train images ({len(D)} pairs: failing {sum(it['status'] == 'failing' for it in D)}, "
          f"labels {dict(Counter(it['label'] for it in D))})", ""]

    def cat_frozen(r):
        return "one group" if r["rel_frozen"] == "same" else ("a patch with no group" if r["rel_frozen"] == "none" else f"split: {r['cross_frozen']}")

    def cat_cand(r):
        if r["rel_cand"] == "same":
            return "one group"
        if r["rel_cand"] == "none":
            return "a patch with no group"
        if r["rel_frozen"] == "same" and r["rel_X"] == "different":
            return "split: α rule"
        return f"split: {r['cross_cand']}"
    yes = lambda it, u: it["label"] == "yes" or (u and it["label"] == "unsure")
    for nm, fn in (("frozen", cat_frozen), ("candidate", cat_cand)):
        L += [f"### (a) Separating boundary under {nm} regions", "", "| category | pairs | failing | reflection yes (unsure as yes / as no) | yes rate (as yes / as no) |", "|---|---|---|---|---|"]
        g = defaultdict(list)
        for it in D:
            g[fn(rec[(it["image"], it["id"])])].append(it)
        for c in sorted(g, key=lambda c: -len(g[c])):
            Q = g[c]
            y1, y0 = sum(yes(q, True) for q in Q), sum(yes(q, False) for q in Q)
            L.append(f"| {c} | {len(Q)} | {sum(q['status'] == 'failing' for q in Q)} | {y1} / {y0} | {100 * y1 / len(Q):.0f} % / {100 * y0 / len(Q):.0f} % |")
            J[f"step2a|{nm}|{c}"] = dict(n=len(Q), failing=sum(q['status'] == 'failing' for q in Q), yes_u1=y1, yes_u0=y0)
        L.append("")
    L += ["### (b) Raw chromaticity distance between the pair's two candidate regions (pairs in two regions)", "",
          "| distance | pairs with a value | median, reflection yes | median, no | AUC P(yes > no) [95% CI] (unsure as no) | AUC (unsure as yes) |", "|---|---|---|---|---|---|"]
    pos = {s: i for i, s in enumerate(imgs)}
    for v, nm in (("now", "as now"), ("img", "one ISD per image")):
        Q = [(it, dist[(it["image"], it["id"], "kit_d")][v]) for it in D if (it["image"], it["id"], "kit_d") in dist and dist[(it["image"], it["id"], "kit_d")][v] is not None]
        row = []
        for u in (False, True):
            py = [(d, pos[it["image"]]) for it, d in Q if yes(it, u)]
            pn = [(d, pos[it["image"]]) for it, d in Q if not yes(it, u)]
            au, c_ = auc_boot([d for d, _ in pn], [i for _, i in pn], [d for d, _ in py], [i for _, i in py], len(imgs))
            row.append((au, c_, py, pn))
        au0, c0, py0, pn0 = row[0]
        J[f"step2b|{v}"] = dict(n=len(Q), med_yes=float(np.median([d for d, _ in py0])) if py0 else None, med_no=float(np.median([d for d, _ in pn0])), auc=au0, ci=c0, auc_u1=row[1][0])
        L.append(f"| {nm} | {len(Q)} | {np.median([d for d, _ in py0]) if py0 else float('nan'):.3f} ({len(py0)}) | {np.median([d for d, _ in pn0]):.3f} ({len(pn0)}) | "
                 f"{au0:.3f} [{c0[0]:.3f}, {c0[1]:.3f}] | {row[1][0]:.3f} |")
    # failing-only view
    L += ["", "Failing d pairs only (as now): " + ", ".join(
        f"{lab_}: median {np.median(x):.3f} (n {len(x)})" for lab_, x in (
            ("yes", [dist[(it['image'], it['id'], 'kit_d')]['now'] for it in D if it['status'] == 'failing' and yes(it, False) and (it['image'], it['id'], 'kit_d') in dist]),
            ("no", [dist[(it['image'], it['id'], 'kit_d')]['now'] for it in D if it['status'] == 'failing' and not yes(it, False) and (it['image'], it['id'], 'kit_d') in dist])) if x), ""]
    # ---- step 3
    allimgs = sorted(C)
    ip = {s: i for i, s in enumerate(allimgs)}
    getv = lambda cat, v, f=lambda p: True: [(p[v], ip[p["image"]]) for p in (q for q in (x for s in C.values() for x in s["pairs"]) if q["cat"] == cat) if p[v] is not None and f(p)]
    refl = {(it["image"], it["id"]) for it in D if it["label"] == "yes"}
    L += ["## Step 3: gloss-robust region chromaticity (candidate regions; train)", "",
          "| chromaticity | median of the 322: glossy / non-glossy | AUC same-material vs different-material d | AUC vs adjacent m | reflection-yes d pairs: n, median | AUC reflection-yes vs different-material d | AUC vs adjacent m |",
          "|---|---|---|---|---|---|---|"]
    for v in CVARS:
        d322 = getv("d322", v)
        g322 = [d for (d, i), p in zip(d322, [q for q in (x for s in C.values() for x in s["pairs"]) if q["cat"] == "d322" and q[v] is not None])
                if st[p["image"]].get("glossy_pool")]
        n322 = [d for (d, i), p in zip(d322, [q for q in (x for s in C.values() for x in s["pairs"]) if q["cat"] == "d322" and q[v] is not None])
                if not st[p["image"]].get("glossy_pool")]
        same = d322 + getv("d_linked", v)
        dm, ma = getv("diffmat", v), getv("m_adj", v)
        ry = getv("kit_d", v, lambda p: (p["image"], p["id"]) in refl)
        a1 = auc_boot([d for d, _ in same], [i for _, i in same], [d for d, _ in dm], [i for _, i in dm], len(allimgs))
        a2 = auc_boot([d for d, _ in same], [i for _, i in same], [d for d, _ in ma], [i for _, i in ma], len(allimgs))
        r1 = auc_boot([d for d, _ in ry], [i for _, i in ry], [d for d, _ in dm], [i for _, i in dm], len(allimgs)) if ry else (np.nan, [None, None])
        r2 = auc_boot([d for d, _ in ry], [i for _, i in ry], [d for d, _ in ma], [i for _, i in ma], len(allimgs)) if ry else (np.nan, [None, None])
        J[f"step3|{v}"] = dict(med_g=float(np.median(g322)), med_ng=float(np.median(n322)), auc_diff=a1, auc_m=a2, n_refl=len(ry),
                               med_refl=float(np.median([d for d, _ in ry])) if ry else None, auc_refl_diff=r1, auc_refl_m=r2)
        fa = lambda x: f"{x[0]:.3f} [{x[1][0]:.3f}, {x[1][1]:.3f}]" if x[1][0] is not None else "n/a"
        L.append(f"| {v} | {np.median(g322):.3f} / {np.median(n322):.3f} | {fa(a1)} | {fa(a2)} | {len(ry)}, {np.median([d for d, _ in ry]) if ry else float('nan'):.3f} | {fa(r1)} | {fa(r2)} |")
    L += ["", "Variants: now = per-pixel ISD; _img = one ISD per image; top10 / top25 = brightest 10 / 25 % of a region's pixels dropped; "
          "illum = pixels ≥ 0.05 closer to the illuminant's chromaticity than the region median dropped; sf_img = modified specular-free image, one ISD per image.", ""]
    (OUT / "report.json").write_text(json.dumps(J, indent=1, default=float))
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("step1", "chroma", "report"):
        sp.add_parser(c)
    a = ap.parse_args()
    dict(step1=cmd_step1, chroma=cmd_chroma, report=cmd_report)[a.cmd](a)


if __name__ == "__main__":
    main()
