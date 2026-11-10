#!/usr/bin/env python3
"""The single held-out challenger: (b) + (c) at sigma* = 4 with |s| weights. Sweep (c)'s importance threshold as a curve
on synthetic data and real v2, choose the operating point on synthetic data only, freeze it.

    illumination_edge/run.sh major_sweep.py synthetic [--workers 10]      # curves + the chosen theta (synthetic only)
    PAIRS_SNAPSHOT=v2 illumination_edge/run.sh major_sweep.py real        # the same thetas on real v2, chosen point marked
    illumination_edge/run.sh major_sweep.py freeze                         # frozen/challenger/MANIFEST.json (once)
    illumination_edge/run.sh major_sweep.py run IMAGES --isd-dir D --step-dir S --material-dir M --out O

Uses major_edges.py unchanged (its classification, caches and frozen (b) parameters for sigma* = 4).
Families, each swept over theta (importance = sum of s(4)^2 over an output contour; theta = 0 is no filter):
  bc    step - material + (b) [frozen params_b_s4] + (c) theta   -> the challenger
  base  step - material + (c) theta                              -> does (c) cut the baseline's own fragments?
Weights: primary |s(4)|, secondary s(4)^2 (synthetic: exact GT s; real: importance.pair_s).
Synthetic false alarms: illumination pixels on contours >= 4 sigma* = 16 px (and on all contours), > t from the shadow
  (far_ok) and > 2 px from a FIXED reference, the step - material detections on the shadow-free source image.
  Also reported against each variant's OWN detections on the source image (injection-induced FA only; the
  major_edges.py definition). [flag] The two bound the truth: source-image edges that (b) protects are FA under the
  fixed reference and not FA under the own reference, and on synthetic data we cannot tell which are real shadows.
Operating point (synthetic only): the largest theta whose |s|-weighted synthetic recall (v2 + glossy) is >= 0.99 x
  that at theta = 0 (the rule accepted for (c)).
Real v2: weighted i+b recall, weighted any-m and (a) boundary confusion (|s| and s^2), any-m confusion of contours
  >= 16 px (unweighted), patch FA (contours >= 16 px and all), recall on the 80%-|s| subset (per image, the i/b pairs
  carrying 80% of the image's total |s|), image-bootstrap CIs and paired differences vs step - material at the chosen
  theta, with and without taiwei_cui_084.
Outputs: outputs/major/sweep/ (synthetic.json, real.json, report.md, curves_synthetic.png, curves_real.png).
"""

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import common as C
import importance as IM
import major_edges as MJ

SIGMA = 4.0
OUT = MJ.OUT / "sweep"
FROZEN = C.ROOT / "frozen" / "challenger"
THETAS = [0.0] + [float(x) for x in np.geomspace(1e-3, 30, 28)]
FAMILIES = ("bc", "base")
KEEP = 0.99
LMIN = int(4 * SIGMA)


def fam_params(fam, theta):
    P = {} if fam == "base" else {k: v for k, v in MJ.variant_params("b", SIGMA).items() if k not in ("c", "theta")}
    if theta > 0:
        P.update(c=1, theta=float(theta))
    return P


# ---------------------------------------------------------------- synthetic
_T = {}


def _init():
    cv2.setNumThreads(1)
    MJ._tinit()
    _T["d"] = MJ._T["d"]
    _T["ref"] = {k: MJ.classify(d, {}) for k, d in _T["d"].items() if k[0] == "orig" or k[1].endswith("__orig")}


def syn_point(job):
    fam, theta = job
    P = fam_params(fam, theta)
    acc = {}
    add = lambda k, v: acc.__setitem__(k, acc.get(k, 0.0) + float(v))
    own = {k: MJ.classify(d, P, SIGMA) for k, d in _T["d"].items() if k[0] == "orig" or k[1].endswith("__orig")}
    for (s, name), d in _T["d"].items():
        if s == "orig" or name.endswith("__orig"):
            continue
        ill = MJ.classify(d, P, SIGMA)
        dist = C.dist_to(ill)
        g = d[f"gt_s{SIGMA:g}"].astype(np.float64)
        r, c = d["gt_r"].astype(int), d["gt_c"].astype(int)
        if s in ("v2", "glossy"):
            hit = dist[r, c] <= float(d["gt_t"])
            for wk, w in (("w1", np.abs(g)), ("w2", g ** 2)):
                add(f"{s}|{wk}", w.sum()); add(f"{s}|{wk}hit", (w * hit).sum())
            add(f"{s}|n", len(hit)); add(f"{s}|hit", hit.sum())
            key = ("orig", name.split("__")[0]) if s == "v2" else ("glossy", name + "__orig")
            new = d["far_ok"] & (C.dist_to(_T["ref"][key]) > 2)
            new_own = d["far_ok"] & (C.dist_to(own[key]) > 2)
            il_long = MJ.long_only(ill, LMIN)
            add(f"{s}|fa_long", (il_long & new).sum()); add(f"{s}|fa_all", (ill & new).sum())
            add(f"{s}|fa_long_own", (il_long & new_own).sum()); add(f"{s}|fa_all_own", (ill & new_own).sum())
        else:
            hit = dist[r, c] <= d["gt_tp"]
            sel = d["gt_kind"] == 2                              # albedo-only (lightness-only set: all)
            if sel.any():
                for wk, w in (("w1", np.abs(g)), ("w2", g ** 2)):
                    add(f"conf|{wk}", w[sel].sum()); add(f"conf|{wk}hit", (w[sel] * hit[sel]).sum())
                    add(f"{s}|{wk}", w[sel].sum()); add(f"{s}|{wk}hit", (w[sel] * hit[sel]).sum())
    q = lambda a, b: acc.get(a, 0.0) / max(acc.get(b, 0.0), 1e-12)
    n = acc.get("v2|n", 0) + acc.get("glossy|n", 0)
    res = dict(fam=fam, theta=theta,
               wrecall1=(acc["v2|w1hit"] + acc["glossy|w1hit"]) / (acc["v2|w1"] + acc["glossy|w1"]),
               wrecall2=(acc["v2|w2hit"] + acc["glossy|w2hit"]) / (acc["v2|w2"] + acc["glossy|w2"]),
               recall=(acc["v2|hit"] + acc["glossy|hit"]) / n,
               wconf1=q("conf|w1hit", "conf|w1"), wconf2=q("conf|w2hit", "conf|w2"),
               lightness_w1=q("lightness|w1hit", "lightness|w1"), coincident_albedo_w1=q("coincident|w1hit", "coincident|w1"),
               partial_albedo_w1=q("partial|w1hit", "partial|w1"),
               fa_long=1000 * (acc["v2|fa_long"] + acc["glossy|fa_long"]) / n, fa_all=1000 * (acc["v2|fa_all"] + acc["glossy|fa_all"]) / n,
               fa_long_own=1000 * (acc["v2|fa_long_own"] + acc["glossy|fa_long_own"]) / n,
               fa_all_own=1000 * (acc["v2|fa_all_own"] + acc["glossy|fa_all_own"]) / n)
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in res.items()}


def snap(theta):
    """The THETAS grid value a (rounded) stored theta refers to."""
    return min(THETAS, key=lambda x: abs(x - theta))


def choose(rows, fam):
    R = sorted([r for r in rows if r["fam"] == fam], key=lambda r: r["theta"])
    ref = R[0]["wrecall1"]
    ok = [r for r in R if r["wrecall1"] >= KEEP * ref]
    return ok[-1]


def cmd_synthetic(args):
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(args.workers, initializer=_init) as ex:
        rows = list(ex.map(syn_point, [(f, t) for f in FAMILIES for t in THETAS]))
    chosen = {f: choose(rows, f) for f in FAMILIES}
    (OUT / "synthetic.json").write_text(json.dumps(dict(rows=rows, chosen=chosen, rule=f"largest theta with |s|-weighted recall >= {KEEP} x theta=0"), indent=1))
    for f in FAMILIES:
        print(f, "chosen", chosen[f])


# ---------------------------------------------------------------- real
def _real_one(stem):
    cv2.setNumThreads(1)
    import m_confusion as MC
    import pairs_score as PS
    import split_metrics as SM
    d = MJ.load_cache("orig", stem)
    img = C.load_rgb(C.IMAGE_DIR / f"{stem}.tif")
    noise = C.estimate_noise_robust(img)
    Ls = IM.smooth(IM.lum(img), SIGMA)
    img_s = cv2.GaussianBlur(img.astype(np.float32), (0, 0), SIGMA)
    P_all = [q for q in PS.read_pairs(PS.snapshot()[1]["csv"]) if q["image"] == stem]
    _, patch, mb = SM.image_setup(stem)
    mbt = {q["t"]: (u, sb) for q, u, sb in mb}
    s_of = {q["t"]: IM.pair_s(Ls, q, SIGMA, img_s, noise)[0] for q in P_all}
    rows = [dict(kind="pair_s", stem=stem, t=q["t"], type=q["type"], s=s_of[q["t"]]) for q in P_all]
    for fam in FAMILIES:
        for th in THETAS:
            ill = MJ.classify(d, fam_params(fam, th), SIGMA)
            il_long = MJ.long_only(ill, LMIN)
            hits = []
            for q in P_all:
                bnd = None
                if q["type"] == "m" and q["t"] in mbt:
                    u, sb = mbt[q["t"]]
                    pts = MC.seg_hits(q, ill)
                    bnd = bool(len(pts) and (np.abs((pts[:, 0] - int(q["a_row"])) * u[0] + (pts[:, 1] - int(q["a_col"])) * u[1] - sb) <= 2).any())
                hits.append((q["t"], bool(PS.near_segment(q, ill)), bool(PS.near_segment(q, il_long)), bnd))
            rows.append(dict(kind="pt", stem=stem, fam=fam, theta=th, hits=hits, patch_long=int((il_long & patch).sum()),
                             patch_all=int((ill & patch).sum()), patch_n=int(patch.sum())))
    return rows


def subset80(S, stems):
    """Per image, the i/b (and separately m) pairs carrying 80% of the image's total |s|."""
    keep = set()
    for st in stems:
        for types in (("i", "b"), ("m",)):
            R = sorted([r for r in S.values() if r["stem"] == st and r["type"] in types], key=lambda r: -abs(r["s"]))
            tot = sum(abs(r["s"]) for r in R)
            acc = 0.0
            for r in R:
                if acc >= 0.8 * tot:
                    break
                keep.add(r["t"])
                acc += abs(r["s"])
    return keep


def real_metrics(pts, S, stems, sub):
    """Per image sums for one (fam, theta): dict of name -> (num per image, den per image)."""
    out = {}
    def put(k, st, a, b):
        x = out.setdefault(k, np.zeros((len(stems), 2)))
        x[stems.index(st)] += (a, b)
    for p in pts:
        st = p["stem"]
        put("patch_long", st, p["patch_long"], p["patch_n"]); put("patch_all", st, p["patch_all"], p["patch_n"])
        for t, hit, hit_long, bnd in p["hits"]:
            r = S[t]
            w1, w2 = abs(r["s"]), r["s"] ** 2
            if r["type"] in ("i", "b"):
                put("wrecall1", st, w1 * hit, w1); put("wrecall2", st, w2 * hit, w2); put("recall", st, hit, 1)
                if t in sub:
                    put("recall80", st, hit, 1)
            else:
                put("wconf1", st, w1 * hit, w1); put("wconf2", st, w2 * hit, w2); put("mconf", st, hit, 1)
                put("mconf_long", st, hit_long, 1)
                if bnd is not None:
                    put("wbnd1", st, w1 * bnd, w1)
                if t in sub:
                    put("mconf80", st, hit, 1)
    return out


def ratio(a, idx=None):
    if idx is None:
        return a[:, 0].sum() / max(a[:, 1].sum(), 1e-12)
    return a[idx, 0].sum(1) / np.maximum(a[idx, 1].sum(1), 1e-12)


def cmd_real(args):
    import pairs_score as PS
    if PS.snapshot()[0] != "v2":
        raise SystemExit("run with PAIRS_SNAPSHOT=v2")
    syn = json.loads((OUT / "synthetic.json").read_text())
    stems = [p.stem for p in C.list_images()]
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        rows = [r for res in ex.map(_real_one, stems) for r in res]
    S = {r["t"]: r for r in rows if r["kind"] == "pair_s"}
    sub = subset80(S, stems)
    KEYS = ("wrecall1", "wrecall2", "recall", "recall80", "wconf1", "wconf2", "wbnd1", "mconf", "mconf_long", "mconf80",
            "patch_long", "patch_all")
    curves, M = {}, {}
    for fam in FAMILIES:
        for th in THETAS:
            pts = [r for r in rows if r["kind"] == "pt" and r["fam"] == fam and r["theta"] == th]
            M[(fam, th)] = real_metrics(pts, S, stems, sub)
            curves.setdefault(fam, []).append(dict(theta=th, **{k: round(float(ratio(M[(fam, th)][k])), 5) for k in KEYS}))
    (OUT / "real.json").write_text(json.dumps(dict(curves=curves, subset80=len(sub)), indent=1))
    L = report(syn, curves, M, stems, sub)
    plots(syn, curves)
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def report(syn, curves, M, stems, sub):
    ch = syn["chosen"]
    L = ["# (c) importance-threshold sweep and the held-out challenger (sigma* = 4, |s| weights)", "",
         f"Operating point chosen on synthetic data only: {syn['rule']}. Importance = sum of s(4)^2 over an output "
         "contour. Synthetic FA per 1k centreline px, contours >= 16 px (all contours in brackets), new w.r.t. the fixed "
         "step - material reference on the source image | w.r.t. the variant's own source-image detections. Real: v2 pairs (sky rule), 10 images; any-m and patch FA also restricted to "
         "contours >= 16 px.", ""]
    for fam, title in (("bc", "challenger family: step - material + (b) + (c)"), ("base", "baseline + (c) only: step - material + (c)")):
        L += [f"## {title}", "", "| theta | synthetic: weighted recall |s| (s^2) | weighted confusion |s| (s^2) | FA / 1k long (all) | "
              "FA own long (all) | real: weighted recall |s| (s^2) | weighted any-m confusion |s| (s^2) | weighted boundary conf |s| | any-m conf, long contours | patch FA long (all) | recall 80%-|s| subset |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        SR = sorted([r for r in syn["rows"] if r["fam"] == fam], key=lambda r: r["theta"])
        for sr, rr in zip(SR, curves[fam]):
            mark = " **(chosen)**" if abs(sr["theta"] - ch[fam]["theta"]) < 1e-12 else ""
            L.append(f"| {sr['theta']:.3g}{mark} | {sr['wrecall1']:.3f} ({sr['wrecall2']:.3f}) | {sr['wconf1']:.3f} ({sr['wconf2']:.3f}) | "
                     f"{sr['fa_long']:.1f} ({sr['fa_all']:.1f}) | {sr['fa_long_own']:.1f} ({sr['fa_all_own']:.1f}) | {rr['wrecall1']:.3f} ({rr['wrecall2']:.3f}) | {rr['wconf1']:.3f} ({rr['wconf2']:.3f}) | "
                     f"{rr['wbnd1']:.3f} | {rr['mconf_long']:.3f} | {rr['patch_long']:.4f} ({rr['patch_all']:.4f}) | {rr['recall80']:.3f} |")
        L.append("")
    # chosen points with CIs and paired differences vs step - material
    rng = np.random.default_rng(0)
    L += ["## At the chosen points: paired image-bootstrap differences vs step - material (2000, seed 0)", "",
          f"80%-|s| subsets: {len(sub)} pairs (i/b and m chosen separately per image).", "",
          "| method | theta | images | weighted recall |s| [CI] | diff [CI] | weighted any-m conf |s| [CI] | diff [CI] | s^2: recall diff; conf diff | any-m conf long diff [CI] | patch FA long diff | recall 80% subset diff |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    base0 = M[("base", 0.0)]
    for fam, nm in (("bc", "challenger (b)+(c)"), ("base", "step - material + (c)")):
        th = snap(ch[fam]["theta"])
        A = M[(fam, th)]
        for sc, keep in (("all", stems), ("w/o 084", [s for s in stems if s != "taiwei_cui_084"])):
            ki = np.array([stems.index(s) for s in keep])
            idx = ki[rng.integers(0, len(ki), (2000, len(ki)))]
            cell = {}
            for k in ("wrecall1", "wconf1", "wrecall2", "wconf2", "mconf_long", "patch_long", "recall80"):
                v = ratio(A[k][ki]); dv = v - ratio(base0[k][ki])
                bs = ratio(A[k], idx); bd = bs - ratio(base0[k], idx)
                cell[k] = (v, [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])], dv,
                           [round(float(x), 4) for x in np.percentile(bd, [2.5, 97.5])])
            f = lambda k, p=3: f"{cell[k][2]:+.{p}f} {cell[k][3]}"
            L.append(f"| {nm} | {th:.3g} | {sc} | {cell['wrecall1'][0]:.3f} {cell['wrecall1'][1]} | {f('wrecall1')} | "
                     f"{cell['wconf1'][0]:.3f} {cell['wconf1'][1]} | {f('wconf1')} | {cell['wrecall2'][2]:+.3f}; {cell['wconf2'][2]:+.3f} | "
                     f"{f('mconf_long')} | {cell['patch_long'][2]:+.4f} | {cell['recall80'][2]:+.3f} |")
    return L


def plots(syn, curves):
    COL = {"bc": (60, 170, 60), "base": (40, 120, 220)}
    def panel(title, xs_by, ylab, xlab, marks):
        W_, H_, pad = 520, 380, 55
        img = np.full((H_, W_, 3), 255, np.uint8)
        allx = [x for v in xs_by.values() for x, _ in v]; ally = [y for v in xs_by.values() for _, y in v]
        x0, x1 = min(allx), max(allx); y0, y1 = min(ally), max(ally)
        x1 += (x1 - x0) * 0.05 + 1e-9; y1 += (y1 - y0) * 0.05 + 1e-9; y0 -= (y1 - y0) * 0.05
        X = lambda x: int(pad + (x - x0) / (x1 - x0) * (W_ - pad - 15)); Y = lambda y: int(25 + (y1 - y) / (y1 - y0) * (H_ - 25 - pad))
        cv2.rectangle(img, (pad, 25), (W_ - 15, H_ - pad), (0, 0, 0), 1)
        for k in range(5):
            xv, yv = x0 + k * (x1 - x0) / 4, y0 + k * (y1 - y0) / 4
            cv2.putText(img, f"{xv:.3g}", (X(xv) - 12, H_ - pad + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(img, f"{yv:.3f}", (2, Y(yv) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img, title, (pad, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img, f"x: {xlab}   y: {ylab}", (pad, H_ - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
        for fam, pts in xs_by.items():
            col = COL[fam][::-1]
            for a, b in zip(pts[:-1], pts[1:]):
                cv2.line(img, (X(a[0]), Y(a[1])), (X(b[0]), Y(b[1])), col, 2, cv2.LINE_AA)
            for x, y in pts:
                cv2.circle(img, (X(x), Y(y)), 2, col, -1)
            mx, my = marks[fam]
            cv2.circle(img, (X(mx), Y(my)), 7, col, 2)
            cv2.circle(img, (X(pts[0][0]), Y(pts[0][1])), 4, (0, 0, 0), 1)
        return img
    SR = {f: sorted([r for r in syn["rows"] if r["fam"] == f], key=lambda r: r["theta"]) for f in FAMILIES}
    ch = syn["chosen"]
    idx = {f: [r["theta"] for r in SR[f]].index(ch[f]["theta"]) for f in FAMILIES}   # same rounding as SR
    s1 = panel("synthetic: weighted recall |s| vs weighted confusion |s|", {f: [(r["wconf1"], r["wrecall1"]) for r in SR[f]] for f in FAMILIES},
               "w recall", "w confusion", {f: (ch[f]["wconf1"], ch[f]["wrecall1"]) for f in FAMILIES})
    s2 = panel("synthetic: weighted recall |s| vs FA/1k (contours >= 16 px)", {f: [(r["fa_long"], r["wrecall1"]) for r in SR[f]] for f in FAMILIES},
               "w recall", "FA long", {f: (ch[f]["fa_long"], ch[f]["wrecall1"]) for f in FAMILIES})
    r1 = panel("real v2: weighted recall |s| vs weighted any-m confusion |s|", {f: [(r["wconf1"], r["wrecall1"]) for r in curves[f]] for f in FAMILIES},
               "w recall", "w m-conf", {f: (curves[f][idx[f]]["wconf1"], curves[f][idx[f]]["wrecall1"]) for f in FAMILIES})
    r2 = panel("real v2: weighted recall |s| vs any-m conf, contours >= 16 px", {f: [(r["mconf_long"], r["wrecall1"]) for r in curves[f]] for f in FAMILIES},
               "w recall", "m-conf long", {f: (curves[f][idx[f]]["mconf_long"], curves[f][idx[f]]["wrecall1"]) for f in FAMILIES})
    leg = np.full((40, 1040, 3), 255, np.uint8)
    cv2.putText(leg, "green: step-material + (b) + (c)   blue: step-material + (c)   big ring: chosen theta (synthetic rule)   black ring: theta = 0",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(OUT / "curves_synthetic.png"), np.vstack([np.hstack([s1, s2]), leg]))
    cv2.imwrite(str(OUT / "curves_real.png"), np.vstack([np.hstack([r1, r2]), leg]))


# ---------------------------------------------------------------- freeze / run
CODE = ["illumination_edge/major_sweep.py", "illumination_edge/major_edges.py", "illumination_edge/importance.py",
        "illumination_edge/common.py", "illumination_edge/illum_edges.py", "log_chromaticity/material_edges.py"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cmd_freeze(args):
    man = FROZEN / "MANIFEST.json"
    if man.exists():
        raise SystemExit(f"{man} exists. Never edit it.")
    syn = json.loads((OUT / "synthetic.json").read_text())
    P = fam_params("bc", snap(syn["chosen"]["bc"]["theta"]))
    FROZEN.mkdir(parents=True, exist_ok=True)
    (FROZEN / "params.json").write_text(json.dumps(P, indent=1))
    M = dict(frozen_at=dt.datetime.now().isoformat(timespec="seconds"), name="challenger_bc_s4", sigma=SIGMA, weights="|s|",
             params="params.json", params_sha256=sha(FROZEN / "params.json"), synthetic_point=syn["chosen"]["bc"],
             rule=syn["rule"], code={rel: sha(C.CODEBASE / rel) for rel in CODE})
    man.write_text(json.dumps(M, indent=1) + "\n")
    os.chmod(man, 0o444)
    print(f"froze challenger {P} -> {man}")


def check_frozen(allow=False):
    M = json.loads((FROZEN / "MANIFEST.json").read_text())
    bad = [rel for rel, h in M["code"].items() if sha(C.CODEBASE / rel) != h]
    if sha(FROZEN / M["params"]) != M["params_sha256"]:
        bad.append("frozen/challenger/params.json")
    if bad and not allow:
        raise SystemExit("frozen challenger changed: " + ", ".join(bad))
    return M, bad


def _run_one(job):
    cv2.setNumThreads(1)
    img_path, isd_path, step_npz, mat_npz, out, P = job
    img = C.load_rgb(img_path)
    isd = cv2.imread(str(isd_path), cv2.IMREAD_UNCHANGED)
    step, _ = MJ.step_load(step_npz)
    z = np.load(mat_npz)
    mat = (z["edges"] if "edges" in z.files else z["material"]).astype(bool)
    d = MJ.build_cache(img, isd, step, mat)
    d.update(H=step.shape[0], W=step.shape[1], step=step, mat=mat)
    ill = MJ.classify(d, P, SIGMA)
    Path(out).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(out) / f"{Path(img_path).stem}.npz", illum=ill, ambiguous=np.zeros_like(ill), material=MJ.material_a(d, P))


def run(paths, isd_dir, out, workers, step_dir, mat_dir, allow=False):
    M, bad = check_frozen(allow)
    P = json.loads((FROZEN / M["params"]).read_text())
    jobs = [(str(p), str(Path(isd_dir) / f"{p.stem}_isd.tiff"), str(Path(step_dir) / f"{p.stem}.npz"),
             str(Path(mat_dir) / f"{p.stem}.npz"), str(Path(out) / M["name"]), P) for p in paths]
    with ProcessPoolExecutor(workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        list(ex.map(_run_one, jobs))
    return M["name"], bad


def cmd_run(args):
    src = Path(args.input)
    paths = [src] if src.is_file() else C.list_images(src)
    print(run(paths, args.isd_dir, args.out, args.workers, args.step_dir, args.material_dir, args.allow_modified))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("synthetic", "real"):
        s = sub.add_parser(nm)
        s.add_argument("--workers", type=int, default=10)
    sub.add_parser("freeze")
    r = sub.add_parser("run")
    r.add_argument("input")
    r.add_argument("--isd-dir", required=True)
    r.add_argument("--step-dir", required=True)
    r.add_argument("--material-dir", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--allow-modified", action="store_true")
    args = ap.parse_args()
    dict(synthetic=cmd_synthetic, real=cmd_real, freeze=cmd_freeze, run=cmd_run)[args.cmd](args)


if __name__ == "__main__":
    main()
