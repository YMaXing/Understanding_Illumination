#!/usr/bin/env python3
"""Report-only screen (owner, 2026-12-14; not registered; no solves): do ADE20K semantic classes (Mask2Former, OneFormer)
separate material pairs without splitting shadow pairs?  Reads the maps of semseg_maps.py.

    training/run_cpu.sh tools/semseg_screen.py

Pairs and end labels exactly as contour-on-d round 7 (the SAM 2.1 screen whose 27% this is set beside):
  - pairs of type i (shadow) and m (material) from metrics/annotations/<stem>.json at tag annotations-v1.1 (git show);
  - an end's label = the majority class in the square patch of half-width r around its rounded endpoint
    (contour_on_d.patch_label); a pair is "separated" (material) / "split" (shadow) when its two ends' labels differ;
  - SAM 2.1 base-plus's own flag (round 7 rows.json, diff.bplus) is read for the same pairs.
Subsets: all; c-relaxed (round 7's d >= 0.5; SAM's 27% is this subset); material pairs failing under arm c
(c_disc_conf.g_none.r_frozen, eligible and failing at tau* 0.30, eval/stage1_rerank60 rows); lightness-like material
pairs (the pipeline's existing definition: Phase 5 sizing records cls "lightness"); and failing-and-lightness-like.
Boundary tolerance t (reading, flagged): pixels within t px (Chebyshev) of a class boundary are left out of an end's vote;
t = 0 is round 7's rule; an end with no pixel left is "undetermined" and its pair is counted apart.
acharya_mrudula_039 (val, diagnostic): its 25 material pairs failing under configuration 3 at tau* (stage6 rows) and its
shadow pairs. Train 60 otherwise; never a test image or a test annotation.
Picture sheet: 039 and six train images (the three with the most material pairs separated, summed over the two models
at t = 0, then the three with the most shadow pairs split, distinct images), input, each model's class map with class
boundaries and a legend, the pairs marked split (red) or not (green); material ends squares, shadow ends circles.
Writes <Project>/pipeline_study/semseg/screen/: results.json, pairs.json, sheet/index.html and sheet/*.png.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import html
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT = PP.root("project")  # project folder (project_paths.py)
CODEBASE = PP.legacy("codebase")
SEM = PP.root("pipeline_study") / "semseg"
ALL_MODELS = {"m2f": "m2f_swinL_ade", "oneformer": "oneformer_swinL_ade", "vistas": "m2f_swinL_vistas"}
MODELS = {"m2f": "m2f_swinL_ade", "oneformer": "oneformer_swinL_ade"}      # default; --models overrides
OUT = SEM / "screen"                                                       # default; --out-name overrides
PNG = PP.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs" / "phase8i" / "sam" / "png"
R7 = PP.legacy("codebase-contour-d") / "illumination_edge" / "outputs" / "contour_on_d" / "round7" / "rows.json"
C_ROWS = PP.root("pipeline_study") / "eval" / "stage1_rerank60" / "rows.json"
S6_ROWS = PP.root("pipeline_study") / "eval" / "stage6" / "rows.json"
SIZING = CODEBASE / "edge_pipeline" / "outputs" / "sizing" / "records.json"
TAG = "annotations-v1.1"
DEV = "acharya_mrudula_039"
C_ARM = "c_disc_conf.g_none.r_frozen"
TOLS = (0, 2, 4)


def split_table():
    d = json.loads((CODEBASE / "metrics" / "splits" / "split100.json").read_text())["images"]
    return {r["stem"]: r["split"] for r in d} if isinstance(d, list) else {k: v["split"] for k, v in d.items()}


def boundary(lab):
    b = np.zeros(lab.shape, bool)
    d = lab[:, 1:] != lab[:, :-1]
    b[:, 1:] |= d
    b[:, :-1] |= d
    d = lab[1:, :] != lab[:-1, :]
    b[1:, :] |= d
    b[:-1, :] |= d
    return b


def dilate(m, t):
    from scipy.ndimage import maximum_filter
    return maximum_filter(m.astype(np.uint8), size=2 * t + 1, mode="constant", cval=0) > 0


def patch_label(G, x, y, r, excl=None):
    """contour_on_d.patch_label, with optional excluded pixels; None if nothing is left."""
    H, W = G.shape
    sl = (slice(max(y - r, 0), min(y + r, H - 1) + 1), slice(max(x - r, 0), min(x + r, W - 1) + 1))
    v = G[sl].ravel()
    if excl is not None:
        v = v[~excl[sl].ravel()]
    if v.size == 0:
        return None
    u, c = np.unique(v, return_counts=True)
    return int(u[np.argmax(c)])


def share(rows, key):
    det = [q for q in rows if q[key] is not None]
    k = sum(1 for q in det if q[key])
    return dict(n=len(rows), n_determined=len(det), n_undetermined=len(rows) - len(det), separated=k, share=(k / len(det)) if det else None)


def top_pairs(rows, labk, names, k=10):
    c = Counter(tuple(sorted((names[q[labk][0]], names[q[labk][1]]))) for q in rows if q[labk] is not None and q[labk][0] != q[labk][1])
    return [dict(pair=f"{a} / {b}", n=n) for (a, b), n in c.most_common(k)]


def agreement(rows, m1, m2):
    a = [q for q in rows if q[f"{m1}_sep0"] is not None and q[f"{m2}_sep0"] is not None]
    both = sum(1 for q in a if q[f"{m1}_sep0"] and q[f"{m2}_sep0"])
    only1 = sum(1 for q in a if q[f"{m1}_sep0"] and not q[f"{m2}_sep0"])
    only2 = sum(1 for q in a if q[f"{m2}_sep0"] and not q[f"{m1}_sep0"])
    return dict(n=len(a), both=both, **{f"only_{m1}": only1, f"only_{m2}": only2}, neither=len(a) - both - only1 - only2)


def lane_pairs(rows, m, names):
    """Shadow / material pairs whose two ends' classes differ and at least one is a lane-marking class (Vistas)."""
    lane = {k for k, v in names[m].items() if "lane marking" in v.lower()}
    out = {}
    for t in ("i", "m"):
        rr = [q for q in rows if q["type"] == t and q[f"{m}_lab0"] is not None]
        sel = [q for q in rr if q[f"{m}_sep0"] and (q[f"{m}_lab0"][0] in lane or q[f"{m}_lab0"][1] in lane)]
        out[t] = dict(n=len(rr), lane_pairs=len(sel), share=len(sel) / len(rr) if rr else None, top=top_pairs(sel, f"{m}_lab0", names[m], 10))
    return out if lane else None


def main():
    import argparse
    global MODELS, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=sorted(ALL_MODELS))
    ap.add_argument("--out-name", default="screen")
    ap.add_argument("--no-sheet", action="store_true")
    a = ap.parse_args()
    MODELS = {m: ALL_MODELS[m] for m in a.models}
    OUT = SEM / a.out_name
    tab = split_table()
    train = sorted(s for s, v in tab.items() if v == "train")
    stems = train + [DEV]
    if any(tab[s] == "test" for s in stems):
        raise SystemExit("a test stem was selected")
    meta = {m: json.loads((SEM / d / "model.json").read_text()) for m, d in MODELS.items()}
    names = {m: {int(k): v for k, v in meta[m]["id2label"].items()} for m in MODELS}
    r7 = {(q["image"], q["id"]): q for q in json.loads(R7.read_text())}
    crows = json.loads(C_ROWS.read_text())[C_ARM]
    cfail = {(s, q["id"]) for s in train for q in crows[s] if q["kind"] == "m" and q["el0.30"] and q["fail0.30"]}
    s6 = json.loads(S6_ROWS.read_text())["cfg3.batch20k"][DEV]
    devfail = {q["id"] for q in s6 if q["kind"] == "m" and q["el0.30"] and q["fail0.30"]}
    light = {(s["stem"], "t=" + q["t"]) for s in json.loads(SIZING.read_text()) for q in s["recs"] if q["type"] in ("m", "b") and q["cls"] == "lightness"}
    rows, geo = [], {}
    for s in stems:
        G = {m: np.load(SEM / d / f"{s}.npz")["cls"] for m, d in MODELS.items()}
        excl = {m: {t: dilate(boundary(G[m]), t) for t in TOLS if t} for m in MODELS}
        ann = json.loads(subprocess.run(["git", "-C", str(CODEBASE), "show", f"{TAG}:metrics/annotations/{s}.json"], check=True,
                                        capture_output=True, text=True).stdout)
        for p in ann["pairs"]:
            if p["type"] not in ("i", "m"):
                continue
            q7 = r7.get((s, p["id"]))
            if q7 is None:
                raise SystemExit(f"{s} {p['id']}: not in round 7's rows")
            A = (int(round(p["A"]["x"])), int(round(p["A"]["y"])), int(p["A"]["r"]))
            B = (int(round(p["B"]["x"])), int(round(p["B"]["y"])), int(p["B"]["r"]))
            rec = dict(image=s, id=p["id"], type=p["type"], c_relaxed=q7["d"] >= 0.5, sam=bool(q7["diff"]["bplus"]),
                       c_fail=(s, p["id"]) in cfail, lightness=(s, p["id"]) in light, dev_fail=(s == DEV and p["id"] in devfail), A=A, B=B)
            for m in MODELS:
                for t in TOLS:
                    ex = excl[m][t] if t else None
                    la, lb = patch_label(G[m], *A, ex), patch_label(G[m], *B, ex)
                    rec[f"{m}_lab{t}"] = None if la is None or lb is None else (la, lb)
                    rec[f"{m}_sep{t}"] = None if la is None or lb is None else (la != lb)
            rows.append(rec)
    tr = [q for q in rows if q["image"] != DEV]
    sel = dict(i_all=lambda q: q["type"] == "i", i_c_relaxed=lambda q: q["type"] == "i" and q["c_relaxed"],
               m_all=lambda q: q["type"] == "m", m_c_relaxed=lambda q: q["type"] == "m" and q["c_relaxed"],
               m_c_failing=lambda q: q["type"] == "m" and q["c_fail"], m_lightness=lambda q: q["type"] == "m" and q["lightness"],
               m_c_failing_lightness=lambda q: q["type"] == "m" and q["c_fail"] and q["lightness"])
    res = dict(models={m: dict(model=meta[m]["model"], snapshot=meta[m]["snapshot"], weights_sha256=meta[m]["weights_sha256"],
                               transformers=meta[m]["transformers"], torch=meta[m]["torch"], inference_size=meta[m].get("inference_size")) for m in MODELS},
               annotations_tag=TAG, n_train_images=len(train), lightness_definition="Phase 5 sizing records (edge_pipeline/outputs/sizing/records.json) cls == 'lightness'",
               populations={})
    for nm, f in sel.items():
        rr = [q for q in tr if f(q)]
        res["populations"][nm] = dict(n=len(rr), sam21_bplus=dict(separated=sum(q["sam"] for q in rr), share=(sum(q["sam"] for q in rr) / len(rr)) if rr else None),
                                      **{m: dict(**{f"t{t}": share(rr, f"{m}_sep{t}") for t in TOLS}, top_class_pairs_t0=top_pairs(rr, f"{m}_lab0", names[m]))
                                         for m in MODELS})
    import itertools
    res["agreement_t0"] = {f"{m1}_vs_{m2}": {k: agreement([q for q in tr if q["type"] == k], m1, m2) for k in ("i", "m")}
                           for m1, m2 in itertools.combinations(MODELS, 2)}
    res["lane_marking_t0"] = {m: lane_pairs(tr, m, names) for m in MODELS}
    dv = [q for q in rows if q["image"] == DEV]
    dfail, di = [q for q in dv if q["dev_fail"]], [q for q in dv if q["type"] == "i"]
    res["dev_039"] = dict(failing_m=len(dfail), shadow_pairs=len(di), sam21_separated_failing_m=sum(q["sam"] for q in dfail), sam21_shadow_split=sum(q["sam"] for q in di),
                          **{m: dict(separated_failing_m={f"t{t}": share(dfail, f"{m}_sep{t}") for t in TOLS}, failing_m_class_pairs_t0=top_pairs(dfail, f"{m}_lab0", names[m], 25),
                                     shadow_split={f"t{t}": share(di, f"{m}_sep{t}") for t in TOLS}, shadow_split_class_pairs_t0=top_pairs(di, f"{m}_lab0", names[m]))
                             for m in MODELS})
    res["seconds_per_image"] = {}
    for m, d in MODELS.items():
        tm = [json.loads((SEM / d / f"{s}.json").read_text())["seconds"] for s in stems]
        res["seconds_per_image"][m] = dict(median=float(np.median(tm)), mean=float(np.mean(tm)), max=float(np.max(tm)), model_load=meta[m].get("load_seconds"))
    # picture sheet: 039 + three most-separated-m and three most-split-i train images (sum over models, t = 0)
    cnt = lambda k: Counter({s: sum(1 for q in tr if q["image"] == s and q["type"] == k for m in MODELS if q[f"{m}_sep0"]) for s in train})
    pick_m = [s for s, _ in sorted(cnt("m").items(), key=lambda kv: (-kv[1], kv[0]))[:3]]
    pick_i = [s for s, _ in sorted(cnt("i").items(), key=lambda kv: (-kv[1], kv[0])) if s not in pick_m][:3]
    res["sheet_images"] = dict(dev=DEV, most_m_separated=pick_m, most_i_split=pick_i)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pairs.json").write_text(json.dumps(rows))
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    if not a.no_sheet:
        sheet(rows, [DEV] + pick_m + pick_i, {DEV: "val diagnostic", **{s: "most material pairs separated" for s in pick_m}, **{s: "most shadow pairs split" for s in pick_i}}, names)
    print(json.dumps(res, indent=1, default=float))


def palette(n=150, seed=7):
    rng = np.random.default_rng(seed)
    return (rng.uniform(0.15, 0.95, (n, 3)) * 255).astype(np.uint8)


def sheet(rows, stems, why, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    d = OUT / "sheet"
    d.mkdir(parents=True, exist_ok=True)
    pal = palette()
    parts = ["<!DOCTYPE html><html><head><meta charset='utf-8'><title>Semantic segmentation screen: picture sheet</title>",
             "<style>body{font-family:sans-serif;margin:16px}h2{margin-top:28px}.row{display:flex;gap:8px;flex-wrap:wrap}.row figure{margin:0}"
             "img{width:520px;border:1px solid #ccc}.leg span{display:inline-block;margin:2px 8px 2px 0;font-size:12px}"
             ".sw{display:inline-block;width:12px;height:12px;margin-right:4px;vertical-align:middle;border:1px solid #666}</style></head><body>",
             "<h1>Semantic segmentation as material-edge evidence: picture sheet</h1>",
             "<p>Report-only screen, not registered, no solves. Pairs from annotations-v1.1; red = the pair's two ends get different classes "
             "(material: separated; shadow: split), green = same class; squares = material-pair ends, circles = shadow-pair ends. "
             "Class boundaries in black. Train images except acharya_mrudula_039 (val, diagnostic).</p>"]
    for s in stems:
        img = np.asarray(Image.open(PNG / f"{s}.png").convert("RGB"))
        pr = [q for q in rows if q["image"] == s]
        parts.append(f"<h2>{html.escape(s)} <small>({html.escape(why[s])})</small></h2><div class='row'>")
        f0 = d / f"{s}__input.png"
        Image.fromarray(img).save(f0)
        parts.append(f"<figure><img src='{f0.name}'><figcaption>input (tone-mapped sRGB, as SAM 2.1)</figcaption></figure>")
        legs = []
        for m, dname in MODELS.items():
            G = np.load(SEM / dname / f"{s}.npz")["cls"]
            col = pal[G].copy()
            col[boundary(G)] = 0
            fig, ax = plt.subplots(figsize=(G.shape[1] / 150, G.shape[0] / 150), dpi=150)
            ax.imshow(col)
            for q in pr:
                sep = q[f"{m}_sep0"]
                c = "#e41a1c" if sep else "#4daf4a"
                (ax_, ay_, _), (bx_, by_, _) = q["A"], q["B"]
                ax.plot([ax_, bx_], [ay_, by_], color=c, lw=1.2)
                ax.scatter([ax_, bx_], [ay_, by_], s=14, c=c, marker="s" if q["type"] == "m" else "o", edgecolors="k", linewidths=0.4, zorder=3)
            ax.set_axis_off()
            fig.subplots_adjust(0, 0, 1, 1)
            fm = d / f"{s}__{m}.png"
            fig.savefig(fm, dpi=150)
            plt.close(fig)
            ns = sum(1 for q in pr if q["type"] == "m" and q[f"{m}_sep0"])
            ni = sum(1 for q in pr if q["type"] == "i" and q[f"{m}_sep0"])
            parts.append(f"<figure><img src='{fm.name}'><figcaption>{m}: material separated {ns}/{sum(q['type'] == 'm' for q in pr)}, "
                         f"shadow split {ni}/{sum(q['type'] == 'i' for q in pr)}</figcaption></figure>")
            u, c = np.unique(G, return_counts=True)
            items = "".join(f"<span><span class='sw' style='background:rgb{tuple(int(v) for v in pal[k])}'></span>{html.escape(names[m][int(k)])} "
                            f"({100 * n / G.size:.1f}%)</span>" for k, n in sorted(zip(u, c), key=lambda t: -t[1]))
            legs.append(f"<div class='leg'><b>{m} legend:</b> {items}</div>")
        parts.append("</div>" + "".join(legs))
    parts.append("</body></html>")
    (d / "index.html").write_text("\n".join(parts))


if __name__ == "__main__":
    main()
