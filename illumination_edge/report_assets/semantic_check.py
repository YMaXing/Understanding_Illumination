"""Semantic class boundaries as material edges, step 3: annotation check before any solve (owner 2026-12-15; information
only; val only; read-only; any numpy + scipy + cv2 env):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

Uses the annotations (review CSVs <stem>_pairs.csv: type, eligibility at tau 0.30, patch centres), the label maps
(semantic_common), and, for the "missed" subset and the crop-sheet flag only, configuration 3's stored bundle inputs
(the pair relaxation and w_illum_term: detector outputs, fixed before any solve). No solve output is read.
Per variant (cls, piece_d0.1, piece_d0.2) and score threshold t in {0.3, 0.5}:
a. shadow precision: share of eligible shadow (i) pairs whose two patch centres get different labels;
b. recall: share of eligible material (m) pairs whose patch centres get different labels; lightness-like m pairs
   (Study 1 class, folded angle to the ISD <= 15 deg, labels.angle_classes as read from OUT/sizing/work/link.json);
   and lightness-like m pairs the material detector misses = configuration 3's stored relaxation at the pair
   (review CSV cfg3_relaxation, max of 1 - w over the pair band) >= 0.5, i.e. the illumination edge is relaxed there.
   Also listed (information): eligible distant same-material (d_R) pairs separated.
c. crop sheet of class boundaries over the input (OUT/semantic/check/sheet_<variant>_t<t>.png): boundaries green,
   detected illumination edges (stored w_illum_term <= 0.5) blue, and in red every boundary run along a detected
   illumination edge for more than 20 px (8-connected components of boundary pixels within 2 px of an illumination-edge
   pixel, > 20 px); per image counts in check.json.
Go rule (owner, fixed before the check): shadow precision <= 5 % of eligible shadow pairs AND >= 20 % of the
lightness-like m pairs the material detector misses separated. Image bootstrap 95 % intervals (2,000, default_rng(0)).
Piece variants: the pair check uses the amendment's pairwise rule (semantic_common.piece_separated); the boundaries and
crop-sheet runs use the partition (semantic_common.label_map). First pass (outputs kept as check/firstpass_*) read the
partition with joins between touching instances only: see semantic_common.
adke_neel_083 named check (piece variants, and cls beside): per tile region (B2 sets: light 56, 71; dark 19, 33, 49, 72,
90, 92, 119, 126, 129, 138, 152; configuration 3 group ids), the majority label and its share; light separated from dark
= no majority label shared between the two sets; same-tone split = distinct majority labels within a set (partition);
and, by the pairwise rule between the regions' majority instances, light-dark and same-tone region pairs separated.
Writes OUT/semantic/check/check.json, check.md, pairs.csv, sheets.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402
import semantic_common as SC  # noqa: E402

RELAX_MISSED = 0.5
W_ILLUM_EDGE = 0.5
ALONG_PX = 2.0
RUN_MIN = 20
LIGHT_083 = [56, 71]
DARK_083 = [19, 33, 49, 72, 90, 92, 119, 126, 129, 138, 152]
OD = SC.SEM / "check"


def boot(num, den, n=2000):
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(num), (n, len(num)))
    v = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def runs_along(bd, illum):
    import cv2
    from scipy import ndimage as ndi
    if not illum.any() or not bd.any():
        return np.zeros_like(bd), []
    near = ndi.distance_transform_edt(~illum) <= ALONG_PX
    al = (bd & near).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(al, connectivity=8)
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > RUN_MIN]
    flag = np.isin(cc, keep)
    return flag, [dict(px=int(st[i, cv2.CC_STAT_AREA]), x=int(st[i, 0]), y=int(st[i, 1]), w=int(st[i, 2]), h=int(st[i, 3])) for i in keep]


def tile(rgb, lab, illum, flag, title, width=480):
    import cv2
    from scipy import ndimage as ndi
    o = MT.tone(rgb)
    o[ndi.binary_dilation(illum)] = (255, 120, 0)
    o[ndi.binary_dilation(SC.boundary(lab))] = (0, 230, 0)
    o[ndi.binary_dilation(flag, iterations=2)] = (0, 0, 255)
    s = width / o.shape[1]
    o = cv2.resize(o, (width, int(o.shape[0] * s)), interpolation=cv2.INTER_AREA)
    t = np.full((o.shape[0] + 22, width, 3), 255, np.uint8)
    t[22:] = o
    cv2.putText(t, title, (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    return t


def sheet(tiles, cols=4):
    H = max(t.shape[0] for t in tiles)
    W = tiles[0].shape[1]
    rows = (len(tiles) + cols - 1) // cols
    out = np.full((rows * H, cols * W, 3), 255, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        out[r * H:r * H + t.shape[0], c * W:(c + 1) * W] = t
    return out


def main():
    import cv2
    OD.mkdir(parents=True, exist_ok=True)
    S = SC.stems()
    link = json.loads((MT.OUT / "sizing" / "work" / "link.json").read_text())
    cells = [(v, t) for v in SC.VARIANTS for t in SC.THRS]
    cnt = {c: {s: {} for s in S} for c in cells}
    runs = {c: {} for c in cells}
    tiles = {c: [] for c in cells}
    rows, infos, c083 = [], {c: {} for c in cells}, {}
    for stem in S:
        cache = SC.load(stem)
        lin = MT.load_linear(stem)
        b = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
        illum = b["w_illum_term"] <= W_ILLUM_EDGE
        groups = b["group_ids"].astype(np.int64)
        P = [p for p in MT.pairs(stem) if p["eligible_tau0.30"] == "yes" and p["type_code"] in ("i", "m", "d_R")]
        labs, extras = {}, {}
        for v, t in cells:
            ex = {} if v != "cls" else None
            lab, info = SC.label_map(stem, t, v, lin=lin, cache=cache, extra=ex)
            extras[(v, t)] = ex
            assert lab.shape == groups.shape, (stem, lab.shape, groups.shape)
            labs[(v, t)] = lab
            infos[(v, t)][stem] = info
            flag, rr = runs_along(SC.boundary(lab), illum)
            runs[(v, t)][stem] = dict(n=len(rr), px=int(sum(r["px"] for r in rr)), runs=rr,
                                      boundary_px=int(SC.boundary(lab).sum()))
            tiles[(v, t)].append(tile(lin, lab, illum, flag, f"{stem}  runs>20px along illum: {len(rr)}"))
        for p in P:
            ang = link[stem]["angle"].get(p["pair_id"]) if p["type_code"] == "m" else None
            light = bool(ang and ang["cls"] == "lightness")
            missed = bool(p["type_code"] == "m" and p["cfg3_relaxation"] != "" and float(p["cfg3_relaxation"]) >= RELAX_MISSED)
            ax, ay, bx, by = (int(p[k]) for k in ("A_x", "A_y", "B_x", "B_y"))
            row = dict(stem=stem, pair_id=p["pair_id"], type=p["type_code"], lightness_like=light if p["type_code"] == "m" else "",
                       missed=missed if p["type_code"] == "m" else "", cfg3_relaxation=p["cfg3_relaxation"])
            for (v, t), lab in labs.items():
                la, lb = int(lab[ay, ax]), int(lab[by, bx])
                ex = extras[(v, t)]
                sep = (la != lb) if ex is None else SC.piece_separated(ex, ay, ax, by, bx)
                row[f"{v}_t{t}"] = f"{SC.name(la)}|{SC.name(lb)}" + (" SEP" if sep else "")
                pops = {"i": ["shadow"], "d_R": ["d_R"], "m": ["m_all"] + (["m_light"] if light else []) + (["m_light_missed"] if light and missed else []) + (["m_missed"] if missed else [])}[p["type_code"]]
                for k in pops:
                    e = cnt[(v, t)][stem].setdefault(k, [0, 0])
                    e[0] += int(sep)
                    e[1] += 1
            rows.append(row)
        if stem == "adke_neel_083":
            for (v, t), lab in labs.items():
                per = {}
                for r in LIGHT_083 + DARK_083:
                    vals, n = np.unique(lab[groups == r], return_counts=True)
                    per[r] = dict(majority=SC.name(vals[n.argmax()]), majority_value=int(vals[n.argmax()]), share=float(n.max() / n.sum()),
                                  labels={SC.name(a): int(c) for a, c in zip(vals, n)})
                ml = {per[r]["majority_value"] for r in LIGHT_083}
                md = {per[r]["majority_value"] for r in DARK_083}
                pw = {}
                ex = extras[(v, t)]
                if ex is not None:      # pairwise rule at region level: each tile region's majority instance
                    mi = {}
                    for r in LIGHT_083 + DARK_083:
                        iv, n = np.unique(ex["inst"][groups == r], return_counts=True)
                        k = int(iv[n.argmax()])
                        mi[r] = k
                        per[r].update(majority_instance=k, instance_share=float(n.max() / n.sum()),
                                      instance_class=SC.name(int(ex["cls"][groups == r][0])) if k < 0 else SC.name(SC.PROMPTS.index(cache[2][k]) + 1),
                                      instance_median_logI=(None if k not in ex["med"] or ex["med"][k] is None else [float(x) for x in ex["med"][k]]))

                    def sep_r(r1, r2):
                        k1, k2 = mi[r1], mi[r2]
                        c1 = -1 if k1 < 0 else SC.PROMPTS.index(cache[2][k1])
                        c2 = -1 if k2 < 0 else SC.PROMPTS.index(cache[2][k2])
                        if c1 != c2:
                            return True
                        if k1 == k2 or k1 < 0:
                            return False
                        return SC.idiff(ex["med"], min(k1, k2), max(k1, k2)) > ex["d"]
                    ld = [sep_r(a, b) for a in LIGHT_083 for b in DARK_083]
                    dd = [sep_r(a, b) for i, a in enumerate(DARK_083) for b in DARK_083[i + 1:]]
                    pw = dict(light_dark_pairs_separated=[int(sum(ld)), len(ld)], light_light_separated=bool(sep_r(56, 71)),
                              dark_dark_pairs_separated=[int(sum(dd)), len(dd)])
                c083[f"{v}_t{t}"] = dict(per_region=per, pairwise=pw, light_majority=sorted(SC.name(x) for x in ml),
                                         dark_majority=sorted(SC.name(x) for x in md),
                                         light_separated_from_dark=bool(not (ml & md) and 0 not in ml | md),
                                         light_split_from_each_other=bool(len(ml) > 1), dark_distinct_labels=len(md))
        print(stem, "done", flush=True)
    res = dict(settings=dict(relax_missed=RELAX_MISSED, w_illum_edge=W_ILLUM_EDGE, along_px=ALONG_PX, run_min_px=RUN_MIN,
                             go_rule="shadow <= 5% AND m_light_missed separated >= 20%"), cells={}, adke_neel_083=c083)
    for c in cells:
        pooled = {}
        for k in ("shadow", "m_all", "m_light", "m_light_missed", "m_missed", "d_R"):
            num = [cnt[c][s].get(k, [0, 0])[0] for s in S]
            den = [cnt[c][s].get(k, [0, 0])[1] for s in S]
            pooled[k] = dict(sep=int(sum(num)), n=int(sum(den)), share=sum(num) / max(1, sum(den)), ci=boot(num, den))
        go = bool(pooled["shadow"]["share"] <= 0.05 and pooled["m_light_missed"]["share"] >= 0.20)
        res["cells"][f"{c[0]}_t{c[1]}"] = dict(pooled=pooled, per_image=cnt[c], GO=go, runs_along=runs[c],
                                                runs_total=int(sum(r["n"] for r in runs[c].values())),
                                                label_info={s: {k: v for k, v in infos[c][s].items() if k not in ("piece_medians",)} for s in S})
        cv2.imwrite(str(OD / f"sheet_{c[0]}_t{c[1]}.png"), sheet(tiles[c]))
    (OD / "check.json").write_text(json.dumps(res, indent=1, default=float))
    with open(OD / "pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    pct = lambda e: f"{100 * e['share']:.1f}% ({e['sep']}/{e['n']}) [{100 * e['ci'][0]:.1f}, {100 * e['ci'][1]:.1f}]"  # noqa: E731
    L = ["# Semantic class boundaries: step 3 annotation check (val 19; before any solve; information only)", "",
         "Go rule (fixed before the check): shadow pairs separated <= 5 % AND lightness-like m pairs the material detector misses "
         f"(configuration 3 relaxation >= {RELAX_MISSED}) separated >= 20 %. Brackets: image bootstrap 95 %.", "",
         "| variant | t | shadow separated | m all | m lightness-like | m lightness-like missed | m missed (all classes) | d_R separated | runs > 20 px along illum. edges | GO |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for c in cells:
        e = res["cells"][f"{c[0]}_t{c[1]}"]
        p = e["pooled"]
        L.append(f"| {c[0]} | {c[1]} | {pct(p['shadow'])} | {pct(p['m_all'])} | {pct(p['m_light'])} | {pct(p['m_light_missed'])} | "
                 f"{pct(p['m_missed'])} | {pct(p['d_R'])} | {e['runs_total']} | {'GO' if e['GO'] else 'no'} |")
    L += ["", "## Per image: shadow separated / eligible; lightness-like missed m separated / n; runs along illumination edges", "",
          "| image | " + " | ".join(f"{v} t{t}" for v, t in cells) + " |", "|---|" + "---|" * len(cells)]
    for s in S:
        cellstr = []
        for c in cells:
            q = res["cells"][f"{c[0]}_t{c[1]}"]["per_image"][s]
            sh, ml = q.get("shadow", [0, 0]), q.get("m_light_missed", [0, 0])
            cellstr.append(f"{sh[0]}/{sh[1]}; {ml[0]}/{ml[1]}; {runs[c][s]['n']}")
        L.append(f"| {s} | " + " | ".join(cellstr) + " |")
    L += ["", "## Piece variants: instances and joins (partition for the split: union-find over every same-class pair with difference <= d)", "",
          "| cell | piece instances | partition components | same-class pairs (touching) | differ > d (touching) | joined by chaining although > d (touching) |", "|---|---|---|---|---|---|"]
    for c in cells:
        if c[0] == "cls":
            continue
        li = res["cells"][f"{c[0]}_t{c[1]}"]["label_info"]
        sm = lambda k: sum(x[k] for x in li.values())  # noqa: E731
        L.append(f"| {c[0]}_t{c[1]} | {sm('piece_instances')} | {sm('piece_components')} | {sm('same_class_pairs')} ({sm('touching_same_class_pairs')}) | "
                 f"{sm('pairs_over_d')} ({sm('touching_pairs_over_d')}) | {sum(len(x['chained_over_d']) for x in li.values())} ({sm('chained_touching_over_d')}) |")
    L += ["", "## adke_neel_083 named check (B2 tile sets; configuration 3 group ids)", "",
          "Partition columns: each tile region's majority label in the label map used for the split. Pairwise columns (piece variants): "
          "each tile region's majority instance, the amendment's rule between regions.", "",
          "| cell | light majority labels | dark majority labels | light separated from dark (partition) | 56 vs 71 split (partition) | distinct dark labels | light-dark region pairs separated (pairwise) | 56 vs 71 (pairwise) | dark-dark pairs separated (pairwise) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, e in c083.items():
        pw = e["pairwise"]
        pws = (f"{pw['light_dark_pairs_separated'][0]}/{pw['light_dark_pairs_separated'][1]} | {pw['light_light_separated']} | "
               f"{pw['dark_dark_pairs_separated'][0]}/{pw['dark_dark_pairs_separated'][1]}") if pw else "- | - | -"
        L.append(f"| {k} | {', '.join(e['light_majority'])} | {', '.join(e['dark_majority'])} | {e['light_separated_from_dark']} | "
                 f"{e['light_split_from_each_other']} | {e['dark_distinct_labels']} of {len(DARK_083)} | {pws} |")
    L += ["", "Per tile region majority label (share):", ""]
    for k, e in c083.items():
        L.append(f"- {k}: " + "; ".join(f"{r} {x['majority']} ({x['share']:.2f})" + (f", inst {x['majority_instance']} {x['instance_class']} ({x['instance_share']:.2f}) mean log I "
                 f"{np.mean(x['instance_median_logI']):.2f}" if x.get('instance_median_logI') else "") for r, x in e["per_region"].items()))
    L += ["", "Crop sheets: sheet_<variant>_t<t>.png (class boundaries green, detected illumination edges blue, runs > 20 px along them red)."]
    (OD / "check.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
