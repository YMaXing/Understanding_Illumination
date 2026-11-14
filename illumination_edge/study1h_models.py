#!/usr/bin/env python3
"""Study 1h: Study 1's model track, feasibility per cue (no rule). Development data: dev v2 + the 15 (reported
separately and pooled). Models run in their own uv project (illumination_edge/models/; see models/README.md).

    illumination_edge/run.sh study1h_models.py export          # pairs + image list -> outputs/models/pairs.json
    (cd illumination_edge/models && uv run python run_models.py all)   # model outputs -> outputs/models/<model>/
    illumination_edge/run.sh study1h_models.py report          # -> walkthrough/study1h/report.md
    illumination_edge/run.sh study1h_models.py report2         # round 2 -> walkthrough/study1h/round2.md

Population and harness as Study 1b: i pairs (negative) vs m pairs whose frozen-detector class is P-COLOURBLIND
(positive), sat_touch excluded; b pairs reported separately; AUC = P(pos > neg) + 0.5 ties, image bootstrap 2000 draws
seed 0. Each cue is oriented so that larger = more colour-blind-m-like (more "different material").
Located edge point: A + edge_pos * unit(B - A) (desc edge_pos, as Study 1b cue c).

Cues (declared before looking at any output; no thresholds fitted):
(a) Materialistic same-material score. Query at A's centre, score averaged over B's patch, and vice versa; s = mean of
    the two. Cue = 1 - s. "Separates the two sides" = s < 0.5 (the demo's default threshold).
(b) Mask2Former (Swin-L, Mapillary Vistas semantic). Road marking = the classes named "Lane Marking - *". Per patch:
    marking share = mean over the patch of the normalised per-pixel score summed over the marking classes; label =
    patch majority of the per-pixel argmax. Cue = |marking share A - marking share B|. "Separates" = exactly one patch
    has a marking majority label. Descriptive extra: "any semantic label differs" (patch majority labels differ).
(c) SILT (PVT v2-B5, SBU), official inference (512 resize, 2 x 2 crop fusion, threshold 0.7). Boundary = mask pixels
    with a 4-neighbour outside the mask. d = distance from the located edge point to the nearest boundary pixel. Cue =
    d (capped at 50 px; larger = less shadow-like). "Separates the two sides" (A and B on opposite sides of the mask)
    and "boundary within 3 px" (d <= 3) are both reported; for (c) the recall risk is the rate of NOT finding a
    boundary within 3 px on i / b pairs.
Pairwise combination with z: Study 1b z (constant 1.8 deg) plus one cue, logistic LOIO (study1b_cues.loio), pooled
LOIO AUC against z alone.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import common as C
import study1b_cues as S1
import walkthrough as W

HERE = Path(__file__).resolve().parent
OUT = C.OUT / "models"
DOC = HERE / "walkthrough" / "study1h"


def cmd_export(a):
    OUT.mkdir(parents=True, exist_ok=True)
    recs, images = [], []
    for s in ("dev", "heldout"):
        cfg = W.set_config(s)
        desc = {str(r["t"]): r for r in json.loads(S1.DESC[s].read_text())["recs"]}
        for st in cfg["stems"]:
            images.append(dict(set=s, stem=st, path=str(cfg["img"][st])))
        for q in cfg["pairs"]:
            t = str(q["t"])
            if t not in desc:
                continue
            d = desc[t]
            recs.append(dict(t=t, set=s, image=q["image"], type=q["type"], a=[int(float(q["a_row"])), int(float(q["a_col"]))],
                             b=[int(float(q["b_row"])), int(float(q["b_col"]))], half=int(float(q.get("half_a", q["half"]))),
                             half_b=int(float(q.get("half_b", q["half"]))), edge_pos=float(d["edge_pos"]) if d.get("edge_pos") is not None else None))
    (OUT / "pairs.json").write_text(json.dumps(dict(images=images, pairs=recs), indent=0))
    print(f"{len(images)} images, {len(recs)} pairs -> {OUT / 'pairs.json'}")


def load_all():
    P = json.loads((OUT / "pairs.json").read_text())
    E = {e["t"]: dict(e) for e in json.loads((C.OUT / "study1b" / "cues.json").read_text())["pairs"]}
    for nm in ("materialistic", "mask2former", "silt"):
        f = OUT / nm / "pair_cues.json"
        if f.exists():
            for t, v in json.loads(f.read_text())["pairs"].items():
                if t in E:
                    E[t].update(v)
    rt = {nm: json.loads((OUT / nm / "pair_cues.json").read_text()).get("runtime") for nm in ("materialistic", "mask2former", "silt")
          if (OUT / nm / "pair_cues.json").exists()}
    return P, list(E.values()), rt


CUES = {
    "(a) Materialistic: 1 − same-material score": ("mat_cue", "mat_sep"),
    "(b) Mask2Former: road-marking share difference": ("m2f_cue", "m2f_sep"),
    "(b') Mask2Former: any label differs (descriptive)": ("m2f_any", "m2f_any_sep"),
    "(c) SILT: distance from edge to shadow boundary (px)": ("silt_d", "silt_nobnd"),
}


def cmd_report(a):
    DOC.mkdir(parents=True, exist_ok=True)
    P, E, RT = load_all()
    L = ["# Study 1h: model track, feasibility per cue (25 development images; no rule)", "",
         "Definitions: `study1h_models.py` docstring; models, environment and tone mapping: `models/README.md`; licences "
         "`models/LICENCES.md`; downloads `models/DOWNLOADS.md`.", "",
         "## AUC, i vs P-COLOURBLIND m (sat_touch excluded; larger cue = more material-like; image-bootstrap 95 % CI; n+ / n−)", "",
         "| cue | " + " | ".join(f"{sc}: with WEAK" for sc, _ in S1.SCOPES) + " | pooled: without WEAK | missing (i / CB) |", "|---|---|---|---|---|---|"]
    for nm, (k, _) in CUES.items():
        f = lambda e, k=k: e.get(k)
        cells = [S1.fmt(S1.boot([e for e in E if sf(e)], f, S1.IS_CB, S1.IS_I)) for _, sf in S1.SCOPES]
        cells.append(S1.fmt(S1.boot(E, f, S1.IS_CBS, S1.IS_I)))
        mi = sum(1 for e in E if S1.IS_I(e) and e.get(k) is None)
        mc = sum(1 for e in E if S1.IS_CB(e) and e.get(k) is None)
        L.append(f"| {nm} | " + " | ".join(cells) + f" | {mi} / {mc} |")
    for nm, f in (("reference: Study 1b z (1.8°)", lambda e: e["z"]),):
        cells = [S1.fmt(S1.boot([e for e in E if sf(e)], f, S1.IS_CB, S1.IS_I)) for _, sf in S1.SCOPES]
        cells.append(S1.fmt(S1.boot(E, f, S1.IS_CBS, S1.IS_I)))
        L.append(f"| {nm} | " + " | ".join(cells) + " | – |")
    # separation rates on i and b pairs by |dpar| bin (recall risk) and on CB pairs (hit rate)
    L += ["", "## Recall risk: rate the cue fires on i and b pairs, by |dpar| bin (pooled; sat_touch excluded)", "",
          "Fires = (a) s < 0.5; (b) exactly one patch has a road-marking majority label; (b') majority labels differ; "
          "(c) NO shadow boundary within 3 px of the located edge. For comparison, the last column is the rate on "
          "P-COLOURBLIND m pairs (with WEAK). n per bin in brackets.", "",
          "| cue | group | " + " | ".join(f"\\|dpar\\| {lo}–{hi if hi < 99 else '∞'}" for lo, hi in S1.DBINS) + " | all | CB m (all) |",
          "|---|---|" + "---|" * (len(S1.DBINS) + 2)]
    for nm, (_, sk) in CUES.items():
        for g, gf in (("i", S1.IS_I), ("b", S1.IS_B)):
            cells = []
            for lo, hi in S1.DBINS + [(0, 1e9)]:
                X = [e for e in E if gf(e) and lo <= abs(e["dpar"]) < hi and e.get(sk) is not None]
                cells.append(f"{np.mean([e[sk] for e in X]):.3f} ({len(X)})" if X else "–")
            Xc = [e for e in E if S1.IS_CB(e) and e.get(sk) is not None]
            L.append(f"| {nm} | {g} | " + " | ".join(cells) + f" | {np.mean([e[sk] for e in Xc]):.3f} ({len(Xc)}) |" if Xc else " | – |")
    # SILT: also the raw separation rate
    L += ["", "SILT, descriptive: A and B on opposite sides of the shadow mask (rate): " + "; ".join(
        f"{g} {np.mean([e['silt_sep'] for e in E if gf(e) and e.get('silt_sep') is not None]):.3f}"
        for g, gf in (("i", S1.IS_I), ("b", S1.IS_B), ("CB m", S1.IS_CB))) + "."]
    # pairwise combination with z (LOIO logistic)
    L += ["", "## Pairwise combination with z (logistic, leave-one-image-out; pooled; i vs P-COLOURBLIND with WEAK)", "",
          "| features | pooled LOIO AUC [image-bootstrap CI of the out-of-fold scores] | n+ / n− |", "|---|---|---|"]
    base = [e for e in E if (S1.IS_I(e) or S1.IS_CB(e)) and e.get("z") is not None]
    for feats in (["z"],) + tuple(["z", k] for _, (k, _) in CUES.items()):
        X = [e for e in base if all(e.get(f) is not None for f in feats)]
        oof = loio(X, feats)
        for e, s in zip(X, oof):
            e["_oof"] = s
        r = S1.boot(X, lambda e: e["_oof"], S1.IS_CB, S1.IS_I)
        L.append(f"| {' + '.join(feats)} | {S1.fmt(r)} | {r[3]} / {r[4]} |")
    L += ["", "Rows with a cue use only pairs where the cue is defined; compare each with z alone on the same pairs "
          "(paired difference: same image draws, 2000, seed 0):", "",
          "| cue | z alone on the same pairs | z + cue | Δ AUC (z + cue − z) [CI] |", "|---|---|---|---|"]
    for nm, (k, _) in CUES.items():
        X = [e for e in base if e.get(k) is not None]
        for feats, tag in ((["z"], "z"), (["z", k], "zc")):
            oof = loio(X, feats)
            for e, s in zip(X, oof):
                e["_" + tag] = s
        r0 = S1.boot(X, lambda e: e["_z"], S1.IS_CB, S1.IS_I)
        r1 = S1.boot(X, lambda e: e["_zc"], S1.IS_CB, S1.IS_I)
        ims = sorted({(e["set"], e["image"]) for e in X})
        by = {i: [e for e in X if (e["set"], e["image"]) == i] for i in ims}
        def dauc(sel):
            pos = [e for e in sel if S1.IS_CB(e)]
            neg = [e for e in sel if S1.IS_I(e)]
            return S1.auc([e["_zc"] for e in pos], [e["_zc"] for e in neg]) - S1.auc([e["_z"] for e in pos], [e["_z"] for e in neg])
        rng = np.random.default_rng(0)
        ds = [dauc([e for j in rng.integers(0, len(ims), len(ims)) for e in by[ims[j]]]) for _ in range(2000)]
        lo, hi = np.nanpercentile(ds, [2.5, 97.5])
        L.append(f"| {nm} | {S1.fmt(r0)} | {S1.fmt(r1)} | {dauc(X):+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    # runtime and licence
    L += ["", "## Runtime (RTX 4090 Laptop, 16 GB; per image unless stated) and licence", "",
          "| model | runtime | licence (models/LICENCES.md) |", "|---|---|---|"]
    lic = {"mask2former": "MIT code; Mapillary Vistas training data CC BY-NC-SA 4.0",
           "silt": "no licence file (unlicensed; owner-accepted for internal feasibility only)",
           "materialistic": "no licence file (unlicensed; owner-accepted for internal feasibility only); DINO code Apache-2.0"}
    for nm, r in RT.items():
        L.append(f"| {nm} | {r} | {lic[nm]} |")
    rd = DOC / "report.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def load_round2():
    """Round-1 cues plus SILT (camera tone map; keys silt_* -> siltc_*), Materialistic retest (both tone maps) and the
    desc fields used here (angle_class, harm_weight)."""
    P, E, RT = load_all()
    D = {}
    for s_ in ("dev", "heldout"):
        for r in json.loads(S1.DESC[s_].read_text())["recs"]:
            D[str(r["t"])] = r
    byt = {e["t"]: e for e in E}
    for e in E:
        e["angle_class"] = D[e["t"]].get("angle_class")
    f = OUT / "silt_camera" / "pair_cues.json"
    if f.exists():
        d = json.loads(f.read_text())
        for t, v in d["pairs"].items():
            if t in byt:
                byt[t].update({"siltc" + k[4:]: x for k, x in v.items()})
        RT["silt (camera tone map)"] = d["runtime"]
    for tm in ("std", "camera"):
        f = OUT / f"materialistic2_{tm}" / "pair_cues.json"
        if f.exists():
            d = json.loads(f.read_text())
            for t, v in d["pairs"].items():
                if t in byt:
                    byt[t].update(v)
            RT[f"materialistic retest ({tm})"] = d["runtime"]
    return P, E, RT


IS_CHROM = lambda e: e["type"] == "m" and e.get("angle_class") == "chromatic" and not e["sat"]


def feas_tables(E, cues, controls=False):
    """AUC table, firing rate on i (and b) by |dpar| bin, and the paired delta AUC added to z (LOIO logistic)."""
    L = ["| cue | " + " | ".join(f"{sc}: with WEAK" for sc, _ in S1.SCOPES) + " | pooled: without WEAK |", "|---|---|---|---|---|"]
    for nm, (k, _) in cues.items():
        f = lambda e, k=k: e.get(k)
        cells = [S1.fmt(S1.boot([e for e in E if sf(e)], f, S1.IS_CB, S1.IS_I)) for _, sf in S1.SCOPES]
        L.append(f"| {nm} | " + " | ".join(cells) + f" | {S1.fmt(S1.boot(E, f, S1.IS_CBS, S1.IS_I))} |")
    hdr = " | ".join(f"\\|dpar\\| {lo}–{hi if hi < 99 else '∞'}" for lo, hi in S1.DBINS)
    L += ["", "Firing rate (n) on i pairs by |dpar| bin" + (", and positive controls (detection rate on chromatic m pairs and on b pairs)" if controls else "") +
          "; colour-blind m for comparison:", "",
          f"| cue | i: {hdr} | i: all | CB m | " + ("chromatic m | b |" if controls else "b: all |"), "|---|" + "---|" * (len(S1.DBINS) + 2) + ("---|---|" if controls else "---|")]
    rate = lambda X, sk: f"{np.mean([e[sk] for e in X]):.3f} ({len(X)})" if X else "–"
    for nm, (_, sk) in cues.items():
        ok = lambda e: e.get(sk) is not None
        cells = [rate([e for e in E if S1.IS_I(e) and ok(e) and lo <= abs(e["dpar"]) < hi], sk) for lo, hi in S1.DBINS]
        cells += [rate([e for e in E if S1.IS_I(e) and ok(e)], sk), rate([e for e in E if S1.IS_CB(e) and ok(e)], sk)]
        if controls:
            cells += [rate([e for e in E if IS_CHROM(e) and ok(e)], sk)]
        cells += [rate([e for e in E if S1.IS_B(e) and ok(e)], sk)]
        L.append(f"| {nm} | " + " | ".join(cells) + " |")
    L += ["", "Added to z (logistic, leave-one-image-out; pooled, with WEAK; paired difference on the same pairs, image draws 2000, seed 0):", "",
          "| cue | z alone | z + cue | Δ AUC [CI] |", "|---|---|---|---|"]
    base = [e for e in E if (S1.IS_I(e) or S1.IS_CB(e)) and e.get("z") is not None]
    for nm, (k, _) in cues.items():
        X = [e for e in base if e.get(k) is not None]
        if not X:
            continue
        for feats, tag in ((["z"], "_z"), (["z", k], "_zc")):
            for e, sc in zip(X, loio(X, feats)):
                e[tag] = sc
        ims = sorted({(e["set"], e["image"]) for e in X})
        by = {i: [e for e in X if (e["set"], e["image"]) == i] for i in ims}

        def dauc(sel):
            pos, neg = [e for e in sel if S1.IS_CB(e)], [e for e in sel if S1.IS_I(e)]
            return S1.auc([e["_zc"] for e in pos], [e["_zc"] for e in neg]) - S1.auc([e["_z"] for e in pos], [e["_z"] for e in neg])
        rng = np.random.default_rng(0)
        ds = [dauc([e for j in rng.integers(0, len(ims), len(ims)) for e in by[ims[j]]]) for _ in range(2000)]
        lo, hi = np.nanpercentile(ds, [2.5, 97.5])
        L.append(f"| {nm} | {S1.fmt(S1.boot(X, lambda e: e['_z'], S1.IS_CB, S1.IS_I))} | {S1.fmt(S1.boot(X, lambda e: e['_zc'], S1.IS_CB, S1.IS_I))} | "
                 f"{dauc(X):+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    return L


def cmd_report2(a):
    DOC.mkdir(parents=True, exist_ok=True)
    P, E, RT = load_round2()
    L = ["# Study 1h, round 2: class-change cue, SILT retest, Materialistic retest (25 development images; feasibility, no rule)", "",
         "Population and harness as round 1 (`report.md`; i vs P-COLOURBLIND m, sat_touch excluded, image bootstrap 2000 / seed 0). "
         "Definitions: `study1h_models.py` and `models/run_models.py` docstrings; tone mappings `models/README.md`.", ""]
    # 1. class change
    L += ["## 1. Mask2Former class change (patch-majority Mapillary class differs between A and B; any classes)", ""]
    L += feas_tables(E, {"class change (binary)": ("m2f_any", "m2f_any_sep")})
    CB = [e for e in E if S1.IS_CB(e)]
    from collections import defaultdict
    g = defaultdict(lambda: [0, 0, 0.0, 0.0])
    for e in CB:
        la, lb = e["m2f_label_a"], e["m2f_label_b"]
        key = f"same class ({la})" if la == lb else " / ".join(sorted((la, lb)))
        g[key][0] += 1
        g[key][2] += e["w4"]
        if e.get("harm_weight"):
            g[key][1] += 1
            g[key][3] += e["w4"]
    tot_h = sum(v[3] for v in g.values())
    same = [v for k, v in g.items() if k.startswith("same class")]
    L += ["", f"P-COLOURBLIND confusions by class pair across the boundary (patch-majority labels A / B; sat_touch excluded; {len(CB)} pairs). "
          "Harm = the frozen step − material weight-rule harm (desc harm_weight), |s|-weighted with w4.", "",
          "| class pair | pairs | harmed pairs | Σ w4 (all) | Σ w4 (harmed) | share of harmed Σ w4 |", "|---|---|---|---|---|---|"]
    for k, v in sorted(g.items(), key=lambda kv: -kv[1][3]):
        L.append(f"| {k} | {v[0]} | {v[1]} | {v[2]:.2f} | {v[3]:.2f} | {v[3] / max(tot_h, 1e-12):.2f} |")
    L.append(f"| **all same-class** | {sum(v[0] for v in same)} | {sum(v[1] for v in same)} | {sum(v[2] for v in same):.2f} | {sum(v[3] for v in same):.2f} | "
             f"{sum(v[3] for v in same) / max(tot_h, 1e-12):.2f} |")
    # 2. SILT retest
    L += ["", "## 2. SILT retest: camera-like tone mapping (median luminance → 0.18, ACES filmic roll-off, sRGB)", "",
          "Fraction of each image marked as shadow (official threshold 0.7):", "",
          "| image | set | standard tone map | camera-like |", "|---|---|---|---|"]
    fr = {"std": [], "camera": []}
    for im in P["images"]:
        row = []
        for tm, d in (("std", "silt"), ("camera", "silt_camera")):
            f = OUT / d / f"{im['stem']}.npz"
            v = float(np.load(f)["mask"].mean()) if f.exists() else float("nan")
            fr[tm].append(v)
            row.append(f"{v:.2f}")
        L.append(f"| {im['stem']} | {'dev' if im['set'] == 'dev' else '15'} | " + " | ".join(row) + " |")
    L.append(f"| **median (range)** | | {np.nanmedian(fr['std']):.2f} ({np.nanmin(fr['std']):.2f}–{np.nanmax(fr['std']):.2f}) | "
             f"{np.nanmedian(fr['camera']):.2f} ({np.nanmin(fr['camera']):.2f}–{np.nanmax(fr['camera']):.2f}) |")
    L += [""]
    L += feas_tables(E, {"SILT, standard tone map: distance to shadow boundary": ("silt_d", "silt_nobnd"),
                         "SILT, camera-like tone map: distance to shadow boundary": ("siltc_d", "siltc_nobnd")})
    L += ["", "Fires = no shadow boundary within 3 px of the located edge (recall risk on i / b). Descriptive: A and B on opposite sides of the mask: " +
          "; ".join(f"{tm} i {np.mean([e[k] for e in E if S1.IS_I(e) and e.get(k) is not None]):.3f}, b {np.mean([e[k] for e in E if S1.IS_B(e) and e.get(k) is not None]):.3f}, "
                    f"CB {np.mean([e[k] for e in E if S1.IS_CB(e) and e.get(k) is not None]):.3f}" for tm, k in (("standard", "silt_sep"), ("camera", "siltc_sep")) if any(e.get(k) is not None for e in E)) + "."]
    # 4. Materialistic retest
    L += ["", "## 4. Materialistic retest (native-resolution 256 × 256 window → 512; 3 × 3 query grid per patch)", ""]
    ck = OUT / "materialistic2_std" / "check.json"
    if ck.exists():
        c = json.loads(ck.read_text())
        L += [f"**Checkpoint check (strict state-dict):** missing keys {len(c['missing'])}, unexpected keys {len(c['unexpected'])} "
              f"({c['n_checkpoint_keys']} checkpoint keys, {c['n_model_keys']} model keys). DINO backbone: {c['dino_keys_in_checkpoint']} of "
              f"{c['dino_model_keys']} keys present in the checkpoint, {c['dino_keys_differing_from_random_init']} differ from the random "
              f"initialisation. Split forward vs the repo's forward: max |diff| {c['split_forward_max_abs_diff']:.2e}.", ""]
    cues4 = {f"Materialistic retest, {tm} tone map: 1 − s": (f"mat2{tm}_cue", f"mat2{tm}_sep") for tm in ("std", "camera")}
    cues4 = {"Materialistic round 1 (downscaled image, centre queries): 1 − s": ("mat_cue", "mat_sep"), **cues4}
    L += feas_tables(E, cues4, controls=True)
    L += ["", "## Runtime", "", "| model / variant | runtime |", "|---|---|"] + [f"| {k} | {v} |" for k, v in RT.items()]
    rd = DOC / "round2.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "round2.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def loio(X, feats):
    """Out-of-fold logistic scores, leave one image out (standardised features, study1b_cues.logistic_fit)."""
    y = np.array([1.0 if S1.IS_CB(e) else 0.0 for e in X])
    A = np.array([[float(e[f]) for f in feats] for e in X])
    img = np.array([f"{e['set']}|{e['image']}" for e in X])
    out = np.zeros(len(X))
    for im in np.unique(img):
        tr, te = img != im, img == im
        mu, sd = A[tr].mean(0), A[tr].std(0) + 1e-12
        w, b = S1.logistic_fit((A[tr] - mu) / sd, y[tr])
        out[te] = (A[te] - mu) / sd @ w + b
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["export", "report", "report2"])
    a = ap.parse_args()
    {"export": cmd_export, "report": cmd_report, "report2": cmd_report2}[a.cmd](a)


if __name__ == "__main__":
    main()
