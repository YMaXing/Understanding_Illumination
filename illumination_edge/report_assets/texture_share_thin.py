"""Texture share beta: thin-shadow sensitivity check (diagnostic, val only; registration 87fbe15 / results 69dac10;
changes no registered number). da3 env, read-only on the solves and caches.

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python texture_share_thin.py masks     # hand masks -> thin_masks.npz + PNGs
    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python texture_share_thin.py compute   # beta with M minus the masks, pooled

Masks (image-only, drawn by hand on gridded full-resolution crops; no annotation, label or solve is used):
  amir_adnan_023 "handrail_shadow" = (a) the rail's sawtooth cast shadow on the steps, a hand-traced polyline 9 px wide,
    dilated 3 px, union (b) the stairs session's rail mask (stairs023 step4_masks.npz "rail": the rails, 7 px), dilated
    3 px. The rail mask alone does not reach the shadow, which lies 100-200 px to the left of the rail.
  acharya_mrudula_079 "eave_shadows" = the cast shadows on the road at the lower left (thin line with blob, y 524-548;
    roofline-shaped shadow, y 600-705): inside two hand-drawn boxes, the pixels darker than the box's Otsu threshold on
    mean log I, dilated 3 px.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import json
import sys

import cv2
import numpy as np
from scipy import ndimage as ndi

import texture_share as T
from ra_common import PROJECT, Part

STAIRS = PP.root("report_assets") / "review" / "val_pairs" / "amir_adnan_023_stairs" / "step4_masks.npz"
RAIL_SHADOW_LINE = [(99, 702), (62, 721), (85, 724), (44, 746), (67, 749), (27, 771), (50, 775), (7, 800), (30, 803), (0, 819)]
EAVE_BOXES = [(0, 524, 186, 549), (0, 600, 256, 706)]  # x0, y0, x1, y1 (exclusive)
DIL = 3
OUTM = T.D / "thin_masks.npz"
STEMS = ("amir_adnan_023", "acharya_mrudula_079")
SIG = (1, 2, 4)
MAIN = ("coarse_sc4_t90", 10)


def disk(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def otsu(v):
    v8 = np.clip((v - v.min()) / (v.max() - v.min()) * 255, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(v8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return v.min() + t / 255 * (v.max() - v.min())


def masks():
    P = Part("texture_share_thin_masks", "Texture share: thin-shadow masks (023 handrail, 079 eaves)")
    out, info = {}, {}
    # 023
    _, I = T.load_image("amir_adnan_023")
    H, W = I.shape[:2]
    line = np.zeros((H, W), np.uint8)
    cv2.polylines(line, [np.array(RAIL_SHADOW_LINE, np.int32)], False, 1, 9)
    shadow = ndi.binary_dilation(line.astype(bool), disk(DIL))
    rail = np.load(P.src(STAIRS, "stairs023 (uncommitted session; read-only)"))["rail"].astype(bool)
    assert rail.shape == (H, W)
    railD = ndi.binary_dilation(rail, disk(DIL))
    out["amir_adnan_023"] = shadow | railD
    info["amir_adnan_023"] = dict(shadow_px=int(shadow.sum()), rail_dilated_px=int(railD.sum()), total_px=int(out["amir_adnan_023"].sum()))
    # 079
    _, I = T.load_image("acharya_mrudula_079")
    H, W = I.shape[:2]
    lI = np.log(np.maximum(I.astype(np.float64), 1.0)).mean(-1)
    m = np.zeros((H, W), bool)
    thr = []
    for x0, y0, x1, y1 in EAVE_BOXES:
        v = lI[y0:y1, x0:x1]
        t = otsu(v)
        thr.append(float(t))
        m[y0:y1, x0:x1] |= v < t
    out["acharya_mrudula_079"] = ndi.binary_dilation(m, disk(DIL))
    info["acharya_mrudula_079"] = dict(dark_px=int(m.sum()), otsu_thresholds_mean_logI=thr, total_px=int(out["acharya_mrudula_079"].sum()))
    np.savez_compressed(OUTM, **out)
    # pictures: full-resolution crops with a 20 px grid, mask outline in magenta
    for stem, (x0, y0, x1, y1) in {"amir_adnan_023": (0, 560, 320, 1023), "acharya_mrudula_079": (0, 500, 280, 720)}.items():
        _, I = T.load_image(stem)
        t = T.tone(I.astype(np.float64), np.percentile(I, 99.5))
        mm = out[stem]
        edge = mm & ~ndi.binary_erosion(mm)
        a = t[y0:y1, x0:x1].copy()
        b = a.copy()
        b[edge[y0:y1, x0:x1]] = (255, 0, 255)
        z = 3
        tiles = []
        for c in (a, b):
            c = cv2.resize(c, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
            for x in range((x0 // 20 + 1) * 20, x1, 20):
                cv2.line(c, ((x - x0) * z, 0), ((x - x0) * z, c.shape[0]), (255, 255, 0), 1)
            for y in range((y0 // 20 + 1) * 20, y1, 20):
                cv2.line(c, (0, (y - y0) * z), (c.shape[1], (y - y0) * z), (255, 255, 0), 1)
            for x in range((x0 // 100 + 1) * 100, x1, 100):
                cv2.putText(c, str(x), ((x - x0) * z + 3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
            for y in range((y0 // 100 + 1) * 100, y1, 100):
                cv2.putText(c, str(y), (3, (y - y0) * z - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
            tiles.append(np.pad(c, ((0, 0), (0, 8), (0, 0)), constant_values=255))
        cv2.imwrite(str(T.D / f"thin_mask_{stem}.png"), cv2.cvtColor(np.concatenate(tiles, 1), cv2.COLOR_RGB2BGR))
    (T.D / "thin_masks.json").write_text(json.dumps(dict(rule=__doc__, info=info, rail_shadow_line=RAIL_SHADOW_LINE, eave_boxes=EAVE_BOXES,
                                                        dilation_px=DIL), indent=1))
    print(json.dumps(info, indent=1))
    P.write()


def pooled_diffs(bmap, scope, idx):
    rows = {}
    for nm, (x, y) in {"d-cfg3": ("d", "cfg3"), "c-cfg3": ("c", "cfg3"), "d-c": ("d", "c")}.items():
        dv = np.array([bmap[s][x] - bmap[s][y] for s in scope])
        rows[nm] = dict(mean=float(dv.mean()), ci=[float(v) for v in np.percentile(dv[idx].mean(1), [2.5, 97.5])])
    return rows


def compute():
    P = Part("texture_share_thin", "Texture share: thin-shadow sensitivity (023, 079)")
    res = T.load_res(P)
    thin = np.load(P.src(OUTM, "thin masks (this run)"))
    j = json.loads(P.src(T.D / "beta.json", "69dac10", "b0071a7bfa621ece9223026005b6311f1ebbdb209009bf54bbcd5a26517d44a1").read_text())
    per = {}
    for stem in STEMS:
        _, I = T.load_image(stem)
        lI = np.log(np.maximum(I.astype(np.float64), 1.0))
        valid, base, edges, Ms = T.masks_for(I, lI, stem)
        M0 = Ms[MAIN]
        M1 = M0 & ~thin[stem]
        sols = {}
        for k_, run, bundle in T.ARMS:
            f, _ = T.solve_path(res, run, bundle, stem)
            P.src(f, "Stage 6 solve (read-only)")
            sols[k_] = np.load(f)["log_L"].astype(np.float64)
        rec = dict(M_px=int(M0.sum()), M_minus_px=int(M1.sum()), removed_px=int((M0 & thin[stem]).sum()),
                   mask_px=int(thin[stem].sum()), sigma={})
        for s in SIG:
            hI = T.hp(lI, s)
            hL = {k: T.hp(sols[k], s) for k in sols}
            a = {k: T.beta(hL[k], hI, M0) for k in sols}
            b = {k: T.beta(hL[k], hI, M1) for k in sols}
            stored = j["images"][stem]["beta"][f"{MAIN[0]}|s{s}|k{MAIN[1]}"]
            assert all(abs(a[k] - stored[k]) < 1e-12 for k in a), (stem, s, a, stored)
            rec["sigma"][s] = dict(stored=stored, minus=b,
                                   d_cfg3=dict(stored=stored["d"] - stored["cfg3"], minus=b["d"] - b["cfg3"]),
                                   d_c=dict(stored=stored["d"] - stored["c"], minus=b["d"] - b["c"]))
        per[stem] = rec
        print(stem, json.dumps(rec["sigma"][2]), flush=True)
    # pooled, val without 084, only these two images changed; same seed and index sets as texture_share.report
    S = j["scopes"]
    scopes = {"val": S["val"], "val_without_084": S["val_without_084"], "the42": S["the42"],
              "the42_without_084": [s for s in S["the42"] if s != T.BAD], "the38": S["the38"]}
    idx = T.boot_sets(scopes)["val_without_084"]
    sc = scopes["val_without_084"]
    pooled = {}
    for s in SIG:
        key = f"{MAIN[0]}|s{s}|k{MAIN[1]}"
        b0 = {st: j["images"][st]["beta"][key] for st in sc}
        b1 = dict(b0)
        for st in STEMS:
            b1[st] = per[st]["sigma"][s]["minus"]
        r0, r1 = pooled_diffs(b0, sc, idx), pooled_diffs(b1, sc, idx)
        stored = json.loads((T.D / "pooled.json").read_text())["pooled"]["val_without_084"][key]
        for nm in r0:
            assert abs(r0[nm]["mean"] - stored[nm]["mean"]) < 1e-12 and np.allclose(r0[nm]["ci"], stored[nm]["ci"], atol=1e-12), (s, nm)
        pooled[s] = {nm: dict(stored=r0[nm], minus=r1[nm],
                              sign_change=bool(np.sign(r0[nm]["mean"]) != np.sign(r1[nm]["mean"])),
                              crosses_0_stored=bool(r0[nm]["ci"][0] <= 0 <= r0[nm]["ci"][1]),
                              crosses_0_minus=bool(r1[nm]["ci"][0] <= 0 <= r1[nm]["ci"][1])) for nm in r0}
    out = dict(setting=f"{MAIN[0]} k{MAIN[1]}", sigmas=SIG, seed=T.SEED, n_boot=T.NBOOT, images=per, pooled_val_without_084=pooled)
    (T.D / "thin_sensitivity.json").write_text(json.dumps(out, indent=1))

    f3 = T.f3
    L = ["# Texture share β: thin-shadow sensitivity (023 handrail shadow, 079 eave shadows)", "",
         "M = coarse sc4 t90, k 10, minus the hand mask (thin_masks.npz). Val only; diagnostic; no registered number changes.", ""]
    for stem in STEMS:
        r = per[stem]
        L += [f"## {stem}", "", f"M {r['M_px']} px; the mask removes {r['removed_px']} of them ({100 * r['removed_px'] / r['M_px']:.2f} %); mask {r['mask_px']} px.", "",
              "| σ | cfg3 stored → minus | d stored → minus | c stored → minus | d − cfg3 stored → minus (Δ) | d − c stored → minus (Δ) |",
              "|---|---|---|---|---|---|"]
        for s in SIG:
            q = r["sigma"][s]
            cells = [f"{f3(q['stored'][k])} → {f3(q['minus'][k])}" for k in ("cfg3", "d", "c")]
            for nm in ("d_cfg3", "d_c"):
                cells.append(f"{f3(q[nm]['stored'], True)} → {f3(q[nm]['minus'], True)} ({q[nm]['minus'] - q[nm]['stored']:+.4f})".replace("-", "−"))
            L.append(f"| {s} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Pooled, val without 084 (19), only 023 and 079 changed", "",
          f"Percentile bootstrap, {T.NBOOT:,} resamples, default_rng({T.SEED}), the same index sets as the results run.", "",
          "| σ | contrast | stored [95 % CI] | minus masks [95 % CI] | sign change | CI crosses 0 (stored / minus) |", "|---|---|---|---|---|---|"]
    for s in SIG:
        for nm, q in pooled[s].items():
            L.append(f"| {s} | {nm.replace('cfg3', 'configuration 3').replace('-', ' − ')} | {f3(q['stored']['mean'], True)} [{f3(q['stored']['ci'][0], True)}, {f3(q['stored']['ci'][1], True)}] | "
                     f"{f3(q['minus']['mean'], True)} [{f3(q['minus']['ci'][0], True)}, {f3(q['minus']['ci'][1], True)}] | {'yes' if q['sign_change'] else 'no'} | "
                     f"{'yes' if q['crosses_0_stored'] else 'no'} / {'yes' if q['crosses_0_minus'] else 'no'} |")
    (T.D / "thin_sensitivity.md").write_text("\n".join(L) + "\n")
    P.write()


if __name__ == "__main__":
    {"masks": masks, "compute": compute}[sys.argv[1]]()
