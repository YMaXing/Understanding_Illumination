"""Texture share beta: thin-shadow check on acharya_mrudula_079 with the eave shadows (diagnostic, val = development data;
information only; changes no registered number). da3 env, read-only on solves and caches.

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python texture_share_eave.py masks     # eave_mask.npz + check PNGs
    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python texture_share_eave.py compute   # pixels in M, beta, pooled, M PNG

Eave mask (image-only, traced by hand on gridded full-resolution crops; the owner's five shadow pairs located the bands):
  upper-storey eave: the dark band under the solar panel's lower edge (x 397-478, y 54-60) and the dark wedge between
    the panel's right edge and the lit gable (up to y 34), ending at the gable;
  porch-roof eave: the dark strip under the porch roof (x 414-456, y 138-144, ending at the white column) and the
    diagonal dark wedge on the siding beside the column, down to y 176 where the shrubs start.
  Each polygon is filled, then dilated 3 px. The road mask (thin_masks.npz, 868038d) is kept separate.
"""
import json
import sys

import cv2
import numpy as np
from scipy import ndimage as ndi

import texture_share as T
import texture_share_thin as X
from ra_common import Part

STEM = "acharya_mrudula_079"
EAVE_UPPER = [(397, 54), (472, 53), (480, 34), (490, 34), (484, 48), (479, 60), (397, 60)]
EAVE_PORCH = [(414, 138), (456, 138), (456, 144), (424, 145), (429, 152), (434, 160), (439, 168), (441, 175), (430, 176), (414, 176)]
OUTM = T.D / "eave_mask.npz"
PAIRS = {  # owner's shadow pairs (A, B) from report_assets/review/val_pairs/acharya_mrudula_079_pairs.csv
    "t=1794271848057": ((491, 46), (484, 39)), "t=1794271851364": ((454, 62), (455, 55)), "t=1794271859675": ((435, 64), (439, 56)),
    "t=1794271862721": ((486, 60), (478, 49)), "t=1794271920932": ((433, 153), (419, 157))}


def grid_crop(t, x0, y0, x1, y1, z, step, outline=None, shade=None):
    c = t[y0:y1, x0:x1].astype(np.float64).copy()
    if shade is not None:  # pixels outside M dimmed and tinted
        s = ~shade[y0:y1, x0:x1]
        c[s] = 0.35 * c[s] + 0.65 * np.array([40, 60, 140])
    c = cv2.resize(c.astype(np.uint8), None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
    if outline is not None:
        e = outline & ~ndi.binary_erosion(outline, border_value=0)
        e = cv2.resize(e[y0:y1, x0:x1].astype(np.uint8), None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST).astype(bool)
        c[e] = (255, 0, 255)
    for x in range((x0 // step + 1) * step, x1, step):
        cv2.line(c, ((x - x0) * z, 0), ((x - x0) * z, c.shape[0]), (255, 255, 0), 1)
        cv2.putText(c, str(x), ((x - x0) * z + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 0), 1)
    for y in range((y0 // step + 1) * step, y1, step):
        cv2.line(c, (0, (y - y0) * z), (c.shape[1], (y - y0) * z), (255, 255, 0), 1)
        cv2.putText(c, str(y), (2, (y - y0) * z - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 0), 1)
    return c


def eave_parts(shape):
    out = {}
    for nm, P in (("upper", EAVE_UPPER), ("porch", EAVE_PORCH)):
        m = np.zeros(shape, np.uint8)
        cv2.fillPoly(m, [np.array(P, np.int32)], 1)
        out[nm] = ndi.binary_dilation(m.astype(bool), X.disk(X.DIL))
    return out


def masks():
    P = Part("texture_share_eave_masks", "Texture share: 079 eave mask")
    _, I = T.load_image(STEM)
    parts = eave_parts(I.shape[:2])
    eave = parts["upper"] | parts["porch"]
    np.savez_compressed(OUTM, eave=eave, upper=parts["upper"], porch=parts["porch"])
    inside = {pid: dict(A=bool(eave[a[1], a[0]]), B=bool(eave[b[1], b[0]])) for pid, (a, b) in PAIRS.items()}
    t = T.tone(I.astype(np.float64), np.percentile(I, 99.5))
    a = grid_crop(t, 385, 25, 520, 80, 8, 5, outline=eave)
    b = grid_crop(t, 400, 125, 500, 185, 8, 5, outline=eave)
    cv2.imwrite(str(T.D / "eave_mask_check_upper.png"), cv2.cvtColor(a, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(T.D / "eave_mask_check_porch.png"), cv2.cvtColor(b, cv2.COLOR_RGB2BGR))
    info = dict(upper_px=int(parts["upper"].sum()), porch_px=int(parts["porch"].sum()), eave_px=int(eave.sum()), pair_endpoints_in_mask=inside)
    (T.D / "eave_mask.json").write_text(json.dumps(dict(rule=__doc__, upper=EAVE_UPPER, porch=EAVE_PORCH, dilation_px=X.DIL, info=info), indent=1))
    print(json.dumps(info, indent=1))
    P.write()


def compute():
    P = Part("texture_share_eave", "Texture share: 079 eave sensitivity")
    res = T.load_res(P)
    em = np.load(P.src(OUTM, "eave mask (pinned)"))
    eave = em["eave"].astype(bool)
    road = np.load(P.src(X.OUTM, "road mask (868038d)"))[STEM].astype(bool)
    j = json.loads(P.src(T.D / "beta.json", "69dac10", "b0071a7bfa621ece9223026005b6311f1ebbdb209009bf54bbcd5a26517d44a1").read_text())
    _, I = T.load_image(STEM)
    lI = np.log(np.maximum(I.astype(np.float64), 1.0))
    valid, base, edges, Ms = T.masks_for(I, lI, STEM)
    inM = {f"{m}|k10": dict(eave=int((eave & Ms[(m, 10)]).sum()), upper=int((em["upper"] & Ms[(m, 10)]).sum()),
                            porch=int((em["porch"] & Ms[(m, 10)]).sum()), road=int((road & Ms[(m, 10)]).sum()), M=int(Ms[(m, 10)].sum()))
           for m in T.MASKS if m.startswith("coarse")}
    M0 = Ms[X.MAIN]
    variants = {"stored": M0, "minus_eave": M0 & ~eave, "minus_eave_road": M0 & ~eave & ~road}
    sols = {}
    for k_, run, bundle in T.ARMS:
        f, _ = T.solve_path(res, run, bundle, STEM)
        P.src(f, "Stage 6 solve (read-only)")
        sols[k_] = np.load(f)["log_L"].astype(np.float64)
    per = {}
    for s in X.SIG:
        hI = T.hp(lI, s)
        hL = {k: T.hp(sols[k], s) for k in sols}
        per[s] = {v: {k: T.beta(hL[k], hI, M) for k in sols} for v, M in variants.items()}
        stored = j["images"][STEM]["beta"][f"{X.MAIN[0]}|s{s}|k{X.MAIN[1]}"]
        assert all(abs(per[s]["stored"][k] - stored[k]) < 1e-12 for k in sols)
    # pooled, val without 084: only 079 changed (023 stays as stored)
    S = j["scopes"]
    scopes = {"val": S["val"], "val_without_084": S["val_without_084"], "the42": S["the42"],
              "the42_without_084": [x for x in S["the42"] if x != T.BAD], "the38": S["the38"]}
    idx = T.boot_sets(scopes)["val_without_084"]
    sc = scopes["val_without_084"]
    pooled = {}
    for s in X.SIG:
        key = f"{X.MAIN[0]}|s{s}|k{X.MAIN[1]}"
        b0 = {x: j["images"][x]["beta"][key] for x in sc}
        pooled[s] = {}
        for v in variants:
            b = dict(b0)
            b[STEM] = per[s][v]
            pooled[s][v] = X.pooled_diffs(b, sc, idx)
    out = dict(eave_px=int(eave.sum()), pixels_in_M_k10=inM, beta=per, pooled_val_without_084=pooled, seed=T.SEED, n_boot=T.NBOOT)
    (T.D / "eave_sensitivity.json").write_text(json.dumps(out, indent=1))
    # PNG: eave outline over the input crop, M (coarse sc4 t90, k 10) shaded: outside M dimmed blue
    t = T.tone(I.astype(np.float64), np.percentile(I, 99.5))
    a = grid_crop(t, 380, 20, 520, 80, 6, 10, outline=eave, shade=M0)
    b = grid_crop(t, 395, 125, 475, 185, 6, 10, outline=eave, shade=M0)
    h = max(a.shape[0], b.shape[0])
    pad = lambda c: np.pad(c, ((0, h - c.shape[0]), (0, 10), (0, 0)), constant_values=255)
    comp = np.concatenate([pad(a), pad(b)], 1)
    head = np.full((30, comp.shape[1], 3), 255, np.uint8)
    cv2.putText(head, f"{STEM}: eave mask (magenta) over the input; outside M (coarse sc4 t90, k 10) dimmed blue. Left: upper eave; right: porch eave",
                (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.imwrite(str(T.D / "eave_mask_M.png"), cv2.cvtColor(np.concatenate([head, comp], 0), cv2.COLOR_RGB2BGR))

    f3 = T.f3
    L = [f"# Texture share β: {STEM} eave shadows (and road)", "", "Pixels of each mask inside M (k 10):", "",
         "| coarse mask | M px | eave (upper / porch) | road |", "|---|---|---|---|"]
    for m, r in inM.items():
        L.append(f"| {m} | {r['M']} | {r['eave']} ({r['upper']} / {r['porch']}) | {r['road']} |")
    L += ["", "β per arm (coarse sc4 t90, k 10):", "", "| σ | variant | cfg3 | d | c | d − cfg3 | c − cfg3 | d − c |", "|---|---|---|---|---|---|---|---|"]
    for s in X.SIG:
        for v, b in per[s].items():
            L.append(f"| {s} | {v} | " + " | ".join(f3(b[k]) for k in ("cfg3", "d", "c")) + " | "
                     + " | ".join(f3(x, True) for x in (b["d"] - b["cfg3"], b["c"] - b["cfg3"], b["d"] - b["c"])) + " |")
    L += ["", "Pooled, val without 084 (19), only 079 changed; same seed and index sets:", "",
          "| σ | variant | d − cfg3 | c − cfg3 | d − c |", "|---|---|---|---|---|"]
    for s in X.SIG:
        for v, r in pooled[s].items():
            L.append(f"| {s} | {v} | " + " | ".join(f"{f3(r[n]['mean'], True)} [{f3(r[n]['ci'][0], True)}, {f3(r[n]['ci'][1], True)}]"
                                                     for n in ("d-cfg3", "c-cfg3", "d-c")) + " |")
    (T.D / "eave_sensitivity.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    P.write()


if __name__ == "__main__":
    {"masks": masks, "compute": compute}[sys.argv[1]]()
