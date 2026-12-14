"""Disagreement-set overlays (texture share; val; information only; no solves). da3 env, read-only.

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python texture_share_overlays.py

Per image, one PNG at 2x (nearest-neighbour) over the full image, three panels side by side:
  input (tone-mapped) with the disagreement set in magenta: configuration 3 relaxation >= 0.8, d relaxation < 0.8, inside
    M (coarse sc4 t90, k 10) - the set removed at w 0.8, k 0 (texture_share_edges_arm.py, 65b9f25 / 9bda163);
  configuration 3 L; d L: one display divisor per image (99.5th percentile of the pooled exp(log L) over configuration 3,
    d and c, as the val page), gamma 1/2.2.
A 64 px grid (image pixels) with column letters A, B, ... and row numbers 1, 2, ... in the margins; cell "C5" = columns
128-191, rows 256-319.
"""
import json
import string

import cv2
import numpy as np

import texture_share as T
import texture_share_edges as E
import texture_share_thin as X
from ra_common import Part

STEMS = ("acharya_mrudula_039", "gade_surabhi_008", "visaria_keval_069", "gade_surabhi_013", "visaria_keval_017")
W_THR = 0.8
Z = 2
G = 64
MAG = np.array([255, 0, 255], np.uint8)
OUTD = T.D / "disagreement_overlays"


def panel(img, title, H, W):
    """img (H, W, 3) uint8 -> 2x with grid and margins (labels)."""
    big = cv2.resize(img, (W * Z, H * Z), interpolation=cv2.INTER_NEAREST)
    for x in range(G, W, G):
        cv2.line(big, (x * Z, 0), (x * Z, H * Z), (255, 255, 0), 1)
    for y in range(G, H, G):
        cv2.line(big, (0, y * Z), (W * Z, y * Z), (255, 255, 0), 1)
    top, left = 70, 44
    out = np.full((H * Z + top + 10, W * Z + left + 10, 3), 255, np.uint8)
    out[top:top + H * Z, left:left + W * Z] = big
    cv2.putText(out, title, (left, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
    for i, x in enumerate(range(0, W, G)):
        lab = string.ascii_uppercase[i]
        cv2.putText(out, lab, (left + x * Z + G * Z // 2 - 8, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
    for i, y in enumerate(range(0, H, G)):
        cv2.putText(out, str(i + 1), (4, top + y * Z + G * Z // 2 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
    return out


def main():
    P = Part("texture_share_overlays", "Texture share: disagreement-set overlays (w 0.8, k 0)")
    res = T.load_res(P)
    OUTD.mkdir(parents=True, exist_ok=True)
    info = {}
    for stem in STEMS:
        img, I = T.load_image(stem)
        P.src(img, "canonical image")
        H, W = I.shape[:2]
        lI = np.log(np.maximum(I.astype(np.float64), 1.0))
        valid, base, edges, Ms = T.masks_for(I, lI, stem)
        M0 = Ms[X.MAIN]
        Wt = E.weights(stem)
        for a in Wt:
            P.src(Wt[a][0], "weight bundle (read-only)")
        dis = (1 - Wt["cfg3"][1] >= W_THR) & (1 - Wt["d"][1] < W_THR) & M0
        Ls = {}
        for k_, run, bundle in T.ARMS:
            f, _ = T.solve_path(res, run, bundle, stem)
            P.src(f, "Stage 6 solve (read-only)")
            Ls[k_] = np.exp(np.load(f)["log_L"].astype(np.float64))
        pL = float(np.percentile(np.concatenate([Ls[k].ravel() for k in Ls]), 99.5))
        inp = T.tone(I.astype(np.float64), np.percentile(I, 99.5))
        ov = inp.copy()
        ov[dis] = MAG
        share = float(dis.sum() / M0.sum())
        panels = [panel(ov, f"{stem} input; magenta = cfg3 relax >= 0.8, d < 0.8, in M ({100 * share:.1f} % of M)", H, W),
                  panel(T.tone(Ls["cfg3"], pL), "L, configuration 3", H, W),
                  panel(T.tone(Ls["d"], pL), "L, d (same display scale)", H, W)]
        comp = np.concatenate([np.pad(p, ((0, 0), (0, 16), (0, 0)), constant_values=255) for p in panels], 1)
        out = OUTD / f"{stem}_disagreement_w0.8.png"
        cv2.imwrite(str(out), cv2.cvtColor(comp, cv2.COLOR_RGB2BGR))
        info[stem] = dict(share_of_M=share, n_px=int(dis.sum()), L_divisor=pL, size=[int(comp.shape[1]), int(comp.shape[0])])
        print(stem, f"{100 * share:.1f} %", comp.shape, flush=True)
    (OUTD / "overlays.json").write_text(json.dumps(dict(rule=__doc__, images=info), indent=1))
    P.write()


if __name__ == "__main__":
    main()
