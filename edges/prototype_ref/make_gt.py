import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
EXP = str(PP.root("scratch") / "prototype_ref" / "exp")
import numpy as np, os
from PIL import Image
from scipy import ndimage as ndi
from common import *
from gt_specs import SPECS
os.makedirs(f"{EXP}/gt", exist_ok=True)
def med(S, xy, r=4):
    x, y = xy; return np.median(S[max(y-r,0):y+r+1, max(x-r,0):x+r+1])
for stem, sp in SPECS.items():
    a, Y, L, valid, eps = load_raw(stem)
    S = nsmooth(L, valid, 3.0); H, W = L.shape
    gr, gc = ndi.sobel(S, 0), ndi.sobel(S, 1)
    GT = np.zeros((H, W), bool); GID = np.zeros((H, W), np.int16); info = []
    for bi, (dk, lt, roi) in enumerate(sp["b"]):
        x0, y0, x1, y1 = roi
        ld, ll = med(S, dk), med(S, lt); mid = 0.5 * (ld + ll)
        ex0, ey0 = max(min(x0, dk[0], lt[0]) - 5, 0), max(min(y0, dk[1], lt[1]) - 5, 0)
        ex1, ey1 = min(max(x1, dk[0], lt[0]) + 5, W), min(max(y1, dk[1], lt[1]) + 5, H)
        R = np.zeros((H, W), bool); R[ey0:ey1, ex0:ex1] = True
        dark = (S < mid) & R & valid
        lab, _ = ndi.label(dark); l = lab[dk[1], dk[0]]
        if l == 0 or ld >= ll: info.append((roi, "BAD SEED", round(float(ld),2), round(float(ll),2))); continue
        comp = lab == l
        bnd = comp & ~ndi.binary_erosion(comp)                       # inner boundary
        inner = np.zeros((H, W), bool); inner[y0+3:y1-3, x0+3:x1-3] = True
        bnd &= inner & ndi.binary_erosion(valid, iterations=3)
        rr, cc = np.nonzero(bnd)
        n = np.hypot(gr[rr, cc], gc[rr, cc]) + 1e-12; nr, nc = gr[rr, cc]/n, gc[rr, cc]/n
        ok = np.zeros(len(rr), bool)
        for t in (6, 15, 30):                                        # sharp or soft (wide-penumbra) transition
            P = ndi.map_coordinates(S, [rr + t*nr, cc + t*nc], order=1); Q = ndi.map_coordinates(S, [rr - t*nr, cc - t*nc], order=1)
            ok |= (P - Q) >= 0.5 * (ll - ld)
        GT[rr[ok], cc[ok]] = True; GID[rr[ok], cc[ok]] = bi + 1
        info.append((roi, "ratio %.2fx" % np.exp(ll - ld), int(ok.sum()), int(len(ok))))
    NEG = np.zeros((H, W), bool)
    for (x0, y0, x1, y1) in sp["neg"]: NEG[y0:y1, x0:x1] = True
    NEG &= valid
    np.savez_compressed(f"{EXP}/gt/{stem}.npz", GT=GT, GID=GID, NEG=NEG)
    tm = tonemap(a, valid); o = tm.copy()
    o[ndi.binary_dilation(GT)] = (255, 0, 255)
    for (x0, y0, x1, y1) in sp["neg"]:
        o[y0:y1, [x0, x1-1]] = (0, 255, 255); o[[y0, y1-1], x0:x1] = (0, 255, 255)
    for (dk, lt, roi) in sp["b"]:
        x0, y0, x1, y1 = roi; o[y0:y1, [x0, min(x1, W)-1]] = (255, 255, 0); o[[y0, min(y1, H)-1], x0:x1] = (255, 255, 0)
    Image.fromarray(o).save(f"{EXP}/gt/ov_{stem}.png")
    print(stem, info)
