import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
EXP = str(PP.root("scratch") / "prototype_ref" / "exp")
import numpy as np, json
from scipy import ndimage as ndi
from common import *
from evaluate import DET
from gt_specs import SPECS
NB = 12
def oriented_dist(E, theta_map):
    """per-orientation-bin EDTs of detected pixels (orientation = gradient direction, polarity kept)."""
    b = ((theta_map % (2*np.pi)) / (2*np.pi) * NB).astype(int) % NB
    return np.stack([ndi.distance_transform_edt(~(E & (b == k))) for k in range(NB)])
res = {k: {} for k in DET}
for stem in SPECS:
    a, Y, L, valid, eps = load_raw(stem)
    g = np.load(f"{EXP}/gt/{stem}.npz"); GT, GID, NEG = g["GT"], g["GID"], g["NEG"]
    S2 = nsmooth(L, valid, 2.0); th = np.arctan2(ndi.sobel(S2, 0), ndi.sobel(S2, 1))
    S3 = nsmooth(L, valid, 3.0); thg = np.arctan2(ndi.sobel(S3, 0), ndi.sobel(S3, 1))
    gb = ((thg[GT] % (2*np.pi)) / (2*np.pi) * NB).astype(int) % NB
    rr, cc = np.nonzero(GT); gid = GID[GT]
    for name, fn in DET.items():
        E = fn(stem, L, valid)
        D = oriented_dist(E, th)
        d = np.min(np.stack([D[(gb + o) % NB, rr, cc] for o in (-1, 0, 1)]), 0)   # within ~±45° and same polarity
        per_b = [float((d[gid == i] <= 3).mean()) for i in np.unique(gid)]
        res[name][stem] = dict(r3o=float((d <= 3).mean()), per_b=per_b, n=int(len(d)), fp=float(1000*E[NEG].mean()))
json.dump(res, open(f"{EXP}/results2.json", "w"), indent=1)
print("%-42s %9s %10s %12s %10s" % ("detector", "R@3 orient", "worst bnd", "bnds <0.8", "FP/1k neg"))
for name in DET:
    R = res[name]; tot = sum(R[s]["n"] for s in R)
    r = sum(R[s]["r3o"] * R[s]["n"] for s in R) / tot; pb = [x for s in R for x in R[s]["per_b"]]
    print("%-42s %9.3f %10.2f %8d/%-4d %10.1f" % (name, r, min(pb), sum(x < 0.8 for x in pb), len(pb), np.mean([R[s]["fp"] for s in R])))
print()
names = ["vanilla (σ=2, quantile)", "vanilla σ=4", "v3: + scale persistence"]
print("%-16s" % "image", *["%-26s" % n[:26] for n in names])
for s in SPECS:
    print("%-16s" % s[-3:], *["R %.2f worst %.2f FP %5.1f    " % (res[n][s]["r3o"], min(res[n][s]["per_b"]), res[n][s]["fp"]) for n in names])
