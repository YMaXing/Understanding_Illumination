import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
EXP = str(PP.root("scratch") / "prototype_ref" / "exp")
import numpy as np, json
from PIL import Image
from scipy import ndimage as ndi
from skimage.feature import canny
from common import *
from stepdet import step_edges
from stepdet3 import step_edges3
from gt_specs import SPECS

def vanilla_png(stem, L, valid): return np.asarray(Image.open(f"{VIZ}/{stem}_edges.png")) > 0
def vanilla_sigma(sig):
    def f(stem, L, valid):
        S = nsmooth(L, valid, sig); mag = np.hypot(ndi.sobel(S, 0), ndi.sobel(S, 1))
        er = ndi.binary_erosion(valid, ndi.generate_binary_structure(2, 2), border_value=0)
        lo, hi = np.percentile(mag[er], [80, 90])
        return canny(L, sigma=sig, low_threshold=lo, high_threshold=hi, mask=valid)
    return f
DET = {
    "vanilla (σ=2, quantile)": vanilla_png,
    "vanilla σ=4": vanilla_sigma(4.0),
    "ablation: multi-scale abs, no step test": lambda s, L, v: step_edges(L, v, r_step=1.0)[0],
    "v1: + step test": lambda s, L, v: step_edges(L, v)[0],
    "v3: + scale persistence": lambda s, L, v: step_edges3(L, v)[0],
    "v3, r_step=1.3": lambda s, L, v: step_edges3(L, v, r_step=1.3)[0],
    "v3, r_step=1.6": lambda s, L, v: step_edges3(L, v, r_step=1.6)[0],
}
if __name__ == '__main__':
    res = {k: {} for k in DET}
    for stem in SPECS:
        a, Y, L, valid, eps = load_raw(stem)
        g = np.load(f"{EXP}/gt/{stem}.npz"); GT, GID, NEG = g["GT"], g["GID"], g["NEG"]
        for name, fn in DET.items():
            E = fn(stem, L, valid)
            dist = ndi.distance_transform_edt(~E)
            r3, r6 = (dist[GT] <= 3).mean(), (dist[GT] <= 6).mean()
            per_b = [float((dist[GID == i] <= 6).mean()) for i in range(1, GID.max() + 1) if (GID == i).any()]
            fp = 1000 * E[NEG].mean()
            res[name][stem] = dict(r3=r3, r6=r6, per_b=per_b, fp=fp, frac=E.mean())
            if name.startswith("v3: "): np.save(f"{EXP}/out3/{stem}_E.npy", E)
    json.dump(res, open(f"{EXP}/results.json", "w"), indent=1, default=float)
    print("%-42s %7s %7s %10s %11s %9s %8s" % ("detector", "R@3px", "R@6px", "worst bnd", "missed(<.5)", "FP/1k neg", "edge%"))
    for name in DET:
        R = res[name]; gtn = {s: np.load(f"{EXP}/gt/{s}.npz")["GT"].sum() for s in R}
        tot = sum(gtn.values())
        r3 = sum(R[s]["r3"] * gtn[s] for s in R) / tot; r6 = sum(R[s]["r6"] * gtn[s] for s in R) / tot
        pb = [x for s in R for x in R[s]["per_b"]]
        print("%-42s %7.3f %7.3f %10.2f %6d/%-4d %9.1f %8.2f" % (name, r3, r6, min(pb), sum(x < 0.5 for x in pb), len(pb),
              np.mean([R[s]["fp"] for s in R]), 100 * np.mean([R[s]["frac"] for s in R])))
