import numpy as np, sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from PIL import Image
from scipy import ndimage as ndi
from proto import load
from common import nsmooth
from evaluate import DET
from evaluate2 import oriented_dist, NB
clean, e, _ = load("acharya_mrudula_068")
x = clean.astype(np.float64) / 255; lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
valid = (clean < 255).all(-1); Y = lin @ [0.2126, 0.7152, 0.0722]
L = np.log(Y + 1e-3 * np.percentile(Y[valid], 99))
S = nsmooth(L, valid, 3.0); H, W = L.shape
med = lambda xy: np.median(S[xy[1]-4:xy[1]+5, xy[0]-4:xy[0]+5])
dk, lt, (x0, y0, x1, y1) = (300, 780), (150, 650), (100, 600, 768, 1000)
ld, ll = med(dk), med(lt); R = np.zeros((H, W), bool); R[y0:y1, x0:x1] = True
lab, _ = ndi.label((S < 0.5 * (ld + ll)) & R & valid); comp = lab == lab[dk[1], dk[0]]
bnd = comp & ~ndi.binary_erosion(comp); inner = np.zeros((H, W), bool); inner[y0+3:y1-3, x0+3:x1-3] = True; bnd &= inner
gr, gc = ndi.sobel(S, 0), ndi.sobel(S, 1); rr, cc = np.nonzero(bnd)
n = np.hypot(gr[rr, cc], gc[rr, cc]) + 1e-12; nr, nc = gr[rr, cc] / n, gc[rr, cc] / n
ok = np.zeros(len(rr), bool)
for t in (6, 15, 30):
    ok |= ndi.map_coordinates(S, [rr + t*nr, cc + t*nc], order=1) - ndi.map_coordinates(S, [rr - t*nr, cc - t*nc], order=1) >= 0.5 * (ll - ld)
GT = np.zeros((H, W), bool); GT[rr[ok], cc[ok]] = True
print("068 GT ratio %.2fx, %d px" % (np.exp(ll - ld), GT.sum()))
th = np.arctan2(ndi.sobel(nsmooth(L, valid, 2.0), 0), ndi.sobel(nsmooth(L, valid, 2.0), 1))
gb = ((np.arctan2(gr, gc)[GT] % (2*np.pi)) / (2*np.pi) * NB).astype(int) % NB; rr, cc = np.nonzero(GT)
tiles = []
for name in ["vanilla (σ=2, quantile)", "vanilla σ=4", "v1: + step test", "v3: + scale persistence"]:
    fn = DET[name]
    E = fn(None, L, valid) if name != "vanilla (σ=2, quantile)" else DET["vanilla σ=4"].__class__ and None
    if name == "vanilla (σ=2, quantile)":
        from evaluate import vanilla_sigma; E = vanilla_sigma(2.0)(None, L, valid)
    D = oriented_dist(E, th); d = np.min(np.stack([D[(gb + o) % NB, rr, cc] for o in (-1, 0, 1)]), 0)
    print("  %-28s R@3o %.2f  R@6o %.2f  edge%% %.2f" % (name, (d <= 3).mean(), (d <= 6).mean(), 100 * E.mean()))
    o = clean.copy(); o[ndi.binary_dilation(GT)] = (255, 0, 255); o[ndi.binary_dilation(E)] = (0, 255, 0); tiles.append(o[580:1023])
Image.fromarray(np.concatenate([np.pad(t, ((0, 0), (0, 8), (0, 0)), constant_values=255) for t in tiles], 1)).save("cmp068.png")
