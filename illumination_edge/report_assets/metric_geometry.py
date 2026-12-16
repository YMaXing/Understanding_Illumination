"""Metric geometry of the annotated val pairs: step size, edge blur and annotation density (read-only, arm-blind).

    cd <repo>/training && env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 \
        uv run --offline --frozen --project ../metrics python <abs path of this file>

Information only, to inform a possible metric revision; no change to the method, METRICS.md or any registered
number. Val only (the 20 Stage 6 val images); the grader is built with split "val" (phase7l.grader refuses test).
Inputs: the input image (the evaluator's log I and valid mask, via core.api.Grader) and the annotations. No solve,
no prediction, no arm output is read; nothing here is pass/fail or per arm.

For every i (shadow) and m (material) pair:
 1. s = RMS over channels of P_B(log I) - P_A(log I) (patch medians; the evaluator's nI, re-derived and checked).
 2. Crossing point c = argmax along the A->B segment (0.25 px steps) of the channel-RMS Gaussian gradient magnitude
    of log I (sigma_g = 1 px). Normal n = principal direction of the channel-summed gradient tensor at c, signed so
    n . (B - A) > 0. Profile p(x) of log luminance (mean of the log channels), x in [-h, h] step 0.25 px along n,
    averaged over u = -k..k (1 px steps) along the tangent (bilinear, samples with an invalid corner dropped).
    Grid h in {8, 16}, k in {2, 5}.
 3. Blur sigma_b: (a) extrema of the Gaussian second-derivative response of p at sigma_f in {1, 2} px (edge-
    replicated ends), d = their spacing, sigma_b = sqrt((d/2)^2 - sigma_f^2) floored at 0; (b) least squares
    a + s_fit Phi((x - x0)/sigma_b) (three starts, best cost). Failures are flagged, never dropped.
 4. Distributions per type and image, pooled, per grid cell; joint (s, sigma_b) and correlations.
 5. Edge grouping: Canny (own implementation: Gaussian derivative at sigma, 4-direction non-maximum suppression,
    hysteresis at fixed thresholds in log-luminance units per px) on log luminance at sigma in {1, 2}; crossing
    points snap to the nearest edge pixel within SNAP px; two points join when they are on the same 8-connected
    edge component and their along-edge (geodesic) distance is <= g, g in {10, 20, 40}; chained (single linkage).
 6. pairs.csv (one row per pair), summary.json, README.md, per_image.md, profiles.npz.

Writes <Project>/report_assets/review/metric_geometry/.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

PROJECT = PP.root("project")  # project folder (project_paths.py)
assert (PP.root("pipeline_study")).is_dir(), PROJECT
CP = PP.REPO
sys.path.insert(0, str(CP))
sys.path.insert(0, str(CP / "training" / "tools"))
import numpy as np  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from scipy import optimize, sparse, stats  # noqa: E402
from scipy.sparse import csgraph  # noqa: E402
from scipy.special import ndtr  # noqa: E402
import phase7l as P7  # noqa: E402

OUT = PP.root("report_assets") / "review" / "metric_geometry"
RES6 = PP.root("pipeline_study") / "eval" / "stage6" / "results.json"
TYPES = ("i", "m")
TYPE_NAME = {"i": "shadow (i)", "m": "material (m)", "all": "both"}
SIGMA_G = 1.0          # crossing-point / direction gradient scale (px)
DX = 0.25              # profile and path sample step (px)
H_GRID = (8, 16)
K_GRID = (2, 5)
SF_GRID = (1, 2)
CANNY_SIGMA = (1, 2)
GAPS = (10, 20, 40)
CANNY_LO, CANNY_HI = 0.0075, 0.015   # log-luminance gradient, per px (a step of 0.1 blurred to sigma_e 2.2 peaks at 0.018)
SNAP = 3.0             # px, crossing point to nearest edge pixel
STEP_REF = 0.30
B_SHARP = 0.25         # fitted sigma_b below this is under the sample step: flagged 'sharp' (informational)
LUM_WEAK = 0.05        # |patch luminance step| below this: flagged 'lum_weak' (luminance profile carries little of s)
S_BINS = [0, 0.1, 0.2, 0.3, 0.5, 1.0, np.inf]
B_BINS = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, np.inf]
QS = (10, 25, 50, 75, 90)


def cell_name(h, k):
    return f"h{h}_k{k}"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- image fields
def bilinear(F, valid, xs, ys):
    """F (H, W[, C]) at float (x, y); NaN where out of bounds or any corner invalid."""
    Hh, Ww = valid.shape
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    fx, fy = xs - x0, ys - y0
    inb = (x0 >= 0) & (y0 >= 0) & (x0 + 1 < Ww) & (y0 + 1 < Hh)
    x0c, y0c = np.clip(x0, 0, Ww - 2), np.clip(y0, 0, Hh - 2)
    ok = inb & valid[y0c, x0c] & valid[y0c, x0c + 1] & valid[y0c + 1, x0c] & valid[y0c + 1, x0c + 1]
    w = [((1 - fx) * (1 - fy)), (fx * (1 - fy)), ((1 - fx) * fy), (fx * fy)]
    corners = [F[y0c, x0c], F[y0c, x0c + 1], F[y0c + 1, x0c], F[y0c + 1, x0c + 1]]
    if F.ndim == 3:
        w = [wi[..., None] for wi in w]
    v = sum(wi * ci for wi, ci in zip(w, corners))
    v = np.where(ok[..., None] if F.ndim == 3 else ok, v, np.nan)
    return v


def gradient_fields(lI, sigma):
    """Per-channel Gaussian derivatives; channel-RMS magnitude and the channel-mean gradient tensor."""
    gx = np.stack([ndi.gaussian_filter(lI[..., c], sigma, order=(0, 1)) for c in range(lI.shape[-1])], -1)
    gy = np.stack([ndi.gaussian_filter(lI[..., c], sigma, order=(1, 0)) for c in range(lI.shape[-1])], -1)
    J = np.stack([(gx * gx).mean(-1), (gx * gy).mean(-1), (gy * gy).mean(-1)], -1)
    mag = np.sqrt(J[..., 0] + J[..., 2])
    return mag, J


def canny(L, valid, sigma):
    gx = ndi.gaussian_filter(L, sigma, order=(0, 1))
    gy = ndi.gaussian_filter(L, sigma, order=(1, 0))
    mag = np.hypot(gx, gy)
    ang = (np.rad2deg(np.arctan2(gy, gx)) + 180.0) % 180.0
    q = np.zeros(L.shape, int)                                   # 0: x neighbours, 1: diag (+), 2: y, 3: diag (-)
    q[(ang >= 22.5) & (ang < 67.5)] = 1
    q[(ang >= 67.5) & (ang < 112.5)] = 2
    q[(ang >= 112.5) & (ang < 157.5)] = 3
    P = np.pad(mag, 1, mode="constant")
    c = P[1:-1, 1:-1]
    nb = {0: (P[1:-1, 2:], P[1:-1, :-2]), 1: (P[2:, 2:], P[:-2, :-2]), 2: (P[2:, 1:-1], P[:-2, 1:-1]),
          3: (P[2:, :-2], P[:-2, 2:])}
    keep = np.zeros(L.shape, bool)
    for d, (a, b) in nb.items():
        m = q == d
        keep |= m & (c >= a) & (c >= b)
    bad = ~ndi.binary_erosion(valid, iterations=int(math.ceil(2 * sigma)), border_value=0)
    cand = keep & (mag >= CANNY_LO) & ~bad
    lab, n = ndi.label(cand, structure=np.ones((3, 3), bool))
    strong = np.zeros(n + 1, bool)
    strong[np.unique(lab[cand & (mag >= CANNY_HI)])] = True
    strong[0] = False
    return strong[lab]


# ---------------------------------------------------------------- per pair
def patch_median(lI, valid, x, y, r):
    """Independent re-derivation of the evaluator's square-patch median (gate on s)."""
    Hh, Ww = valid.shape
    ys, xs = np.mgrid[y - r:y + r + 1, x - r:x + r + 1]
    inb = (xs >= 0) & (xs < Ww) & (ys >= 0) & (ys < Hh)
    ys, xs = ys[inb], xs[inb]
    v = valid[ys, xs]
    return np.median(lI[ys[v], xs[v]], axis=0)


def crossing(mag, J, gvalid, A, B):
    a = np.array([A["x"], A["y"]], float)
    b = np.array([B["x"], B["y"]], float)
    T = float(np.hypot(*(b - a)))
    u = (b - a) / T
    t = np.arange(0.0, T + 1e-9, DX)
    pts = a[None] + t[:, None] * u[None]
    m = bilinear(mag, gvalid, pts[:, 0], pts[:, 1])
    if not np.isfinite(m).any():
        return None
    i = int(np.nanargmax(m))
    c = pts[i]
    Jc = bilinear(J, gvalid, np.array([c[0]]), np.array([c[1]]))[0]
    theta = 0.5 * math.atan2(2 * Jc[1], Jc[0] - Jc[2])
    n = np.array([math.cos(theta), math.sin(theta)])
    if n @ u < 0:
        n = -n
    inA = abs(c[0] - A["x"]) <= A["r"] + 0.5 and abs(c[1] - A["y"]) <= A["r"] + 0.5
    inB = abs(c[0] - B["x"]) <= B["r"] + 0.5 and abs(c[1] - B["y"]) <= B["r"] + 0.5
    ang = math.degrees(math.acos(min(1.0, abs(float(n @ u)))))
    return dict(t=float(t[i]), T=T, c=c, n=n, gmax=float(m[i]), in_patch=bool(inA or inB), angle=ang)


def profile(Lum, valid, c, n, h, k):
    e = np.array([-n[1], n[0]])
    xs = np.arange(-h, h + 1e-9, DX)
    us = np.arange(-k, k + 1, 1.0)
    P = c[None, None] + xs[:, None, None] * n[None, None] + us[None, :, None] * e[None, None]
    V = bilinear(Lum, valid, P[..., 0], P[..., 1])
    nv = np.isfinite(V).sum(1)
    with np.errstate(invalid="ignore"):
        p = np.where(nv >= (len(us) + 1) // 2, np.nanmean(np.where(np.isfinite(V), V, np.nan), 1), np.nan)
    return xs, p


def parabolic(q, i):
    if 0 < i < len(q) - 1:
        den = q[i - 1] - 2 * q[i] + q[i + 1]
        if den != 0:
            return float(np.clip(0.5 * (q[i - 1] - q[i + 1]) / den, -0.5, 0.5))
    return 0.0


def blur_a(xs, p, sf):
    """sigma_b from the spacing of the Gaussian second-derivative extrema at sigma_f."""
    flags = []
    fin = np.isfinite(p)
    if fin.sum() < len(p) // 2:
        return dict(sigma=float("nan"), d=float("nan"), flags=["a_invalid"])
    if not fin.all():
        p = np.interp(xs, xs[fin], p[fin])
        flags.append("a_filled")
    ne = int(round(1.0 / DX))
    sdir = np.sign(p[-ne:].mean() - p[:ne].mean())
    if sdir == 0:
        return dict(sigma=float("nan"), d=float("nan"), flags=flags + ["a_nostep"])
    xk = np.arange(-4 * sf, 4 * sf + 1e-9, DX)
    g = np.exp(-0.5 * (xk / sf) ** 2) / (sf * math.sqrt(2 * math.pi))
    k2 = (xk ** 2 / sf ** 4 - 1 / sf ** 2) * g * DX
    q = sdir * ndi.convolve1d(p, k2, mode="nearest")
    imax, imin = int(np.argmax(q)), int(np.argmin(q))
    xmax = xs[imax] + DX * parabolic(q, imax)
    xmin = xs[imin] + DX * parabolic(-q, imin)
    edge = int(round(0.5 / DX))
    if min(imax, imin) < edge or max(imax, imin) > len(q) - 1 - edge:
        flags.append("a_bound")
    d = xmin - xmax
    if d <= 0:
        return dict(sigma=float("nan"), d=float(d), flags=flags + ["a_order"])
    v = (d / 2) ** 2 - sf ** 2
    if v < 0:
        flags.append("a_floor")
    return dict(sigma=float(math.sqrt(max(v, 0.0))), d=float(d), flags=flags)


def blur_b(xs, p, h):
    fin = np.isfinite(p)
    flags = []
    if fin.sum() < len(p) // 2:
        return dict(sigma=float("nan"), s=float("nan"), x0=float("nan"), a=float("nan"), rms=float("nan"),
                    flags=["b_invalid"])
    x, y = xs[fin], p[fin]
    ne = max(int(round(1.0 / DX)), 1)
    a0, s0 = y[:ne].mean(), y[-ne:].mean() - y[:ne].mean()

    def res(th):
        return th[0] + th[1] * ndtr((x - th[2]) / th[3]) - y

    best = None
    for sg in (0.5, 1.5, 4.0):
        try:
            r = optimize.least_squares(res, [a0, s0, 0.0, sg], bounds=([-np.inf, -np.inf, -h, 0.02], [np.inf, np.inf, h, 2 * h]),
                                       method="trf", x_scale=[1.0, 1.0, 1.0, 1.0], max_nfev=2000)
        except Exception:                                         # noqa: BLE001
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None or not best.success:
        flags.append("b_nofit")
        if best is None:
            return dict(sigma=float("nan"), s=float("nan"), x0=float("nan"), a=float("nan"), rms=float("nan"), flags=flags)
    a, s, x0, sg = best.x
    rms = float(np.sqrt(np.mean(best.fun ** 2)))
    if sg > h / 2:
        flags.append("b_wide")
    if abs(x0) > h / 2:
        flags.append("b_shift")
    if abs(s) < 2 * rms:
        flags.append("b_lowsnr")
    if sg < B_SHARP:
        flags.append("b_sharp")
    return dict(sigma=float(sg), s=float(s), x0=float(x0), a=float(a), rms=rms, flags=flags)


A_FAIL = {"a_invalid", "a_nostep", "a_order", "a_bound"}
B_FAIL = {"b_invalid", "b_nofit", "b_wide", "b_shift", "b_lowsnr"}


# ---------------------------------------------------------------- edge grouping
class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, i, j):
        a, b = self.find(i), self.find(j)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def group_edges(edge, pts, gaps):
    """pts: (n, 2) crossing points (x, y). Returns {g: labels (n,)}, snap distances, snapped flags."""
    n = len(pts)
    dist_t, (iy, ix) = ndi.distance_transform_edt(~edge, return_indices=True)
    yi = np.clip(np.rint(pts[:, 1]).astype(int), 0, edge.shape[0] - 1)
    xi = np.clip(np.rint(pts[:, 0]).astype(int), 0, edge.shape[1] - 1)
    sy, sx = iy[yi, xi], ix[yi, xi]
    snapd = np.hypot(sy - pts[:, 1], sx - pts[:, 0])
    snapped = snapd <= SNAP
    lab, _ = ndi.label(edge, structure=np.ones((3, 3), bool))
    comp = np.where(snapped, lab[sy, sx], 0)
    G = {}                                                         # geodesic distances between snapped points
    for cid in np.unique(comp[comp > 0]):
        idx = np.flatnonzero(comp == cid)
        if len(idx) < 2:
            continue
        ys, xs = np.nonzero(lab == cid)
        node = -np.ones(edge.shape, int)
        node[ys, xs] = np.arange(len(ys))
        rows, cols, w = [], [], []
        for dy, dx, wt in ((0, 1, 1.0), (1, -1, math.sqrt(2)), (1, 0, 1.0), (1, 1, math.sqrt(2))):
            y2, x2 = ys + dy, xs + dx
            ok = (y2 >= 0) & (y2 < edge.shape[0]) & (x2 >= 0) & (x2 < edge.shape[1])
            j = np.full(len(ys), -1)
            j[ok] = node[y2[ok], x2[ok]]
            m = j >= 0
            rows.append(np.arange(len(ys))[m])
            cols.append(j[m])
            w.append(np.full(m.sum(), wt))
        M = sparse.coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(len(ys), len(ys))).tocsr()
        src = node[sy[idx], sx[idx]]
        D = csgraph.dijkstra(M, directed=False, indices=src, limit=max(gaps) + 1e-6)
        for a_, ia in enumerate(idx):
            for b_, ib in enumerate(idx):
                if ib > ia and np.isfinite(D[a_, src[b_]]):
                    G[(ia, ib)] = float(D[a_, src[b_]])
    out = {}
    for g in gaps:
        uf = UF(n)
        for (ia, ib), dd in G.items():
            if dd <= g:
                uf.union(ia, ib)
        roots = [uf.find(i) for i in range(n)]
        ren = {}
        out[g] = np.array([ren.setdefault(r, len(ren)) for r in roots])
    return out, snapd, snapped


# ---------------------------------------------------------------- summaries
def fnum(x, nd=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:.{nd}f}"


def quant(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if not len(v):
        return dict(n=0, **{f"q{q}": None for q in QS}, mean=None)
    return dict(n=int(len(v)), **{f"q{q}": float(np.percentile(v, q)) for q in QS}, mean=float(v.mean()))


def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 4 or np.ptp(x[m]) == 0 or np.ptp(y[m]) == 0:
        return dict(n=int(m.sum()), pearson=None, spearman=None, spearman_p=None)
    sp = stats.spearmanr(x[m], y[m])
    return dict(n=int(m.sum()), pearson=float(np.corrcoef(x[m], y[m])[0, 1]), spearman=float(sp.statistic),
                spearman_p=float(sp.pvalue))


def joint(s, b):
    s, b = np.asarray(s, float), np.asarray(b, float)
    m = np.isfinite(s) & np.isfinite(b)
    Hc, _, _ = np.histogram2d(s[m], b[m], bins=[S_BINS, B_BINS])
    return Hc.astype(int).tolist()


def bin_label(edges, i):
    lo, hi = edges[i], edges[i + 1]
    return f"≥ {lo:g}" if not np.isfinite(hi) else f"{lo:g}–{hi:g}"


# ---------------------------------------------------------------- main
def main():
    res6 = json.loads(RES6.read_text())
    val = res6["scopes"]["val"]["images"]
    assert len(val) == 20, len(val)
    G = P7.grader("val", [0.10], images=val)
    assert G.split == "val" and sorted(G.stems) == sorted(val)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, prof_store, edge_info = [], {}, {}
    cells = [(h, k) for h in H_GRID for k in K_GRID]
    gate_max = 0.0
    for stem in G.stems:
        lI = G.log_I[stem]
        valid = G.images[stem]["valid"]
        Lum = lI.mean(-1)
        mag, J = gradient_fields(lI, SIGMA_G)
        gvalid = ndi.binary_erosion(valid, iterations=int(math.ceil(3 * SIGMA_G)), border_value=0)
        statics = [S for S in G.images[stem]["statics"] if S["kind"] in TYPES]
        img_rows = []
        for S in statics:
            pr = S["pair"]
            A, B = pr["A"], pr["B"]
            dI = S["sIB"]["median"] - S["sIA"]["median"]
            s = float(np.sqrt(np.mean(dI ** 2)))
            dI2 = patch_median(lI, valid, B["x"], B["y"], B["r"]) - patch_median(lI, valid, A["x"], A["y"], A["r"])
            gate_max = max(gate_max, float(np.max(np.abs(dI2 - dI))))
            s_lum = float(dI.mean())
            row = dict(image=stem, pair_id=pr["id"], pair_type=pr["type"], confidence=pr["confidence"],
                       used_in_loss=bool(pr.get("used_in_loss", False)), ax=A["x"], ay=A["y"], ar=A["r"], bx=B["x"],
                       by=B["y"], br=B["r"], length_px=round(S["length"], 3), s=s, ratio_030_over_s=(STEP_REF / s if s > 0 else float("inf")),
                       s_le_030=bool(s <= STEP_REF), s_lum=s_lum)
            pflags = []
            if abs(s_lum) < LUM_WEAK:
                pflags.append("lum_weak")
            cr = crossing(mag, J, gvalid, A, B)
            if cr is None:
                pflags.append("no_crossing")
                row.update(cross_t=float("nan"), cross_x=float("nan"), cross_y=float("nan"), cross_in_patch=None,
                           normal_vs_path_deg=float("nan"), grad_max=float("nan"))
            else:
                if cr["in_patch"]:
                    pflags.append("cross_in_patch")
                row.update(cross_t=round(cr["t"], 3), cross_x=round(float(cr["c"][0]), 3), cross_y=round(float(cr["c"][1]), 3),
                           cross_in_patch=cr["in_patch"], normal_vs_path_deg=round(cr["angle"], 2), grad_max=cr["gmax"])
            for h, k in cells:
                cn = cell_name(h, k)
                if cr is None:
                    for sf in SF_GRID:
                        row[f"sb_a_sf{sf}_{cn}"] = float("nan")
                    row.update({f"sb_b_{cn}": float("nan"), f"s_fit_{cn}": float("nan"), f"x0_fit_{cn}": float("nan"),
                                f"resid_rms_{cn}": float("nan"), f"flags_{cn}": "no_crossing"})
                    continue
                xs, p = profile(Lum, valid, cr["c"], cr["n"], h, k)
                prof_store[(stem, pr["id"], cn)] = p
                fl = []
                for sf in SF_GRID:
                    ra = blur_a(xs, p, sf)
                    row[f"sb_a_sf{sf}_{cn}"] = ra["sigma"]
                    fl += [f"{f.replace('a_', f'a{sf}_')}" for f in ra["flags"]]
                rb = blur_b(xs, p, h)
                row.update({f"sb_b_{cn}": rb["sigma"], f"s_fit_{cn}": rb["s"], f"x0_fit_{cn}": rb["x0"],
                            f"resid_rms_{cn}": rb["rms"]})
                fl += rb["flags"]
                row[f"flags_{cn}"] = ";".join(fl)
            row["flags"] = ";".join(pflags)
            img_rows.append(row)
        # edge grouping (both types together; per-type regrouping for the per-type statistics)
        Lfill = Lum
        pts = np.array([[r["cross_x"], r["cross_y"]] for r in img_rows], float)
        okp = np.isfinite(pts).all(1)
        ei = {}
        for cs in CANNY_SIGMA:
            edge = canny(Lfill, valid, cs)
            ei[cs] = dict(edge_px=int(edge.sum()))
            for scope in ("all",) + TYPES:
                sel = np.array([okp[i] and (scope == "all" or img_rows[i]["pair_type"] == scope) for i in range(len(img_rows))])
                idx = np.flatnonzero(sel)
                if not len(idx):
                    continue
                labs, snapd, snapped = group_edges(edge, pts[idx], GAPS)
                for g in GAPS:
                    for j, i in enumerate(idx):
                        key = f"edge_cs{cs}_g{g}" + ("" if scope == "all" else f"_{scope}only")
                        img_rows[i][key] = f"{stem}#{labs[g][j]}"
                if scope == "all":
                    for j, i in enumerate(idx):
                        img_rows[i][f"snap_px_cs{cs}"] = round(float(snapd[j]), 3)
                        img_rows[i][f"on_edge_cs{cs}"] = bool(snapped[j])
        edge_info[stem] = ei
        for i, r in enumerate(img_rows):
            if not okp[i]:
                for cs in CANNY_SIGMA:
                    for g in GAPS:
                        r[f"edge_cs{cs}_g{g}"] = f"{stem}#nocross{i}"
                    r[f"snap_px_cs{cs}"] = float("nan")
                    r[f"on_edge_cs{cs}"] = False
        rows += img_rows
        print(stem, len(img_rows), "pairs", flush=True)
    if gate_max > 1e-9:
        raise SystemExit(f"gate: re-derived patch medians differ from the evaluator's by {gate_max}")
    write(G, val, rows, prof_store, edge_info, cells, gate_max)


def est_cols(cells):
    out = []
    for h, k in cells:
        cn = cell_name(h, k)
        for sf in SF_GRID:
            out.append((f"a, σ_f {sf}", cn, f"sb_a_sf{sf}_{cn}", lambda r, sf=sf, cn=cn: not (set(f.replace(f"a{sf}_", "a_") for f in r[f"flags_{cn}"].split(";") if f.startswith(f"a{sf}_")) & A_FAIL) and r[f"flags_{cn}"] != "no_crossing"))
        out.append(("b, fit", cn, f"sb_b_{cn}", lambda r, cn=cn: not (set(r[f"flags_{cn}"].split(";")) & B_FAIL) and r[f"flags_{cn}"] != "no_crossing"))
    return out


def write(G, val, rows, prof_store, edge_info, cells, gate_max):
    ests = est_cols(cells)
    S = dict(scope=dict(split="val", images=val, n_images=len(val), types=list(TYPES)),
             settings=dict(sigma_g=SIGMA_G, dx=DX, h=H_GRID, k=K_GRID, sigma_f=SF_GRID, canny_sigma=CANNY_SIGMA, gaps=GAPS,
                           canny_lo=CANNY_LO, canny_hi=CANNY_HI, snap_px=SNAP, step_ref=STEP_REF, b_sharp=B_SHARP,
                           lum_weak=LUM_WEAK, a_fail=sorted(A_FAIL), b_fail=sorted(B_FAIL)),
             gate=dict(patch_median_max_abs_diff=gate_max))
    by = {"all": rows, "i": [r for r in rows if r["pair_type"] == "i"], "m": [r for r in rows if r["pair_type"] == "m"]}
    # 1. step size
    S["step"] = {}
    for t, R in by.items():
        sv = np.array([r["s"] for r in R])
        rv = np.array([r["ratio_030_over_s"] for r in R])
        S["step"][t] = dict(n=len(R), share_s_le_030=float(np.mean(sv <= STEP_REF)), n_s_le_030=int(np.sum(sv <= STEP_REF)),
                            s=quant(sv), ratio=quant(rv), share_s_le_010=float(np.mean(sv <= 0.10)),
                            ratio_bins={b: int(c) for b, c in zip(["<0.25", "0.25–0.5", "0.5–1", "1–2", "2–3", "≥3"],
                                                                 np.histogram(rv, [0, 0.25, 0.5, 1, 2, 3, np.inf])[0])},
                            share_lum_weak=float(np.mean(["lum_weak" in r["flags"] for r in R])),
                            share_cross_in_patch=float(np.mean(["cross_in_patch" in r["flags"] for r in R])),
                            normal_vs_path_deg=quant([r["normal_vs_path_deg"] for r in R]))
    # 3-4. blur
    S["blur"] = {}
    S["fail"] = {}
    for lab, cn, col, ok in ests:
        key = f"{lab} | {cn}"
        S["blur"][key] = {}
        for t, R in by.items():
            okm = [ok(r) for r in R]
            v = [r[col] if o else float("nan") for r, o in zip(R, okm)]
            vall = [r[col] for r in R]
            sv = [r["s"] for r in R]
            S["blur"][key][t] = dict(n=len(R), n_fail=int(len(R) - sum(okm)), share_fail=float(1 - np.mean(okm)),
                                     dist=quant(v), dist_incl_flagged=quant(vall), corr_s=corr(sv, v), joint=joint(sv, v),
                                     share_floor0=float(np.mean([np.isfinite(x) and x == 0 for x in v])))
        S["blur"][key]["per_image"] = {}
        for stem in val:
            for t in TYPES:
                R = [r for r in by[t] if r["image"] == stem]
                okm = [ok(r) for r in R]
                v = [r[col] if o else float("nan") for r, o in zip(R, okm)]
                S["blur"][key]["per_image"][f"{stem}|{t}"] = dict(n=len(R), n_fail=int(len(R) - sum(okm)), dist=quant(v),
                                                                  corr_s=corr([r["s"] for r in R], v))
    # failure flags tallies
    for h, k in cells:
        cn = cell_name(h, k)
        tally = {}
        for r in rows:
            for f in filter(None, r[f"flags_{cn}"].split(";")):
                tally[f] = tally.get(f, 0) + 1
        both = [r for r in rows]
        a_fail = {sf: [not o for o in map(next(e[3] for e in ests if e[2] == f"sb_a_sf{sf}_{cn}"), both)] for sf in SF_GRID}
        b_fail = [not o for o in map(next(e[3] for e in ests if e[2] == f"sb_b_{cn}"), both)]
        S["fail"][cn] = dict(flag_counts=dict(sorted(tally.items())),
                             share_either_fails={f"sf{sf}": float(np.mean([x or y for x, y in zip(a_fail[sf], b_fail)])) for sf in SF_GRID},
                             share_a_fails={f"sf{sf}": float(np.mean(a_fail[sf])) for sf in SF_GRID},
                             share_b_fails=float(np.mean(b_fail)))
    # 3. agreement (a) vs (b), fitted s vs patch s
    S["agree"] = {}
    for h, k in cells:
        cn = cell_name(h, k)
        okb = next(e[3] for e in ests if e[2] == f"sb_b_{cn}")
        for sf in SF_GRID:
            oka = next(e[3] for e in ests if e[2] == f"sb_a_sf{sf}_{cn}")
            for t, R in by.items():
                P = [(r[f"sb_a_sf{sf}_{cn}"], r[f"sb_b_{cn}"]) for r in R if oka(r) and okb(r)]
                a = np.array([p[0] for p in P])
                b = np.array([p[1] for p in P])
                if not len(a):
                    S["agree"][f"a sf{sf} vs b | {cn} | {t}"] = dict(n=0)
                    continue
                dif = a - b
                bb = b > B_SHARP
                S["agree"][f"a sf{sf} vs b | {cn} | {t}"] = dict(
                    n=int(len(a)), median_diff=float(np.median(dif)), median_abs_diff=float(np.median(np.abs(dif))),
                    share_abs_diff_le_05=float(np.mean(np.abs(dif) <= 0.5)),
                    median_ratio=float(np.median(a[bb] / b[bb])) if bb.any() else None,
                    share_within_x15=float(np.mean((a[bb] / b[bb] <= 1.5) & (a[bb] / b[bb] >= 1 / 1.5))) if bb.any() else None,
                    corr=corr(a, b))
        for t, R in by.items():
            P = [(r[f"s_fit_{cn}"], r["s_lum"], r["s"], r[f"resid_rms_{cn}"]) for r in R if okb(r)]
            sf_, sl, sp, rr = (np.array([p[j] for p in P]) for j in range(4))
            m = np.abs(sl) > 0
            S["agree"][f"s_fit vs patch | {cn} | {t}"] = dict(
                n=int(len(P)), sign_agree_lum=float(np.mean(np.sign(sf_) == np.sign(sl))),
                ratio_fit_over_lum=quant(np.abs(sf_[m]) / np.abs(sl[m])), ratio_fit_over_s=quant(np.abs(sf_) / sp),
                corr_fit_lum=corr(np.abs(sf_), np.abs(sl)), corr_fit_s=corr(np.abs(sf_), sp),
                resid_rms=quant(rr), resid_over_sfit=quant(rr / np.abs(sf_)))
    # 5. edge grouping
    S["edges"] = {}
    for cs in CANNY_SIGMA:
        for g in GAPS:
            for scope in ("all",) + TYPES:
                col = f"edge_cs{cs}_g{g}" + ("" if scope == "all" else f"_{scope}only")
                R = by[scope]
                cnt = {}
                for r in R:
                    cnt[r[col]] = cnt.get(r[col], 0) + 1
                c = np.array(sorted(cnt.values(), reverse=True))
                ntop = int(math.ceil(0.1 * len(c)))
                tie = int(c[ntop - 1]) if ntop else None
                entry = dict(n_pairs=int(c.sum()), n_edges=int(len(c)), mean=float(c.mean()), median=float(np.median(c)),
                             max=int(c.max()), hist={b: int(x) for b, x in zip(["1", "2", "3", "4", "5", "6–10", "11–20", ">20"],
                                                                              np.histogram(c, [1, 2, 3, 4, 5, 6, 11, 21, np.inf])[0])},
                             top10pct_edges=ntop, top10pct_share_pairs=float(c[:ntop].sum() / c.sum()),
                             top10pct_cut_count=tie, n_edges_at_cut=int(np.sum(c == tie)) if tie else None,
                             share_pairs_on_multi_pair_edges=float(c[c > 1].sum() / c.sum()),
                             per_image={stem: dict(n_pairs=int(sum(v for kk, v in cnt.items() if kk.startswith(stem + "#"))),
                                                   n_edges=int(sum(1 for kk in cnt if kk.startswith(stem + "#"))),
                                                   max=int(max([v for kk, v in cnt.items() if kk.startswith(stem + "#")] or [0])))
                                        for stem in val})
                if scope == "all":
                    entry["share_on_edge"] = float(np.mean([r[f"on_edge_cs{cs}"] for r in R]))
                    entry["mixed_type_edges"] = int(sum(1 for e in cnt if len({r["pair_type"] for r in R if r[col] == e}) > 1))
                S["edges"][f"cs{cs}_g{g}|{scope}"] = entry
        S["edges"][f"cs{cs}|snap"] = dict(snap_px=quant([r[f"snap_px_cs{cs}"] for r in rows]),
                                          edge_px_per_image={s: edge_info[s][cs]["edge_px"] for s in val})
    # ---- files
    cols = ["image", "pair_id", "pair_type", "confidence", "used_in_loss", "ax", "ay", "ar", "bx", "by", "br", "length_px",
            "s", "ratio_030_over_s", "s_le_030", "s_lum", "cross_t", "cross_x", "cross_y", "cross_in_patch",
            "normal_vs_path_deg", "grad_max"]
    for h, k in cells:
        cn = cell_name(h, k)
        cols += [f"sb_a_sf{sf}_{cn}" for sf in SF_GRID] + [f"sb_b_{cn}", f"s_fit_{cn}", f"x0_fit_{cn}", f"resid_rms_{cn}", f"flags_{cn}"]
    cols += ["flags"]
    for cs in CANNY_SIGMA:
        cols += [f"on_edge_cs{cs}", f"snap_px_cs{cs}"] + [f"edge_cs{cs}_g{g}" for g in GAPS]
    for cs in CANNY_SIGMA:
        for t in TYPES:
            cols += [f"edge_cs{cs}_g{g}_{t}only" for g in GAPS]
    csvp = OUT / "pairs.csv"
    with csvp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="raise")
        w.writeheader()
        for r in rows:
            w.writerow({c: (f"{r.get(c):.6g}" if isinstance(r.get(c), float) else r.get(c, "")) for c in cols})
    np.savez_compressed(OUT / "profiles.npz", keys=np.array(["|".join(k) for k in prof_store]),
                        **{f"p{i}": v for i, v in enumerate(prof_store.values())})
    S["provenance"] = dict(G.provenance, results_json=str(RES6), results_json_sha256=sha(RES6), script=str(Path(__file__).resolve()),
                           script_sha256=sha(__file__))
    (OUT / "summary.json").write_text(json.dumps(S, indent=1, default=str))
    write_md(S, val, cells, ests)
    print("wrote", OUT)


def write_md(S, val, cells, ests):
    L = []
    st = S["step"]
    L += ["# Metric geometry of the annotated val pairs", "",
          "Read-only and arm-blind: the input image (the evaluator's log I and valid mask) and the annotations of the 20 val",
          "images; no prediction, solve or per-arm value is read. Information only. Script:",
          f"`{Path(S['provenance']['script']).relative_to(PROJECT)}` (SHA-256 {S['provenance']['script_sha256'][:16]}…).", "",
          "Gate: s re-derived from independent square-patch medians equals the evaluator's patch medians "
          f"(max |diff| {S['gate']['patch_median_max_abs_diff']:.1e}).", "",
          "## 1. Step size s (RMS over channels of the patch-median log I difference, = the evaluator's nI)", "",
          "| type | pairs | s ≤ 0.30 | s ≤ 0.10 | s median [IQR] | 0.30/s median [IQR] | 0.30/s q10 / q90 |", "|---|---|---|---|---|---|---|"]
    for t in ("i", "m", "all"):
        x = st[t]
        L.append(f"| {TYPE_NAME[t]} | {x['n']} | {x['n_s_le_030']} ({100 * x['share_s_le_030']:.1f} %) | {100 * x['share_s_le_010']:.1f} % | "
                 f"{fnum(x['s']['q50'])} [{fnum(x['s']['q25'])}, {fnum(x['s']['q75'])}] | {fnum(x['ratio']['q50'], 2)} "
                 f"[{fnum(x['ratio']['q25'], 2)}, {fnum(x['ratio']['q75'], 2)}] | {fnum(x['ratio']['q10'], 2)} / {fnum(x['ratio']['q90'], 2)} |")
    L += ["", "0.30/s binned (count of pairs):", "", "| type | " + " | ".join(st["all"]["ratio_bins"]) + " |",
          "|---|" + "---|" * len(st["all"]["ratio_bins"])]
    for t in ("i", "m", "all"):
        L.append(f"| {TYPE_NAME[t]} | " + " | ".join(str(v) for v in st[t]["ratio_bins"].values()) + " |")
    L += ["", "Crossing point (argmax of channel-RMS gradient of log I, σ_g 1 px, along A→B): share inside a patch "
          + ", ".join(f"{TYPE_NAME[t]} {100 * st[t]['share_cross_in_patch']:.1f} %" for t in ("i", "m"))
          + "; angle between edge normal and path, median "
          + ", ".join(f"{TYPE_NAME[t]} {fnum(st[t]['normal_vs_path_deg']['q50'], 1)}°" for t in ("i", "m"))
          + f". Patch luminance step |mean ΔlogI| < {LUM_WEAK} ('lum_weak', luminance profile carries little of s): "
          + ", ".join(f"{TYPE_NAME[t]} {100 * st[t]['share_lum_weak']:.1f} %" for t in ("i", "m")) + ".", ""]
    L += ["## 3–4. Blur σ_b (px), pooled per grid cell", "",
          "Values over pairs whose estimate did not fail (failure flags below; flagged pairs stay in pairs.csv). "
          "h = profile half-length, k = ±k px averaged along the edge.", ""]
    for t in ("i", "m", "all"):
        L += [f"### {TYPE_NAME[t]}", "", "| estimate | cell | n ok / n | fail | median | IQR | q10 / q90 | median incl. flagged | σ_b = 0 | Spearman(s, σ_b) | Pearson |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for lab, cn, col, _ in ests:
            x = S["blur"][f"{lab} | {cn}"][t]
            d, c = x["dist"], x["corr_s"]
            L.append(f"| {lab} | {cn} | {d['n']} / {x['n']} | {100 * x['share_fail']:.1f} % | {fnum(d['q50'], 2)} | "
                     f"{fnum(d['q25'], 2)}–{fnum(d['q75'], 2)} | {fnum(d['q10'], 2)} / {fnum(d['q90'], 2)} | {fnum(x['dist_incl_flagged']['q50'], 2)} | "
                     f"{100 * x['share_floor0']:.1f} % | {fnum(c['spearman'], 2)} | {fnum(c['pearson'], 2)} |")
        L.append("")
    L += ["Median σ_b over all pairs (both types, non-failed), per cell: "
          + "; ".join(f"{lab} {cn} {fnum(S['blur'][f'{lab} | {cn}']['all']['dist']['q50'], 2)}" for lab, cn, _, _ in ests) + ".", ""]
    # joint table for each estimator in one representative cell per estimator, all cells in summary.json
    L += ["### Joint distribution of (s, σ_b), both types, counts (rows s, columns σ_b; every cell in summary.json)", ""]
    for lab, cn, _, _ in ests:
        if cn != "h16_k5":
            continue
        jt = S["blur"][f"{lab} | {cn}"]["all"]["joint"]
        L += [f"{lab}, {cn}:", "", "| s \\ σ_b | " + " | ".join(bin_label(B_BINS, j) for j in range(len(B_BINS) - 1)) + " |",
              "|---|" + "---|" * (len(B_BINS) - 1)]
        for i, rr in enumerate(jt):
            L.append(f"| {bin_label(S_BINS, i)} | " + " | ".join(str(v) for v in rr) + " |")
        L.append("")
    L += ["### Failures (flag counts per cell, both types)", "",
          "a{σ_f}_order: extrema in the wrong order (no σ_b); a{σ_f}_bound: an extremum within 0.5 px of the window end; "
          "a{σ_f}_floor: (d/2)² < σ_f², σ_b set to 0 (not a failure); b_wide: σ_b > h/2; b_shift: |x0| > h/2; b_lowsnr: |s_fit| < 2 × "
          f"residual RMS; b_nofit: optimiser failure; b_sharp: σ_b < {B_SHARP} px (not a failure). "
          f"Failures: (a) {', '.join(sorted(A_FAIL))}; (b) {', '.join(sorted(B_FAIL))}.", "",
          "| cell | either fails (σ_f 1 / 2) | (a) fails (σ_f 1 / 2) | (b) fails | flag counts |", "|---|---|---|---|---|"]
    for h, k in cells:
        cn = cell_name(h, k)
        x = S["fail"][cn]
        L.append(f"| {cn} | {100 * x['share_either_fails']['sf1']:.1f} % / {100 * x['share_either_fails']['sf2']:.1f} % | "
                 f"{100 * x['share_a_fails']['sf1']:.1f} % / {100 * x['share_a_fails']['sf2']:.1f} % | {100 * x['share_b_fails']:.1f} % | "
                 + ", ".join(f"{k_} {v}" for k_, v in x["flag_counts"].items()) + " |")
    L += ["", "### Agreement", "", "(a) vs (b), pairs where neither fails:", "",
          "| cell | σ_f | type | n | median a − b | median abs diff | abs diff ≤ 0.5 px | median a/b (b > 0.25) | within ×1.5 | Spearman |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for h, k in cells:
        cn = cell_name(h, k)
        for sf in SF_GRID:
            for t in ("i", "m", "all"):
                x = S["agree"][f"a sf{sf} vs b | {cn} | {t}"]
                if not x.get("n"):
                    continue
                sw = x["share_within_x15"]
                L.append(f"| {cn} | {sf} | {t} | {x['n']} | {fnum(x['median_diff'], 2)} | {fnum(x['median_abs_diff'], 2)} | "
                         f"{100 * x['share_abs_diff_le_05']:.0f} % | {fnum(x['median_ratio'], 2)} | "
                         f"{'–' if sw is None else f'{100 * sw:.0f} %'} | {fnum(x['corr']['spearman'], 2)} |")
    L += ["", "Fitted step vs patch step, pairs where (b) does not fail. s_lum = mean over channels of the patch ΔlogI "
          "(the luminance analogue of s; the profile is log luminance).", "",
          "| cell | type | n | sign(s_fit) = sign(s_lum) | abs s_fit / abs s_lum median [IQR] | abs s_fit / s median [IQR] | Spearman(abs s_fit, s) | residual RMS median | residual / abs s_fit median |",
          "|---|---|---|---|---|---|---|---|---|"]
    for h, k in cells:
        cn = cell_name(h, k)
        for t in ("i", "m", "all"):
            x = S["agree"][f"s_fit vs patch | {cn} | {t}"]
            a, b = x["ratio_fit_over_lum"], x["ratio_fit_over_s"]
            L.append(f"| {cn} | {t} | {x['n']} | {100 * x['sign_agree_lum']:.0f} % | {fnum(a['q50'], 2)} [{fnum(a['q25'], 2)}, {fnum(a['q75'], 2)}] | "
                     f"{fnum(b['q50'], 2)} [{fnum(b['q25'], 2)}, {fnum(b['q75'], 2)}] | {fnum(x['corr_fit_s']['spearman'], 2)} | "
                     f"{fnum(x['resid_rms']['q50'], 4)} | {fnum(x['resid_over_sfit']['q50'], 3)} |")
    L += ["", "## 5. Edge grouping (annotation density)", "",
          f"Canny on log luminance (thresholds {CANNY_LO} / {CANNY_HI} log units per px on the σ-scale gradient), crossing "
          f"points snapped to the nearest edge pixel within {SNAP:g} px (others are single-pair edges), joined when on the "
          "same 8-connected edge with along-edge distance ≤ g, chained. 'both' groups i and m points together; 'i' / 'm' "
          "regroup that type's points alone.", "",
          "| σ | g | pairs | scope | edges | pairs/edge mean | median | max | 1 | 2 | 3 | 4 | 5 | 6–10 | 11–20 | >20 | share on multi-pair edges | share on top 10 % edges |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for cs in CANNY_SIGMA:
        for g in GAPS:
            for scope in ("all",) + TYPES:
                x = S["edges"][f"cs{cs}_g{g}|{scope}"]
                L.append(f"| {cs} | {g} | {x['n_pairs']} | {TYPE_NAME[scope]} | {x['n_edges']} | {x['mean']:.2f} | {x['median']:g} | {x['max']} | "
                         + " | ".join(str(v) for v in x["hist"].values())
                         + f" | {100 * x['share_pairs_on_multi_pair_edges']:.1f} % | {100 * x['top10pct_share_pairs']:.1f} % "
                         f"({x['top10pct_edges']} edges; cut at {x['top10pct_cut_count']} pairs, {x['n_edges_at_cut']} edges there) |")
    L += [""]
    for cs in CANNY_SIGMA:
        x = S["edges"][f"cs{cs}|snap"]
        e = S["edges"][f"cs{cs}_g10|all"]
        L.append(f"σ {cs}: {100 * e['share_on_edge']:.1f} % of crossing points within {SNAP:g} px of an edge (snap distance median "
                 f"{fnum(x['snap_px']['q50'], 2)} px); edges holding both types (g 10 / 20 / 40): "
                 + " / ".join(str(S['edges'][f'cs{cs}_g{g}|all']['mixed_type_edges']) for g in GAPS) + ".")
    L += ["", "## Files", "", "- `pairs.csv`: one row per pair (columns listed in the script's `write`): s, 0.30/s, crossing point, per "
          "cell (h, k) σ_b (a) at σ_f 1 and 2, σ_b (b), s_fit, x0, residual RMS, flags; pair flags; edge id per (σ, g) for both "
          "types grouped together and for each type alone.",
          "- `summary.json`: every number above, per-image distributions and correlations for every estimator and cell, joint "
          "tables for every cell, per-image edge counts.", "- `per_image.md`: per image and type, median [IQR] σ_b and Spearman(s, σ_b).",
          "- `profiles.npz`: the log-luminance profiles (key 'image|pair id|cell', step 0.25 px from −h).", "",
          "Inputs: annotation SHA-256 per image and config SHA-256 in summary.json → provenance."]
    (OUT / "README.md").write_text("\n".join(L) + "\n")
    # per image
    P = ["# σ_b per image and type (median [IQR], n ok / n, Spearman(s, σ_b))", ""]
    for lab, cn, _, _ in ests:
        P += [f"## {lab}, {cn}", "", "| image | type | n ok / n | median [IQR] | Spearman |", "|---|---|---|---|---|"]
        for stem in val:
            for t in TYPES:
                x = S["blur"][f"{lab} | {cn}"]["per_image"][f"{stem}|{t}"]
                d = x["dist"]
                P.append(f"| {stem} | {t} | {d['n']} / {x['n']} | {fnum(d['q50'], 2)} [{fnum(d['q25'], 2)}, {fnum(d['q75'], 2)}] | "
                         f"{fnum(x['corr_s']['spearman'], 2)} |")
        P.append("")
    (OUT / "per_image.md").write_text("\n".join(P) + "\n")


if __name__ == "__main__":
    main()
