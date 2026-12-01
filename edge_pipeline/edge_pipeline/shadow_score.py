"""Phase 8e Part C (parallel): the combined shadow-vs-material score (METRICS.md "Phase 8e (parallel)"). Features are
label-free; the models are trained on shadow pairs (i, y = 0) vs lightness-like material pairs (m, y = 1).

Features (the same ten for a pair and for a region-builder boundary; NaN = missing):
  match    |s − ρ|: s the pair-scale along-n step (pair: the pair code's patch medians; boundary: the median of the Q2
           darkening points within 4 px of its Γ), ρ the image's shadow depth (Q2, K = 1)
  margin   corrected bound: dark·n̄ + |ρ| − anchor_med (pair: dark patch median; boundary: the darker unit's robust level;
           anchor_med = Q2's per-image anchor along the median ISD, for both)
  r42, r82, peak   edge softness (8c): medians of |s(4)|/|s(2)|, |s(8)|/|s(2)|, the σ of the largest median |s(σ)| over
           the step pixels within 3 px of the pair's edge point / within 2 px of the boundary's Γ
  angle    the ISD angle from grey (pair n̄ / the two units' n̄)
  D        the median material strength mat.fine_D over the crossing step contour's pixels (the contour holding most of
           those step pixels; contours = step.raw components ≥ 16 px)
  dZ       the median DA3 depth discontinuity |geom.depth_dZ| (network resolution, nearest-upsampled) over that contour
  length   log(1 + the contour's pixel count)
  nostep   1 if no step pixel lies within 3 px of the edge point (pair) / 2 px of Γ (boundary), else 0
Models: L2 logistic regression (features standardised by training mean / SD over non-missing values, missing → 0, plus
missing indicators for match, the softness group and the contour group; C = 1) and gradient-boosted trees (numpy:
100 trees, depth 3, learning rate 0.1, ≥ 20 samples per leaf, L2 leaf penalty 1, 32 quantile bins per feature; missing →
the training median, plus the same indicators).
"""

from __future__ import annotations

import json

import numpy as np

from . import cues as CU

FEATURES = ("match", "margin", "r42", "r82", "peak", "angle", "D", "dZ", "length", "nostep")
# Phase 8f score v2: the crossing contour's darkening consistency, normal change, shape and occlusion coincidence
V2_NEW = ("mad", "share05", "normal_change", "closedness", "curvature", "tortuosity", "occl")
FEATURES_V2 = FEATURES + V2_NEW
GROUPS = dict(miss_match=("match",), miss_soft=("r42", "r82", "peak"), miss_contour=("D", "dZ", "length"),
              miss_consistency=("mad", "share05"), miss_normal=("normal_change",))
G3 = np.ones(3) / np.sqrt(3)


# ---------------------------------------------------------------- image context
class Context:
    def __init__(self, ev, rho):
        raw = ev.get("step.raw")
        self.H, self.W = raw.shape
        self.raw = raw
        self.lab, ids = CU.contours(raw)
        self.a2, self.a4, self.a8 = ev.get("step.abs_s2"), ev.get("step.abs_s4"), ev.get("step.abs_s8")
        fD = ev.get("mat.fine_D")
        dz = np.abs(ev.get("geom.depth_dZ").astype(np.float64))
        h, w = dz.shape
        dz = dz[(np.arange(self.H) * h // self.H)][:, (np.arange(self.W) * w // self.W)]
        flat = self.lab.ravel()
        order = np.argsort(flat, kind="stable")
        fl = flat[order]
        self.cinfo = {}
        for k in ids:
            a, b = np.searchsorted(fl, k), np.searchsorted(fl, k, side="right")
            px = order[a:b]
            d_ = dz.ravel()[px]
            d_ = d_[np.isfinite(d_)]
            self.cinfo[int(k)] = (float(np.median(fD.ravel()[px])), float(np.median(d_)) if len(d_) else float("nan"), int(len(px)))
        self.rho, self.anchor = rho["rho"], rho["anchor"]
        P = rho["pts"]
        dark = P["depth"] < 0
        self.pts_rc = np.c_[P["pr"][dark], P["pc"][dark]].astype(float)
        self.pts_d = P["depth"][dark]

    def contour_feats(self, rr, cc):
        cl = self.lab[rr, cc] if len(rr) else np.zeros(0, int)
        cl = cl[cl > 0]
        if not len(cl):
            return dict(D=float("nan"), dZ=float("nan"), length=float("nan"))
        D, dZ, n = self.cinfo[int(np.bincount(cl).argmax())]
        return dict(D=D, dZ=dZ, length=float(np.log1p(n)))

    def soft(self, rr, cc):
        f = CU.profile_features(self.a2, self.a4, self.a8, rr, cc)
        return dict(r42=f["p_r42"], r82=f["p_r82"], peak=f["p_peak"], nostep=float(len(rr) == 0))


def pair_features(ctx: Context, pr, s_par, dark, nbar):
    """pr: the pair (q, edge_pos); s_par, dark (dark patch median), nbar: the pair code's values."""
    q = pr["q"]
    ar, ac, br, bc = (float(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
    L = float(np.hypot(br - ar, bc - ac))
    u = np.array([br - ar, bc - ac]) / max(L, 1e-9)
    er, ec = ar + pr["edge_pos"] * u[0], ac + pr["edge_pos"] * u[1]
    rr, cc = CU.disc_pixels(ctx.raw, er, ec, 3.0)
    f = dict(match=abs(s_par - ctx.rho) if np.isfinite(ctx.rho) else float("nan"),
             margin=float(dark @ nbar) + abs(ctx.rho) - ctx.anchor if np.isfinite(ctx.rho) else float("nan"),
             angle=float(np.degrees(np.arccos(np.clip(nbar @ G3, -1, 1)))))
    return f | ctx.soft(rr, cc) | ctx.contour_feats(rr, cc)


def boundary_features(ctx: Context, gamma_px, st_u, st_v, tree=None):
    """gamma_px: (k, 2) Γ pixels of the unit edge; st_u, st_v: the two units' statistics (regions.Stats)."""
    from scipy.spatial import cKDTree
    f = {}
    if len(ctx.pts_d):
        tr = tree if tree is not None else cKDTree(ctx.pts_rc)
        hits = sorted({j for h in tr.query_ball_point(gamma_px.astype(float), 4.0) for j in h})
        f["match"] = abs(float(np.median(ctx.pts_d[hits])) - ctx.rho) if hits and np.isfinite(ctx.rho) else float("nan")
    else:
        f["match"] = float("nan")
    if st_u.n and st_v.n:
        n = st_u.isd + st_v.isd
        n = n / max(np.linalg.norm(n), 1e-12)
        dark = st_u if st_u.level.mean() <= st_v.level.mean() else st_v
        f["margin"] = float(dark.level @ n) + abs(ctx.rho) - ctx.anchor if np.isfinite(ctx.rho) else float("nan")
        f["angle"] = float(np.degrees(np.arccos(np.clip(n @ G3, -1, 1))))
    else:
        f["margin"] = f["angle"] = float("nan")
    m = np.zeros((ctx.H, ctx.W), bool)
    m[gamma_px[:, 0], gamma_px[:, 1]] = True
    from .policy import dist_to
    near = (dist_to(m) <= 2.0) & ctx.raw
    rr, cc = np.nonzero(near)
    return f | ctx.soft(rr, cc) | ctx.contour_feats(rr, cc)


# ---------------------------------------------------------------- design matrices
def raw_matrix(feats: list[dict], names=FEATURES) -> np.ndarray:
    return np.array([[f.get(k, np.nan) for k in names] for f in feats], float)


def indicator_names(names=FEATURES):
    return [g for g, cols in GROUPS.items() if all(c in names for c in cols)]


def indicators(V, names=FEATURES):
    names = list(names)
    cols = [np.isnan(V[:, [names.index(c) for c in GROUPS[g]]]).any(1).astype(float) for g in indicator_names(names)]
    return np.stack(cols, 1)


def lr_design(V, stats=None, names=FEATURES):
    if stats is None:
        mu, sd = np.nanmean(V, 0), np.nanstd(V, 0)
        stats = (np.nan_to_num(mu), np.where(np.nan_to_num(sd) > 0, np.nan_to_num(sd), 1.0))
    Z = np.nan_to_num((V - stats[0]) / stats[1], nan=0.0)
    return np.c_[Z, indicators(V, names)], stats


def gbt_design(V, med=None, names=FEATURES):
    if med is None:
        med = np.nan_to_num(np.nanmedian(V, 0))
    Z = np.where(np.isnan(V), med, V)
    return np.c_[Z, indicators(V, names)], med


# ---------------------------------------------------------------- gradient-boosted trees (numpy)
GBT = dict(n_trees=100, depth=3, lr=0.1, min_leaf=20, lam=1.0, n_bins=32)


def _bins(X, n_bins):
    return [np.unique(np.quantile(X[:, j], np.linspace(0, 1, n_bins + 1)[1:-1])) for j in range(X.shape[1])]


def _build(Xb, g, h, idx, depth, prm, gains):
    G, Hs = g[idx].sum(), h[idx].sum()
    leaf = dict(value=float(-G / (Hs + prm["lam"])))
    if depth == 0 or len(idx) < 2 * prm["min_leaf"]:
        return leaf
    best = None
    for j in range(Xb.shape[1]):
        b = Xb[idx, j]
        nb = int(b.max()) + 1
        gl = np.cumsum(np.bincount(b, weights=g[idx], minlength=nb))[:-1]
        hl = np.cumsum(np.bincount(b, weights=h[idx], minlength=nb))[:-1]
        cl = np.cumsum(np.bincount(b, minlength=nb))[:-1]
        ok = (cl >= prm["min_leaf"]) & (len(idx) - cl >= prm["min_leaf"])
        if not ok.any():
            continue
        gain = gl ** 2 / (hl + prm["lam"]) + (G - gl) ** 2 / (Hs - hl + prm["lam"]) - G ** 2 / (Hs + prm["lam"])
        gain = np.where(ok, gain, -np.inf)
        t = int(np.argmax(gain))
        if best is None or gain[t] > best[0]:
            best = (float(gain[t]), j, t)
    if best is None or best[0] <= 0:
        return leaf
    gains[best[1]] += best[0]
    left = idx[Xb[idx, best[1]] <= best[2]]
    right = idx[Xb[idx, best[1]] > best[2]]
    return dict(feat=best[1], thr_bin=best[2], left=_build(Xb, g, h, left, depth - 1, prm, gains),
                right=_build(Xb, g, h, right, depth - 1, prm, gains))


def _pred_tree(t, Xb):
    out = np.empty(len(Xb))
    stack = [(t, np.arange(len(Xb)))]
    while stack:
        node, idx = stack.pop()
        if "value" in node:
            out[idx] = node["value"]
            continue
        m = Xb[idx, node["feat"]] <= node["thr_bin"]
        stack += [(node["left"], idx[m]), (node["right"], idx[~m])]
    return out


def fit_gbt(X, y, prm=GBT):
    edges = _bins(X, prm["n_bins"])
    Xb = np.stack([np.searchsorted(e, X[:, j], side="right") for j, e in enumerate(edges)], 1)
    p0 = np.clip(y.mean(), 1e-6, 1 - 1e-6)
    F = np.full(len(y), np.log(p0 / (1 - p0)))
    trees, gains = [], np.zeros(X.shape[1])
    for _ in range(prm["n_trees"]):
        p = 1 / (1 + np.exp(-F))
        t = _build(Xb, p - y, p * (1 - p), np.arange(len(y)), prm["depth"], prm, gains)
        trees.append(t)
        F += prm["lr"] * _pred_tree(t, Xb)
    return dict(edges=[e.tolist() for e in edges], init=float(np.log(p0 / (1 - p0))), trees=trees, lr=prm["lr"], gains=gains.tolist())


def predict_gbt(model, X):
    Xb = np.stack([np.searchsorted(np.array(e), X[:, j], side="right") for j, e in enumerate(model["edges"])], 1)
    F = np.full(len(X), model["init"])
    for t in model["trees"]:
        F += model["lr"] * _pred_tree(t, Xb)
    return F


# ---------------------------------------------------------------- one trained model (either kind)
def fit(kind, V, y, names=FEATURES):
    extra = {} if tuple(names) == FEATURES else dict(names=list(names))    # 8e model files carry no names (v1)
    if kind == "lr":
        X, st = lr_design(V, names=names)
        w, b = CU.fit_logistic(X, y, 1.0)
        return dict(kind="lr", mu=st[0].tolist(), sd=st[1].tolist(), w=w.tolist(), b=float(b), **extra)
    X, med = gbt_design(V, names=names)
    return dict(kind="gbt", med=med.tolist(), model=fit_gbt(X, y), **extra)


def score(m, V):
    names = tuple(m.get("names", FEATURES))
    if m["kind"] == "lr":
        X, _ = lr_design(V, (np.array(m["mu"]), np.array(m["sd"])), names)
        return X @ np.array(m["w"]) + m["b"]
    X, _ = gbt_design(V, np.array(m["med"]), names)
    return predict_gbt(m["model"], X)


def importances(m):
    names = list(m.get("names", FEATURES)) + indicator_names(tuple(m.get("names", FEATURES)))
    if m["kind"] == "lr":
        return dict(zip(names, np.abs(m["w"]).tolist()))
    g = np.array(m["model"]["gains"])
    return dict(zip(names, (g / max(g.sum(), 1e-12)).tolist()))


def load_model_file(path):
    return json.loads(open(path).read())


# ---------------------------------------------------------------- Phase 8f: score v2 contour features
class ContourV2:
    """Per crossing contour (the same step.raw contour numbering as Context and Q2's cache): darkening consistency over
    its Q2 points (MAD of the darkening depths; share within 0.5 of their median), normal change (median angle between
    the DA3 normals at each point's dark patch centre and its mirror on the bright side, network resolution, nearest),
    shape (closedness = the largest endpoint gap / pixel count, 0 for a loop; curvature = mean over every 4th pixel of
    λ2 / (λ1 + λ2) of the PCA of the contour pixels within 5 px; tortuosity = pixel count / (bounding-box diagonal + 1)),
    and occlusion coincidence (the share of its pixels within 2 px of geom depth_edge_mask, nearest-upsampled)."""

    def __init__(self, ev, rho, ctx: "Context"):
        from scipy import ndimage as ndi
        from scipy.spatial import cKDTree
        from .policy import dist_to
        H, W = ctx.H, ctx.W
        nh = ev.get("geom.n_hat").astype(np.float64)
        nv = ev.get("geom.normal_valid").astype(bool)
        h, w = nv.shape
        dem = ev.get("geom.depth_edge_mask").astype(bool)
        demf = dem[(np.arange(H) * h // H)][:, (np.arange(W) * w // W)]
        occ = dist_to(demf) <= 2.0 if demf.any() else np.zeros((H, W), bool)
        P = rho["pts"]
        dk = P["depth"] < 0
        pr, pc, dep, con = P["pr"][dk], P["pc"][dk], P["depth"][dk], P["contour"][dk]
        drr, dcc = P["dark_r"][dk], P["dark_c"][dk]
        nb_ok = 3 * 3
        lab = ctx.lab
        slices = ndi.find_objects(lab)
        self.f = {}
        for cid in ctx.cinfo:
            sl = slices[cid - 1]
            rr, cc = np.nonzero(lab[sl] == cid)
            rr, cc = rr + sl[0].start, cc + sl[1].start
            n = len(rr)
            m = np.zeros((sl[0].stop - sl[0].start + 2, sl[1].stop - sl[1].start + 2), np.int32)
            m[rr - sl[0].start + 1, cc - sl[1].start + 1] = 1
            nbr = ndi.convolve(m, np.ones((3, 3), np.int32), mode="constant")[rr - sl[0].start + 1, cc - sl[1].start + 1] - 1
            ends = np.flatnonzero(nbr == 1)
            if len(ends) < 2:
                closed = 0.0
            else:
                E = np.c_[rr[ends], cc[ends]].astype(float)
                d = np.sqrt(((E[:, None] - E[None]) ** 2).sum(-1)).max()
                closed = float(d / n)
            tree = cKDTree(np.c_[rr, cc].astype(float))
            curv = []
            for j in range(0, n, 4):
                idx = tree.query_ball_point([rr[j], cc[j]], 5.0)
                if len(idx) >= 3:
                    Q = np.c_[rr[idx], cc[idx]].astype(float)
                    ev_ = np.linalg.eigvalsh(np.cov(Q.T))
                    curv.append(float(ev_[0] / max(ev_.sum(), 1e-12)))
            diag = float(np.hypot(rr.max() - rr.min(), cc.max() - cc.min()))
            sel = con == cid
            f = dict(closedness=closed, curvature=float(np.mean(curv)) if curv else float("nan"), tortuosity=float(n / (diag + 1.0)),
                     occl=float(occ[rr, cc].mean()))
            if sel.sum() >= 1:
                x = dep[sel]
                med = float(np.median(x))
                f["mad"] = float(np.median(np.abs(x - med)))
                f["share05"] = float(np.mean(np.abs(x - med) <= 0.5))
                ang = []
                for a, b, r0, c0 in zip(drr[sel], dcc[sel], pr[sel], pc[sel]):
                    br, bc = int(np.clip(2 * r0 - a, 0, H - 1)), int(np.clip(2 * c0 - b, 0, W - 1))
                    ra, ca, rb, cb = a * h // H, b * w // W, br * h // H, bc * w // W
                    if nv[ra, ca] and nv[rb, cb]:
                        u, v = nh[ra, ca], nh[rb, cb]
                        ang.append(float(np.degrees(np.arccos(np.clip(u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-12), -1, 1)))))
                f["normal_change"] = float(np.median(ang)) if ang else float("nan")
            else:
                f |= dict(mad=float("nan"), share05=float("nan"), normal_change=float("nan"))
            self.f[cid] = f

    def of(self, ctx: "Context", rr, cc):
        cl = ctx.lab[rr, cc] if len(rr) else np.zeros(0, int)
        cl = cl[cl > 0]
        if not len(cl):
            return {k: float("nan") for k in V2_NEW}
        return dict(self.f[int(np.bincount(cl).argmax())])


def pair_features_v2(ctx: "Context", v2: ContourV2, pr, s_par, dark, nbar):
    f = pair_features(ctx, pr, s_par, dark, nbar)
    q = pr["q"]
    ar, ac, br, bc = (float(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
    L = float(np.hypot(br - ar, bc - ac))
    u = np.array([br - ar, bc - ac]) / max(L, 1e-9)
    rr, cc = CU.disc_pixels(ctx.raw, ar + pr["edge_pos"] * u[0], ac + pr["edge_pos"] * u[1], 3.0)
    return f | v2.of(ctx, rr, cc)


def contour_features(ctx: "Context", v2: ContourV2 | None, point_levels: dict):
    """Per step contour (all of them, annotated or not): the pair features at contour level. match = |median darkening
    depth − ρ|, margin = median over its darkening Q2 points of dark·n̄ + |ρ| − anchor_med, angle = median ISD angle of
    those points (point_levels: contour id -> list of (dark (3,), n̄ (3,), s)); softness over all its pixels; D, dZ, length;
    nostep 0; v2: ContourV2's values."""
    from scipy import ndimage as ndi
    slices = ndi.find_objects(ctx.lab)
    out = {}
    for cid, (D, dZ, n) in ctx.cinfo.items():
        sl = slices[cid - 1]
        rr, cc = np.nonzero(ctx.lab[sl] == cid)
        rr, cc = rr + sl[0].start, cc + sl[1].start
        pl = point_levels.get(cid, [])
        f = dict(D=D, dZ=dZ, length=float(np.log1p(n)), nostep=0.0)
        soft = CU.profile_features(ctx.a2, ctx.a4, ctx.a8, rr, cc)
        f |= dict(r42=soft["p_r42"], r82=soft["p_r82"], peak=soft["p_peak"])
        if pl and np.isfinite(ctx.rho):
            s = np.array([x[2] for x in pl])
            f["match"] = abs(float(np.median(s)) - ctx.rho)
            f["margin"] = float(np.median([float(d @ nb) + abs(ctx.rho) - ctx.anchor for d, nb, _ in pl]))
            f["angle"] = float(np.median([np.degrees(np.arccos(np.clip(nb @ G3, -1, 1))) for _, nb, _ in pl]))
        else:
            f |= dict(match=float("nan"), margin=float("nan"),
                      angle=float(np.median([np.degrees(np.arccos(np.clip(nb @ G3, -1, 1))) for _, nb, _ in pl])) if pl else float("nan"))
        if v2 is not None:
            f |= v2.f[cid]
        out[cid] = f
    return out
