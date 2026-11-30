"""Weight-level evaluation harness on bundles (docs/METRICS.md; DECISIONS.md 2026-11-27, Phase 3 review rulings).

Per image it scores a w map (the bundle's w, or an attribution arm's) against labelled pairs (labels.py):
  legacy_cells    legacy_illum_only: the body of armb2.cells_of (copied, marked), with its w_illum replaced by the
                  bundle's T(R_i) and its mask by the illumination node set {a = 1}. Parity only.
  combined_cells  the combined metric on final w: relaxed set Z_w = {w < 0.5}, 8-components, component length
                  l(C) = Zhang-Suen skeleton pixel count + c * free ends, long(x) = [l(C(x)) >= 16], 0 outside Z_w.
Aggregation: |s(4)|-weighted (descriptor w4) and unweighted ratio-of-sums, image bootstrap (2000, default_rng(0), one
index matrix per run, paired across arms), D(lambda) = d_recall - lambda * d_conf_long.
C_END is the end correction c, fixed by the label-free calibration (tools/phase4_calibrate.py) and recorded in
DECISIONS.md before any labelled comparison; combined_cells refuses to run while it is None.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from . import policy as PO
from . import sources as SRC
from .config import from_dict

ST8 = np.ones((3, 3), bool)
L_MIN = 16
C_END = 0.0                  # calibrated 2026-11-27 (tools/phase4_calibrate.py; DECISIONS.md), before any labelled comparison
C_GRID = tuple(np.arange(0, 8.0001, 0.25).round(2).tolist())
N_BOOT = 2000
LAMBDAS = (0.25, 0.5)
FORMS = {                    # name: (pair types, cell key)
    "recall_pf": (("i", "b"), "wrel"),
    "conf_long_pf": (("m",), "wrel_long"),
    "recall_cont": (("i", "b"), "relax"),
    "conf_long_cont": (("m",), "relax_long"),
}
LEGACY_FORMS = FORMS | {"harm_pf": (("m",), "harm")}
D_PAIRS = {"pf": ("recall_pf", "conf_long_pf"), "cont": ("recall_cont", "conf_long_cont")}


class HarnessError(ValueError):
    pass


def _frozen():
    SRC.ie_path()
    import contours as CT
    import major_edges as MJ
    import validation as V
    return CT, MJ, V


# ---------------------------------------------------------------- the illumination node set from a bundle
def policy_config(bundle) -> PO.PolicyConfig:
    return from_dict(PO.PolicyConfig, bundle.provenance["config"]["policy"], "policy")


def illum_node_set(bundle) -> np.ndarray:
    """{a = 1} recomputed from the bundle graph and the policy recorded in its provenance. Refused unless a is binary
    and the EDT path on that set reproduces the bundle's w_illum_term bit for bit."""
    cfg = policy_config(bundle)
    g, wc = bundle.graph, cfg.weight
    from .aux_inputs import policy_aux, set_of
    aux = policy_aux(cfg, set_of(bundle.stem), bundle.stem, g) if (cfg.band != "fixed" or cfg.extra_material) else None
    a, _ = PO.illum_a(g, cfg, aux)
    if not np.all((a == 0) | (a == 1)):
        raise HarnessError(f"{bundle.stem}: a is not binary; legacy_illum_only is undefined")
    m = g.raster(a == 1, False, bool)
    t = PO.transfer(PO.illum_R(g, a, cfg, aux, "edt"), wc.gammas()[0], wc.w_min)
    if not np.array_equal(t, bundle.w_illum_term):
        raise HarnessError(f"{bundle.stem}: T(R_i) of the recomputed node set differs from the bundle's w_illum_term")
    return m


def nearest_long(mask: np.ndarray) -> np.ndarray:
    """Contour-length rule per pixel: the nearest pixel of mask lies on an 8-connected component of >= 16 px
    (armb2.cells_of's nl, major_edges.long_only)."""
    _, MJ, _ = _frozen()
    lg = MJ.long_only(mask, L_MIN)
    if not mask.any():
        return np.zeros(mask.shape, bool)
    _, (ir, ic) = ndi.distance_transform_edt(~mask, return_indices=True)
    return lg[ir, ic]


# ---------------------------------------------------------------- legacy_illum_only
def legacy_cells(mask: np.ndarray, wi: np.ndarray, gw: np.ndarray, pairs: list[dict]) -> dict:
    _, _, V = _frozen()
    # ---- copied from armb2.cells_of (unchanged except: wi is given (the bundle's T(R_i)), not CV.w_illum(mask); the
    #      descriptor and pair are carried by each pairs entry; the nearest-index bookkeeping it returns is dropped)
    nl = nearest_long(mask)
    c = {}
    for p in pairs:
        zr, zc, _, _ = V.band(p["q"], mask.shape, p["edge_pos"])
        w_, n_l, g_ = wi[zr, zc].astype(np.float64), nl[zr, zc], gw[zr, zc] >= 0.5
        rel = w_ < 0.5
        c[p["t"]] = dict(type=p["type"], w4=p["w4"], wrel=bool(rel.any()), wrel_long=bool((rel & n_l).any()),
                         harm=bool((rel & g_).any()),
                         relax=float(np.mean(1 - w_)) if len(w_) else 0.0,
                         relax_long=float(np.mean((1 - w_) * n_l)) if len(w_) else 0.0)
    # ---- end of copied block
    return c


# ---------------------------------------------------------------- combined
def skeleton_components(Z: np.ndarray):
    """(labels, n, skeleton pixel count per label, free ends per label), label 0 = background. Free end: a skeleton
    pixel with exactly one 8-neighbour in the skeleton; an isolated skeleton pixel counts as two."""
    CT, _, _ = _frozen()
    lab, n = ndi.label(Z, structure=ST8)
    if not n:
        return lab, 0, np.zeros(1), np.zeros(1)
    sk = CT.thin(Z)
    if np.any(sk & ~Z):
        raise HarnessError("skeleton outside the relaxed set")
    nb = ndi.convolve(sk.astype(np.int32), np.ones((3, 3), np.int32), mode="constant") - sk.astype(np.int32)
    ends = np.where(nb == 1, 1, np.where(nb == 0, 2, 0))
    ls = lab[sk]
    cnt = np.bincount(ls, minlength=n + 1).astype(np.float64)
    e = np.bincount(ls, weights=ends[sk], minlength=n + 1).astype(np.float64)
    return lab, n, cnt, e


def long_map(Z: np.ndarray, c: float, comps=None) -> np.ndarray:
    lab, n, cnt, e = comps if comps is not None else skeleton_components(Z)
    if not n:
        return np.zeros(Z.shape, bool)
    lg = (cnt + float(c) * e) >= L_MIN
    lg[0] = False
    return lg[lab] & Z


def end_correction(c: float | None) -> float:
    c = C_END if c is None else c
    if c is None:
        raise HarnessError("C_END is not set: run the calibration and record c in DECISIONS.md first")
    return float(c)


def contour_long_on(Z: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Diagnostic length rule (Phase 4 review ruling 1; never for adoption): x in Z is long iff its nearest illumination
    node pixel lies on an 8-connected node piece of >= 16 px. All False without illumination nodes."""
    return Z & nearest_long(mask)


def combined_cells(w: np.ndarray, pairs: list[dict], c: float | None = None, t_i: np.ndarray | None = None,
                   t_g: np.ndarray | None = None, long_rule: np.ndarray | None = None) -> dict:
    """The combined metric's cells on w. With t_i and t_g, each relaxed pair also gets its source (descriptive): "illum"
    when every relaxed zone pixel has T_i < 0.5 <= T_g, "geom" when every one has T_g < 0.5 <= T_i, else "mixed".
    long_rule replaces the merged-band long map (diagnostics only, e.g. contour_long_on)."""
    _, _, V = _frozen()
    Z = w < 0.5
    lg = long_map(Z, end_correction(c)) if long_rule is None else (long_rule & Z)
    out = {}
    for p in pairs:
        zr, zc, _, _ = V.band(p["q"], w.shape, p["edge_pos"])
        w_, l_ = w[zr, zc].astype(np.float64), lg[zr, zc]
        rel = w_ < 0.5
        cell = dict(type=p["type"], w4=p["w4"], wrel=bool(rel.any()), wrel_long=bool((rel & l_).any()),
                    relax=float(np.mean(1 - w_)) if len(w_) else 0.0,
                    relax_long=float(np.mean((1 - w_) * l_)) if len(w_) else 0.0)
        if t_i is not None and rel.any():
            i_, g_ = t_i[zr, zc][rel] < 0.5, t_g[zr, zc][rel] < 0.5
            cell["source"] = "illum" if np.all(i_ & ~g_) else "geom" if np.all(g_ & ~i_) else "mixed"
        out[p["t"]] = cell
    return out


# ---------------------------------------------------------------- calibration of c (label-free)
def calibration_components(bundle) -> dict:
    """Per 8-component of Z_i = {T(R_i) < 0.5}: skeleton count, free ends, and its pixels split by the contour-length
    rule (nearest illumination node on a >= 16 px contour) into long / short."""
    Z = bundle.w_illum_term < 0.5
    mask = illum_node_set(bundle)
    nl = nearest_long(mask)
    lab, n, cnt, e = skeleton_components(Z)
    p_long = np.bincount(lab[Z & nl], minlength=n + 1)[1:]
    p_short = np.bincount(lab[Z & ~nl], minlength=n + 1)[1:]
    return dict(cnt=cnt[1:], ends=e[1:], p_long=p_long, p_short=p_short)


def calibration_agreement(comps: list[dict], grid=C_GRID) -> list[dict]:
    cnt = np.concatenate([d["cnt"] for d in comps])
    e = np.concatenate([d["ends"] for d in comps])
    pl = np.concatenate([d["p_long"] for d in comps]).astype(np.float64)
    ps = np.concatenate([d["p_short"] for d in comps]).astype(np.float64)
    tot = pl.sum() + ps.sum()
    out = []
    for c in grid:
        lg = (cnt + c * e) >= L_MIN
        out.append(dict(c=float(c), agree=float((np.where(lg, pl, ps)).sum() / tot),
                        skel_long_contour_short=float(ps[lg].sum() / tot), skel_short_contour_long=float(pl[~lg].sum() / tot),
                        components=int(len(cnt)), comp_long=int(lg.sum())))
    return out


def choose_c(table: list[dict]) -> float:
    best = max(r["agree"] for r in table)
    return min(r["c"] for r in table if r["agree"] == best)


# ---------------------------------------------------------------- aggregation
def per_image(cells_by_image: list[dict], forms=FORMS) -> dict:
    """{form: {"w": (n_img, 2) [num, den], "u": (n_img, 2)}} in image order."""
    out = {}
    for nm, (types, key) in forms.items():
        A = {"w": np.zeros((len(cells_by_image), 2)), "u": np.zeros((len(cells_by_image), 2))}
        for i, cells in enumerate(cells_by_image):
            for c in cells.values():
                if c["type"] in types:
                    x = float(c[key])
                    A["w"][i] += (c["w4"] * x, c["w4"])
                    A["u"][i] += (x, 1.0)
        out[nm] = A
    return out


def boot_index(n_images: int) -> np.ndarray:
    return np.random.default_rng(0).integers(0, n_images, (N_BOOT, n_images))


def _ratio(A, idx=None):
    if idx is None:
        return float(A[:, 0].sum() / A[:, 1].sum()) if A[:, 1].sum() else float("nan")
    X = A[idx].sum(1)
    return X[:, 0] / np.maximum(X[:, 1], 1e-12)


def ci(x) -> list[float]:
    return np.percentile(x, [2.5, 97.5]).tolist()


def rate_table(P: dict, idx: np.ndarray) -> dict:
    return {nm: {k: dict(value=_ratio(A[k]), ci95=ci(_ratio(A[k], idx)), n=int(A["u"][:, 1].sum())) for k in ("w", "u")}
            for nm, A in P.items()}


def delta_table(PA: dict, PB: dict, idx: np.ndarray) -> dict:
    """A - B on the same pairs (paired)."""
    return combo_table([(1.0, PA), (-1.0, PB)], idx)


def combo_table(terms: list, idx: np.ndarray) -> dict:
    """sum_k coef_k * M(arm_k) on the same pairs, with the same bootstrap draws for every arm (paired): per form and
    weighting, plus D(lambda) for pass/fail and continuous. A difference is [(1, A), (-1, B)]; the two-tag interaction
    is [(1, all), (-1, X only), (-1, Y only), (1, off)]."""
    out, boots = {}, {}
    P0 = terms[0][1]
    for nm in P0:
        out[nm] = {}
        for k in ("w", "u"):
            for _, P in terms:
                if not np.array_equal(P[nm][k][:, 1], P0[nm][k][:, 1]):
                    raise HarnessError(f"{nm}: arms scored on different pairs")
            val = float(sum(cf * _ratio(P[nm][k]) for cf, P in terms))
            bt = sum(cf * _ratio(P[nm][k], idx) for cf, P in terms)
            boots[(nm, k)] = (val, bt)
            out[nm][k] = dict(value=val, ci95=ci(bt))
    for dn, (r, cf) in D_PAIRS.items():
        if (r, "w") not in boots:
            continue
        for lam in LAMBDAS:
            out[f"D_{dn}_{lam}"] = {}
            for k in ("w", "u"):
                (vr, br), (vc, bc) = boots[(r, k)], boots[(cf, k)]
                out[f"D_{dn}_{lam}"][k] = dict(value=vr - lam * vc, ci95=ci(br - lam * bc))
    return out


def alone_allowed(module: str, tag: str) -> bool:
    """A change has an "alone" price (and an interaction row) only if it can exist independently: its resolver
    declares no prerequisite for it (Resolver.change_requires; Phase 4 review ruling 2)."""
    from .registry import get
    return not get(module).change_requires.get(tag)


def arm_valid(kept: set[tuple[str, str]]) -> bool:
    """An attribution arm (the set of (module, tag) changes kept) can exist only if every kept change's prerequisites
    are kept too. A comparison that uses an arm that cannot exist is void (Phase 4 review ruling 2): for H35-SB the
    "piece_drop only" arm, hence release leave-one-out, piece_drop alone and the interaction."""
    from .registry import get
    return all((m, r) in kept for m, t in kept for r in get(m).change_requires.get(t, ()))


def changed_cells(cA: list[dict], cB: list[dict]) -> dict:
    """Pairs whose pass/fail cell differs between two arms: recall (i + b, wrel) and confusion_long (m, wrel_long)."""
    n = {"recall_pf": {"i": 0, "b": 0, "gain": 0, "loss": 0}, "conf_long_pf": {"m": 0, "up": 0, "down": 0}}
    for a, b in zip(cA, cB):
        for t, x in a.items():
            y = b[t]
            if x["type"] in ("i", "b") and x["wrel"] != y["wrel"]:
                n["recall_pf"][x["type"]] += 1
                n["recall_pf"]["gain" if x["wrel"] else "loss"] += 1
            if x["type"] == "m" and x["wrel_long"] != y["wrel_long"]:
                n["conf_long_pf"]["m"] += 1
                n["conf_long_pf"]["up" if x["wrel_long"] else "down"] += 1
    return n
