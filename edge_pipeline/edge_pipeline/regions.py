"""Region builder spec v1 (DECISIONS.md 2026-11-27: Phase 3 review ruling 5, Phase 4c): S1 units -> boundary vote ->
constrained S2 merge -> material-loss masks. A loss input only; never the metrics B2 region source.

S1 units come from the cache tools/s1_worker.py writes (it runs in the ../edges env, which holds the frozen step functions
and scikit-image); `load_s1` checks the cache key against the current input files. Everything else runs here.

Boundary vote, on the region-adjacency graph of the units (4-adjacency):
  Gamma_uv  the pixels of the lower-id unit min(u, v) that have a 4-neighbour in the other unit (one pixel per boundary
            position; one-sided, so |Gamma_uv| measures boundary length in px)
  covered   a Gamma_uv pixel within r_b of a node with p_mat >= tau_mat (final graph labels, so piece_drop pixels, at
            p_mat 0, are not boundaries); also within r_b of an occlusion edge when depth_edges_bound_regions is on
  keep_split(u, v) iff covered >= L_min or covered / |Gamma_uv| >= phi
S2 merge (constrained agglomerative; deterministic):
  every keep_split pair is a cannot-link between the regions holding its units. Adjacent regions merge in ascending order
  of `region_distance` (ties by the regions' smallest unit ids); a merge is refused if it would violate a cannot-link, or
  (appearance veto) if the distance exceeds the material detector's lo threshold. Every merge and refusal is logged.
  A refused pair is reconsidered only after one of its regions changes.
Region statistics (OPEN items, as recorded in DECISIONS.md): core pixels = valid pixels (all channels in (0, sat)) not
within core_band_px of an S1 unit boundary (fallback: all valid pixels of the region when it has < min_core_px core
pixels); level = per-channel median of log-RGB over the core; ISD = unit(per-component median of the unit ISD map over
the core); covariance and mean noise variance of the core (additive sufficient statistics).
Masks (material loss only): band = pixels within band_px of an S2 boundary crack; small = regions below A_min_frac of the
image; sky = geometry sky_mask, nearest-upsampled; saturated = any channel >= sat_threshold.

Region builder v2 (Phase 8a Part A, DECISIONS.md "Phase 8a (parallel)"; source region_builder_v2): only the coverage rule
changes. A Γ_uv pixel p is covered iff some node with p_mat >= tau_mat lies within r_b of p (Euclidean, the v1 disk) AND
the angle between that node's material-contour orientation (export_fields mat.fine_theta, the fine pass's winning edge
NORMAL angle t in (x = col, y = row); contour = t + 90°) and Γ_uv's local tangent at p is <= theta_tol_deg. The tangent
is the principal axis (PCA) of the Γ_uv pixels within ± tangent_half_px (Chebyshev) of p, the same (u, v) pair only, so a
junction's other boundaries never enter it. Where it is undefined (< 2 pixels, or an isotropic spread) the v1 rule applies
at p. Everything else (S1, Γ_uv, keep_split, merge, masks) is spec v1; with theta_tol_deg = 90 v2 equals v1 exactly.

Region builder v3 (Phase 8b Part G; source region_builder_v3): only the S2 merge changes, to greedy additive edge
contraction on the RAG of the S1 units (`merge_gaec`): attraction A_uv = uncovered |Γ_uv| · max(0, 1 − d_uv / lo), repulsion
R_uv = covered (v1 rule), net cost A − beta·R; no hard cannot-links and no appearance veto. The rag's keep_split column
keeps v1's rule for reference only; the merge log holds merges only (outcome 0, with their net cost).
"""

from __future__ import annotations

import heapq
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from . import sources as SRC
from .hashing import array_sha256, file_sha256, obj_hash, to_plain
from .policy import RegionBuilderParams, dist_to

SOURCE = "region_builder_v1"
SOURCE_V2 = "region_builder_v2"
SOURCE_V3 = "region_builder_v3"
SOURCE_V4 = "region_builder_v4"
SOURCES = (SOURCE, SOURCE_V2, SOURCE_V3, SOURCE_V4)
V4_S1_ROOT = SRC.OUT / "phase8d_rev"
S1_ROOT = SRC.OUT / "regions"
OUTCOME = {"merge": 0, "cannot_link": 1, "appearance_veto": 2}


class RegionError(ValueError):
    pass


# ---------------------------------------------------------------- S1 cache
def s1_dir(h: float, area: int, root: Path = S1_ROOT) -> Path:
    return Path(root) / "s1" / f"h{h:g}_a{area}"


def load_s1(stem: str, prm: RegionBuilderParams, inputs: dict, root: Path | None = None) -> tuple[np.ndarray, dict]:
    """(units int32 (H, W), cache key). Refused unless the key's params and input SHA-256s match. root: default v1's
    caches, or the V1 caches when prm.s1_tau_g is set (Phase 8d)."""
    SRC.assert_allowed(stem)
    root = s1_root(prm) if root is None else root
    d = s1_dir(prm.h, prm.min_marker_area, root)
    key = json.loads((d / f"{stem}.json").read_text())
    want = dict(image=inputs["image"], raw=inputs["raw"], export=inputs["export"], geom=inputs["geom"])
    got = {k: key["inputs"][k] for k in want}
    if got != want:
        raise RegionError(f"{stem}: S1 cache inputs differ from the current files")
    if key["params"]["h"] != prm.h or key["params"]["min_marker_area"] != prm.min_marker_area or \
            key["params"].get("tau_g") != getattr(prm, "s1_tau_g", None):
        raise RegionError(f"{stem}: S1 cache params differ")
    if file_sha256(d / f"{stem}.npz") != key["units_npz_sha256"]:
        raise RegionError(f"{stem}: S1 units file differs from its key")
    with np.load(d / f"{stem}.npz") as z:
        units = z["units"].astype(np.int32)
    if units.min() < 1:
        raise RegionError(f"{stem}: S1 units must cover every pixel")
    return units, key


# ---------------------------------------------------------------- helpers
def crack_pixels(lab: np.ndarray) -> np.ndarray:
    """Pixels with a 4-neighbour of another label (both sides of every boundary)."""
    B = np.zeros(lab.shape, bool)
    dv = lab[1:, :] != lab[:-1, :]
    dh = lab[:, 1:] != lab[:, :-1]
    B[1:, :] |= dv
    B[:-1, :] |= dv
    B[:, 1:] |= dh
    B[:, :-1] |= dh
    return B


def upsample_nearest(m: np.ndarray, shape) -> np.ndarray:
    H, W = shape
    h, w = m.shape
    return m[(np.arange(H) * h // H)][:, (np.arange(W) * w // W)]


def rag(units: np.ndarray, covered_px: np.ndarray):
    """Edges (u < v) with |Gamma_uv| and covered counts; Gamma_uv = lower-id-unit pixels with a 4-neighbour in v."""
    W = units.shape[1]
    trip = []
    # horizontal neighbours (r, c) - (r, c + 1); vertical (r, c) - (r + 1, c)
    rr, cc = np.nonzero(units[:, :-1] != units[:, 1:])
    la, lb = units[rr, cc], units[rr, cc + 1]
    pa, pb = rr * W + cc, rr * W + cc + 1
    trip.append(np.c_[np.minimum(la, lb), np.maximum(la, lb), np.where(la < lb, pa, pb)])
    rr, cc = np.nonzero(units[:-1, :] != units[1:, :])
    la, lb = units[rr, cc], units[rr + 1, cc]
    pa, pb = rr * W + cc, (rr + 1) * W + cc
    trip.append(np.c_[np.minimum(la, lb), np.maximum(la, lb), np.where(la < lb, pa, pb)])
    T = np.unique(np.concatenate(trip).astype(np.int64), axis=0)          # unique (u, v, pixel)
    if not len(T):
        return np.zeros((0, 4), np.int64)
    cov = covered_px.ravel()[T[:, 2]].astype(np.int64)
    uv, inv = np.unique(T[:, :2], axis=0, return_inverse=True)
    gamma = np.bincount(inv.ravel(), minlength=len(uv))
    covered = np.bincount(inv.ravel(), weights=cov, minlength=len(uv)).astype(np.int64)
    return np.c_[uv, gamma, covered]


# ---------------------------------------------------------------- region statistics and distance
@dataclass
class Stats:
    idx: np.ndarray            # core pixel flat indices
    n: int
    level: np.ndarray          # (3,) median log-RGB
    isd: np.ndarray            # (3,) unit
    cov: np.ndarray            # (3, 3)
    noise: float               # 2 x mean per-pixel log variance (in-plane expected noise, as material_edges)
    s1: np.ndarray = field(default=None)       # sum p
    s2: np.ndarray = field(default=None)       # sum p p^T
    sv: float = 0.0            # sum var_log


class Image:
    """Per-image arrays the statistics read: log-RGB p, unit ISD u, per-pixel log variance, validity."""

    def __init__(self, img: np.ndarray, isd_unit: np.ndarray, noise_params, sat: float):
        I = img.astype(np.float64)
        self.H, self.W = I.shape[:2]
        self.valid = np.all((I > 0) & (I < sat), -1)
        self.p = np.log(np.maximum(I, 1.0)).reshape(-1, 3)
        self.u = isd_unit.astype(np.float64).reshape(-1, 3)
        var = np.stack([(g * I[..., c] + r2) / np.maximum(I[..., c], 1.0) ** 2 for c, (g, r2) in enumerate(noise_params)], -1).mean(-1)
        self.var = var.ravel()


def stats_of(im: Image, idx: np.ndarray) -> Stats:
    if len(idx) == 0:
        nan3 = np.full(3, np.nan)
        return Stats(idx, 0, nan3, nan3, np.full((3, 3), np.nan), float("nan"), np.zeros(3), np.zeros((3, 3)), 0.0)
    P = im.p[idx]
    lv = np.median(P, axis=0)
    u = np.median(im.u[idx], axis=0)
    u = u / max(np.linalg.norm(u), 1e-12)
    s1 = P.sum(0)
    s2 = P.T @ P
    sv = float(im.var[idx].sum())
    return _finish(idx, lv, u, s1, s2, sv)


def _finish(idx, lv, u, s1, s2, sv):
    n = len(idx)
    m = s1 / n
    cov = s2 / n - np.outer(m, m)
    return Stats(idx, n, lv, u, cov, 2.0 * sv / n, s1, s2, sv)


def merged_stats(im: Image, a: Stats, b: Stats) -> Stats:
    idx = np.concatenate([a.idx, b.idx])
    if len(idx) == 0:
        return stats_of(im, idx)
    P = im.p[idx]
    lv = np.median(P, axis=0)
    u = np.median(im.u[idx], axis=0)
    u = u / max(np.linalg.norm(u), 1e-12)
    return _finish(idx, lv, u, a.s1 + b.s1, a.s2 + b.s2, a.sv + b.sv)


def inplane_texture(st: Stats, n: np.ndarray) -> float:
    """T = tr(S) - n^T S n - expected in-plane noise, clipped at 0 (material_edges' T_s on a region)."""
    return max(float(np.trace(st.cov) - n @ st.cov @ n) - st.noise, 0.0)


def region_distance(a: Stats, b: Stats, prm: RegionBuilderParams) -> float:
    """ISD-aware level distance between two regions: the material detector's D_mu form on the regions' robust levels,
    D_mu = max(0, dperp - alpha |dpar|) / sqrt(floor^2 + (T_a + T_b) / 4), with n = unit(isd_a + isd_b), dpar = n . dm,
    dperp = |dm - dpar n|, dm = level_a - level_b. The shared function linking will reuse. inf if a region has no
    valid pixel. texture_term "none" drops T (floor only); "inplane_var" (v1) uses each region's in-plane variance."""
    if a.n == 0 or b.n == 0:
        return float("inf")
    n = a.isd + b.isd
    n = n / max(np.linalg.norm(n), 1e-12)
    dm = a.level - b.level
    dpar = float(n @ dm)
    dperp = float(np.sqrt(max(dm @ dm - dpar * dpar, 0.0)))
    T = (inplane_texture(a, n) + inplane_texture(b, n)) if prm.texture_term == "inplane_var" else 0.0
    return max(dperp - prm.alpha * abs(dpar), 0.0) / float(np.sqrt(prm.floor ** 2 + T / 4))


# ---------------------------------------------------------------- the builder
@dataclass
class RegionOutput:
    s1: np.ndarray             # int32 (H, W) unit ids 1..K
    s2: np.ndarray             # int32 (H, W) region ids 1..R
    rag: np.ndarray            # int64 (E, 5): u, v, |Gamma|, covered, keep_split
    merge_log: np.ndarray      # float64 (M, 5): step, rep_a, rep_b, distance, outcome (0 merge, 1 cannot_link, 2 veto)
    masks: dict                # band, small, sky, saturated: bool (H, W)
    params: dict
    s1_key: dict
    stats: dict
    v4_info: dict = field(default=None, repr=False)   # Phase 8d: repairs etc. (evaluation only; not hashed, not written)
    cannot_added: np.ndarray = field(default=None, repr=False)   # Phase 8d tiered: cannot-links added per rag row (V2 / V3)
    groups: np.ndarray = field(default=None, repr=False)         # Phase 8e Part D: group ids (H, W) from linking

    @property
    def group_ids(self) -> np.ndarray:
        return self.s2 if self.groups is None else self.groups

    def arrays(self) -> dict:
        a = {"region/s1_units": self.s1, "region/s2": self.s2, "region/rag": self.rag, "region/merge_log": self.merge_log}
        if self.cannot_added is not None:
            a["region/cannot_added"] = self.cannot_added
        if self.groups is not None:
            a["region/groups"] = self.groups
        a |= {f"region/mask/{k}": v for k, v in sorted(self.masks.items())}
        return a

    def content_hash(self) -> str:
        return obj_hash(dict(arrays={k: array_sha256(v) for k, v in sorted(self.arrays().items())}, params=self.params,
                             s1_key_units=self.s1_key.get("units_npz_sha256")))


# ---------------------------------------------------------------- v2 coverage (Phase 8a Part A)
def region_params(prm: RegionBuilderParams) -> dict:
    """The builder params written into the region output: v1 builds omit the v2 fields, so v1 hashes are unchanged."""
    from .policy import V2_FIELDS, V3_FIELDS, V4_FIELDS
    d = to_plain(prm)
    if prm.coverage == "v1":
        for k in V2_FIELDS:
            d.pop(k)
    if prm.merge_rule == "constrained":
        for k in V3_FIELDS:
            d.pop(k)
    elif prm.merge_rule == "tiered":
        d.pop("beta")
    if prm.merge_rule != "tiered":
        for k in V4_FIELDS:
            d.pop(k)
    if prm.s1_tau_g is None:
        d.pop("s1_tau_g")
    from .policy import V5_DEFAULTS
    for k, v in V5_DEFAULTS.items():
        if d.get(k) == v:
            d.pop(k)
    return d


def s1_root(prm: RegionBuilderParams) -> Path:
    """The S1 cache root: v1's, or the V1 caches of Phase 8d (outputs/phase8d_rev/s1_tg<tau_g>)."""
    return S1_ROOT if prm.s1_tau_g is None else V4_S1_ROOT / f"s1_tg{prm.s1_tau_g:g}"


def gamma_triples(units: np.ndarray) -> np.ndarray:
    """Unique (u, v, pixel) rows, u < v: the Γ_uv pixels (lower-id side, 4-adjacency), exactly as `rag` builds them."""
    W = units.shape[1]
    trip = []
    rr, cc = np.nonzero(units[:, :-1] != units[:, 1:])
    la, lb = units[rr, cc], units[rr, cc + 1]
    pa, pb = rr * W + cc, rr * W + cc + 1
    trip.append(np.c_[np.minimum(la, lb), np.maximum(la, lb), np.where(la < lb, pa, pb)])
    rr, cc = np.nonzero(units[:-1, :] != units[1:, :])
    la, lb = units[rr, cc], units[rr + 1, cc]
    pa, pb = rr * W + cc, (rr + 1) * W + cc
    trip.append(np.c_[np.minimum(la, lb), np.maximum(la, lb), np.where(la < lb, pa, pb)])
    return np.unique(np.concatenate(trip).astype(np.int64), axis=0)


def disk_offsets(r: float) -> list[tuple[int, int]]:
    """Integer offsets with Euclidean length <= r (the set dist_to(.) <= r reaches)."""
    R = int(np.floor(r))
    return [(dr, dc) for dr in range(-R, R + 1) for dc in range(-R, R + 1) if dr * dr + dc * dc <= r * r + 1e-9]


def gamma_tangent(T: np.ndarray, shape, half: int):
    """Per triple: the Γ_uv tangent angle phi in (x = col, y = row), radians, from the PCA of the same pair's Γ pixels within
    ± half (Chebyshev) of the pixel, and whether it is defined (>= 2 pixels and an anisotropic spread)."""
    H, W = shape
    _, e = np.unique(T[:, :2], axis=0, return_inverse=True)
    e = e.ravel().astype(np.int64)
    pix = T[:, 2]
    r, c = pix // W, pix % W
    key = e * (H * W) + pix
    skey = np.sort(key)
    n = np.zeros(len(T))
    sx, sy, sxx, syy, sxy = (np.zeros(len(T)) for _ in range(5))
    for dr in range(-half, half + 1):
        for dc in range(-half, half + 1):
            rr, cc = r + dr, c + dc
            ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
            k2 = e * (H * W) + rr * W + cc
            pos = np.minimum(np.searchsorted(skey, k2), len(skey) - 1)
            h = (ok & (skey[pos] == k2)).astype(np.float64)
            n += h
            sx += h * dc
            sy += h * dr
            sxx += h * dc * dc
            syy += h * dr * dr
            sxy += h * dc * dr
    mx, my = sx / n, sy / n
    cxx, cyy, cxy = sxx / n - mx * mx, syy / n - my * my, sxy / n - mx * my
    phi = 0.5 * np.arctan2(2 * cxy, cxx - cyy)
    defined = (n >= 2) & (np.hypot(cxx - cyy, 2 * cxy) > 1e-9)
    return phi, defined


def line_angle(phi: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Angle in [0, π/2] between a line at phi and the contour whose normal angle is `normal` (contour = normal + π/2)."""
    return np.abs(np.mod(phi - normal.astype(np.float64), np.pi) - np.pi / 2)


def covered_v2(T: np.ndarray, shape, mat: np.ndarray, theta: np.ndarray, prm: RegionBuilderParams,
               occlusion: np.ndarray | None = None, depth_on: bool = False):
    """Per triple: covered under the v2 rule, and the v1 rule (any node within r_b) for comparison. Returns (cov_v2,
    cov_v1, defined)."""
    H, W = shape
    pix = T[:, 2]
    r, c = pix // W, pix % W
    phi, defined = gamma_tangent(T, shape, prm.tangent_half_px)
    tol = np.deg2rad(prm.theta_tol_deg)
    near = np.zeros(len(T), bool)
    cov = np.zeros(len(T), bool)
    for dr, dc in disk_offsets(prm.r_b):
        rr, cc = r + dr, c + dc
        ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
        rr, cc = np.clip(rr, 0, H - 1), np.clip(cc, 0, W - 1)
        m = ok & mat[rr, cc]
        near |= m
        cov |= m & (line_angle(phi, theta[rr, cc]) <= tol + 1e-12)
    cov = np.where(defined, cov, near)
    if depth_on and occlusion is not None:
        occ = (dist_to(occlusion) <= prm.r_b).ravel()[pix]
        cov, near = cov | occ, near | occ
    return cov, near, defined


def rag_v2(units: np.ndarray, mat: np.ndarray, theta: np.ndarray, prm: RegionBuilderParams,
           occlusion: np.ndarray | None = None, depth_on: bool = False):
    """`rag` with the v2 coverage: (E, 4) rows u, v, |Γ_uv|, covered, plus label-free coverage counts."""
    T = gamma_triples(units)
    if not len(T):
        return np.zeros((0, 4), np.int64), {}
    cov, near, defined = covered_v2(T, units.shape, mat, theta, prm, occlusion, depth_on)
    uv, inv = np.unique(T[:, :2], axis=0, return_inverse=True)
    inv = inv.ravel()
    gamma = np.bincount(inv, minlength=len(uv))
    covered = np.bincount(inv, weights=cov.astype(np.int64), minlength=len(uv)).astype(np.int64)
    info = dict(n_gamma_px=int(len(T)), n_covered_v1_rule=int(near.sum()), n_covered_v2=int(cov.sum()),
                n_tangent_undefined=int((~defined).sum()), n_undefined_covered=int((~defined & near).sum()))
    return np.c_[uv, gamma, covered], info


def cannot_links(R: np.ndarray, prm: RegionBuilderParams) -> np.ndarray:
    """keep_split per RAG edge."""
    if not len(R):
        return np.zeros(0, bool)
    g, c = R[:, 2].astype(np.float64), R[:, 3].astype(np.float64)
    return (c >= prm.L_min) | (c / np.maximum(g, 1) >= prm.phi)


def covered_mask(mat: np.ndarray, occlusion: np.ndarray | None, prm: RegionBuilderParams, depth_on: bool) -> np.ndarray:
    cov = dist_to(mat) <= prm.r_b
    if depth_on and occlusion is not None:
        cov |= dist_to(occlusion) <= prm.r_b
    return cov


def unit_core(units: np.ndarray, im: Image, prm: RegionBuilderParams) -> dict[int, np.ndarray]:
    """Core flat indices per unit (valid, not within core_band_px of a unit crack); fallback to all valid pixels."""
    B = crack_pixels(units)
    core = im.valid & ~(dist_to(B) <= prm.core_band_px - 1) if B.any() else im.valid.copy()
    lab = units.ravel()
    K = int(units.max())
    order = np.argsort(lab, kind="stable")
    bounds = np.searchsorted(lab[order], np.arange(1, K + 2))
    cflat, vflat = core.ravel(), im.valid.ravel()
    out = {}
    for k in range(1, K + 1):
        px = order[bounds[k - 1]:bounds[k]]
        c = px[cflat[px]]
        out[k] = c if len(c) >= prm.min_core_px else px[vflat[px]]
    return out


def unit_stats(units: np.ndarray, im: Image, prm: RegionBuilderParams) -> dict[int, Stats]:
    core = unit_core(units, im, prm)
    return {k: stats_of(im, core[k]) for k in range(1, int(units.max()) + 1)}


def merge(units: np.ndarray, R: np.ndarray, keep: np.ndarray, im: Image, prm: RegionBuilderParams, base: dict | None = None):
    """Constrained agglomerative merge. Returns (unit -> region representative array, merge log, counts). base: the
    unit statistics (unit_stats), reused across vote settings; never mutated."""
    K = int(units.max())
    st = dict(base) if base is not None else unit_stats(units, im, prm)
    nb = {k: set() for k in range(1, K + 1)}
    cl = {k: set() for k in range(1, K + 1)}
    for (u, v, _, _), ks in zip(R[:, :4], keep):
        u, v = int(u), int(v)
        nb[u].add(v)
        nb[v].add(u)
        if ks:
            cl[u].add(v)
            cl[v].add(u)
    rep = np.arange(K + 1)
    ver = {k: 0 for k in range(1, K + 1)}
    heap = []
    for u in range(1, K + 1):
        for v in nb[u]:
            if u < v:
                heapq.heappush(heap, (region_distance(st[u], st[v], prm), u, v, 0, 0))
    log, step = [], 0
    counts = dict(merge=0, cannot_link=0, appearance_veto=0)
    members = {k: [k] for k in range(1, K + 1)}
    while heap:
        d, a, b, va, vb = heapq.heappop(heap)
        if a not in ver or b not in ver or ver[a] != va or ver[b] != vb:
            continue                                         # stale: a region changed since this entry was pushed
        if b in cl[a]:
            out = "cannot_link"
        elif prm.appearance_veto and not (d <= prm.veto_threshold):
            out = "appearance_veto"
        else:
            out = "merge"
        log.append((step, a, b, d, OUTCOME[out]))
        step += 1
        counts[out] += 1
        if out != "merge":
            continue
        keep_r, drop_r = min(a, b), max(a, b)
        st[keep_r] = merged_stats(im, st[keep_r], st[drop_r])
        del st[drop_r]
        members[keep_r] += members.pop(drop_r)
        for m in members[keep_r]:
            rep[m] = keep_r
        nb[keep_r] = (nb[keep_r] | nb.pop(drop_r)) - {keep_r, drop_r}
        cl[keep_r] = (cl[keep_r] | cl.pop(drop_r)) - {keep_r, drop_r}
        for x in nb[keep_r]:
            nb[x].discard(drop_r)
            nb[x].add(keep_r)
            if drop_r in cl[x]:
                cl[x].discard(drop_r)
                cl[x].add(keep_r)
        del ver[drop_r]
        ver[keep_r] += 1
        for x in sorted(nb[keep_r]):
            lo_, hi_ = min(keep_r, x), max(keep_r, x)
            heapq.heappush(heap, (region_distance(st[lo_], st[hi_], prm), lo_, hi_, ver[lo_], ver[hi_]))
    return rep, np.array(log, np.float64).reshape(-1, 5), counts


# ---------------------------------------------------------------- v3 merge (Phase 8b Part G)
def gaec_weights(R: np.ndarray, st: dict, prm: RegionBuilderParams, T: np.ndarray | None = None) -> np.ndarray:
    """Per RAG edge (u, v): A_uv = (|Γ_uv| − covered) · s_uv with s_uv = max(0, 1 − d_uv / lo), d_uv = region_distance on the
    units' statistics and lo = veto_threshold (the material detector's lo, 2.0); R_uv = covered (v1's coverage rule).
    Returns (E, 2) float64 [A, R]; with T (Phase 8f: the per-edge soft score term), (E, 3) [A, R, T]."""
    out = np.zeros((len(R), 2 if T is None else 3))
    for i, (u, v, g, c) in enumerate(R[:, :4]):
        d = region_distance(st[int(u)], st[int(v)], prm)
        s = max(0.0, 1.0 - d / prm.veto_threshold) if np.isfinite(d) else 0.0
        out[i, :2] = ((g - c) * s, c)
    if T is not None:
        out[:, 2] = T
    return out


def merge_gaec(units: np.ndarray, R: np.ndarray, im: Image, prm: RegionBuilderParams, base: dict | None = None,
               T: np.ndarray | None = None):
    """Greedy additive edge contraction (Phase 8b Part G): repeatedly contract the edge with the largest positive net cost
    c = A − beta·R (ties: smaller region ids first); a contracted region's edges to a common neighbour sum their A and R.
    Stop when no edge has c > 0. No cannot-links, no appearance veto: appearance enters only through s_uv (fixed per unit
    pair). Region ids are their smallest unit id. Returns (unit -> representative, merge log (step, a, b, c, 0), counts)."""
    K = int(units.max())
    st = dict(base) if base is not None else unit_stats(units, im, prm)
    AR = gaec_weights(R, st, prm, T)
    adj = {k: {} for k in range(1, K + 1)}
    for (u, v), row in zip(R[:, :2], AR):
        u, v = int(u), int(v)
        adj[u][v] = list(row)
        adj[v][u] = adj[u][v]
    if T is None:
        cost = lambda e: e[0] - prm.beta * e[1]
    else:                                                        # Phase 8f Part C: c = A − beta·R − gamma·T
        cost = lambda e: e[0] - prm.beta * e[1] - prm.score_gamma * e[2]
    ver = {k: 0 for k in range(1, K + 1)}
    heap = [(-cost(e), u, v, 0, 0) for u in range(1, K + 1) for v, e in adj[u].items() if u < v and cost(e) > 0]
    heapq.heapify(heap)
    rep = np.arange(K + 1)
    members = {k: [k] for k in range(1, K + 1)}
    log, step = [], 0
    while heap:
        nc, a, b, va, vb = heapq.heappop(heap)
        if a not in ver or b not in ver or ver[a] != va or ver[b] != vb:
            continue
        log.append((step, a, b, -nc, 0))
        step += 1
        keep_r, drop_r = min(a, b), max(a, b)
        del adj[keep_r][drop_r]
        for x, e in adj.pop(drop_r).items():
            if x == keep_r:
                continue
            del adj[x][drop_r]
            if x in adj[keep_r]:
                f = adj[keep_r][x]
                for j in range(len(f)):
                    f[j] += e[j]                                 # shared list: adj[x][keep_r] is the same object
            else:
                adj[keep_r][x] = list(e)
                adj[x][keep_r] = adj[keep_r][x]
        members[keep_r] += members.pop(drop_r)
        for m in members[keep_r]:
            rep[m] = keep_r
        del ver[drop_r]
        ver[keep_r] += 1
        for x in sorted(adj[keep_r]):
            c = cost(adj[keep_r][x])
            if c > 0:
                lo_, hi_ = min(keep_r, x), max(keep_r, x)
                heapq.heappush(heap, (-c, lo_, hi_, ver[lo_], ver[hi_]))
    return rep, np.array(log, np.float64).reshape(-1, 5), dict(merge=len(log), cannot_link=0, appearance_veto=0)


def prepare(units, mat, occlusion, im: Image, prm: RegionBuilderParams, depth_on: bool, theta: np.ndarray | None = None,
            base: dict | None = None) -> dict:
    """What does not depend on L_min / phi: the RAG with coverage (depends on r_b, tau_mat via mat; v2 also on theta_tol
    and the tangent window) and unit statistics (base, if given, is reused: it depends on S1 and the image only)."""
    base = base if base is not None else unit_stats(units, im, prm)
    if prm.coverage == "junction_v2":
        if theta is None:
            raise RegionError("coverage junction_v2 needs mat.fine_theta")
        R, info = rag_v2(units, mat, theta, prm, occlusion, depth_on)
        return dict(R=R, base=base, coverage_info=info)
    if prm.coverage != "v1":
        raise RegionError(f"unknown coverage rule {prm.coverage!r}")
    return dict(R=rag(units, covered_mask(mat, occlusion, prm, depth_on)), base=base)


def build(units: np.ndarray, mat: np.ndarray, occlusion: np.ndarray | None, sky: np.ndarray | None, im: Image,
          prm: RegionBuilderParams, depth_on: bool, s1_key: dict | None = None, prep: dict | None = None,
          theta: np.ndarray | None = None, extra: dict | None = None) -> RegionOutput:
    H, W = units.shape
    prep = prep or prepare(units, mat, occlusion, im, prm, depth_on, theta)
    R = prep["R"]
    keep = cannot_links(R, prm)                       # v3: v1's keep_split rule, informational only (no cannot-links)
    info = added = None
    v5 = {}
    if prm.extra_keep != "none":                      # Phase 8e Parts A / C: added direct keep-splits before the merge
        from .regions_v5 import extra_keep
        added, v5["extra_keep"] = extra_keep(units, R, prep["base"], prm, extra)
        keep = keep | added
    if prm.merge_rule == "gaec":
        T = None
        if prm.score_gamma:                           # Phase 8f Part C
            from .regions_v5 import step_logit_term
            T, v5["soft_score"] = step_logit_term(units, R, extra, prm.score_cache_sha256)
        rep, log, counts = merge_gaec(units, R, im, prm, prep["base"], T)
    elif prm.merge_rule == "tiered":
        from .regions_v4 import build_tiered
        rep, log, counts, info, added_t = build_tiered(units, R, keep, im, prm, prep["base"], dict(extra, mat=mat))
        added = added_t if added is None else (added | added_t)
    elif prm.merge_rule == "constrained":
        rep, log, counts = merge(units, R, keep, im, prm, prep["base"])
    else:
        raise RegionError(f"unknown merge rule {prm.merge_rule!r}")
    reps = np.unique(rep[1:])
    relabel = np.zeros(rep.max() + 1, np.int32)
    relabel[reps] = np.arange(1, len(reps) + 1, dtype=np.int32)
    s2 = relabel[rep[units]].astype(np.int32)
    B2 = crack_pixels(s2)
    band = dist_to(B2) <= prm.band_px - 1 if B2.any() else np.zeros((H, W), bool)
    area = np.bincount(s2.ravel(), minlength=len(reps) + 1)
    small = (area < prm.A_min_frac * H * W)[s2]
    masks = dict(band=band, small=small, sky=(sky if sky is not None else np.zeros((H, W), bool)),
                 saturated=_saturated(im, prm))
    stats = dict(n_units=int(units.max()), n_regions=int(len(reps)), n_rag_edges=int(len(R)), n_keep_split=int(keep.sum()),
                 **{f"n_{k}": int(v) for k, v in counts.items()}, region_area=area[1:].tolist())
    if prm.coverage != "v1":
        stats["coverage"] = prep.get("coverage_info", {})
    if info is not None:
        stats["v4"] = {k: v for k, v in info.items() if k != "repairs"}
    rag5 = np.c_[R, cannot_links(R, prm).astype(np.int64)] if len(R) else np.zeros((0, 5), np.int64)   # v1 keep_split column
    groups = None
    if prm.link:                                      # Phase 8e Part D
        from .regions_v5 import ratio_link
        rg, v5["link"] = ratio_link(units, s2, rag5, im, prm, prep["base"], extra["rho"]["rho"])
        groups = rg[s2].astype(np.int32)
    if v5:
        stats["v5"] = v5
    return RegionOutput(units, s2, rag5, log, masks, region_params(prm), s1_key or {}, stats, info, added, groups)


def _saturated(im: Image, prm: RegionBuilderParams) -> np.ndarray:
    """any channel >= sat_threshold (log p >= log sat)."""
    return np.any(im.p >= np.log(prm.sat_threshold), -1).reshape(im.H, im.W)
