"""Pair labels for the harness (METRICS.md; DECISIONS.md 2026-11-27, Phase 3 review rulings).

Two sources, each giving per image a list of scored pairs {t, type, q, w4, edge_pos}:
  frozen   failure_review.set_config(set)["pairs"] with the walkthrough descriptors (outputs/walkthrough/desc_<set>.json),
           exactly the pairs and descriptors every earlier evaluation used. Parity only.
  v1.1     metrics/annotations/<stem>.json read from git tag annotations-v1.1 (git show, never the working copy), the
           "pairs" list only. The single label source after parity.
Type filter: i, b and m are scored. s and d (annotations-v1.1 types) are excluded by name. Any other type is refused.
v1.1 descriptors: a pair whose id "t=<t>" matches a frozen pair with the same type and the same A / B centres and radii
takes the frozen descriptor (w4, edge_pos). Any other i / b pair gets w4 = |importance.pair_s(L_4, q, 4)[0]| and
edge_pos = its [1] (the frozen i / b rule, walkthrough._desc_one). An m pair needing a new descriptor is refused: the m
rule (mconf_decomp.m_record) needs the detector context, which Phase 4b provides.
The network test split is never read (sources.assert_allowed).
"""

from __future__ import annotations

import json
import subprocess

import numpy as np

from . import sources as SRC
from .hashing import sha256_text

SCORED = ("i", "b", "m")
EXCLUDED_BY_NAME = ("s", "d")


class LabelError(ValueError):
    pass


def type_filter(ptype: str) -> bool:
    """True if scored; False for the excluded-by-name types; raises on anything else."""
    if ptype in SCORED:
        return True
    if ptype in EXCLUDED_BY_NAME:
        return False
    raise LabelError(f"unknown pair type {ptype!r}: refused (METRICS.md type filter)")


def frozen_desc(setname: str) -> dict:
    """{(stem, t): descriptor record} from outputs/walkthrough/desc_<set>.json, test-split rows refused."""
    recs = json.loads((SRC.IE_OUT / "walkthrough" / f"desc_{setname}.json").read_text())["recs"]
    ok, _ = SRC.admit_rows(recs)
    return {(r["image"], str(r["t"])): r for r in ok}


def frozen_pairs(setname: str, stem: str, cfg: dict | None = None, desc: dict | None = None) -> list[dict]:
    """The frozen pairs of one image that have a descriptor (as dperp/p0.py default), type-filtered."""
    SRC.assert_allowed(stem)
    cfg = cfg or SRC.set_config(setname)
    desc = desc if desc is not None else frozen_desc(setname)
    out = []
    for q in cfg["pairs"]:
        t = str(q["t"])
        if q["image"] != stem or (stem, t) not in desc:
            continue
        if not type_filter(q["type"]):
            continue
        d = desc[(stem, t)]
        out.append(dict(t=t, type=q["type"], q=q, w4=float(d["w4"]), edge_pos=float(d["edge_pos"]), desc_source="frozen",
                        w2=float(d["w2"]), w8=float(d["w8"])))
    return out


def v11_file(stem: str) -> tuple[dict, str]:
    SRC.assert_allowed(stem)
    txt = subprocess.run(["git", "show", f"{SRC.ANNOTATIONS_TAG}:metrics/annotations/{stem}.json"], cwd=SRC.CODEBASE,
                         check=True, capture_output=True, text=True).stdout
    return json.loads(txt), sha256_text(txt)


def geom_frozen(q) -> tuple:
    return (float(q["a_row"]), float(q["a_col"]), float(q["b_row"]), float(q["b_col"]), float(q["half_a"]), float(q["half_b"]))


def geom_v11(p) -> tuple:
    return (float(p["A"]["y"]), float(p["A"]["x"]), float(p["B"]["y"]), float(p["B"]["x"]), float(p["A"]["r"]), float(p["B"]["r"]))


def q_from_v11(p, stem: str) -> dict:
    """The frozen pair-row fields the frozen pair code reads, from a v1.1 pair (metrics/migrate_v0.py mapping)."""
    t = str(p["id"])[2:] if str(p["id"]).startswith("t=") else str(p["id"])
    return dict(image=stem, t=t, type=p["type"], a_row=p["A"]["y"], a_col=p["A"]["x"], b_row=p["B"]["y"], b_col=p["B"]["x"],
                half_a=p["A"]["r"], half_b=p["B"]["r"])


def v11_pairs(setname: str, stem: str, L4=None, frozen: list[dict] | None = None, cfg: dict | None = None,
              desc: dict | None = None) -> tuple[list[dict], dict]:
    """(scored v1.1 pairs with descriptors, info). L4 = importance.smooth(lum(img), 4) is needed only when a pair has no
    frozen descriptor, or for the w4 control; pass None to have it computed on demand."""
    ann, sha = v11_file(stem)
    if ann.get("image") != stem:
        raise LabelError(f"{stem}: annotation file names {ann.get('image')}")
    F = {p["t"]: p for p in (frozen if frozen is not None else frozen_pairs(setname, stem, cfg, desc))}
    out, info = [], dict(v11_sha256=sha, n_excluded_by_name={}, n_frozen_desc=0, n_new_desc={})
    lazy = {"L4": L4}

    def L4_():
        if lazy["L4"] is None:
            lazy["L4"] = image_L4(setname, stem)
        return lazy["L4"]

    for p in ann["pairs"]:
        if not type_filter(p["type"]):
            info["n_excluded_by_name"][p["type"]] = info["n_excluded_by_name"].get(p["type"], 0) + 1
            continue
        q = q_from_v11(p, stem)
        f = F.get(q["t"]) if str(p["id"]).startswith("t=") else None
        if f is not None and f["type"] == q["type"] and geom_frozen(f["q"]) == geom_v11(p):
            out.append(dict(t=q["t"], type=q["type"], q=q, w4=f["w4"], edge_pos=f["edge_pos"], desc_source="frozen"))
            info["n_frozen_desc"] += 1
            continue
        if q["type"] == "m":
            raise LabelError(f"{stem} t={q['t']}: m pair without a frozen descriptor; the m rule needs Phase 4b")
        why = "new" if f is None else ("retyped" if f["type"] != q["type"] else "moved")
        w4, te = pair_desc(L4_(), q)
        out.append(dict(t=q["t"], type=q["type"], q=q, w4=w4, edge_pos=te, desc_source=f"pair_s ({why})"))
        info["n_new_desc"][why] = info["n_new_desc"].get(why, 0) + 1
    return out, info


class ImageContext:
    """What the descriptor expressions read for one image: L_sigma = smooth(lum(img), sigma) for sigma 2 / 4 / 8, the
    log image and the unit ISD map (as mconf_decomp.load_image_set builds them)."""

    def __init__(self, setname: str, stem: str):
        SRC.assert_allowed(stem)
        SRC.ie_path()
        import cv2
        import common as C
        import importance as IM
        cfg = SRC.set_config(setname)
        img = C.load_rgb(cfg["img"][stem])
        self.L = {sg: IM.smooth(IM.lum(img), sg) for sg in (2.0, 4.0, 8.0)}
        self.logimg = C.log_rgb(img)
        self.isd = C.unit(cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED).astype(np.float64))


def fresh_desc(ctx: ImageContext, q: dict) -> dict:
    """The walkthrough descriptor expressions (walkthrough._desc_one), pair code only (Phase 2 ruling 1):
    w_sigma = |importance.pair_s(L_sigma, q, sigma)[0]|; edge_pos = pair_s(L_4, q, 4)[1] for i / b, and for m the s_b of
    m_confusion.seg_profile(log img, unit ISD at the rounded segment midpoint, q) (mconf_decomp.m_record's s_boundary)."""
    SRC.ie_path()
    import importance as IM
    import m_confusion as MC
    s_ = {sg: IM.pair_s(ctx.L[sg], q, sg) for sg in (2.0, 4.0, 8.0)}
    if q["type"] == "m":
        ar, ac, br, bc = (int(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
        mr, mc = int(round((ar + br) / 2)), int(round((ac + bc) / 2))
        te = float(MC.seg_profile(ctx.logimg, ctx.isd[mr, mc], q)[3])
    else:
        te = float(s_[4.0][1])
    return dict(w2=abs(float(s_[2.0][0])), w4=abs(float(s_[4.0][0])), w8=abs(float(s_[8.0][0])), edge_pos=te)


def v11_pairs_fresh(setname: str, stem: str, ctx: ImageContext | None = None) -> tuple[list[dict], dict]:
    """(scored v1.1 pairs, every one with fresh descriptors, info). info["shared"] compares, for every pair shared with
    the frozen labels (same t, type, A / B centres and radii), the fresh w2 / w4 / w8 / edge_pos with desc_*.json."""
    ann, sha = v11_file(stem)
    if ann.get("image") != stem:
        raise LabelError(f"{stem}: annotation file names {ann.get('image')}")
    F = {} if setname == SRC.FRESH_SET else {p["t"]: p for p in frozen_pairs(setname, stem)}
    ctx = ctx or ImageContext(setname, stem)
    out = []
    info = dict(v11_sha256=sha, image_sha256=ann.get("image_sha256"), n_excluded_by_name={}, kind={},
                shared=dict(n=0, equal=0, by_key={k: 0 for k in ("w2", "w4", "w8", "edge_pos")}, by_type={}))
    for p in ann["pairs"]:
        if not type_filter(p["type"]):
            info["n_excluded_by_name"][p["type"]] = info["n_excluded_by_name"].get(p["type"], 0) + 1
            continue
        q = q_from_v11(p, stem)
        d = fresh_desc(ctx, q)
        f = F.get(q["t"]) if str(p["id"]).startswith("t=") else None
        kind = "new" if f is None else ("retyped" if f["type"] != q["type"] else
                                        "moved" if geom_frozen(f["q"]) != geom_v11(p) else "shared")
        info["kind"][kind] = info["kind"].get(kind, 0) + 1
        if kind == "shared":
            sh = info["shared"]
            eq = {k: d[k] == f[k] for k in sh["by_key"]}
            sh["n"] += 1
            sh["equal"] += all(eq.values())
            for k, v in eq.items():
                sh["by_key"][k] += v
            bt = sh["by_type"].setdefault(q["type"], [0, 0])
            bt[0] += 1
            bt[1] += all(eq.values())
        out.append(dict(t=q["t"], type=q["type"], q=q, w4=d["w4"], edge_pos=d["edge_pos"], w2=d["w2"], w8=d["w8"],
                        desc_source=f"fresh ({kind})"))
    return out, info


def image_L4(setname: str, stem: str):
    SRC.ie_path()
    import common as C
    import importance as IM
    cfg = SRC.set_config(setname)
    return IM.smooth(IM.lum(C.load_rgb(cfg["img"][stem])), 4.0)


def pair_desc(L4, q) -> tuple[float, float]:
    """(w4, edge_pos) by the frozen i / b rule."""
    SRC.ie_path()
    import importance as IM
    s, te, _ = IM.pair_s(L4, q, 4.0)
    return abs(float(s)), float(te)


def angle_classes(setname: str, stem: str, pairs: list[dict]) -> dict:
    """Study 1 classification of m pairs, as the pair export computes its QC angle (annotate_pairs.export): patch medians
    of log-RGB over valid pixels (annotate_pairs.patch_stats), dp = A - B, n = unit ISD at the rounded segment midpoint
    (common.load_isd), angle = degrees(atan2(dperp, dpar)) rounded to 3 decimals, folded = min(a, 180 - a)
    (pairs_score.read_pairs). Class: "lightness" if folded <= 15, "chromatic" if > 15, "nan" if undefined.
    Returns {t: (folded, class)} for every pair given."""
    SRC.assert_allowed(stem)
    SRC.ie_path()
    from pathlib import Path
    import annotate_pairs as AP
    import common as C
    cfg = SRC.set_config(setname)
    img = C.load_rgb(cfg["img"][stem])
    p, valid = C.log_rgb(img), C.valid_mask(img)
    bad = np.zeros(valid.shape, bool)
    isd = C.load_isd(stem, Path(cfg["isd"][stem]).parent, img.shape).astype(np.float64)
    out = {}
    for pr in pairs:
        q = pr["q"]
        ar, ac, br, bc = (int(round(float(q[k]))) for k in ("a_row", "a_col", "b_row", "b_col"))
        ma, _, _ = AP.patch_stats(p, valid, bad, ar, ac, int(q["half_a"]))
        mb, _, _ = AP.patch_stats(p, valid, bad, br, bc, int(q["half_b"]))
        dp = ma - mb
        mr, mc = int(round((ar + br) / 2)), int(round((ac + bc) / 2))
        n = isd[mr, mc] / np.linalg.norm(isd[mr, mc])
        dpar = float(n @ dp)
        dperp = float(np.sqrt(max(dp @ dp - dpar ** 2, 0.0)))
        a = round(float(np.degrees(np.arctan2(dperp, dpar))), 3)
        f = min(a, 180 - a) if np.isfinite(a) else float("nan")
        out[pr["t"]] = (f, "nan" if not np.isfinite(f) else "lightness" if f <= 15 else "chromatic")
    return out
