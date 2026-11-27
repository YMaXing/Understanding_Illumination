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
        out.append(dict(t=t, type=q["type"], q=q, w4=float(d["w4"]), edge_pos=float(d["edge_pos"]), desc_source="frozen"))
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
