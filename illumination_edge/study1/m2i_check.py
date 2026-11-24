#!/usr/bin/env python3
"""Read-only check of the sub-deck items the owner labelled cast shadow / shading (proposed m -> i) and R-dev-304 (m -> b).
Owner request, 2026-11-24; per-item output allowed for these 31 items (no harm status). key.json is not opened.

    illumination_edge/run.sh study1/m2i_check.py      # -> outputs/study1/review_subdeck/m2i_check.json, markdown on stdout

Sources: rid -> (stem, pair id) from the sub-deck page's item list. Labels: every pair annotation export on disk, in time
order (type per file, the pair's own edit log), the frozen v2 scorer CSV (outputs/annotate/frozen_v2_pairs.csv, the
labels every dev result used), the owner label overlay walkthrough/case_notes.json, and mentions in DECISIONS.md /
walkthrough/*.md. Geometry along the A-B segment (t = px from A):
  raw step crossings  raw step pixels within 1 px of the segment, t in [0, L], grouped (gap > 2 px), mean t per group
  ring                the review panel's yellow ring = the descriptor edge_pos (precision_char.py:277): for i / b pairs
                      the s(4) luminance edge, for m pairs the located material boundary (m_confusion.seg_profile)
  m-rule boundary     m_confusion.seg_profile recomputed for every pair (in-plane maximum, or own-step fallback); for m pairs
                      it must equal the ring
  s(4) luma edge      importance.pair_s at sigma 4 (the luminance located edge)
  in-plane peaks      local maxima of seg_profile's in-plane gradient >= 0.5 x its maximum
Classes (owner): a raw type i or b; b type m, one edge only (annotation error); c type m, another edge (raw crossing or
in-plane peak) > 3 px from the ring, ring at the shadow edge (scorer artefact, b-like); d other / ambiguous.
[flag] c is geometric evidence of a second edge; its material nature is not verified here.
"""

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import s1common as S

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C

IE = S.IE
ITEMS = ["R-dev-002", "R-dev-003", "R-dev-011", "R-dev-023", "R-dev-030", "R-dev-045", "R-dev-056", "R-dev-090", "R-dev-103",
         "R-dev-156", "R-dev-172", "R-dev-179", "R-dev-192", "R-dev-200", "R-dev-201", "R-dev-218", "R-dev-228", "R-dev-232",
         "R-dev-235", "R-dev-249", "R-dev-271", "R-dev-280", "R-dev-281", "R-dev-283", "R-dev-291", "R-dev-299", "R-dev-363",
         "R-dev-372", "R-dev-373", "R-dev-375", "R-dev-304"]
EXPORTS = ["pairs_2026-11-08T23-09-29.json", "outputs/annotate/pairs_2026-11-09T00-25-25_autosized.json",
           "outputs/annotate/pairs_2026-11-09T00-25-43_balanced.json", "pairs_2026-11-09T05-33-47.json",
           "pairs_2026-11-10T04-23-53.json", "pairs_2026-11-10T04-47-25.json"]
FROZEN_CSV = "outputs/annotate/frozen_v2_pairs.csv"
SEP = 3.0


def sha(p):
    return hashlib.sha256((IE / p).read_bytes()).hexdigest()


def main():
    sys.path.insert(0, str(S.HERE))
    import subdeck_verdicts as SV
    import importance as IM
    import m_confusion as MC
    import walkthrough as W
    d = SV.page_data()
    it = {x["rid"]: x for x in d["items"]}
    rec = json.loads((S.OUT / "review_subdeck" / "verdicts_merged.json").read_text(encoding="utf-8"))["rec"]
    T = {r: str(it[r]["t"]) for r in ITEMS}
    files = {}
    for f in EXPORTS:
        P = json.loads((IE / f).read_text())
        files[f] = dict(sha256=sha(f), pairs={str(p["t"]): p for p in P["pairs"]}, deleted={str(p["t"]) for p in P.get("deleted", [])})
    frozen = {r["t"]: r for r in csv.DictReader(open(IE / FROZEN_CSV, newline=""))}
    notes = json.loads((IE / "walkthrough" / "case_notes.json").read_text())
    docs = [IE / "DECISIONS.md"] + sorted((IE / "walkthrough").glob("*.md"))
    texts = {p: p.read_text(encoding="utf-8").splitlines() for p in docs}
    cfg = W.set_config("dev")
    pairs = {str(q["t"]): q for q in cfg["pairs"]}
    desc = {str(r["t"]): r["edge_pos"] for r in json.loads((C.OUT / "walkthrough" / "desc_dev.json").read_text())["recs"]}  # edge_pos only
    cache = {}
    out = []
    for rid in ITEMS:
        t, stem = T[rid], it[rid]["stem"]
        prov = {}
        for f, F in files.items():
            p = F["pairs"].get(t)
            prov[f] = (p["type"] if p else ("deleted" if t in F["deleted"] else "absent"))
        p2 = files["pairs_2026-11-09T05-33-47.json"]["pairs"].get(t, {})
        edits = p2.get("edits", [])
        mentions = [f"{p.relative_to(IE)}:{i + 1}" for p, L in texts.items() for i, line in enumerate(L) if t in line]
        e = dict(rid=rid, stem=stem, t=t, review_label=rec[rid]["label"], frozen_type=frozen[t]["type"] if t in frozen else "absent",
                 types_by_export=prov, v2_edits=edits, case_notes=notes.get(t), mentions=mentions)
        # geometry
        q = pairs[t]
        if stem not in cache:
            img = C.load_rgb(cfg["img"][stem])
            isd = C.unit(cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED).astype(np.float64))
            raw = np.load(cfg["raw"] / f"{stem}.npz")["illum"].astype(bool)
            cache = {stem: (img, C.log_rgb(img).astype(np.float64), isd, raw, IM.smooth(IM.lum(img), 4.0))}
        img, p, isd, raw, Ls = cache[stem]
        H, Wd = raw.shape
        a_, b_, Lseg, uu = W.geo(q)
        zr, zc, zt, _ = W.band_pixels(q, (H, Wd), tol=1.0)
        on = raw[zr, zc] & (zt >= 0) & (zt <= Lseg)
        ts = np.sort(zt[on])
        groups = [float(np.mean(g)) for g in np.split(ts, np.flatnonzero(np.diff(ts) > 2) + 1)] if len(ts) else []
        ar, ac, br, bc = (int(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
        mr, mc = int(round((ar + br) / 2)), int(round((ac + bc) / 2))
        s, u, L, s_b, src = MC.seg_profile(p, isd[mr, mc], q)
        # in-plane gradient profile (seg_profile's own computation)
        mr_, mc_ = (ar + s * u[0]).astype(np.float32)[None], (ac + s * u[1]).astype(np.float32)[None]
        prof = cv2.remap(p.astype(np.float32), mc_, mr_, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[0].astype(np.float64)
        n = isd[mr, mc]
        perp = prof - (prof @ n)[:, None] * n
        gp = np.linalg.norm(np.gradient(ndi.gaussian_filter1d(perp, 2.0, axis=0), axis=0), axis=1)
        pk = [float(s[i]) for i in range(1, len(gp) - 1) if gp[i] >= gp[i - 1] and gp[i] >= gp[i + 1] and gp[i] >= 0.5 * gp.max()]
        _, te, _ = IM.pair_s(Ls, q, 4.0)
        ring = float(desc[t])
        near_ring = [g for g in groups if abs(g - ring) <= SEP]
        other_raw = [g for g in groups if abs(g - ring) > SEP]
        other_pk = [x for x in pk if abs(x - ring) > SEP and all(abs(x - g) > SEP for g in other_raw)]
        if e["frozen_type"] not in ("m",):
            cls, why = "a", f"raw type {e['frozen_type']}"
        elif not groups:
            cls, why = "d", "no raw step crossing on the segment"
        elif not near_ring:
            cls, why = "d", "ring not at a raw step crossing"
        elif not other_raw and not other_pk:
            cls, why = "b", "one edge on the segment (ring at the only raw step crossing; no other in-plane peak)"
        else:
            cls, why = "c", "another edge on the segment: " + ", ".join([f"raw step at {g:.1f}" for g in other_raw] + [f"in-plane peak at {x:.1f}" for x in other_pk])
        e.update(length=float(Lseg), half_a=int(q["half_a"]), half_b=int(q["half_b"]), raw_crossings=[round(g, 1) for g in groups],
                 ring=round(ring, 1), m_rule_boundary=round(float(s_b), 1), m_rule=src,
                 m_rule_equals_ring=abs(float(s_b) - ring) < 1e-6 if e["frozen_type"] == "m" else None,
                 ring_equals_s4=abs(float(te) - ring) < 1e-6 if e["frozen_type"] != "m" else None, s4_luma_edge=round(float(te), 1),
                 ring_minus_nearest_raw=round(min((ring - g for g in groups), key=abs), 1) if groups else None,
                 inplane_peaks=[round(x, 1) for x in pk], ring_minus_s4=round(ring - float(te), 1), cls=cls, why=why)
        out.append(e)
    (S.OUT / "review_subdeck" / "m2i_check.json").write_text(json.dumps(dict(files={f: F["sha256"] for f, F in files.items()},
                                                                             frozen_csv=FROZEN_CSV, frozen_csv_sha256=sha(FROZEN_CSV), items=out), indent=1))
    L = ["| rid | stem | pair id | review label | frozen type | types across exports | edits / overlay / mentions | segment L | raw crossings (t) | ring | ring − nearest raw | s(4) edge | m-rule boundary (rule) | in-plane peaks | class |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in out:
        ty = "/".join(sorted(set(e["types_by_export"].values())))
        ed = f"{len(e['v2_edits'])} edit(s)" + (f"; overlay: {e['case_notes']}" if e["case_notes"] else "") + (f"; {len(e['mentions'])} mention(s)" if e["mentions"] else "")
        L.append(f"| {e['rid']} | {e['stem']} | {e['t']} | {e['review_label']} | {e['frozen_type']} | {ty} | {ed} | {e['length']:.1f} | "
                 f"{', '.join(f'{g:.1f}' for g in e['raw_crossings']) or '—'} | {e['ring']:.1f} | {e['ring_minus_nearest_raw'] if e['ring_minus_nearest_raw'] is not None else '—'} | "
                 f"{e['s4_luma_edge']:.1f} | {e['m_rule_boundary']:.1f} ({e['m_rule']}) | "
                 f"{', '.join(f'{x:.1f}' for x in e['inplane_peaks'])} | **{e['cls']}** |")
    from collections import Counter
    L += ["", "counts: " + str(dict(Counter(e["cls"] for e in out))),
          "i pairs: ring = s(4) luminance edge on all: " + str(all(e["ring_equals_s4"] for e in out if e["frozen_type"] != "m")),
          "m pairs: m-rule boundary = ring on all: " + str(all(e["m_rule_equals_ring"] for e in out if e["frozen_type"] == "m"))]
    for e in out:
        if e["cls"] != "b":
            L.append(f"- {e['rid']} ({e['cls']}): {e['why']}")
    for e in out:
        if e["v2_edits"] or e["mentions"] or e["case_notes"]:
            L.append(f"- provenance {e['rid']}: edits {e['v2_edits']}; overlay {e['case_notes']}; mentions {e['mentions'][:6]}")
    print("\n".join(L))


if __name__ == "__main__":
    main()
