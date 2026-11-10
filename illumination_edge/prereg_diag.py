#!/usr/bin/env python3
"""Pre-registration diagnostics on the dev set (real v2): power of the amended held-out rule, and what (b) restores.

    PAIRS_SNAPSHOT=v2 illumination_edge/run.sh prereg_diag.py [--workers 10] [--outer 2000]
Output: outputs/major/prereg/report.md (+ power.json, restored.json).

Methods: step - material (frozen) and the frozen challenger (frozen/challenger/params.json), on the dev originals.
Per image, sums at sigma* = 4 with w = |s|: weighted i+b recall (num, den) and weighted m confusion counting only
detections on contours >= 16 px (num, den), plus the any-m confusion.
Power (rule of HELDOUT_PROTOCOL.md 5a, amended 2026-11-09): D(lambda) = delta_recall - lambda delta_confusion_long;
passes if the 2000-draw image-bootstrap CI of D excludes 0. A held-out set of 15 images is simulated by drawing 15 dev
images with replacement (so the true effect and its image-to-image spread equal the dev ones); on each simulated set
the scorer's own bootstrap (2000 draws) decides. Outcome shares over --outer simulated sets: adopted (robust) /
adopted (recall-first only) / not adopted. With all 10 dev images and without taiwei_cui_084.
(b) restoration: restored pixels = challenger illumination and not step - material illumination; 8-connected
restored components; per image, how many cross (any pixel within 1 px of) an i/b pair segment, an m pair segment,
both, or none, and how many i/b and m pairs become hits.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C
import importance as IM
import major_edges as MJ

OUT = C.OUT / "major" / "prereg"
SIGMA, LONG, LAMS, N_HELD = 4.0, 16, (0.25, 0.5), 15


def _one(stem):
    cv2.setNumThreads(1)
    import pairs_score as PS
    d = MJ.load_cache("orig", stem)
    P = json.loads((C.ROOT / "frozen" / "challenger" / "params.json").read_text())
    img = C.load_rgb(C.IMAGE_DIR / f"{stem}.tif")
    Ls = IM.smooth(IM.lum(img), SIGMA)
    pairs = [q for q in PS.read_pairs(PS.snapshot()[1]["csv"]) if q["image"] == stem]
    s = {q["t"]: abs(IM.pair_s(Ls, q, SIGMA)[0]) for q in pairs}
    out = dict(stem=stem)
    masks = {}
    for nm, PP in (("base", {}), ("chal", P)):
        ill = MJ.classify(d, PP, SIGMA)
        il_long = MJ.long_only(ill, LONG)
        masks[nm] = ill
        acc = np.zeros(6)
        hits = {}
        for q in pairs:
            w = s[q["t"]]
            h, hl = PS.near_segment(q, ill), PS.near_segment(q, il_long)
            hits[q["t"]] = h
            if q["type"] in ("i", "b"):
                acc[0] += w * h; acc[1] += w
            else:
                acc[2] += w * hl; acc[3] += w
                acc[4] += w * h; acc[5] += w
        out[nm] = acc.tolist()
        out[nm + "_hits"] = hits
    rest = masks["chal"] & ~masks["base"]
    lab, n = ndi.label(rest, structure=np.ones((3, 3)))
    ib = np.zeros(n + 1, bool)
    mm = np.zeros(n + 1, bool)
    for q in pairs:
        ar, ac, br, bc = (int(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
        for lb in np.unique(lab[_seg_band(q, lab.shape)]):
            if lb:
                (ib if q["type"] in ("i", "b") else mm)[lb] = True
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    comp = lambda sel: (int(sel[1:].sum()), int(sizes[1:][sel[1:]].sum()))
    out["restored"] = dict(px=int(rest.sum()), components=int(n), ib_only=comp(ib & ~mm), m_only=comp(mm & ~ib),
                           both=comp(ib & mm), none=comp(~ib & ~mm),
                           new_ib_hits=sum(1 for q in pairs if q["type"] in ("i", "b") and out["chal_hits"][q["t"]] and not out["base_hits"][q["t"]]),
                           new_m_hits=sum(1 for q in pairs if q["type"] == "m" and out["chal_hits"][q["t"]] and not out["base_hits"][q["t"]]),
                           lost_ib_hits=sum(1 for q in pairs if q["type"] in ("i", "b") and out["base_hits"][q["t"]] and not out["chal_hits"][q["t"]]),
                           n_ib=sum(q["type"] in ("i", "b") for q in pairs), n_m=sum(q["type"] == "m" for q in pairs))
    return out


def _seg_band(q, shape, tol=1.0):
    """Pixels within tol px of the A-B centre segment (as pairs_score.near_segment)."""
    ar, ac, br, bc = (float(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
    H, W = shape
    r0, r1 = int(max(np.floor(min(ar, br) - tol), 0)), int(min(np.ceil(max(ar, br) + tol), H - 1))
    c0, c1 = int(max(np.floor(min(ac, bc) - tol), 0)), int(min(np.ceil(max(ac, bc) + tol), W - 1))
    rr, cc = np.mgrid[r0:r1 + 1, c0:c1 + 1]
    dr, dc = br - ar, bc - ac
    L2 = dr * dr + dc * dc
    u = np.clip(((rr - ar) * dr + (cc - ac) * dc) / L2, 0, 1) if L2 else np.zeros(rr.shape)
    ok = np.hypot(rr - ar - u * dr, cc - ac - u * dc) <= tol + 1e-9
    m = np.zeros(shape, bool)
    m[rr[ok], cc[ok]] = True
    return m


def D_of(B, Ch, lam, idx=None):
    """B, Ch: (n_img, 6) per-image sums. D = delta recall - lam delta conf_long (pooled ratios)."""
    def r(A, a, b):
        return A[..., a].sum(-1) / np.maximum(A[..., b].sum(-1), 1e-12)
    if idx is not None:
        B, Ch = B[idx], Ch[idx]
    return (r(Ch, 0, 1) - r(B, 0, 1)) - lam * (r(Ch, 2, 3) - r(B, 2, 3))


def power(B, Ch, outer, seed=1):
    rng = np.random.default_rng(seed)
    n = len(B)
    res = {"adopted (robust)": 0, "adopted (recall-first only)": 0, "not adopted": 0}
    passes = {lam: 0 for lam in LAMS}
    inner = np.random.default_rng(0).integers(0, N_HELD, (2000, N_HELD))     # the scorer's own draws (seed 0)
    for _ in range(outer):
        pick = rng.integers(0, n, N_HELD)
        b, c = B[pick], Ch[pick]
        ok = {}
        for lam in LAMS:
            lo = np.percentile(D_of(b, c, lam, inner), 2.5)
            ok[lam] = lo > 0
            passes[lam] += ok[lam]
        res["adopted (robust)" if ok[0.25] and ok[0.5] else "adopted (recall-first only)" if ok[0.25] else "not adopted"] += 1
    return {k: v / outer for k, v in res.items()}, {f"pass_{lam:g}": v / outer for lam, v in passes.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--outer", type=int, default=2000)
    args = ap.parse_args()
    import pairs_score as PS
    if PS.snapshot()[0] != "v2":
        raise SystemExit("run with PAIRS_SNAPSHOT=v2")
    cv2.setNumThreads(1)
    stems = [p.stem for p in C.list_images()]
    with ProcessPoolExecutor(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        R = list(ex.map(_one, stems))
    OUT.mkdir(parents=True, exist_ok=True)
    L = ["# Pre-registration diagnostics (dev, real v2; v2 was used for development)", ""]
    L += ["## 5. Power of the amended rule with 15 held-out images", "",
          "Simulated held-out sets: 15 dev images drawn with replacement (true effect = the dev effect); on each set the "
          f"scorer's 2000-draw bootstrap decides. {args.outer} simulated sets.", "",
          "| dev images | dev delta_recall | dev delta_conf_long | dev D(0.25) [CI, 10 images] | dev D(0.5) [CI] | P(adopted, robust) | P(adopted, recall-first only) | P(not adopted) | P(pass at 0.25) | P(pass at 0.5) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    pw = {}
    for sc, keep in (("all 10", stems), ("w/o 084 (9)", [s for s in stems if s != "taiwei_cui_084"])):
        B = np.array([r["base"] for r in R if r["stem"] in keep])
        Ch = np.array([r["chal"] for r in R if r["stem"] in keep])
        idx = np.random.default_rng(0).integers(0, len(B), (2000, len(B)))
        dr = D_of(B, Ch, 0.0)
        dcl = (Ch[:, 2].sum() / Ch[:, 3].sum()) - (B[:, 2].sum() / B[:, 3].sum())
        cells = []
        for lam in LAMS:
            cells.append(f"{D_of(B, Ch, lam):+.4f} {[round(float(x), 4) for x in np.percentile(D_of(B, Ch, lam, idx), [2.5, 97.5])]}")
        probs, passes = power(B, Ch, args.outer)
        pw[sc] = dict(probs=probs, passes=passes, delta_recall=float(dr), delta_conf_long=float(dcl))
        L.append(f"| {sc} | {dr:+.4f} | {dcl:+.4f} | {cells[0]} | {cells[1]} | {probs['adopted (robust)']:.3f} | "
                 f"{probs['adopted (recall-first only)']:.3f} | {probs['not adopted']:.3f} | {passes['pass_0.25']:.3f} | {passes['pass_0.5']:.3f} |")
    L += ["", "Caveats: held-out images come from other photographers and scenes; their per-image effects may differ from "
          "dev's, and guide v3 gives them more pairs per image (smaller per-image noise). The simulation keeps dev's "
          "per-image sums as they are.", ""]
    # 6. restoration
    L += ["## 6. What (b) restores (challenger illumination not in step - material), real v2", "",
          "| image | restored px | restored components | crossing i/b only (components / px) | m only | both | neither | i/b pairs newly hit | m pairs newly hit | i/b pairs lost (by (c)) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    tot = np.zeros(13)
    for r in R:
        x = r["restored"]
        L.append(f"| {r['stem']} | {x['px']} | {x['components']} | {x['ib_only'][0]} / {x['ib_only'][1]} | {x['m_only'][0]} / {x['m_only'][1]} | "
                 f"{x['both'][0]} / {x['both'][1]} | {x['none'][0]} / {x['none'][1]} | {x['new_ib_hits']} / {x['n_ib']} | "
                 f"{x['new_m_hits']} / {x['n_m']} | {x['lost_ib_hits']} |")
        tot += [x["px"], x["components"], *x["ib_only"], *x["m_only"], *x["both"], *x["none"], x["new_ib_hits"], x["new_m_hits"], x["lost_ib_hits"]]
    L.append(f"| **all** | {int(tot[0])} | {int(tot[1])} | {int(tot[2])} / {int(tot[3])} | {int(tot[4])} / {int(tot[5])} | "
             f"{int(tot[6])} / {int(tot[7])} | {int(tot[8])} / {int(tot[9])} | {int(tot[10])} | {int(tot[11])} | {int(tot[12])} |")
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    (OUT / "power.json").write_text(json.dumps(pw, indent=1))
    (OUT / "restored.json").write_text(json.dumps([dict(stem=r["stem"], **r["restored"]) for r in R], indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
