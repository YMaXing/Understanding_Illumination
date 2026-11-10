#!/usr/bin/env python3
"""Patch-size optimizer for annotated pairs (tool A). Grows each patch to the largest half-size <= 4 that passes
four pixel-only checks; never shrinks, never moves, never modifies the input JSON.

    illumination_edge/run.sh optimize_patches.py /mnt/c/Users/<you>/Downloads/pairs_<time>.json
        [--out-dir outputs/annotate] [--homogeneity spec|spec+sides] [--no-isd-diagnostic]
    illumination_edge/run.sh optimize_patches.py --selftest

Only the image pixels and the robust noise model (common.estimate_noise_robust) are used for every decision. No
ISD map or detector output is read, except AFTER all decisions are made, for one per-type aggregate diagnostic
in the report (eq. 3 step spread and angle to the ISD, before vs after; never per pair; skip with
--no-isd-diagnostic).

Per pair, with A, B the patch centres and s the position along the A-B segment (0 at A, L at B):
  profile   log RGB sampled every 0.5 px along the segment (bilinear, averaged over three parallel lines 1 px
            apart), projected on the pair's own step direction d = (p_B - p_A)/|p_B - p_A| (end levels: medians of
            the first / last 2 px); for an i pair this is log brightness, for an m pair it also sees chroma-only
            boundaries. Boundary = position of maximum |gradient| in [2, L-2] (profile smoothed at sigma 1 px);
            transition = the 10-90 % interval around it (crossings on the profile smoothed at sigma 0.5 px only, so
            a sharp edge is not widened). "Locatable" if the step exceeds max(0.05, 6 x the profile noise).
  1 validity    every pixel inside the image, 0 < I < 65000 and no channel below the near-black floor
                max(64 DN, 5 sigma_read) (the annotation tool's cut)
  2 own side    the patch's farthest pixel centre along the segment, h(|u_r| + |u_c|), stays >= 2 px outside the
                transition (A: <= s10 - 2; B: >= s90 + 2). Not evaluated when the boundary is not locatable, and
                then the patch is not grown.
  3 plateau     moving the patch 3 px outward along the segment changes its median log RGB by <= 10 % of the
                pair's step |med A - med B|, the step taken at the annotator's own sizes (fixed, so reruns agree)
  4 homogeneity noise-corrected robust spread (1.4826 MAD per channel, minus the noise variance at the patch's
                median brightness, RMS over channels) <= max(1.5 x the spread at h = 1, 2 x the noise sigma)
  4b sides      (--homogeneity spec+sides, the default; see DECISIONS.md) the median of each outer row / column of
                the square differs from the h = 1 core median by <= 3 x its standard error + 0.02. MAD is robust by
                design, so 4 alone lets a patch grow until ~43 % of it is another material; 4b stops at the first
                outer row or column that crosses into one.
Growth is contiguous: h goes from the current size up while every check passes and stops at the first failure.
A patch whose CURRENT size fails a check is not changed; the pair is flagged (and the whole pair left as is). A
patch failing the plateau check gets suggested moves: its centre 1-3 px outward along the segment, the first that
passes checks 1-3 at its current size; suggestions go to the review CSV, never into the JSON.

Each pair also gets QC metadata (1.1): patch_ok (every check passes at the final sizes) and patch_flags (the
failures; empty when ok). They are recomputed on every run (a change is logged as op "patch_qc"); edits made later
in annotate_pairs.html do not update them, so rerun this tool after editing. Detection scoring ignores them.

Outputs in --out-dir: pairs_<time>_autosized.json (version 2; every change logged in the pair's edits with
tool/version and before/after), pairs_<time>_autosized_review.csv (t, reason; one row per flagged or suggested pair,
reasons joined with " | ") and pairs_<time>_autosized_report.md.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C
import pairs_common as PC

TOOL, VERSION = "optimize_patches.py", "1.1"
HMAX, SHIFT, PLATEAU, MARGIN = 4, 3, 0.10, 2.0


# ---------------------------------------------------------------- per-patch statistics
def robust_spread(d, r, c, h):
    """(noise-corrected robust spread, noise sigma, per-channel medians) of log RGB in the patch (valid px)."""
    sl, _ = PC.window(d, r, c, h)
    v = d["valid"][sl]
    if not v.any():
        return np.inf, 0.0, None
    x, I = d["p"][sl][v], d["I"][sl][v]
    med = np.median(x, axis=0)
    mad = 1.4826 * np.median(np.abs(x - med), axis=0)
    Im = np.maximum(np.median(I, axis=0), 1.0)
    sn = np.array([np.sqrt(g * Im[k] + r2) / Im[k] for k, (g, r2) in enumerate(d["noise"])])
    corr = np.sqrt(np.maximum(mad ** 2 - sn ** 2, 0))
    return float(np.sqrt(np.mean(corr ** 2))), float(np.sqrt(np.mean(sn ** 2))), (corr, sn)


def side_check(d, r, c, h):
    """Max over the four outer rows / columns of |median(side) - median(core h=1)| minus its threshold (> 0 fails)."""
    core = PC.patch_median(d, r, c, 1)
    _, _, cs = robust_spread(d, r, c, 1)
    if core is None or cs is None:
        return np.inf
    corr, sn = cs
    sig2 = corr ** 2 + sn ** 2
    n = 2 * h + 1
    thr = 3 * np.sqrt(np.sum(1.2533 ** 2 * sig2 * (1 / n + 1 / 9))) + 0.02
    worst = -np.inf
    for sl in ((r - h, slice(c - h, c + h + 1)), (r + h, slice(c - h, c + h + 1)),
               (slice(r - h, r + h + 1), c - h), (slice(r - h, r + h + 1), c + h)):
        v = d["valid"][sl]
        if not v.any():
            return np.inf
        worst = max(worst, float(np.linalg.norm(np.median(d["p"][sl][v], axis=0) - core)) - thr)
    return worst


def profile(d, ra, ca, rb, cb):
    """Transition [s10, s90] along A->B on the pair's own step direction; None if not locatable."""
    L = float(np.hypot(rb - ra, cb - ca))
    if L < 6:
        return None
    u = np.array([rb - ra, cb - ca]) / L
    v = np.array([-u[1], u[0]])
    s = np.arange(0, L + 1e-9, 0.5)
    prof = 0
    for o in (-1.0, 0.0, 1.0):
        mr = (ra + s * u[0] + o * v[0]).astype(np.float32)[None]
        mc = (ca + s * u[1] + o * v[1]).astype(np.float32)[None]
        prof = prof + cv2.remap(d["p"].astype(np.float32), mc, mr, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[0]
    prof = prof / 3
    pA, pB = np.median(prof[s <= 2], axis=0), np.median(prof[s >= L - 2], axis=0)
    step = float(np.linalg.norm(pB - pA))
    if step == 0:
        return None
    f = (prof - pA) @ ((pB - pA) / step)
    noise = 1.4826 * np.median(np.abs(np.diff(f))) / np.sqrt(2)
    if step < max(0.05, 6 * noise):
        return None
    g = np.abs(np.gradient(ndi.gaussian_filter1d(f, 2.0)))           # boundary: sigma 1 px (2 samples)
    fs = ndi.gaussian_filter1d(f, 1.0) / step                      # 10-90 % crossings: sigma 0.5 px only
    inner = np.flatnonzero((s >= 2) & (s <= L - 2))
    if not len(inner):
        return None
    ib = inner[np.argmax(g[inner])]
    i10 = ib
    while i10 > 0 and fs[i10] > 0.1:
        i10 -= 1
    i90 = ib
    while i90 < len(s) - 1 and fs[i90] < 0.9:
        i90 += 1
    return dict(L=L, u=u, s_b=float(s[ib]), s10=float(s[i10]), s90=float(s[i90]), step=step)


# ---------------------------------------------------------------- per-pair decision
def annotator_halves(q):
    """The sizes before any autosize edit (so reruns use the same plateau reference)."""
    for e in q.get("edits", []):
        if e.get("tool") == TOOL and e.get("op") == "autosize":
            b = dict({f: q.get(f) for f in ("half", "half_a", "half_b")}, **e["before"])
            h = b["half"]
            return int(b.get("half_a") or h), int(b.get("half_b") or h)
    return PC.hA(q), PC.hB(q)


def checks(d, q, end, r, c, h, prof, step_ref, homog):
    """List of failed checks for patch `end` centred at (r, c) with half h (empty = passes)."""
    fails, info = [], {}
    sl, inside = PC.window(d, r, c, h)
    if not inside or not d["ok"][sl].all():
        n_bad = int((~d["ok"][sl]).sum()) + (0 if inside else 1)
        fails.append(f"validity ({n_bad} invalid/near-black px{'' if inside else ', outside image'})")
    if prof is not None:
        u = prof["u"]
        reach = h * (abs(u[0]) + abs(u[1]))
        pos = float(np.dot([r - q["a_row"], c - q["a_col"]], u))   # patch centre position along the segment
        info["short"] = (pos + reach - (prof["s10"] - MARGIN)) if end == "a" else ((prof["s90"] + MARGIN) - (pos - reach))
        if end == "a" and pos + reach > prof["s10"] - MARGIN:
            fails.append(f"own side (reaches {pos + reach:.1f} px, transition starts {prof['s10']:.1f})")
        if end == "b" and pos - reach < prof["s90"] + MARGIN:
            fails.append(f"own side (reaches {pos - reach:.1f} px, transition ends {prof['s90']:.1f})")
    L = np.hypot(q["b_row"] - q["a_row"], q["b_col"] - q["a_col"]) or 1.0
    sgn = -1 if end == "a" else 1
    ur, uc = (q["b_row"] - q["a_row"]) / L, (q["b_col"] - q["a_col"]) / L
    m0 = PC.patch_median(d, r, c, h)
    r2 = min(max(int(round(r + sgn * SHIFT * ur)), 0), d["H"] - 1)
    c2 = min(max(int(round(c + sgn * SHIFT * uc)), 0), d["W"] - 1)
    m1 = PC.patch_median(d, r2, c2, h)
    pl = np.inf if m0 is None or m1 is None or not step_ref else float(np.linalg.norm(m1 - m0)) / step_ref
    if pl > PLATEAU:
        fails.append(f"plateau ({100 * pl:.0f}% of step > {100 * PLATEAU:.0f}%)")
    if h > 1:
        sp, sn, _ = robust_spread(d, r, c, h)
        sp1, _, _ = robust_spread(d, r, c, 1)
        if sp > max(1.5 * sp1, 2 * sn):
            fails.append(f"homogeneity (spread {sp:.3f} > max(1.5 x {sp1:.3f}, 2 x {sn:.3f}))")
        if homog == "spec+sides" and side_check(d, r, c, h) > 0:
            fails.append("sides (an outer row/column differs from the core)")
    info["plateau"] = pl
    return fails, info


def analyze(d, q, homog="spec+sides"):
    """Decision for one pair: dict(new=(hA, hB), flags=[...], suggestions=[...], status, stop={end: reason})."""
    ha0, hb0 = annotator_halves(q)
    mA, mB = PC.patch_median(d, q["a_row"], q["a_col"], ha0), PC.patch_median(d, q["b_row"], q["b_col"], hb0)
    step_ref = float(np.linalg.norm(mA - mB)) if mA is not None and mB is not None else 0.0
    prof = profile(d, q["a_row"], q["a_col"], q["b_row"], q["b_col"])
    cur = {"a": PC.hA(q), "b": PC.hB(q)}
    pos = {"a": (q["a_row"], q["a_col"]), "b": (q["b_row"], q["b_col"])}
    flags, sugg, stop, finfo = [], [], {}, {}
    for end in "ab":
        f, inf = checks(d, q, end, *pos[end], cur[end], prof, step_ref, homog)
        pl = inf["plateau"]
        if f:
            finfo[end] = dict(inf, h=cur[end], kinds=[x.split(" (")[0] for x in f])
        if f:
            flags.append(f"{end.upper()} at current half {cur[end]}: " + "; ".join(f))
        if any(x.startswith("plateau") for x in f):
            L = np.hypot(q["b_row"] - q["a_row"], q["b_col"] - q["a_col"])
            sgn = -1 if end == "a" else 1
            ur, uc = (q["b_row"] - q["a_row"]) / L, (q["b_col"] - q["a_col"]) / L
            for k in (1, 2, 3):
                r2, c2 = int(round(pos[end][0] + sgn * k * ur)), int(round(pos[end][1] + sgn * k * uc))
                f2, inf2 = checks(d, q, end, r2, c2, cur[end], prof, step_ref, "spec")
                pl2 = inf2["plateau"]
                if not [x for x in f2 if not x.startswith("homogeneity")]:
                    sugg.append(f"suggest: move {end.upper()} {k} px outward to (row {r2}, col {c2}): "
                                f"plateau {100 * pl:.0f}% -> {100 * pl2:.0f}%")
                    break
    new = dict(cur)
    if not flags:
        for end in "ab":
            h = cur[end]
            if prof is None:
                stop[end] = "boundary not locatable"
            while prof is not None and h < HMAX:
                f, _ = checks(d, q, end, *pos[end], h + 1, prof, step_ref, homog)
                if f:
                    stop[end] = f[0].split(" (")[0]
                    break
                h += 1
            else:
                if prof is not None:
                    stop[end] = "reached max" if h >= HMAX else stop.get(end, "")
            new[end] = h
    status = "flagged" if flags else ("grown" if new != cur else "unchanged")
    return dict(new=(new["a"], new["b"]), cur=(cur["a"], cur["b"]), flags=flags, suggestions=sugg, status=status,
                stop=stop, locatable=prof is not None, finfo=finfo)


# ---------------------------------------------------------------- report
def isd_diagnostic(pairs_before, pairs_after, images):
    """AFTER all decisions: per type, the eq. 3 step spread (angle of each pair's unit step to its image's mean unit
    step, same type) and the angle of the step to the ISD map at the midpoint; aggregate distributions only."""
    out = {}
    isd = {}
    for label, pairs in (("before", pairs_before), ("after", pairs_after)):
        steps = []
        for q in pairs:
            d = images[q["image"]]
            mA = PC.patch_median(d, q["a_row"], q["a_col"], PC.hA(q))
            mB = PC.patch_median(d, q["b_row"], q["b_col"], PC.hB(q))
            if mA is None or mB is None or not np.linalg.norm(mA - mB):
                continue
            dp = (mA - mB) / np.linalg.norm(mA - mB)
            if q["image"] not in isd:
                isd[q["image"]] = C.load_isd(q["image"])
            mr, mc = int(round((q["a_row"] + q["b_row"]) / 2)), int(round((q["a_col"] + q["b_col"]) / 2))
            n = isd[q["image"]][mr, mc].astype(np.float64)
            ang = np.degrees(np.arccos(np.clip(abs(dp @ n) if q["type"] == "m" else dp @ n, -1, 1)))
            steps.append((q["type"], q["image"], dp, ang))
        res = {}
        for typ in sorted({s[0] for s in steps}):
            S = [s for s in steps if s[0] == typ]
            spread = []
            for im in sorted({s[1] for s in S}):
                V = np.array([s[2] for s in S if s[1] == im])
                if len(V) < 2:
                    continue
                if typ == "m":                      # m order is arbitrary: align signs to the first principal axis
                    ax = np.linalg.svd(V, full_matrices=False)[2][0]
                    V = V * np.sign(V @ ax)[:, None]
                mu = V.mean(0) / np.linalg.norm(V.mean(0))
                spread += list(np.degrees(np.arccos(np.clip(V @ mu, -1, 1))))
            q4 = lambda x: [round(float(v), 2) for v in np.percentile(x, [25, 50, 75, 90])] if len(x) else []
            res[typ] = dict(n=len(S), spread_deg_p25_50_75_90=q4(spread), isd_angle_deg_p25_50_75_90=q4([s[3] for s in S]))
        out[label] = res
    return out


def size_table(rows, which):
    types = sorted({r["type"] for r in rows})
    lines = [f"| type | patch | " + " | ".join(f"h={h}" for h in range(1, 9)) + " |", "|---|---|" + "---|" * 8]
    for t in types:
        for end in "ab":
            c = Counter(r[which][0 if end == "a" else 1] for r in rows if r["type"] == t)
            lines.append(f"| {t} | {end.upper()} | " + " | ".join(str(c.get(h, 0)) for h in range(1, 8)) +
                         f" | {sum(v for k, v in c.items() if k >= 8)} |")
    return "\n".join(lines)


def run(args):
    src = load = PC.load_json(args.json)
    images = PC.Images(args.images)
    pairs = json.loads(json.dumps(load["pairs"]))
    before = json.loads(json.dumps(load["pairs"]))
    rows, review = [], []
    for q in pairs:
        res = analyze(images[q["image"]], q, args.homogeneity)
        if res["status"] == "grown":
            snap = PC.snapshot(q)
            PC.set_halves(q, *res["new"])
            PC.log_edit(q, "autosize", snap, TOOL, VERSION, criteria=args.homogeneity,
                        stopped_by={k.upper(): v for k, v in res["stop"].items()})
        # per-pair QC metadata (1.1): patch_ok = every check passes at the final sizes; patch_flags = the failures.
        # Detection scoring ignores it; step-based analyses report all pairs and patch_ok-only.
        qc_before = dict(patch_ok=q.get("patch_ok"), patch_flags=q.get("patch_flags"))
        q["patch_ok"], q["patch_flags"] = not res["flags"], list(res["flags"])
        if qc_before != dict(patch_ok=q["patch_ok"], patch_flags=q["patch_flags"]):
            q.setdefault("edits", []).append(dict(op="patch_qc", at=PC.now_iso(), tool=TOOL, version=VERSION,
                                                  before=qc_before, after=dict(patch_ok=q["patch_ok"],
                                                                               patch_flags=q["patch_flags"])))
        reasons = [f"flag: {f}" for f in res["flags"]] + res["suggestions"]
        if reasons:                                   # one row per pair, so n / p in the tool visit it once
            review.append(dict(t=q["t"], reason=" | ".join(reasons)))
        rows.append(dict(t=q["t"], image=q["image"], type=q["type"], **res))
    paths = PC.out_paths(args.out_dir, "autosized", (".json", "_review.csv", "_report.md"))
    obj = PC.new_snapshot(src, args.json, pairs, json.loads(json.dumps(load.get("deleted", []))), TOOL, VERSION,
                          f"patch sizes grown to <= {HMAX} by checks 1-4 ({args.homogeneity})")
    PC.write_new(paths[".json"], obj)
    with open(paths["_review.csv"], "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["t", "reason"])
        wr.writeheader()
        wr.writerows(review)
    # ---- report
    st = Counter(r["status"] for r in rows)
    n_sugg = sum(1 for r in rows if r["suggestions"])
    L = [f"# Patch-size optimizer report", "",
         f"- input: `{args.json}` (unchanged)", f"- output: `{paths['.json']}`", f"- review CSV: `{paths['_review.csv']}`",
         f"- tool {TOOL} {VERSION}; homogeneity checks: {args.homogeneity}; max half {HMAX}; plateau {PLATEAU:.0%}; "
         f"margin {MARGIN} px", "",
         f"## Counts ({len(rows)} pairs; {len(load.get('deleted', []))} deleted pairs untouched)", "",
         "| type | pairs | grown | unchanged | flagged | with a suggested move | boundary not locatable |",
         "|---|---|---|---|---|---|---|"]
    for t in sorted({r["type"] for r in rows}) + ["all"]:
        R = [r for r in rows if t == "all" or r["type"] == t]
        c = Counter(r["status"] for r in R)
        L.append(f"| {t} | {len(R)} | {c['grown']} | {c['unchanged']} | {c['flagged']} | "
                 f"{sum(1 for r in R if r['suggestions'])} | {sum(1 for r in R if not r['locatable'])} |")
    stops = Counter(v for r in rows for v in r["stop"].values())
    flag_kinds = Counter(f.split(": ", 1)[1].split(" (")[0] for r in rows for f in r["flags"] for _ in [0])
    L += ["", "What stopped growth (per patch, unflagged pairs): " + ", ".join(f"{k or 'n/a'} {v}" for k, v in stops.most_common()),
          "", "First failed check of flagged patches: " + ", ".join(f"{k} {v}" for k, v in flag_kinds.most_common()),
          "", "### How far flagged patches fail (at the annotator's size)", "",
          "Own side: shortfall = how far the patch's farthest pixel centre reaches past (transition - 2 px).", "",
          "| type | own-side fails | <= 0.5 px | 0.5-1 px | 1-2 px | > 2 px |", "|---|---|---|---|---|---|"]
    for t in sorted({r["type"] for r in rows}):
        sh = [i["short"] for r in rows if r["type"] == t for i in r["finfo"].values() if "own side" in i["kinds"]]
        b = np.histogram(sh, [-1e9, 0.5, 1, 2, 1e9])[0] if sh else [0] * 4
        L.append(f"| {t} | {len(sh)} | " + " | ".join(str(int(x)) for x in b) + " |")
    L += ["", "Plateau: change of the median after a 3 px outward move, % of the step, by the patch's current half.", "",
          "| type | current half | plateau fails | 10-15 % | 15-25 % | 25-50 % | > 50 % |", "|---|---|---|---|---|---|---|"]
    for t in sorted({r["type"] for r in rows}):
        for hh in (1, 2, 3):
            pv = [i["plateau"] for r in rows if r["type"] == t for i in r["finfo"].values()
                  if "plateau" in i["kinds"] and (i["h"] == hh or (hh == 3 and i["h"] >= 3))]
            b = np.histogram(pv, [0, 0.15, 0.25, 0.5, 1e9])[0] if pv else [0] * 4
            L.append(f"| {t} | {hh if hh < 3 else '>= 3'} | {len(pv)} | " + " | ".join(str(int(x)) for x in b) + " |")
    L += ["", "## Half-size distribution, before", "", size_table(rows, "cur"),
          "", "## Half-size distribution, after", "", size_table(rows, "new")]
    L += ["", f"patch_ok (all checks pass at the final sizes): {sum(q['patch_ok'] for q in pairs)} of {len(pairs)} "
          "pairs (" + ", ".join(f"{t} {sum(q['patch_ok'] for q in pairs if q['type'] == t)}/"
                                f"{sum(1 for q in pairs if q['type'] == t)}" for t in sorted({q['type'] for q in pairs})) + ")"]
    if not args.no_isd_diagnostic:
        ok_t = {q["t"] for q in pairs if q["patch_ok"]}
        diag = isd_diagnostic(before, pairs, images)
        diag_ok = isd_diagnostic([q for q in before if q["t"] in ok_t], [q for q in pairs if q["t"] in ok_t], images)
        L += ["", "## Diagnostic only (ISD map read after all decisions; aggregate, never per pair)", "",
              "eq. 3 step spread = angle of each pair's unit step to its image's mean unit step (same type); "
              "angle to ISD at the segment midpoint (m pairs folded to [0, 90]). Percentiles 25/50/75/90, degrees.", "",
              "| type | n | spread before | spread after | ISD angle before | ISD angle after |", "|---|---|---|---|---|---|"]
        L[-2] = "| pairs | type | n | spread before | spread after | ISD angle before | ISD angle after |"
        L[-1] = "|---|---|---|---|---|---|---|"
        for scope, dg in (("all", diag), ("patch_ok", diag_ok)):
            for t in sorted(dg["after"]):
                b, a = dg["before"].get(t, {}), dg["after"][t]
                L.append(f"| {scope} | {t} | {a['n']} | {b.get('spread_deg_p25_50_75_90')} | {a['spread_deg_p25_50_75_90']} | "
                         f"{b.get('isd_angle_deg_p25_50_75_90')} | {a['isd_angle_deg_p25_50_75_90']} |")
    paths["_report.md"].write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return paths


# ---------------------------------------------------------------- self-test
def selftest():
    """Synthetic: (1) a step edge with a known linear penumbra; (2) a patch next to a second material."""
    H, W = 200, 200
    noise = [(0.5, 50.0)] * 3
    rng = np.random.default_rng(0)
    cols = np.arange(W)
    # (1) lit 20000 DN for col < 96, shadow 4000 DN for col > 104, linear ramp in intensity between. On the LOG
    #     profile the 10-90 % transition is where I = 20000 * 0.2^0.1 = 17025 (col 97.49) and 20000 * 0.2^0.9 = 4718
    #     (col 103.64). A at col 92: farthest pixel 92 + h <= 97.49 - 2  ->  h = 3.  B at col 108: 108 - h >= 105.64
    #     ->  h = 2.
    lvl = np.interp(cols, [96, 104], [20000, 4000])
    img = np.repeat(np.repeat(lvl[None, :, None], H, 0), 3, 2)
    img = img * np.array([1.0, 0.9, 0.8])
    img = np.clip(img + rng.normal(0, 1, img.shape) * np.sqrt(0.5 * img + 50), 1, 60000)
    ims = PC.Images()
    d = ims.add("syn1", img, noise)
    q = dict(image="syn1", type="i", a_row=100, a_col=92, b_row=100, b_col=108, half=1, t=1)
    r = analyze(d, q)
    print("test 1 (penumbra 96-104, A at col 92, B at col 108):", r["new"], r["stop"])
    assert r["new"] == (3, 2), r
    # (2) material 2 (different colour) for rows <= 97; A at row 100 (2.5 px away); boundary between A and B lit/shadow
    img2 = np.repeat(np.repeat(np.interp(cols, [118, 122], [20000, 4000])[None, :, None], H, 0), 3, 2) * np.array([1.0, 0.9, 0.8])
    img2[:98, :, :] *= np.array([0.6, 1.0, 1.3])
    img2 = np.clip(img2 + rng.normal(0, 1, img2.shape) * np.sqrt(0.5 * img2 + 50), 1, 60000)
    d2 = ims.add("syn2", img2, noise)
    q2 = dict(image="syn2", type="i", a_row=100, a_col=90, b_row=100, b_col=150, half=1, t=2)
    r_sides = analyze(d2, q2, "spec+sides")
    r_spec = analyze(d2, q2, "spec")
    print("test 2 (material 2 at rows <= 97, A at row 100): spec+sides", r_sides["new"], r_sides["stop"],
          "| spec only", r_spec["new"], r_spec["stop"])
    assert r_sides["new"][0] == 2, r_sides       # h=3 would take in row 97
    # (3) idempotence of the decision: applying the result and rerunning changes nothing
    for dd, qq in ((d, q), (d2, q2)):
        q3 = json.loads(json.dumps(qq))
        res = analyze(dd, q3)
        snap = PC.snapshot(q3)
        PC.set_halves(q3, *res["new"])
        PC.log_edit(q3, "autosize", snap, TOOL, VERSION)
        assert analyze(dd, q3)["status"] == "unchanged"
    print("selftest OK" + ("" if r_spec["new"][0] == 2 else
                           f"  (note: with the spec criterion alone patch A grows to {r_spec['new'][0]}: MAD is robust "
                           f"to the second material until it fills ~43% of the patch)"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("json", nargs="?", type=Path)
    ap.add_argument("--images", type=Path, default=C.IMAGE_DIR)
    ap.add_argument("--out-dir", type=Path, default=C.OUT / "annotate")
    ap.add_argument("--homogeneity", choices=["spec", "spec+sides"], default="spec+sides")
    ap.add_argument("--no-isd-diagnostic", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
    elif args.json:
        run(args)
    else:
        ap.error("give a pairs JSON or --selftest")


if __name__ == "__main__":
    main()
