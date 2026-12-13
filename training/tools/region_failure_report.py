"""Items 2-6 report for the region failure-mode analysis (called by region_failure_modes.py report). Train only."""

import json
from collections import Counter, defaultdict

import numpy as np

import region_failure as RF

OUT = RF.OUT
TS = RF.TS
WK = ("i", "m", "d_R")
NAME = {"i": "i", "m": "m", "d_R": "d"}


def load():
    base = {(p["image"], p["id"]): p for p in RF.load_pairs()}
    col = json.loads((OUT / "modes_collect.json").read_text())
    pr = json.loads((OUT / "proxy.json").read_text())["validation"]["frozen map, 60 images, d_soft_conf frozen solve"]
    dpass = {k: pr[k]["dpass"]["value"] / 100 for k in WK}
    P = []
    for s, v in col.items():
        for r in v["pairs"]:
            b = base[(s, r["id"])]
            if not b["el030"]:
                continue
            P.append({**b, **r, "alpha": v["alpha"]})
    n = Counter(p["kind"] for p in P)
    w = {"i": 100 / (2 * n["i"]), "m": 100 / (2 * n["m"]), "d_R": 100 / n["d_R"]}
    return P, col, dpass, w, n


def rt(p, m):
    return RF.right(p["kind"], p[f"rel_{m}"])


def est(P, a, b, dpass, w):
    """Proxy-estimated (Δsplit, Δlong-range) going from map a to map b."""
    ds = dl = 0.0
    for p in P:
        d = int(rt(p, b)) - int(rt(p, a))
        if d:
            v = -d * dpass[p["kind"]] * w[p["kind"]]
            if p["kind"] == "d_R":
                dl += v
            else:
                ds += v
    return ds, dl


def acc(P, m):
    return {k: 100 * np.mean([rt(p, m) for p in P if p["kind"] == k]) for k in WK}


def auc(pos, neg):
    """P(pos > neg) + ½ P(tie)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return None
    gt = (pos[:, None] > neg[None]).mean()
    eq = (pos[:, None] == neg[None]).mean()
    return float(gt + 0.5 * eq)


def youden(pos, neg):
    """Best threshold t for 'feature >= t' flags pos (wrong merges): (t, J, pos flagged, neg flagged)."""
    vals = np.unique(np.concatenate([pos, neg]))
    best = None
    for t in vals:
        tp, fp = np.mean(np.asarray(pos) >= t), np.mean(np.asarray(neg) >= t)
        if best is None or tp - fp > best[1]:
            best = (float(t), float(tp - fp), int(np.sum(np.asarray(pos) >= t)), int(np.sum(np.asarray(neg) >= t)))
    return best


def actual_stage4():
    R = RF.load_rows(*RF.VALID["stage4"])
    out = {}
    for v in ("frozen", "cand", "candlink"):
        rows = [r for rr in R[f"d_soft_conf.g_none.r_{v}"].values() for r in rr]
        er = lambda k: np.mean([r["fail0.30"] for r in rows if r["kind"] == k and r["el0.30"]])
        out[v] = dict(split=50 * (er("i") + er("m")), lr=100 * er("d_R"))
    return out


def report():
    P, col, dpass, w, n = load()
    L = ["# Region building and linking: failure modes, items 2–6 (train only, 60 images; τ* 0.30 eligible pairs)", "",
         f"Pairs: i {n['i']}, m {n['m']}, d {n['d_R']}. Pair weights: i {w['i']:.4f} and m {w['m']:.4f} split points, d {w['d_R']:.4f} "
         f"long-range points. Δpass (item 1, frozen map, arm d solve, 60): i {dpass['i']:.3f}, m {dpass['m']:.3f}, d {dpass['d_R']:.3f}. "
         "Expected Δ = Σ ±1 × Δpass × weight (negative = better).", "",
         f"Checks: cone-1.5° (α-rule) images {sum(v['alpha'] for v in col.values())} of 60; linking recompute equals candlink on "
         f"{sum(v['link_ok'] for v in col.values())} of 60.", ""]
    J = {}
    # ---- estimator check on the 12
    screen = set(json.loads((RF.CM.EDGE / "configs" / "pipeline_study" / "imagesets.json").read_text())["sets"]["screen12"])
    P12 = [p for p in P if p["image"] in screen]
    n12 = Counter(p["kind"] for p in P12)
    w12 = {"i": 100 / (2 * n12["i"]), "m": 100 / (2 * n12["m"]), "d_R": 100 / n12["d_R"]}
    act = actual_stage4()
    L += ["## Estimator check on the 12 (proxy-estimated vs actual Stage 4 change, arm d, geometry none; points)", "",
          "| change | estimated Δsplit | actual Δsplit | estimated Δlong-range | actual Δlong-range |", "|---|---|---|---|---|"]
    for v in ("cand", "candlink"):
        es, el = est(P12, "frozen", v, dpass, w12)
        L.append(f"| frozen → {v} | {es:+.2f} | {act[v]['split'] - act['frozen']['split']:+.2f} | {el:+.2f} | {act[v]['lr'] - act['frozen']['lr']:+.2f} |")
        J[f"check|{v}"] = dict(est_split=es, act_split=act[v]["split"] - act["frozen"]["split"], est_lr=el, act_lr=act[v]["lr"] - act["frozen"]["lr"])
    L += ["", "Group accuracy (% of pairs with the right relation):", "", "| map | i | m | d |", "|---|---|---|---|"]
    for m in ("frozen", "X", "cand", "candlink"):
        a = acc(P, m)
        L.append(f"| {m} | {a['i']:.1f} | {a['m']:.1f} | {a['d_R']:.1f} |")
    # ---- item 2
    L += ["", "## 2. Candidate vs frozen: pairs whose relation's rightness changes", "",
          "Step: α rule (frozen → cone-1.5° map, depth off) or depth bound (→ cand). Boundary: the separating boundary type in the map where the pair is split.", "",
          "| type | direction | step | boundary | pairs | raw weight | expected Δ (points) |", "|---|---|---|---|---|---|---|"]
    t2 = defaultdict(lambda: [0, 0.0, 0.0])
    for p in P:
        rf, rc = rt(p, "frozen"), rt(p, "cand")
        if rf == rc:
            continue
        k = p["kind"]
        dirn = "wrong → right" if rc else "right → wrong"
        step = "α rule" if rt(p, "X") != rf else "depth bound"
        split_in = "cand" if p["rel_cand"] == "different" else ("frozen" if p["rel_frozen"] == "different" else None)
        bnd = p[f"cross_{split_in}"] if split_in else "a patch with no group"
        key = (NAME[k], dirn, step, bnd)
        t2[key][0] += 1
        t2[key][1] += w[k]
        t2[key][2] += -(1 if rc else -1) * dpass[k] * w[k]
    for key in sorted(t2, key=lambda k: (k[0], k[1], -abs(t2[k][2]))):
        c, rw, e = t2[key]
        L.append(f"| {' | '.join(key)} | {c} | {rw:.2f} | {e:+.2f} |")
    J["item2"] = {" / ".join(k): v for k, v in t2.items()}
    es, el = est(P, "frozen", "cand", dpass, w)
    esa, ela = est(P, "frozen", "X", dpass, w)
    esd, eld = est(P, "X", "cand", dpass, w)
    L += ["", f"Totals, frozen → cand: expected Δsplit {es:+.2f}, Δlong-range {el:+.2f} (α rule {esa:+.2f} / {ela:+.2f}; depth bounds {esd:+.2f} / {eld:+.2f}).", ""]
    # ---- item 3
    merged = [p for p in P if p["rel_cand"] != "same" and p["rel_candlink"] == "same"]
    wrong = [p for p in merged if p["kind"] == "m"]
    rightm = [p for p in merged if p["kind"] in ("i", "d_R")]
    missed = [p for p in P if p["kind"] == "d_R" and p["rel_candlink"] != "same"]
    L += ["## 3. Linking (cand → candlink)", "",
          f"Linking merges {len(merged)} pairs: wrong (m) {len(wrong)}, right {len(rightm)} (d {sum(p['kind'] == 'd_R' for p in rightm)}, i {sum(p['kind'] == 'i' for p in rightm)}). "
          "Linking only merges, so no i pair can be merged wrongly.", ""]
    es, el = est(P, "cand", "candlink", dpass, w)
    L += [f"Expected effect of linking: Δsplit {es:+.2f}, Δlong-range {el:+.2f}; wrong merges cost {sum(dpass['m'] * w['m'] for _ in wrong):+.2f} split points; "
          f"right merges gain {-sum(dpass[p['kind']] * w[p['kind']] for p in rightm if p['kind'] == 'i'):+.2f} split and "
          f"{-sum(dpass['d_R'] * w['d_R'] for p in rightm if p['kind'] == 'd_R'):+.2f} long-range points.", ""]
    feats = ("dchi", "height", "area_min", "area_max", "nint_min")
    fv = lambda Q, f: [q["feat"][f] for q in Q if q["feat"].get(f) is not None]
    L += ["| group | n | dχ median [IQR] | join height median | min area median | adjacent | covered share of shared boundary (adjacent) median |", "|---|---|---|---|---|---|---|"]
    q3 = lambda x: (f"{np.median(x):.3f} [{np.percentile(x, 25):.3f}, {np.percentile(x, 75):.3f}]" if len(x) else "n/a")
    for nm, Q in (("wrong merges (m)", wrong), ("right merges (d, i)", rightm), ("missed links (d still split)", missed)):
        adjv = [q["feat"].get("adjacent") for q in Q if "adjacent" in q["feat"]]
        cov = fv(Q, "covered_share")
        L.append(f"| {nm} | {len(Q)} | {q3(fv(Q, 'dchi'))} | {q3(fv(Q, 'height'))} | {np.median(fv(Q, 'area_min')) if fv(Q, 'area_min') else 'n/a'} | "
                 f"{sum(adjv)}/{len(adjv)} | {np.median(cov) if cov else 'n/a'} |")
    L += ["", "Separation of wrong from right merges (AUC = P(feature of a wrong merge > a right merge's); best single threshold by Youden J, flagging ≥ t):", "",
          "| feature | AUC | threshold | J | wrong merges flagged | right merges flagged | expected Δsplit / Δlong-range if flagged merges were undone |", "|---|---|---|---|---|---|---|"]
    sep = {}
    for f in feats + ("adjacent", "covered_share"):
        get = (lambda q, f=f: float(q["feat"].get(f) or 0.0)) if f in ("adjacent", "covered_share") else (lambda q, f=f: q["feat"].get(f))
        pos = [get(q) for q in wrong if get(q) is not None]
        neg = [get(q) for q in rightm if get(q) is not None]
        A_ = auc(pos, neg)
        for sign, lab in ((1, "≥"), (-1, "≤")):
            yb = youden([sign * x for x in pos], [sign * x for x in neg]) if pos and neg else None
            if yb is None:
                continue
            t = sign * yb[0]
            flag = lambda q: get(q) is not None and sign * get(q) >= yb[0]
            ds = sum(-dpass["m"] * w["m"] for q in wrong if flag(q)) + sum(dpass["i"] * w["i"] for q in rightm if q["kind"] == "i" and flag(q))
            dl = sum(dpass["d_R"] * w["d_R"] for q in rightm if q["kind"] == "d_R" and flag(q))
            sep[f"{f} {lab}"] = dict(auc=A_, t=t, J=yb[1], wrong=yb[2], right=yb[3], dsplit=ds, dlr=dl)
            L.append(f"| {f} ({lab}) | {A_ if A_ is None else format(A_, '.3f')} | {t:.4g} | {yb[1]:.3f} | {yb[2]}/{len(pos)} | {yb[3]}/{len(neg)} | {ds:+.2f} / {dl:+.2f} |")
    J["item3"] = dict(n_merged=len(merged), n_wrong=len(wrong), n_right=len(rightm), n_missed=len(missed), separation=sep)
    reasons = Counter()
    for q in missed:
        f = q["feat"]
        if q["rel_candlink"] == "none":
            reasons["a patch with no group"] += 1
        elif "dchi" not in f:
            reasons["same s2 region but not same group (patch majority)"] += 1
        elif not f["eligible"]:
            reasons["a region below A_min 200 or < 20 interior px (never linked)"] += 1
        elif f["height"] is not None and f["height"] <= 0.08:
            reasons["eligible, joins at height ≤ 0.08"] += 1
        elif f["height"] is not None and f["height"] <= 0.10:
            reasons["eligible, joins at height 0.08–0.10"] += 1
        else:
            reasons["eligible, joins above 0.10"] += 1
    L += ["", f"Missed links ({len(missed)} d pairs not in one group after linking), by reason:", ""]
    L += [f"- {k}: {v} ({100 * v / len(missed):.0f} %)" for k, v in reasons.most_common()]
    J["item3"]["missed_reasons"] = dict(reasons)
    # ---- item 4
    helpful = [p for p in P if p["kind"] == "m" and not rt(p, "frozen") and rt(p, "cand")]
    back = [p for p in helpful if not rt(p, "candlink")]
    L += ["", "## 4. Interaction", "",
          f"The candidate separates {len(helpful)} m pairs that frozen merged ({len(helpful) * w['m']:.2f} split points raw, expected {-len(helpful) * dpass['m'] * w['m']:+.2f}). "
          f"Linking merges back {len(back)} of them ({100 * len(back) / max(len(helpful), 1):.0f} %; expected cost {len(back) * dpass['m'] * w['m']:+.2f} split points).", ""]
    J["item4"] = dict(helpful=len(helpful), merged_back=len(back))
    # ---- item 5
    L += ["## 5. Gloss: what splits the d pairs (train)", "", "| images | map | d pairs | split (different) | by depth | by material | by other | off-segment | a patch with no group |",
          "|---|---|---|---|---|---|---|---|---|"]
    for gname, f in (("glossy (13)", lambda p: p["glossy"]), ("non-glossy of the 42", lambda p: not p["glossy"] and p["set"] != "draw54"),
                     ("the 38", lambda p: p["set"] == "draw54")):
        Q = [p for p in P if p["kind"] == "d_R" and f(p)]
        for m in ("frozen", "cand", "candlink"):
            sp = [p for p in Q if p[f"rel_{m}"] == "different"]
            c = Counter(p[f"cross_{m}"] for p in sp)
            pc = lambda x: f"{x} ({100 * x / len(Q):.0f} %)"
            L.append(f"| {gname} | {m} | {len(Q)} | {pc(len(sp))} | {pc(c['depth'])} | {pc(c['material'])} | {pc(c['other'])} | {pc(c['off-segment'])} | "
                     f"{pc(sum(p[f'rel_{m}'] == 'none' for p in Q))} |")
            J[f"item5|{gname}|{m}"] = dict(n=len(Q), split=len(sp), **c)
    # ---- item 6: failure modes under candlink
    modes = defaultdict(lambda: [0, 0.0])
    for p in P:
        if rt(p, "candlink"):
            continue
        k = p["kind"]
        if k == "m":
            mode = "m merged by linking" if p["rel_cand"] != "same" else "m merged in region building (cand)"
        elif p["rel_candlink"] == "none":
            mode = f"{NAME[k]}: a patch with no group"
        else:
            f = p["feat"]
            sub = ""
            if k == "d_R":
                sub = (", never linkable (small region)" if ("eligible" in f and not f["eligible"]) else
                       ", linkable but χ too far" if "eligible" in f else "")
            mode = f"{NAME[k]} split by {p['cross_candlink']} boundary{sub}"
        modes[mode][0] += 1
        modes[mode][1] += dpass[k] * w[k]
    L += ["", "## 6. Failure modes under candlink, ranked (expected weight = pairs × Δpass × weight; split points for i and m, long-range for d)", "",
          "| mode | pairs | expected weight at stake |", "|---|---|---|"]
    for mname, (c, wt) in sorted(modes.items(), key=lambda kv: -kv[1][1]):
        L.append(f"| {mname} | {c} | {wt:.2f} |")
    J["item6_modes"] = {k: v for k, v in modes.items()}
    # variants
    variants = sorted({k[4:] for k in P[0] if k.startswith("rel_V")})
    L += ["", "### Variant grid (proxy, 60 train images)", "",
          "| variant | i acc | m acc | d acc | Δacc vs candlink i / m / d | est. Δsplit vs candlink | est. Δlong-range vs candlink | est. Δsplit vs frozen | est. Δlong-range vs frozen |",
          "|---|---|---|---|---|---|---|---|---|"]
    a0 = acc(P, "candlink")
    G = {}
    for v in ["frozen", "X", "cand", "candlink"] + variants:
        a = acc(P, v)
        s1, l1 = est(P, "candlink", v, dpass, w)
        s0, l0 = est(P, "frozen", v, dpass, w)
        G[v] = dict(acc=a, ds_cl=s1, dl_cl=l1, ds_fr=s0, dl_fr=l0)
        L.append(f"| {v} | {a['i']:.1f} | {a['m']:.1f} | {a['d_R']:.1f} | {a['i'] - a0['i']:+.1f} / {a['m'] - a0['m']:+.1f} / {a['d_R'] - a0['d_R']:+.1f} | "
                 f"{s1:+.2f} | {l1:+.2f} | {s0:+.2f} | {l0:+.2f} |")
    J["variants"] = G
    # selection (rule fixed before the grid was computed): per family, est. Δsplit vs frozen <= +0.5, lowest est. Δlong-range vs frozen
    L += ["", "### Proposals (rule fixed before the grid was computed: per family, estimated Δsplit vs frozen ≤ +0.5; lowest estimated Δlong-range vs frozen)", ""]
    picks = {}
    for fam in ("V1", "V2", "V3"):
        cand_ = [(v, g) for v, g in G.items() if v.startswith(fam) and g["ds_fr"] <= 0.5]
        if cand_:
            v, g = min(cand_, key=lambda x: (x[1]["dl_fr"], x[1]["ds_fr"]))
            picks[fam] = v
            L.append(f"- **{fam}: {v}**: accuracy i {g['acc']['i']:.1f} / m {g['acc']['m']:.1f} / d {g['acc']['d_R']:.1f} %; vs frozen Δsplit {g['ds_fr']:+.2f}, "
                     f"Δlong-range {g['dl_fr']:+.2f}; vs candlink Δsplit {g['ds_cl']:+.2f}, Δlong-range {g['dl_cl']:+.2f}.")
        else:
            L.append(f"- {fam}: no variant meets Δsplit ≤ +0.5 vs frozen.")
    J["picks"] = picks
    (OUT / "modes.json").write_text(json.dumps(J, indent=1, default=float))
    (OUT / "modes.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
