"""Report for h35_variants_v2.py (imported by `h35_variants_v2.py report`). Descriptive; no variant is adopted or frozen."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C
import h35_variants_v2 as V

HERE = Path(__file__).resolve().parent
ARMS_ALL = ("base", "sb", "cap", "ratio", "clean", "illum")
LABEL = {"base": "base", "sb": "frozen H35-SB", "cap": "(1) dielectric cap", "ratio": "(1d) surface-ratio (descriptive)", "clean": "(2) clean-surface bound",
         "illum": "(3) illuminant-line S"}
NEWCONF_CONFIRM = ["1794790714960", "1794790852717", "1794790609947", "1794794322546"]


def real_context():
    import glossy_strata as GS
    import walkthrough as W
    ctx = {}
    for setname in ("glossy", "glossy_confirm", "dev"):
        cfg = W.set_config(setname)
        D = {str(r["t"]): r for r in json.loads((W.OUT / f"desc_{setname}.json").read_text())["recs"]}
        Q = {str(q["t"]): q for q in cfg["pairs"]}
        if setname == "glossy":
            sd = HERE / "glossy_dev" / "strata"
        elif setname == "glossy_confirm":
            sd = HERE / "glossy_confirm" / "frozen" / "strata"
        else:
            sd = None
        strata = {n: {str(r["t"]) for r in json.loads((sd / f"{n}.json").read_text())["pairs"]} for n in ("glass_over_backing", "glass_side", "bare_metal")} if sd else \
            {n: set() for n in ("glass_over_backing", "glass_side", "bare_metal")}
        if sd:
            kept = {str(t) for t in json.loads((sd / "thinning_kept.json").read_text())["30"]}
        else:
            P = [dict(q, a_row=float(q["a_row"]), a_col=float(q["a_col"]), b_row=float(q["b_row"]), b_col=float(q["b_col"])) for q in cfg["pairs"]
                 if q["image"] == "taiwei_cui_084"]
            kept = {str(t) for t in GS.thin(P, 30.0)}
        ctx[setname] = dict(D=D, Q=Q, strata=strata, kept=kept)
    return ctx


def flag(q, k):
    return str(q.get(k, "")).strip() in ("1", "True", "true")


def pooled_D(per, stems, lam):
    A = np.array([per[s] for s in stems])
    def f(X):
        dr = (X[..., 0] - X[..., 1]) / np.maximum(X[..., 2], 1e-12)
        dc = (X[..., 3] - X[..., 4]) / np.maximum(X[..., 5], 1e-12)
        return dr - lam * dc, dr, dc
    d, dr, dc = f(A.sum(0))
    idx = np.random.default_rng(0).integers(0, len(stems), (2000, len(stems)))
    b = f(A[idx].sum(1))[0]
    loo = [f(np.delete(A, j, 0).sum(0))[0] for j in range(len(stems))]
    return float(d), float(dr), float(dc), tuple(np.percentile(b, [2.5, 97.5])), (float(min(loo)), float(max(loo)))


def report():
    import glossy_strata as GS
    R = json.loads((V.OUT / "real" / "data.json").read_text())
    ctx = real_context()
    L = ["# H35-SB variants v2 (NEXT_PLAN.md; descriptive; no variant adopted or frozen)", "",
         "**None of these images can validate a variant; all are development data. Validation needs new captures.**", "",
         "Arms and constants: `h35_variants_v2.py` docstring (fixed in NEXT_PLAN.md before any S was inspected). H29 base primary, SM base secondary. "
         "Real: 12 glossy dev + 9 confirmation (frozen labels / strata / 30 px thinning) + taiwei_cui_084 (dev v2 labels, thinned at 30 px here) + 5 B images. "
         "Weight form, |s(4)|-weighted; image bootstrap 2000 (seed 0); LOO = leave-one-image-out range.", ""]
    base_ok = all(r["base_ok"] for r in R)
    L.append(f"SM base equals the frozen detector's material on all {len(R)} real images: {base_ok}. Frozen-SB replica asserted equal to glossy_h35sb.release_sb on every image.")
    imgs = [r for r in R if r["set"] != "B"]
    # ------------------------------------------------ real measures
    for b in ("h29", "sm"):
        L += ["", f"## Real images, {b.upper()} base{' (primary)' if b == 'h29' else ' (secondary)'}", ""]
        rows, per_D, newc = {}, {a: {} for a in ARMS_ALL}, {}
        for thin in (True, False):
            tab = []
            for a in ARMS_ALL:
                cg = dict(gw=0, gr=0, miss=0, rec=0, mw=0, mc=0, lw=0, lc=0)
                nc = dict(G=0, L=0, non=0, strata=0)
                for r in imgs:
                    cx = ctx[r["set"]]
                    cb, ca = r["cells"][f"{b}_base"], r["cells"][f"{b}_{a}"]
                    for t, c in ca.items():
                        if t in r["sky_drop"] or (thin and t not in cx["kept"]):
                            continue
                        q, w = cx["Q"][t], cx["D"][t]["w4"]
                        st = next((n for n, S in cx["strata"].items() if t in S), "main")
                        g, l = flag(q, "glossy"), flag(q, "lightness")
                        if cx["D"][t]["type"] == "m" and c["wrel_long"] and not cb[t]["wrel_long"] and a != "base":
                            nc["strata" if st != "main" else ("L" if g and l else "G" if g else "non")] += 1
                        if st != "main" or r["set"] == "dev":
                            continue
                        if cx["D"][t]["type"] != "m" and g:
                            cg["gw"] += w
                            cg["gr"] += w * c["wrel"]
                            if not cb[t]["wrel"]:
                                cg["miss"] += w
                                cg["rec"] += w * c["wrel"]
                        elif cx["D"][t]["type"] == "m" and g:
                            cg["mw"] += w
                            cg["mc"] += w * c["wrel_long"]
                            if l:
                                cg["lw"] += w
                                cg["lc"] += w * c["wrel_long"]
                tab.append((a, cg, nc))
            L += [f"### {'thinned 30 px (primary)' if thin else 'all pairs (secondary)'}", "",
                  "| arm | G i/b recall | share of base-missed G i/b weight recovered | G m conf_long | L conf_long | new conf vs base: G / L / non-G (main) | new conf in strata |",
                  "|---|---|---|---|---|---|---|"]
            for a, cg, nc in tab:
                eff = "–" if a == "base" else "%.3f" % (cg["rec"] / max(cg["miss"], 1e-12))
                ncs = "–" if a == "base" else "%d / %d / %d" % (nc["G"], nc["L"], nc["non"])
                nst = "–" if a == "base" else str(nc["strata"])
                L.append(f"| {LABEL[a]} | {cg['gr'] / max(cg['gw'], 1e-12):.3f} | {eff} | "
                         f"{cg['mc'] / max(cg['mw'], 1e-12):.3f} | {cg['lc'] / max(cg['lw'], 1e-12):.3f} | {ncs} | {nst} |")
            L.append("")
        # overall D(lambda), thinned main set incl. 084
        stems = sorted(r["stem"] for r in imgs)
        L += ["### Overall D(λ), thinned main set, 22 images (all i/b recall and m conf_long)", "",
              "| arm | vs | Δ recall | Δ conf_long | D(0.25) [CI] (LOO) | D(0.5) [CI] (LOO) |", "|---|---|---|---|---|---|"]
        for a in ARMS_ALL[1:]:
            for ref in ("base", "sb") if a != "sb" else ("base",):
                per = {}
                for r in imgs:
                    cx = ctx[r["set"]]
                    x = np.zeros(6)
                    ca, cr = r["cells"][f"{b}_{a}"], r["cells"][f"{b}_{ref}"]
                    for t, c in ca.items():
                        if t in r["sky_drop"] or t not in cx["kept"] or any(t in S for S in cx["strata"].values()):
                            continue
                        w = cx["D"][t]["w4"]
                        if cx["D"][t]["type"] == "m":
                            x[3:] += [w * c["wrel_long"], w * cr[t]["wrel_long"], w]
                        else:
                            x[:3] += [w * c["wrel"], w * cr[t]["wrel"], w]
                    per[r["stem"]] = x
                cells = []
                for lam in (0.25, 0.5):
                    d, dr, dc, ci, loo = pooled_D(per, stems, lam)
                    cells.append(f"{d:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] ({loo[0]:+.4f} to {loo[1]:+.4f})")
                d, dr, dc, _, _ = pooled_D(per, stems, 0.25)
                L.append(f"| {LABEL[a]} | {LABEL[ref]} | {dr:+.4f} | {dc:+.4f} | {cells[0]} | {cells[1]} |")
        # strata releases
        L += ["", "### Glass-side and bare-metal pairs: releases near them (≤ 6 px of the segment) and newly relaxed", "",
              "| arm | glass-side: pairs with releases / px / newly relaxed | bare-metal: pairs with releases / px / newly relaxed |", "|---|---|---|"]
        for a in ARMS_ALL[1:]:
            out_ = []
            for st in ("glass_side", "bare_metal"):
                npair = npx = nrel = 0
                for r in imgs:
                    cx = ctx[r["set"]]
                    nr = r["near"][f"{b}_{a}"]
                    for t in cx["strata"][st]:
                        if t in nr:
                            npair += 1
                            npx += nr[t][0]
                        ca, cb = r["cells"][f"{b}_{a}"].get(t), r["cells"][f"{b}_base"].get(t)
                        if ca is None:
                            continue
                        f = "wrel_long" if cx["D"][t]["type"] == "m" else "wrel"
                        nrel += bool(ca[f] and not cb[f])
                out_.append(f"{npair} / {npx} / {nrel}")
            L.append(f"| {LABEL[a]} | {out_[0]} | {out_[1]} |")
        fb = sum(r["info"][b]["clean"]["fallback"] for r in R)
        ns = sum(r["info"][b]["clean"]["surfaces"] for r in R)
        L += ["", f"Clean-surface bound fallbacks (< {V.CLEAN_MIN} remaining candidates → frozen SB bound): **{fb} of {ns} surfaces** on the {len(R)} real images."]
        L.append("Released material px per arm (all real images): " + ", ".join(f"{LABEL[a]} {sum(r['info'][b][a]['released_px'] for r in R)}" for a in ARMS_ALL[1:]) + ".")
    # 084 R-ADD
    r84 = next(r for r in R if r["stem"] == "taiwei_cui_084")
    D84 = ctx["dev"]["D"]
    radd = [t for t, r_ in D84.items() if r_["image"] == "taiwei_cui_084" and r_.get("failure") == "recall" and r_.get("class") == "R-ADD"]
    L += ["", f"### taiwei_cui_084: the {len(radd)} R-ADD misses, weight-relaxed (H29 base)", "",
          "| " + " | ".join(LABEL[a] for a in ARMS_ALL) + " |", "|" + "---|" * len(ARMS_ALL),
          "| " + " | ".join(str(sum(r84["cells"][f"h29_{a}"][t]["wrel"] for t in radd)) for a in ARMS_ALL) + " |"]
    # ------------------------------------------------ metal
    L += metal_section(R)
    # ------------------------------------------------ new confusion crops (H29 base, any tag, all pairs)
    L += newconf_page(R, ctx)
    # ------------------------------------------------ synthetic
    L += synth_section()
    # ------------------------------------------------ S / L_env (after the runs)
    L += s_lenv_section(R, ctx)
    rd = V.DOC / "h35_variants_v2.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (V.DOC / "h35_variants_v2.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def groups_of(rel):
    lab, n = ndi.label(cv2.dilate(rel.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0, structure=np.ones((3, 3)))
    g = sorted([(int((rel & (lab == k)).sum()), k) for k in range(1, n + 1)], key=lambda x: -x[0])
    return lab, g


def metal_section(R):
    import glossy_confirm_score as GCS
    vd = json.loads((GCS.RUN / "metal" / "verdict.json").read_text())["images"]
    L = ["", "## Metal check (5 B images, H29 base): released px inside the owner's judged groups", "",
         "Groups = frozen H35-SB's released pixels, 8-connected after a 13 × 13 dilation, largest first (as the inspection page and verdict.json). "
         "Released px outside every group form NEW groups, rendered for the owner's judgement (not counted as metal / not metal).", "",
         "| image | arm | released px | in judged-metal groups | in judged non-metal groups | in not-judged groups | NEW (outside all groups) | new groups |", "|---|---|---|---|---|---|---|---|"]
    page = V.OUT / "metal_new"
    (page / "crops").mkdir(parents=True, exist_ok=True)
    html = ["<html><meta charset='utf-8'><style>body{font:13px system-ui;background:#111;color:#ddd;margin:16px}img{image-rendering:pixelated;margin:3px}</style>",
            "<h1>NEW release groups on the B images (variants v2; post hoc, descriptive): please judge metal / not metal</h1>"
            "<p>Released pixels (H29 material removed by the variant) outside every frozen-H35-SB group; left plain, right marked red.</p>"]
    nnew = 0
    for s in GCS.B_STEMS:
        Z = np.load(V.OUT / "real" / "masks" / f"{s}.npz")
        Zf = np.load(GCS.RUN / "arms" / f"{s}.npz")
        rel0 = Zf["mat_h29"].astype(bool) & ~Zf["mat_h29_h35sb"].astype(bool)
        assert np.array_equal(rel0, Z["mat_h29_base"].astype(bool) & ~Z["mat_h29_sb"].astype(bool)), f"{s}: frozen-SB release differs"
        lab, groups = groups_of(rel0)
        verdict = {gg["group"]: gg["verdict"] for gg in vd[s]["groups"]}
        gl = np.zeros(lab.max() + 1, object)
        for i, (_, k) in enumerate(groups, 1):
            v = verdict.get(i, "not judged")
            gl[k] = "metal" if v.startswith("metal") else ("unjudged" if v.startswith("not judged") else "nonmetal")
        tone = C.tone(C.load_rgb(GCS.GLOSSY / f"{s}.tif"))
        H, W = rel0.shape
        for a in ARMS_ALL[1:]:
            rel = Z["mat_h29_base"].astype(bool) & ~Z[f"mat_h29_{a}"].astype(bool)
            cls = gl[lab[rel]] if lab.max() else np.array([0] * int(rel.sum()), object)
            ins = lab[rel] > 0
            cnt = {k: int(((cls == k) & ins).sum()) for k in ("metal", "nonmetal", "unjudged")}
            new = rel & (lab == 0)
            nl, ng = groups_of(new) if new.any() else (None, [])
            L.append(f"| {s} | {LABEL[a]} | {int(rel.sum())} | {cnt['metal']} | {cnt['nonmetal']} | {cnt['unjudged']} | {int(new.sum())} | {len(ng)} |")
            if a == "sb" or not ng:
                continue
            html.append(f"<h2>{s} · {LABEL[a]}: {int(new.sum())} new px in {len(ng)} groups</h2>")
            for gi, (npx, k) in enumerate(ng, 1):
                ys, xs = np.nonzero(new & (nl == k))
                cy, cx_ = int(ys.mean()), int(xs.mean())
                S = int(max(64, ys.max() - ys.min() + 24, xs.max() - xs.min() + 24))
                a0, b0 = int(np.clip(cy - S // 2, 0, max(H - S, 0))), int(np.clip(cx_ - S // 2, 0, max(W - S, 0)))
                pl = tone[a0:a0 + S, b0:b0 + S].copy()
                mk = pl.copy()
                mk[(new & (nl == k))[a0:a0 + S, b0:b0 + S]] = (255, 0, 0)
                f = 256 / S
                big = lambda x: cv2.resize(x, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST)
                fn = f"{s}_{a}_{gi}.jpg"
                cv2.imwrite(str(page / "crops" / fn), cv2.cvtColor(np.concatenate([big(pl), np.full((big(pl).shape[0], 4, 3), 255, np.uint8), big(mk)], 1), cv2.COLOR_RGB2BGR))
                html.append(f"<div style='display:inline-block;margin:4px'><img src='crops/{fn}'><br>{s} {LABEL[a]} new group {gi}: {npx} px at row {cy}, col {cx_}</div>")
                nnew += 1
    (page / "index.html").write_text("\n".join(html))
    L += ["", f"Not judged by the owner (recorded as such): visaria_keval_016 57 groups / 591 px, taiwei_cui_104 7 groups / 34 px (frozen H35-SB release). "
          f"NEW groups for judgement: {nnew} crops in `outputs/h35_variants_v2/metal_new/index.html`."]
    return L


def newconf_page(R, ctx):
    import glossy_strata as GS
    page = V.OUT / "newconf"
    (page / "crops").mkdir(parents=True, exist_ok=True)
    html = ["<html><meta charset='utf-8'><style>body{font:13px system-ui;background:#111;color:#ddd;margin:16px}.it{display:inline-block;margin:5px;width:330px}</style>",
            "<h1>New confusions vs H29 per arm (any tag, any stratum, all pairs; post hoc, descriptive)</h1>"]
    L = ["", "## New confusions vs H29 (any tag, any stratum, all pairs)", "", "| arm | pairs (thinned-in) | list |", "|---|---|---|"]
    tones = {}
    for a in ARMS_ALL[1:]:
        lst = []
        for r in R:
            if r["set"] == "B":
                continue
            cx = ctx[r["set"]]
            for t, c in r["cells"][f"h29_{a}"].items():
                if cx["D"][t]["type"] == "m" and c["wrel_long"] and not r["cells"]["h29_base"][t]["wrel_long"]:
                    st = next((n for n, S in cx["strata"].items() if t in S), "main")
                    q = cx["Q"][t]
                    lst.append((r["stem"], t, st, flag(q, "glossy"), flag(q, "lightness"), t in cx["kept"], cx["D"][t]["w4"], r["set"]))
        L.append(f"| {LABEL[a]} | {len(lst)} ({sum(x[5] for x in lst)}) | " + "; ".join(f"{x[0][-3:]} t={x[1]} {x[2]}{' G' if x[3] else ''}{' L' if x[4] else ''}" for x in lst) + " |")
        html.append(f"<h2>{LABEL[a]}: {len(lst)}</h2>")
        for stem, t, st, g, l, k, w, setname in lst:
            if stem not in tones:
                p = next(r_ for r_ in V.real_sets() if r_["stem"] == stem)["img"]
                tones[stem] = cv2.cvtColor(C.tone(C.load_rgb(p)), cv2.COLOR_RGB2BGR)
            q = ctx[setname]["Q"][t]
            qq = dict(q, a_row=float(q["a_row"]), a_col=float(q["a_col"]), b_row=float(q["b_row"]), b_col=float(q["b_col"]), half=int(float(q["half"])),
                      half_a=int(float(q["half_a"])), half_b=int(float(q["half_b"])))
            fn = f"{a}_{t}"
            GS.crops(tones[stem], qq, page / "crops" / f"{fn}_ctx.jpg", page / "crops" / f"{fn}_close.jpg")
            html.append(f"<div class='it'><img src='crops/{fn}_ctx.jpg' width='160'><img src='crops/{fn}_close.jpg' width='160'><div>{stem} t={t} {st}"
                        f"{' G' if g else ''}{' L' if l else ''} |s4| {w:.2f}{'' if k else ' (thinned-out)'}</div></div>")
    (page / "index.html").write_text("\n".join(html))
    L.append("")
    L.append("Crops: `outputs/h35_variants_v2/newconf/index.html`.")
    return L


def synth_section():
    if not (V.OUT / "synth" / "data.json").exists():
        return ["", "## Synthetic", "", "(not run yet)"]
    S = json.loads((V.OUT / "synth" / "data.json").read_text())
    cases = ["G1", "G2", "G3", "G4", "G5", "G6", "G7", "v1_glossy", "v1_glossy_lightonly"]
    L = ["", "## Synthetic (H29 base)", "",
         "Shadow recall = |s(4)|-weighted share of GT centreline pixels within max(2, w/2) px of an illumination detection (G1–G6, v1 glossy). "
         "Lightness-only illumination rate (G7, v1 glossy lightness-only) = the same share on lightness-only boundary pixels (within 2 px; lower is better). "
         "G5 / G6: share of the region's H29 material pixels released, and illumination pixels in the region (all images summed).", "",
         "| case | n | " + " | ".join(LABEL[a] for a in ARMS_ALL) + " |", "|---|---|" + "---|" * len(ARMS_ALL)]
    for c in cases:
        X = [x for x in S if x["case"] == c]
        if not X:
            continue
        vals = [sum(x["res"][a]["whit"] for x in X) / max(sum(x["res"][a]["wsum"] for x in X), 1e-12) for a in ARMS_ALL]
        L.append(f"| {c}{' (illumination rate on lightness-only edges)' if 'lightonly' in c or c == 'G7' else ''} | {len(X)} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    for c in ("G5", "G6"):
        X = [x for x in S if x["case"] == c]
        if not X:
            continue
        mb = sum(x["res"]["base"]["region_mat_base"] for x in X)
        L.append(f"| {c}: region material released / illumination px in region | {len(X)} | " +
                 " | ".join(f"{(sum(x['res'][a]['region_released'] for x in X) / max(mb, 1)):.3f} / {sum(x['res'][a]['region_illum'] for x in X)}" for a in ARMS_ALL) + " |")
    X = [x for x in S if x["case"] == "G4"]
    if X:
        L += ["", "G4 (mixed-material): bound-setting pixels lying on the second-material band — frozen H35-SB "
              f"{sum(x['res']['sb'].get('bound_on_band', 0) for x in X)} of {sum(x['res']['sb'].get('bound_px', 0) for x in X)}; clean-surface bound (pixels at or below its bound) "
              f"{sum(x['res']['clean'].get('bound_on_band', 0) for x in X)} of {sum(x['res']['clean'].get('bound_px', 0) for x in X)}."]
    fb = sum(x["res"]["clean"]["fallback"] for x in S)
    L.append(f"Clean-surface bound fallbacks on synthetic images: {fb} surfaces in total.")
    G6 = [x for x in S if x["case"] == "G6"]
    return L


def s_lenv_section(R, ctx):
    import glossy_confirm_score as GCS
    L = ["", "## Fitted S / L_env (frozen H35-SB, H29 base; reported after the runs, descriptive; F_MAX = 0.2 was fixed before)", ""]
    import m_confusion as MC
    rows = []
    for r in R:
        if r["set"] == "B":
            continue
        cx = ctx[r["set"]]
        Z = np.load(V.OUT / "real" / "masks" / f"{r['stem']}.npz")
        Simg = Z["S_h29_sb"]
        relS = (Z["mat_h29_base"].astype(bool) & ~Z["mat_h29_sb"].astype(bool)) & (Simg > 0)
        def S_near(t):
            pts = MC.seg_hits(cx["Q"][t], relS, tol=V.NEAR_PX)
            return float(np.median(Simg[pts[:, 0], pts[:, 1]])) if len(pts) else None
        for t, c in r["cells"]["h29_sb"].items():
            cb = r["cells"]["h29_base"][t]
            typ = cx["D"][t]["type"]
            if typ != "m" and c["wrel"] and not cb["wrel"] and r["set"] in ("glossy", "dev") and (r["set"] == "dev" or flag(cx["Q"][t], "glossy")):
                sv = S_near(t)
                if sv is not None:
                    rows.append(("dev recovery", r["stem"], t, sv, r["L_env"]))
            if t in NEWCONF_CONFIRM:
                sv = S_near(t)
                rows.append(("confirmation new confusion", r["stem"], t, sv if sv is not None else float("nan"), r["L_env"]))
    vd = json.loads((GCS.RUN / "metal" / "verdict.json").read_text())["images"]
    for r in R:
        if r["set"] != "B":
            continue
        s = r["stem"]
        Z = np.load(V.OUT / "real" / "masks" / f"{s}.npz")
        rel0 = Z["mat_h29_base"].astype(bool) & ~Z["mat_h29_sb"].astype(bool)
        lab, groups = groups_of(rel0)
        Simg = Z["S_h29_sb"]
        verdict = {gg["group"]: gg["verdict"] for gg in vd[s]["groups"]}
        for i, (_, k) in enumerate(groups, 1):
            if verdict.get(i, "").startswith("metal"):
                sv = Simg[rel0 & (lab == k) & (Simg > 0)]
                rows.append(("metal-misfire group", s, f"group {i}", float(np.median(sv)) if len(sv) else float("nan"), r["L_env"]))
    L += ["| kind | n | S / L_env median | min | max | share > F_MAX (0.2) |", "|---|---|---|---|---|---|"]
    for kind in ("dev recovery", "confirmation new confusion", "metal-misfire group"):
        x = np.array([s_ / le for k_, _, _, s_, le in rows if k_ == kind and np.isfinite(s_)])
        nn = sum(1 for k_, _, _, s_, _ in rows if k_ == kind and not np.isfinite(s_))
        if nn:
            L.append(f"| {kind}: items with no fitted-S release nearby (min-length fragments only) | {nn} | – | – | – | – |")
        if len(x):
            L.append(f"| {kind} | {len(x)} | {np.median(x):.4f} | {x.min():.4f} | {x.max():.4f} | {(x > V.F_MAX).mean():.2f} |")
        else:
            L.append(f"| {kind} | 0 | – | – | – | – |")
    L += ["", "S = median fitted S of the frozen H35-SB releases (S > 0) within 6 px of the pair's segment, or in the metal group.", "",
          "Per item: " + "; ".join((f"{k_[:4]} {s[-3:]} {t} S {s_:.0f} / L_env {le:.0f} = {s_ / le:.4f}" if np.isfinite(s_) else f"{k_[:4]} {s[-3:]} {t}: no fitted-S release")
                                   for k_, s, t, s_, le in rows if k_ != "dev recovery") + "."]
    return L
