"""Report for h35sb_ib.py (imported by `h35sb_ib.py report`). Descriptive; nothing adopted or frozen."""

import json
from pathlib import Path

import cv2
import numpy as np

import common as C
import h35_variants_v2 as V
import h35_variants_v2_report as R2
import h35sb_ib as IB

HERE = Path(__file__).resolve().parent
LAB = {"base": "H29", "sb": "frozen H35-SB", "ib": "H35-SB-IB"}


def card(stem, q, desc_r, Z, title, sub):
    import candidates_v2 as CV
    import glossy_confirm_viz as GV
    import validation as V_
    img_p = next(j for j in V.real_sets() if j["stem"] == stem)["img"]
    tone = C.tone(C.load_rgb(img_p))
    H, W = tone.shape[:2]
    w_sb = CV.w_illum(Z["il_sb"].astype(bool), 2.0, 1.0)
    w_ib = CV.w_illum(Z["il_ib"].astype(bool), 2.0, 1.0)
    zr, zc, _, _ = V_.band(q, (H, W), desc_r["edge_pos"])
    zone = np.zeros((H, W), bool)
    zone[zr, zc] = True
    r0, c0, Sh, Sw = GV.window(q, (H, W))
    S = max(Sh, Sw)
    sl = (slice(r0, r0 + Sh), slice(c0, c0 + Sw))
    c1, f = GV.up(tone[sl].copy(), S)
    GV.patches(c1, q, r0, c0, f)
    c2, _ = GV.up(GV.gray(w_sb[sl]), S)
    GV.outline(c2, zone[sl], f, (255, 230, 0))
    g3 = GV.gray(w_ib[sl])
    g3[((w_sb >= 0.5) & (w_ib < 0.5))[sl]] = (255, 0, 255)
    c3, _ = GV.up(g3, S)
    GV.outline(c3, zone[sl], f, (255, 230, 0))
    wz_sb, wz_ib = w_sb[zr, zc], w_ib[zr, zc]
    meta = (f"{title} · {stem} · t={q['t']} · {q['type']} · {sub} · |s(4)| {desc_r['w4']:.2f} · min w_illum in the edge zone: frozen H35-SB "
            f"{wz_sb.min():.3f} / H35-SB-IB {wz_ib.min():.3f}")
    return (f"<div class='card'><img src='{GV.b64(c1)}'><img src='{GV.b64(c2)}'><img src='{GV.b64(c3)}'><div class='meta'>{meta}</div></div>")


def report():
    import glossy_confirm_score as GCS
    Rr = json.loads((IB.OUT / "real" / "data.json").read_text())
    ctx = R2.real_context()
    imgs = [r for r in Rr if r["set"] != "B"]
    L = ["# H35-SB-IB (interior surface bound): one descriptive run (definition and rule committed first, a77c734)", "",
         "**None of these images can validate a variant; all are development data. Validation needs new captures. Nothing is adopted or frozen.**", "",
         "Definition and decision rule: NEXT_PLAN.md \"H35-SB-IB\" and the `h35sb_ib.py` docstring. Both arms on the H29 base; weight form; |s(4)|-weighted; "
         "thinned 30 px where stated; image bootstrap 2000 (seed 0); LOO = leave-one-image-out.", ""]
    ok_v = all(r["check"]["variants_v2_masks"] for r in Rr)
    ok_f = all(r["check"].get("frozen_runner_arms", True) for r in Rr)
    nf = sum("frozen_runner_arms" in r["check"] for r in Rr)
    L.append(f"**Check:** frozen H35-SB reproduces the committed results bit for bit on all {len(Rr)} images (variants-v2 material masks: {ok_v}; "
             f"frozen runner arms on the {nf} confirmation / B images: {ok_f}); the SM base equals the frozen detector on all: "
             f"{all(r['check']['sm_base_equals_frozen_detector'] for r in Rr)}.")
    # ---------------- R, S1
    gained, lost, newc_gl, newc_non, per = [], [], [], [], {}
    for r in imgs:
        cx = ctx[r["set"]]
        cs, ci = r["cells"]["sb"], r["cells"]["ib"]
        for t in ci:
            if t in r["sky_drop"]:
                continue
            q, dr = cx["Q"][t], cx["D"][t]
            st = next((n for n, S in cx["strata"].items() if t in S), "main")
            g, l = R2.flag(q, "glossy"), R2.flag(q, "lightness")
            if dr["type"] != "m" and st == "main" and g and r["set"] != "dev":
                if ci[t]["wrel"] and not cs[t]["wrel"]:
                    gained.append((r["stem"], t, t in cx["kept"]))
                if cs[t]["wrel"] and not ci[t]["wrel"]:
                    lost.append((r["stem"], t, t in cx["kept"]))
            if dr["type"] == "m" and ci[t]["wrel_long"] and not cs[t]["wrel_long"]:
                (newc_gl if (st == "main" and g) else newc_non).append((r["stem"], t, st, g, l, t in cx["kept"]))
    Rg = [x for x in gained if x[2]]
    Rl = [x for x in lost if x[2]]
    R_ok = len(Rg) >= 5
    S1_ok = not newc_gl
    # ---------------- S2
    vd = json.loads((GCS.RUN / "metal" / "verdict.json").read_text())["images"]
    page = IB.OUT / "metal_new"
    (page / "crops").mkdir(parents=True, exist_ok=True)
    mh = ["<html><meta charset='utf-8'><style>body{font:13px system-ui;background:#111;color:#ddd;margin:16px}img{image-rendering:pixelated;margin:3px}</style>",
          "<h1>H35-SB-IB: NEW release groups on the B images (post hoc, descriptive) — please judge: on metal or not?</h1>"
          "<p>Pixels released by H35-SB-IB (H29 material removed) outside every frozen-H35-SB group; left plain, right marked red.</p>"]
    s2rows, added_metal, n_new = [], 0, 0
    for s in GCS.B_STEMS:
        Z = np.load(IB.OUT / "real" / "masks" / f"{s}.npz")
        rel_sb = Z["mat_base"].astype(bool) & ~Z["mat_sb"].astype(bool)
        rel_ib = Z["mat_base"].astype(bool) & ~Z["mat_ib"].astype(bool)
        lab, groups = R2.groups_of(rel_sb)
        verdict = {gg["group"]: gg["verdict"] for gg in vd[s]["groups"]}
        metal_lab = np.zeros(lab.max() + 1, bool)
        for i, (_, k) in enumerate(groups, 1):
            metal_lab[k] = verdict.get(i, "").startswith("metal")
        added = rel_ib & ~rel_sb
        am = int((added & metal_lab[lab]).sum()) if lab.max() else 0
        added_metal += am
        new = rel_ib & (lab == 0)
        ng = R2.groups_of(new)[1] if new.any() else []
        nl = R2.groups_of(new)[0] if new.any() else None
        s2rows.append(f"| {s} | {int(rel_sb.sum())} | {int(rel_ib.sum())} | {int(added.sum())} | {am} | {int(new.sum())} | {len(ng)} |")
        tone = C.tone(C.load_rgb(GCS.GLOSSY / f"{s}.tif"))
        H, W = new.shape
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
            fn = f"{s}_{gi}.jpg"
            cv2.imwrite(str(page / "crops" / fn), cv2.cvtColor(np.concatenate([big(pl), np.full((big(pl).shape[0], 4, 3), 255, np.uint8), big(mk)], 1), cv2.COLOR_RGB2BGR))
            mh.append(f"<div style='display:inline-block;margin:4px'><img src='crops/{fn}'><br>{s} new group {gi}: {npx} px at row {cy}, col {cx_}</div>")
            n_new += 1
    (page / "index.html").write_text("\n".join(mh))
    if added_metal > 0:
        S2 = "fails (added released pixels inside judged-metal groups)"
    elif n_new:
        S2 = f"pending ({n_new} new groups await the owner's judgement)"
    else:
        S2 = "holds (no added metal pixels; no new groups)"
    if not (R_ok and S1_ok) or added_metal > 0:
        label = "stays parked"
    elif n_new:
        label = "pending (S2 awaits the owner's judgement; R and S1 hold)"
    else:
        label = "resume Study 2 before the pilot"
    L += ["", f"## Outcome: **{label}**", "",
          "| criterion | value | rule | result |", "|---|---|---|---|",
          f"| (R) main-set G i/b pairs gained (thinned) | {len(Rg)} gained, {len(Rl)} lost (net {len(Rg) - len(Rl):+d}); all pairs {len(gained)} / {len(lost)} | ≥ 5 gained | {'holds' if R_ok else 'fails'} |",
          f"| (S1) new main-set G m / L confusions (all pairs) | {len(newc_gl)}" + (": " + "; ".join(f"{x[0][-3:]} t={x[1]}{' L' if x[4] else ''}" for x in newc_gl) if newc_gl else "") +
          f" | 0 | {'holds' if S1_ok else 'fails'} |",
          f"| (S2) added released px inside judged-metal groups; NEW groups for judgement | {added_metal}; {n_new} new groups | 0; none judged metal | {S2} |", "",
          "### S2 per B image", "", "| image | released, frozen H35-SB | released, H35-SB-IB | added (IB not SB) | added inside judged-metal groups | NEW px (outside all groups) | new groups |",
          "|---|---|---|---|---|---|---|"] + s2rows
    L.append(f"\nNew-group crops for judgement: `outputs/h35sb_ib/metal_new/index.html`.")
    # ---------------- secondaries
    def gstats(arm, thin):
        gw = gr = miss = rec = 0.0
        for r in imgs:
            if r["set"] == "dev":
                continue
            cx = ctx[r["set"]]
            for t, c in r["cells"][arm].items():
                if t in r["sky_drop"] or (thin and t not in cx["kept"]) or any(t in S for S in cx["strata"].values()):
                    continue
                if cx["D"][t]["type"] != "m" and R2.flag(cx["Q"][t], "glossy"):
                    w = cx["D"][t]["w4"]
                    gw += w
                    gr += w * c["wrel"]
                    if not r["cells"]["base"][t]["wrel"]:
                        miss += w
                        rec += w * c["wrel"]
        return gr / max(gw, 1e-12), rec / max(miss, 1e-12)
    L += ["", "## Secondaries", "", "| arm | G i/b recall, thinned | share of H29-missed G i/b weight recovered, thinned | G i/b recall, all pairs | share recovered, all pairs |", "|---|---|---|---|---|"]
    for a in ("base", "sb", "ib"):
        t1, t2 = gstats(a, True), gstats(a, False)
        L.append(f"| {LAB[a]} | {t1[0]:.3f} | {'–' if a == 'base' else f'{t1[1]:.3f}'} | {t2[0]:.3f} | {'–' if a == 'base' else f'{t2[1]:.3f}'} |")
    L += ["", f"New confusions (H35-SB-IB vs frozen H35-SB, any m pair, all pairs) outside the main-set G m / L set: {len(newc_non)}" +
          (" — " + "; ".join(f"{x[0][-3:]} t={x[1]} {x[2]}{' G' if x[3] else ''}{'' if x[5] else ' (thinned-out)'}" for x in newc_non) if newc_non else "") + "."]
    # strata releases
    L += ["", "| stratum | pairs with releases (≤ 6 px): frozen H35-SB / H35-SB-IB | released px near them | newly relaxed vs frozen H35-SB |", "|---|---|---|---|"]
    for st in ("glass_side", "bare_metal"):
        a_p = b_p = a_x = b_x = nrel = 0
        for r in imgs:
            cx = ctx[r["set"]]
            for t in cx["strata"][st]:
                if t not in r["cells"]["ib"]:
                    continue
                if t in r["near"]["sb"]:
                    a_p += 1
                    a_x += r["near"]["sb"][t]
                if t in r["near"]["ib"]:
                    b_p += 1
                    b_x += r["near"]["ib"][t]
                f = "wrel_long" if cx["D"][t]["type"] == "m" else "wrel"
                nrel += bool(r["cells"]["ib"][t][f] and not r["cells"]["sb"][t][f])
        L.append(f"| {st.replace('_', '-')} | {a_p} / {b_p} | {a_x} / {b_x} | {nrel} |")
    # D(lambda)
    stems = sorted(r["stem"] for r in imgs)
    per = {}
    for r in imgs:
        cx = ctx[r["set"]]
        x = np.zeros(6)
        for t, c in r["cells"]["ib"].items():
            if t in r["sky_drop"] or t not in cx["kept"] or any(t in S for S in cx["strata"].values()):
                continue
            w, cr = cx["D"][t]["w4"], r["cells"]["sb"][t]
            if cx["D"][t]["type"] == "m":
                x[3:] += [w * c["wrel_long"], w * cr["wrel_long"], w]
            else:
                x[:3] += [w * c["wrel"], w * cr["wrel"], w]
        per[r["stem"]] = x
    L += ["", "### Overall D(λ), H35-SB-IB vs frozen H35-SB, thinned main set, 22 images", "", "| λ | Δ recall | Δ conf_long | D [CI] | LOO range |", "|---|---|---|---|---|"]
    for lam in (0.25, 0.5):
        d, dr, dc, ci, loo = R2.pooled_D(per, stems, lam)
        L.append(f"| {lam} | {dr:+.4f} | {dc:+.4f} | {d:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | {loo[0]:+.4f} to {loo[1]:+.4f} |")
    # per image
    L += ["", "### Per image", "", "| image | set | G i/b gained / lost (thinned) | new G m / L conf | other new conf | D(0.25) vs frozen H35-SB | released px frozen / IB | fallback surfaces |",
          "|---|---|---|---|---|---|---|---|"]
    for r in Rr:
        s = r["stem"]
        x = per.get(s)
        dd = ""
        if x is not None:
            dr = (x[0] - x[1]) / x[2] if x[2] else 0.0
            dc = (x[3] - x[4]) / x[5] if x[5] else 0.0
            dd = f"{dr - 0.25 * dc:+.4f}"
        L.append(f"| {s} | {r['set']} | {sum(1 for y in Rg if y[0] == s)} / {sum(1 for y in Rl if y[0] == s)} | {sum(1 for y in newc_gl if y[0] == s)} | "
                 f"{sum(1 for y in newc_non if y[0] == s)} | {dd} | {r['released']['sb']} / {r['released']['ib']} | {r['info']['fallback']} of {r['info']['surfaces']} |")
    tot_s = sum(r["info"]["surfaces"] for r in Rr)
    tot_f = sum(r["info"]["fallback"] for r in Rr)
    reasons = {}
    for r in Rr:
        for k, v in r["info"]["reasons"].items():
            reasons[k] = reasons.get(k, 0) + v
    L += ["", f"**Fallback surfaces (real, 27 images): {tot_f} of {tot_s}** ({tot_f / tot_s:.0%}); reasons: " + ", ".join(f"{k} {v}" for k, v in reasons.items()) + ". "
          f"Where the interior bound is defined, IB / SB bound median per image: " + ", ".join(f"{r['stem'][-3:]} {r['info']['ib_over_sb_median']:.2f}" for r in Rr if r['info']['ib_over_sb_median']) + "."]
    # cards
    cards = ["<!doctype html><html><meta charset='utf-8'><title>H35-SB-IB cards</title><style>body{font:13px system-ui;background:#111;color:#ddd;margin:16px}"
             ".card{display:inline-block;margin:6px;padding:6px;background:#1b1b1b;border:1px solid #333;width:792px}.card img{width:256px;margin-right:4px;image-rendering:pixelated}"
             ".meta{margin-top:4px}</style><h1>H35-SB-IB vs frozen H35-SB: newly relaxed G i/b pairs and new confusions (post hoc, descriptive)</h1>"
             "<p>Crops: image with A (green) / B (magenta) · w_illum frozen H35-SB, edge zone yellow · w_illum H35-SB-IB, released (frozen ≥ 0.5 → IB &lt; 0.5) magenta.</p>"]
    for title, lst in (("newly relaxed G i/b", gained), ("new confusion", [(x[0], x[1], x[5]) for x in newc_gl + newc_non])):
        cards.append(f"<h2>{title}: {len(lst)}</h2>")
        for stem, t, k in lst:
            r = next(x for x in imgs if x["stem"] == stem)
            cx = ctx[r["set"]]
            q = dict(cx["Q"][t])
            Z = np.load(IB.OUT / "real" / "masks" / f"{stem}.npz")
            st = next((n for n, S in cx["strata"].items() if t in S), "main")
            cards.append(card(stem, q, cx["D"][t], Z, title, f"{st}{' G' if R2.flag(q, 'glossy') else ''}{' L' if R2.flag(q, 'lightness') else ''}{'' if k else ' (thinned-out)'}"))
    (IB.OUT / "cards").mkdir(parents=True, exist_ok=True)
    (IB.OUT / "cards" / "index.html").write_text("\n".join(cards))
    L.append("\nCards (every newly relaxed G i/b pair and every new confusion): `outputs/h35sb_ib/cards/index.html`.")
    # ---------------- synthetic context
    L += synth_section()
    rd = IB.DOC / "h35sb_ib.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (IB.DOC / "h35sb_ib.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def synth_section():
    p = IB.OUT / "synth" / "data.json"
    if not p.exists():
        return ["", "## Synthetic v2 (context only)", "", "(not run yet)"]
    S = json.loads(p.read_text())
    L = ["", "## Synthetic v2 (context only; H29 base)", "", "| case | n | H29 | frozen H35-SB | H35-SB-IB |", "|---|---|---|---|---|"]
    for c in ("G1", "G2", "G3", "G4", "G5", "G6", "G7"):
        X = [x for x in S if x["case"] == c]
        if not X:
            continue
        v = [sum(x["res"][a]["whit"] for x in X) / max(sum(x["res"][a]["wsum"] for x in X), 1e-12) for a in ("base", "sb", "ib")]
        L.append(f"| {c}{' (illumination rate on lightness-only edges)' if c == 'G7' else ''} | {len(X)} | " + " | ".join(f"{x:.3f}" for x in v) + " |")
    for c in ("G5", "G6"):
        X = [x for x in S if x["case"] == c]
        mb = sum(x["res"]["base"]["region_mat_base"] for x in X)
        L.append(f"| {c}: region material released | {len(X)} | " + " | ".join(f"{sum(x['res'][a]['region_released'] for x in X) / max(mb, 1):.3f}" for a in ("base", "sb", "ib")) + " |")
    g1 = [y for x in S if x["case"] == "G1" for y in x["g1"]]
    sb = np.array([y[0] for y in g1])
    ib_all = np.array([y[1] if y[1] is not None else y[0] for y in g1])
    ib_def = np.array([y[1] for y in g1 if y[1] is not None])
    sb_def = np.array([y[0] for y in g1 if y[1] is not None])
    L += ["", "**G1 sanity** (surfaces in glossy regions, ≥ 5 candidates): share with bound < true S / median bound ÷ S —",
          f"frozen H35-SB {np.mean(sb < 1):.0%} / {np.median(sb):.2f}; H35-SB-IB (fallbacks keep the SB bound) {np.mean(ib_all < 1):.0%} / {np.median(ib_all):.2f}; "
          f"on the {len(ib_def)} of {len(g1)} surfaces with a defined interior bound: SB {np.mean(sb_def < 1):.0%} / {np.median(sb_def):.2f} vs IB {np.mean(ib_def < 1):.0%} / {np.median(ib_def):.2f}."]
    fb = sum(x["info"]["fallback"] for x in S)
    ns = sum(x["info"]["surfaces"] for x in S)
    L.append(f"Synthetic fallback surfaces: {fb} of {ns} ({fb / max(ns, 1):.0%}).")
    return L
