"""Val pair review, step 4 addition and step 5 (da3 env; read-only):

    python review_crops.py step4b
    python review_crops.py crops adke_neel_074 acharya_mrudula_039

step4b: the newly failing shadow pairs (d against configuration 3, c against configuration 3; val with and without
taiwei_cui_084) split by the failed test; for the profile-only ones, how many exceed the profile tolerance by at most
0.01, 0.02, 0.05 and 0.10. From review/val_pairs/pairs_full.json (the evaluator re-grade; equals Stage 6's rows.json).

crops: crop sheets per val image. One row per pair needing review (shadow and material pairs eligible at τ 0.30 where
any arm's call differs from configuration 3's, or all three fail). Columns: input, then R, L and 1 − w for
configuration 3, d and c, cropped from the full-resolution solves and weight maps on the page's shared display scale
(input: ÷ its 99.5th percentile; R and L: ÷ the 99.5th percentile of exp(log R), resp. exp(log L), pooled over the
three arms and the whole image; gamma 1/2.2; 1 − w: magma on [0, 0.95]), drawn nearest-neighbour; the A–B segment,
the 3 px sampling band and both patches are drawn on every cell. Eleventh column: the evaluator's profiles along the
segment (review/val_pairs/profiles_<image>.json). Val images only.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from ra_common import OUT, Part
from val_page import ARMS, CFG3_DIR, PS, magma_lut, tone

REV = OUT / "review" / "val_pairs"
T = 0.30
X084 = "taiwei_cui_084"
ARMK = ("cfg3", "d", "c")
NAME = {"cfg3": "configuration 3", "d": "d", "c": "c"}
COL = {k: c for k, _, _, _, c in ARMS}


def rms(v, axis=-1):
    return np.sqrt(np.mean(np.square(v), axis=axis))


def step4b(P):
    D = P.json(REV / "pairs_full.json", "review_val_pairs.py")
    full = D["pairs"]
    val = sorted(full["cfg3"])
    scopes = {"val without 084 (19)": [s for s in val if s != X084], "val (20)": val}
    out = {}
    L = ["# Newly failing shadow pairs at τ 0.30, by failed test", "",
         "Newly failing = eligible, passes under configuration 3, fails under the arm. Failed test from the evaluator's own quantities "
         "(magnitude: E > E_tol; profile: H > H_tol). Excess = H − H_tol for the profile-only pairs; the margins are cumulative "
         "(excess ≤ 0.01 is included in ≤ 0.02, and so on).", ""]
    for sc, stems in scopes.items():
        L += [f"## {sc}", "", "| arm | newly failing | magnitude only | profile only | both | profile-only with excess ≤ 0.01 | ≤ 0.02 | ≤ 0.05 | ≤ 0.10 | > 0.10 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for k in ("d", "c"):
            cnt = dict(magnitude=0, profile=0, both=0)
            exc = []
            for s in stems:
                ref = {r["id"]: r for r in full["cfg3"][s]}
                for r in full[k][s]:
                    j = r["J0.30"]
                    if r["kind"] != "i" or j["exclusions"] or j["pass_wide"]:
                        continue
                    j0 = ref[r["id"]]["J0.30"]
                    if j0["exclusions"] or not j0["pass_wide"]:
                        continue
                    mag = not (np.isfinite(r["E"]) and r["E"] <= j["tolE_wide"])
                    prof = not (np.isfinite(r["H"]) and r["H"] <= j["tolH_wide"])
                    cnt["both" if mag and prof else ("magnitude" if mag else "profile")] += 1
                    if prof and not mag:
                        exc.append(r["H"] - j["tolH_wide"])
            exc = np.array(exc)
            n = sum(cnt.values())
            m = {f"le_{x:.2f}": int((exc <= x).sum()) for x in (0.01, 0.02, 0.05, 0.10)}
            out.setdefault(sc, {})[k] = dict(newly_failing=n, **cnt, profile_only_excess=m, profile_only_excess_values=sorted(exc.tolist()))
            L.append(f"| {NAME[k]} against configuration 3 | {n} | {cnt['magnitude']} | {cnt['profile']} | {cnt['both']} | {m['le_0.01']} | {m['le_0.02']} | "
                     f"{m['le_0.05']} | {m['le_0.10']} | {int((exc > 0.10).sum())} |")
        L.append("")
    # consistency with step 4 (same pairs)
    s4 = json.loads((REV / "step4_counts.json").read_text())
    for sc in scopes:
        for k in ("d", "c"):
            a, b = out[sc][k], s4[sc][f"new_{k}"]
            if a["newly_failing"] != b["newly_failing"] or a["profile"] != b["profile_only"]:
                P.mismatches.append(f"step4b vs step4 {sc} {k}: {a['newly_failing']}/{a['profile']} vs {b['newly_failing']}/{b['profile_only']}")
    (REV / "step4b_newfail_by_test.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (REV / "step4b_newfail_by_test.json").write_text(json.dumps(out, indent=1))
    print("\n".join(L))


def crops(P, stems):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle
    res = P.json(PS / "eval" / "stage6" / "results.json", "87f7ae3", "0cbee1117ae97fe52dc5")
    val = res["scopes"]["val"]["images"]
    bad = [s for s in stems if s not in val]
    if bad:
        raise SystemExit(f"val images only; refused: {bad}")
    D = P.json(REV / "pairs_full.json", "review_val_pairs.py")
    lut = magma_lut()
    for stem in stems:
        prof = P.json(REV / f"profiles_{stem}.json", "review_val_profiles.py")
        F = {k: {r["id"]: r for r in D["pairs"][k][stem]} for k in ARMK}
        # pairs needing review
        need = []
        for pid, r0 in F["cfg3"].items():
            if r0["kind"] not in ("i", "m"):
                continue
            js = {k: F[k][pid]["J0.30"] for k in ARMK}
            if any(j["exclusions"] for j in js.values()):
                assert all(j["exclusions"] for j in js.values()), (stem, pid)
                continue
            fails = {k: not js[k]["pass_wide"] for k in ARMK}
            if fails["d"] != fails["cfg3"] or fails["c"] != fails["cfg3"] or all(fails.values()):
                need.append(pid)
        need.sort(key=lambda p: (F["cfg3"][p]["kind"] != "i", p))
        # full-resolution arrays (same files the evaluator graded)
        sol, wts = {}, {}
        for k, run, bundle, *_ in ARMS:
            f = Path(D["files"][k][stem]["file"])
            z = np.load(f)
            sol[k] = (z["log_R"].astype(np.float64), z["log_L"].astype(np.float64))
            P.src(f, "Stage 6 val solve (read-only)", D["files"][k][stem]["sha256"][:20])
            wf = CFG3_DIR / stem / "bundle" / f"{stem}.npz" if k == "cfg3" else PS / "bundles" / bundle / f"{stem}.npz"
            wts[k] = np.load(wf)["w"].astype(np.float64)
        img_path = Path(json.loads((PS / "runs" / ARMS[1][2] / stem / f"{stem}_optimum.json").read_text())["inputs"]["image"])
        rgb = cv2.cvtColor(cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB).astype(np.float64)
        H, W = rgb.shape[:2]
        inp = tone(rgb, np.percentile(rgb, 99.5))
        pR = np.percentile(np.concatenate([np.exp(sol[k][0]).ravel() for k in ARMK]), 99.5)
        pL = np.percentile(np.concatenate([np.exp(sol[k][1]).ravel() for k in ARMK]), 99.5)
        maps = {"input": inp}
        for k in ARMK:
            maps[f"R_{k}"] = tone(np.exp(sol[k][0]), pR)
            maps[f"L_{k}"] = tone(np.exp(sol[k][1]), pL)
            maps[f"X_{k}"] = lut[(np.clip(1 - wts[k], 0, 0.95) / 0.95 * 255 + 0.5).astype(np.uint8)]
        cols = ["input"] + [f"{q}_{k}" for k in ARMK for q in ("R", "L", "X")]
        head = ["input"] + [f"{NAME[k]} · {q}" for k in ARMK for q in ("R", "L", "1 − w")] + ["profile: RMS over channels of p(t) − P_A"]
        per = 6
        pages = [need[i:i + per] for i in range(0, len(need), per)] or [[]]
        written = []
        for pg, ids in enumerate(pages, 1):
            nr = max(len(ids), 1)
            cw = 2.25
            fig = plt.figure(figsize=(10 * cw + 2.6 * cw + 0.6, nr * (cw + 0.62) + 1.9), dpi=110)
            gs = fig.add_gridspec(nr, 13, width_ratios=[1] * 10 + [0.17, 1.6, 1.0], left=0.01, right=0.985, top=1 - 1.25 / fig.get_figheight(),
                                  bottom=0.75 / fig.get_figheight(), wspace=0.04, hspace=0.42)
            fig.suptitle(f"{stem}: pairs needing review ({len(need)}; page {pg} of {len(pages)}). Shadow and material pairs eligible at τ 0.30 where an arm's call "
                         "differs from configuration 3's, or all three fail.", x=0.01, ha="left", fontsize=13, y=1 - 0.25 / fig.get_figheight())
            for ri, pid in enumerate(ids):
                r0 = F["cfg3"][pid]
                A = np.array([r0["ax"], r0["ay"]], float)
                B = np.array([r0["bx"], r0["by"]], float)
                rad = r0["ar"]
                h = int(np.ceil(max(abs(B - A)) / 2)) + rad + 10
                cx, cy = (A + B) / 2
                x0 = int(np.clip(round(cx) - h, 0, W - 2 * h - 1))
                y0 = int(np.clip(round(cy) - h, 0, H - 2 * h - 1))
                x1, y1 = x0 + 2 * h, y0 + 2 * h
                u = (B - A) / np.linalg.norm(B - A)
                nrm = np.array([-u[1], u[0]])
                band = np.array([A + 1.5 * nrm, B + 1.5 * nrm, B - 1.5 * nrm, A - 1.5 * nrm])
                kind = r0["kind"]
                calls = []
                for k in ARMK:
                    j = F[k][pid]["J0.30"]
                    if j["pass_wide"]:
                        calls.append(f"{NAME[k]} pass")
                    else:
                        r = F[k][pid]
                        mag = not (np.isfinite(r["E"]) and r["E"] <= j["tolE_wide"])
                        pr = not (np.isfinite(r["H"]) and r["H"] <= j["tolH_wide"])
                        calls.append(f"{NAME[k]} FAIL ({'both' if mag and pr else ('magnitude' if mag else 'profile')})")
                for ci, key in enumerate(cols):
                    ax = fig.add_subplot(gs[ri, ci])
                    ax.imshow(maps[key][y0:y1 + 1, x0:x1 + 1], interpolation="nearest", extent=(x0 - 0.5, x1 + 0.5, y1 + 0.5, y0 - 0.5))
                    ax.add_patch(Polygon(band, closed=True, fill=False, ec="#FFD400", lw=0.9, ls=(0, (3, 2))))
                    ax.plot([A[0], B[0]], [A[1], B[1]], color="k", lw=2.0)
                    ax.plot([A[0], B[0]], [A[1], B[1]], color="white", lw=0.9)
                    for (px, py), lab, col in ((A, "A", "#56B4E9"), (B, "B", "#CC79A7")):
                        ax.add_patch(Rectangle((px - rad - 0.5, py - rad - 0.5), 2 * rad + 1, 2 * rad + 1, fill=False, ec="k", lw=2.2))
                        ax.add_patch(Rectangle((px - rad - 0.5, py - rad - 0.5), 2 * rad + 1, 2 * rad + 1, fill=False, ec=col, lw=1.2))
                        if ci == 0:
                            ax.text(px + rad + 1.5, py, lab, color=col, fontsize=9, weight="bold", va="center",
                                    path_effects=[matplotlib.patheffects.withStroke(linewidth=2, foreground="k")])
                    ax.set_xlim(x0 - 0.5, x1 + 0.5), ax.set_ylim(y1 + 0.5, y0 - 0.5)
                    ax.set_xticks([]), ax.set_yticks([])
                    if ri == 0:
                        pos = ax.get_position()
                        fig.text((pos.x0 + pos.x1) / 2, pos.y1 + 0.42 / fig.get_figheight(), head[ci], fontsize=10.5, ha="center", va="bottom")
                    if ci == 0:
                        lit = r0.get("lit_end")
                        ax.text(0, 1.04, f"{pid} · {'shadow' if kind == 'i' else 'material'}" + (f" · lit end {lit}" if lit else "") + " · " + " · ".join(calls),
                                transform=ax.transAxes, fontsize=9.5, va="bottom", ha="left")
                # profile column
                ax = fig.add_subplot(gs[ri, 11])
                tax = fig.add_subplot(gs[ri, 12])
                tax.axis("off")
                if ri == 0:
                    pos = ax.get_position()
                    fig.text(pos.x0, pos.y1 + 0.42 / fig.get_figheight(), head[10], fontsize=10.5, ha="left", va="bottom")
                X = "R" if kind == "i" else "L"
                txt = []
                pI = None
                for k in ARMK:
                    pr_ = prof[pid][k]
                    t = np.array(pr_["t"])
                    p = np.array(pr_[X], float)
                    r = F[k][pid]
                    if X == "R":
                        PA, PB = np.array(r["PA_R"]), np.array(r["PB_R"])
                    else:
                        PA, PB = np.array(r["PA_I"]) - np.array(r["PA_R"]), np.array(r["PB_I"]) - np.array(r["PB_R"])
                    ax.plot(t, rms(p - PA), color=COL[k], lw=1.4)
                    ax.plot([t[0], t[-1]], [0, rms(PB - PA)], color=COL[k], lw=0.9, ls="--")
                    j = r["J0.30"]
                    ok = np.isfinite(r["H"]) and r["H"] <= j["tolH_wide"]
                    txt.append((f"{NAME[k]}: H_{X} {r['H']:.3f} {'≤' if ok else '>'} {j['tolH_wide']:.3f}", COL[k]))
                    if pI is None:
                        pI = (t, np.array(pr_["I"], float), np.array(r["PA_I"]), np.array(r["PB_I"]))
                t, pi, PAI, PBI = pI
                ax.plot(t, rms(pi - PAI), color="#9E9E9E", lw=1.0, ls=":")
                ax.plot([t[0], t[-1]], [0, rms(PBI - PAI)], color="#9E9E9E", lw=0.7, ls="-.")
                txt.append((f"input: H_I {F['cfg3'][pid]['H_I']:.3f}", "#757575"))
                for ti, (s_, c_) in enumerate(txt):
                    tax.text(0.0, 0.95 - ti * 0.17, s_, transform=tax.transAxes, fontsize=8.2, color=c_, ha="left", va="top")
                tax.text(0.0, 0.95 - len(txt) * 0.17, f"{'R' if X == 'R' else 'L'} profile; tolerance as applied", transform=tax.transAxes,
                         fontsize=8, color="#666", ha="left", va="top")
                ax.tick_params(labelsize=7.5, length=2)
                ax.set_xlabel("t along A → B (px)", fontsize=8, labelpad=1)
                ax.grid(True, color="#E6E6E6", lw=0.5)
            fig.text(0.01, 0.012,
                     f"Display (shared, as the page): input ÷ its 99.5th percentile; R ÷ p_R {pR:.4g} and L ÷ p_L {pL:.4g} (99.5th percentiles pooled over the three arms "
                     "and the whole image); clip [0, 1], gamma 1/2.2; 1 − w magma on [0, 0.95]. Nearest-neighbour pixels. White line: A–B segment; yellow dashed: the "
                     "3 px sampling band (±1.5 px); squares: the (2r + 1)² patches (A blue, B purple).\n"
                     "Profile: the evaluator's smoothed band profile p(t) (log R for shadow pairs, log L for material pairs), shown as the RMS over channels of p(t) − "
                     "P_A, with P_A, P_B the patch medians; dashed: the straight colour segment from P_A to P_B in the same units; dotted grey: the input's profile, "
                     "dash-dot grey its straight line. H = the largest RMS distance of p(t) from that colour segment; printed against each arm's tolerance.",
                     fontsize=8.6, color="#444", va="bottom", ha="left", wrap=True)
            dst = REV / f"{stem}_crops_{pg:02d}.png"
            fig.savefig(dst, dpi=110, facecolor="white")
            plt.close(fig)
            written.append(str(dst))
        P.add("crop sheets", f"{stem}_crops", f"{stem}: {len(need)} pairs needing review on {len(pages)} page(s)", written,
              [str(REV / "pairs_full.json"), str(REV / f"profiles_{stem}.json")])
        print(stem, len(need), "pairs needing review,", len(pages), "pages")


def main():
    import matplotlib.patheffects  # noqa: F401
    P = Part(f"review_val_pairs_{sys.argv[1]}", "Val pair review: newly failing shadow pairs by test; crop sheets")
    if sys.argv[1] == "step4b":
        step4b(P)
    elif sys.argv[1] == "crops":
        crops(P, sys.argv[2:])
    P.write()


if __name__ == "__main__":
    main()
