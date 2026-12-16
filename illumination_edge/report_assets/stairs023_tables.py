"""Stairs diagnostic on amir_adnan_023: figures (step 1), the region table (step 2), the linking summary (step 3) and the
counterfactual results (step 4), from the outputs of stairs023_s1 / _regions / _solve / _grade (edge_pipeline env):

    <Project>/codebase/edge_pipeline/run.sh <abs path of this file>

Reads only; writes under OUT (PNG crops, CSV / Markdown tables, masks, results.json).
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stairs023_common as SC  # noqa: E402

OUT = SC.OUT
KS = ("1", "1.5", "2", "3")
ARMS = ("cfg3", "d", "c")
CH = "rgb"
SHORT = {"material edge": "mat", "depth-edge bound": "depth", "other (appearance)": "app", "other (step score)": "step"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tone(x, p=99.0):
    v = np.clip(x / np.percentile(x, p), 0, 1) ** (1 / 2.2)
    return np.ascontiguousarray((v * 255).astype(np.uint8)[..., ::-1])          # BGR for cv2


def lut(n, seed=7):
    rng = np.random.default_rng(seed)
    return rng.integers(35, 245, (n + 1, 3)).astype(np.uint8)


def crack(lab):
    B = np.zeros(lab.shape, bool)
    B[1:] |= lab[1:] != lab[:-1]
    B[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    return B


def label_map(lab, base, ids_text=True, min_px=150):
    o = (0.6 * lut(int(lab.max()))[lab] + 0.4 * base).astype(np.uint8)
    o[crack(lab)] = 0
    if ids_text:
        y0 = SC.CROP[0].start
        for r in np.unique(lab[SC.CROP]):
            yy, xx = np.nonzero(lab == r)
            s = yy >= y0
            if s.sum() < min_px:
                continue
            cy, cx = int(np.median(yy[s])), int(np.median(xx[s]))
            cv2.putText(o, str(r), (cx - 8, cy + 4), 0, 0.33, (255, 255, 255), 2)
            cv2.putText(o, str(r), (cx - 8, cy + 4), 0, 0.33, (0, 0, 0), 1)
    return o


def mark(img, marks):
    o = img.copy()
    for m in marks:
        col = (0, 255, 255) if m["kind"] == "d" else (0, 140, 255)
        for (x, y, r), end in ((m["A"], "A"), (m["B"], "B")):
            cv2.rectangle(o, (x - r - 1, y - r - 1), (x + r + 1, y + r + 1), col, 1)
        cv2.line(o, m["A"][:2], m["B"][:2], col, 1, cv2.LINE_AA)
        x, y = m["A"][:2]
        cv2.putText(o, m["tag"], (x + 5, y - 4), 0, 0.33, (0, 0, 0), 2)
        cv2.putText(o, m["tag"], (x + 5, y - 4), 0, 0.33, col, 1)
    return o


def save_crop(name, img):
    cv2.imwrite(str(OUT / name), img[SC.CROP])


def patch_med(x, cx, cy, r):
    return np.median(x[max(cy - r, 0):cy + r + 1, max(cx - r, 0):cx + r + 1].reshape(-1, x.shape[-1]), axis=0)


def anchors(npz, regions, elig, logR):
    """Stored c (the loss's per-group anchor) by group id, and the inverted-CDF q 0.95 of log R over the group's eligible px."""
    uniq = np.unique(regions[elig])
    c = npz["c"]
    assert c.shape == (len(uniq), 3), (c.shape, len(uniq))
    lab = regions[elig]
    lr = logR[elig]
    emp = {}
    order = np.argsort(lab, kind="stable")
    b = np.searchsorted(lab[order], np.r_[uniq, uniq[-1] + 1])
    for i, g in enumerate(uniq):
        v = np.sort(lr[order[b[i]:b[i + 1]]], axis=0)
        k = max(int(np.ceil(np.round(0.95 * len(v) * 1e9) / 1e9)) - 1, 0)
        emp[int(g)] = v[k]
    return {int(g): c[i] for i, g in enumerate(uniq)}, emp


def otsu(v, bins=256):
    h, e = np.histogram(v, bins)
    m = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    s0 = np.cumsum(h * m)
    mu0 = s0 / np.maximum(w0, 1)
    mu1 = (s0[-1] - s0) / np.maximum(w1, 1)
    return float(m[np.argmax(w0 * w1 * (mu0 - mu1) ** 2)])


def main():
    SC.split_guard()
    R = np.load(OUT / "work" / "regions.npz")
    meta = json.loads((OUT / "work" / "regions_meta.json").read_text())
    link = json.loads((OUT / "linking.json").read_text())
    G = json.loads((OUT / "work" / "grades.json").read_text())
    cf = np.load(OUT / "work" / "cf_inputs.npz")
    s2, stairs, rail = R["s2"], R["stairs"], R["rail"]
    touch, tread = [int(x) for x in R["touch"]], set(int(x) for x in R["tread"])
    I = cv2.imread(str(SC.WORK / "images" / f"{SC.STEM}.tif"), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float64)
    sol = {a: np.load(SC.RUNS[a]) for a in ARMS}
    bun = {a: np.load(SC.BUNDLES[a]) for a in ARMS}
    for a in ARMS:      # the three arms share configuration 3's regions (r_frozen): same groups and masks
        assert np.array_equal(bun[a]["group_ids"], bun["cfg3"]["group_ids"]), a
        for k in ("band", "sky", "saturated", "small"):
            assert np.array_equal(bun[a][f"region/mask/{k}"], bun["cfg3"][f"region/mask/{k}"]), (a, k)
    groups = bun["cfg3"]["group_ids"].astype(np.int64)
    assert np.array_equal(groups, s2)
    elig = R["eligible"]

    # ---------------- step 1: crops
    P = {p["pair_id"]: p for p in SC.pairs()}
    poly = np.zeros(s2.shape, np.uint8)
    cv2.fillPoly(poly, [np.array(SC.STAIR_POLY, np.int32)], 1)
    on = lambda x, y: bool(poly[min(int(round(float(y))), SC.H - 1), min(int(round(float(x))), SC.W - 1)])
    shadow_on = [t for t, p in P.items() if p["type_code"] == "i" and on(p["A_x"], p["A_y"]) and on(p["B_x"], p["B_y"])]
    marks = []
    for i, t in enumerate(list(SC.DISTANT) + shadow_on):
        p = P[t]
        kind = "d" if t in SC.DISTANT else "i"
        tag = f"D{SC.DISTANT.index(t) + 1}" if kind == "d" else f"S{i - len(SC.DISTANT) + 1}"
        marks.append(dict(t=t, kind=kind, tag=tag, A=(int(round(float(p["A_x"]))), int(round(float(p["A_y"]))), int(p["A_r"])),
                          B=(int(round(float(p["B_x"]))), int(round(float(p["B_y"]))), int(p["B_r"]))))
    vI = tone(I)
    lR, lL = sol["cfg3"]["log_R"].astype(np.float64), sol["cfg3"]["log_L"].astype(np.float64)
    save_crop("step1_input.png", mark(vI, marks))
    save_crop("step1_input_unmarked.png", vI)
    save_crop("step1_regions.png", mark(label_map(s2, vI), marks))
    save_crop("step1_groups_cfg3.png", mark(label_map(groups, vI), marks))
    for k in KS:
        save_crop(f"step1_groups_linktest_x{k}.png", mark(label_map(R[f"groups_k{k}"], vI, ids_text=False), marks))
    save_crop("step1_R_cfg3.png", mark(tone(np.exp(lR)), marks))
    save_crop("step1_L_cfg3.png", mark(tone(np.exp(lL)), marks))
    stair_vis = vI.copy()
    stair_vis[stairs] = (0.5 * stair_vis[stairs] + [0, 90, 0]).astype(np.uint8)
    stair_vis[rail] = (0.5 * stair_vis[rail] + [0, 0, 120]).astype(np.uint8)
    save_crop("step1_stair_mask.png", stair_vis)

    # ---------------- step 2: region table
    area = np.bincount(s2.ravel())
    st_px = np.bincount(s2.ravel(), weights=stairs.ravel().astype(float), minlength=len(area)).astype(int)
    garea = np.bincount(groups.ravel())
    gst = np.bincount(groups.ravel(), weights=stairs.ravel().astype(float), minlength=len(garea)).astype(int)
    med, anc, chk = {}, {}, {}
    for a in ARMS:
        lr = sol[a]["log_R"].astype(np.float64)
        anc[a], emp = anchors(sol[a], groups, elig, lr)
        chk[a] = float(max(np.abs(anc[a][g] - emp[g]).max() for g in anc[a]))
        lab = s2.ravel()
        med[a] = {}
        order = np.argsort(lab, kind="stable")
        b = np.searchsorted(lab[order], np.arange(1, int(s2.max()) + 2))
        flat = lr.reshape(-1, 3)
        for r in touch:
            med[a][r] = np.median(flat[order[b[r - 1]:b[r]]], axis=0)
    hdr = ["region", "px", "stair_px", "tread_riser", "group", "group_px", "group_stair_share", "bnd_len_material", "bnd_len_depth",
           "bnd_len_other_appearance", "bnd_len_other_step", "boundaries (neighbour:type:length)"]
    for a in ARMS:
        hdr += [f"medlogR_{c}_{a}" for c in CH] + [f"anchor_{c}_{a}" for c in CH]
    rows = []
    for r in sorted(touch, key=lambda r: -st_px[r]):
        bl = sorted(meta["boundaries"].get(str(r), []), key=lambda e: -e["gamma"])
        ln = {k: sum(e["gamma"] for e in bl if SHORT[e["type"]] == k) for k in ("mat", "depth", "app", "step")}
        g = int(groups[s2 == r][0])
        row = [r, int(area[r]), int(st_px[r]), "yes" if r in tread else "no", g, int(garea[g]), f"{gst[g] / garea[g]:.3f}",
               ln["mat"], ln["depth"], ln["app"], ln["step"], " ".join(f"{e['nb']}:{SHORT[e['type']]}:{e['gamma']}" for e in bl)]
        for a in ARMS:
            row += [f"{x:.3f}" for x in med[a][r]] + ([f"{x:.3f}" for x in anc[a][g]] if g in anc[a] else ["", "", ""])
        rows.append(row)
    with open(OUT / "step2_regions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(rows)
    md = ["| region | px | stair px | tread/riser | group | group px | stair share | boundary length mat / depth / app / step | "
          "med log R cfg3 (r g b) | anchor cfg3 | med log R d | anchor d | med log R c | anchor c |", "|" + "---|" * 14]
    for row in rows:
        k = 12
        trip = lambda j: " ".join(row[j:j + 3]) if row[j] != "" else "—"
        md.append(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} | {row[5]} | {row[6]} | {row[7]} / {row[8]} / {row[9]} / {row[10]} | "
                  f"{trip(k)} | {trip(k + 3)} | {trip(k + 6)} | {trip(k + 9)} | {trip(k + 12)} | {trip(k + 15)} |")
    (OUT / "step2_regions.md").write_text("\n".join(md) + "\n")

    # ---------------- step 3: summary of the unlinked stair pairs
    LP = list(csv.DictReader(open(OUT / "link_pairs.csv")))
    tt = [p for p in LP if p["both_tread_riser"] == "1"]
    bind = {}
    for p in tt:
        if p["linked_k1"] == "1" or p["min_unit_d"] == "nan":
            continue
        terms = dict(light=float(p["min_unit_light"]), in_plane=float(p["min_unit_D_mu"]) / link["defaults"]["link_tau_c"],
                     texture=float(p["min_unit_D_tg"]) / link["defaults"]["link_tau_c"])
        bind[max(terms, key=terms.get)] = bind.get(max(terms, key=terms.get), 0) + 1
    adj = [p for p in tt if p["adjacent"] == "1"]

    # ---------------- step 4: masks, medians, pairs
    geo = np.load(SC.WORK / "geom" / "stage_b" / "geom_v1_1" / f"{SC.STEM}.npz")
    n, nv = geo["n_hat"], geo["normal_valid"]
    h, w_ = nv.shape
    ri, ci = np.arange(SC.H) * h // SC.H, np.arange(SC.W) * w_ // SC.W
    N, NV = n[ri][:, ci], nv[ri][:, ci]
    tread_px = stairs & NV & (np.nan_to_num(N[..., 1], nan=0.0) < -0.9)           # up-facing (camera y points down)
    mL = lL.mean(-1)
    thr = otsu(mL[tread_px])
    k5 = np.ones((7, 7), np.uint8)
    lit = cv2.erode((tread_px & (mL >= thr)).astype(np.uint8), k5).astype(bool)
    shd = cv2.erode((tread_px & (mL < thr)).astype(np.uint8), k5).astype(bool)
    np.savez_compressed(OUT / "step4_masks.npz", lit_tread=lit, shaded_tread=shd, tread=tread_px, stairs=stairs, rail=rail,
                        otsu_threshold_mean_logL=thr)
    vis = vI.copy()
    vis[lit] = (0.45 * vis[lit] + [0, 140, 140]).astype(np.uint8)
    vis[shd] = (0.45 * vis[shd] + [140, 60, 0]).astype(np.uint8)
    save_crop("step4_masks.png", vis)
    V = dict(stored_cfg3=SC.RUNS["cfg3"], a=OUT / "solves" / "a" / f"{SC.STEM}_optimum.npz", b=OUT / "solves" / "b" / f"{SC.STEM}_optimum.npz",
             c=OUT / "solves" / "c" / f"{SC.STEM}_optimum.npz")
    gname = dict(stored_cfg3="stored_cfg3", a="cf_a", b="cf_b", c="cf_c")
    res = dict(masks=dict(otsu_threshold_mean_logL=thr, lit_px=int(lit.sum()), shaded_px=int(shd.sum()), tread_px=int(tread_px.sum()),
                          definition="tread = stair mask (rails excluded) & geometry normal_valid & n_hat_y < -0.9 (up-facing); lit / shaded "
                                     "= tread with configuration 3's mean-over-channels log L >= / < its Otsu threshold on the tread pixels; "
                                     "both eroded by 3 px (7 x 7)"),
               variants={})
    lra = np.load(V["a"])["log_R"].astype(np.float64)
    res["a_reproduction"] = dict(max_abs_dlogR=float(np.abs(lra - lR).max()), median_abs_dlogR=float(np.median(np.abs(lra - lR))),
                                 stored_it=int(json.loads((SC.WORK / f"{SC.STEM}_optimum.json").read_text())["it"]))
    for v, p in V.items():
        z = np.load(p)
        lr = z["log_R"].astype(np.float64)
        ml, ms = np.median(lr[lit], 0), np.median(lr[shd], 0)
        g = G["solves"][gname[v]]["pairs"]
        dist = {}
        for t in SC.DISTANT:
            q = P[t]
            A = patch_med(lr, int(round(float(q["A_x"]))), int(round(float(q["A_y"]))), int(q["A_r"]))
            B = patch_med(lr, int(round(float(q["B_x"]))), int(round(float(q["B_y"]))), int(q["B_r"]))
            d = B - A
            dist[t] = dict(d_logR=d.tolist(), norm_rms=float(np.sqrt((d ** 2).mean())), grader_nR=g[t]["nR"],
                           call="pass" if g[t]["passed"] else ("fail" if g[t]["fail"] else "not scored"))
        pr = {t: dict(type=x["kind"], call="pass" if x["passed"] else "fail", E=x["E"], tolE=x["tolE"], nR=x["nR"], nL=x["nL"])
              for t, x in g.items() if x["eligible"] and x["kind"] in ("i", "m")}
        res["variants"][v] = dict(file=str(p), sha256=sha(p), median_logR_lit=ml.tolist(), median_logR_shaded=ms.tolist(),
                                  lit_minus_shaded=(ml - ms).tolist(), distant=dist, pairs=pr,
                                  counts={k: dict(n=sum(1 for x in pr.values() if x["type"] == k),
                                                  passed=sum(1 for x in pr.values() if x["type"] == k and x["call"] == "pass")) for k in ("i", "m")},
                                  all_eligible=dict(n=sum(1 for x in g.values() if x["eligible"]), passed=sum(1 for x in g.values() if x["passed"])))
    # reference only (not the brief's masks): the same tread pixels split by the input's own mean log I (Otsu), to show how
    # configuration 3's L-defined lit / shaded masks sit against the image's sun / shade
    lI = np.log(np.maximum(I, 1.0))
    mI = lI.mean(-1)
    thrI = otsu(mI[tread_px])
    litI = cv2.erode((tread_px & (mI >= thrI)).astype(np.uint8), k5).astype(bool)
    shdI = cv2.erode((tread_px & (mI < thrI)).astype(np.uint8), k5).astype(bool)
    np.savez_compressed(OUT / "step4_masks_input_reference.npz", lit_tread_input=litI, shaded_tread_input=shdI, otsu_threshold_mean_logI=thrI)
    vis = vI.copy()
    vis[litI] = (0.45 * vis[litI] + [0, 140, 140]).astype(np.uint8)
    vis[shdI] = (0.45 * vis[shdI] + [140, 60, 0]).astype(np.uint8)
    save_crop("step4_masks_input_reference.png", vis)
    res["input_reference_masks"] = dict(otsu_threshold_mean_logI=thrI, lit_px=int(litI.sum()), shaded_px=int(shdI.sum()),
                                        cfg3_lit_that_is_input_lit=float((lit & litI).sum() / max(lit.sum(), 1)),
                                        cfg3_lit_that_is_input_shaded=float((lit & shdI).sum() / max(lit.sum(), 1)),
                                        cfg3_shaded_that_is_input_shaded=float((shd & shdI).sum() / max(shd.sum(), 1)),
                                        median_logI_lit_minus_shaded=(np.median(lI[litI], 0) - np.median(lI[shdI], 0)).tolist(),
                                        per_variant={v: dict(median_logR_lit=np.median(np.load(p)["log_R"].astype(np.float64)[litI], 0).tolist(),
                                                             median_logR_shaded=np.median(np.load(p)["log_R"].astype(np.float64)[shdI], 0).tolist())
                                                     for v, p in V.items()})
    # the linking test's light term against the stairs: along-ISD log-I step of the eligible shadow pairs on the stairs
    isd = bun["cfg3"]["isd"].astype(np.float64)
    rc = []
    for t in shadow_on:
        q = P[t]
        if q["eligible_tau0.30"] != "yes":
            continue
        ax_, ay_, bx_, by_ = (int(round(float(q[k]))) for k in ("A_x", "A_y", "B_x", "B_y"))
        dI = patch_med(lI, bx_, by_, int(q["B_r"])) - patch_med(lI, ax_, ay_, int(q["A_r"]))
        nn = patch_med(isd, ax_, ay_, int(q["A_r"])) + patch_med(isd, bx_, by_, int(q["B_r"]))
        nn /= np.linalg.norm(nn)
        dpar = float(nn @ dI)
        rc.append(dict(t=t, dpar=dpar, s=-abs(dpar)))
    res["rho_check"] = dict(rho=link["rho"], stair_shadow_pairs=rc,
                            median_s=float(np.median([r["s"] for r in rc])) if rc else None,
                            note="s = (dark - bright) along the pair's mean unit ISD; the light term passes a pair at |s - rho| <= link_delta")
    # boundary types between two tread / riser regions (configuration 3)
    bt = {}
    for (a, b), e in ((tuple(map(int, (r["region_a"], r["region_b"]))), r) for r in csv.DictReader(open(OUT / "boundaries.csv"))):
        if a in tread and b in tread:
            x = bt.setdefault(e["edge_type"], dict(pairs=0, length_px=0))
            x["pairs"] += 1
            x["length_px"] += int(e["gamma_px"])
    res["tread_tread_boundaries"] = bt
    res["anchor_check_max_abs"] = chk
    res["shadow_pairs_on_stairs"] = shadow_on
    res["marks"] = marks
    res["linking_binding_terms_k1_tread_pairs"] = bind
    res["n_tread_pairs"] = len(tt)
    res["n_tread_pairs_adjacent"] = len(adj)
    res["cf_inputs_sha256"] = sha(OUT / "work" / "cf_inputs.npz")
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    # step 4 pair table
    ids = sorted(set().union(*[set(res["variants"][v]["pairs"]) for v in V]), key=lambda t: (res["variants"]["a"]["pairs"].get(t, {}).get("type", "z"), t))
    with open(OUT / "step4_pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "type", "on_stairs", "A_x", "A_y", "B_x", "B_y"] + [f"{v}_{k}" for v in V for k in ("call", "E", "tolE")])
        for t in ids:
            q = P[t]
            row = [t, q["type_code"], int(on(q["A_x"], q["A_y"]) and on(q["B_x"], q["B_y"])), q["A_x"], q["A_y"], q["B_x"], q["B_y"]]
            for v in V:
                x = res["variants"][v]["pairs"].get(t)
                row += [x["call"], f"{x['E']:.4f}", f"{x['tolE']:.4f}"] if x else ["not scored", "", ""]
            w.writerow(row)
    print(json.dumps({k: res[k] for k in ("masks", "a_reproduction", "anchor_check_max_abs", "linking_binding_terms_k1_tread_pairs",
                                           "n_tread_pairs", "n_tread_pairs_adjacent")}, indent=1, default=float))
    for v in V:
        x = res["variants"][v]
        print(v, "lit", np.round(x["median_logR_lit"], 3), "shaded", np.round(x["median_logR_shaded"], 3), "diff", np.round(x["lit_minus_shaded"], 3),
              "counts", x["counts"], "all", x["all_eligible"])
        for t, d in x["distant"].items():
            print("   ", t, d["call"], "nR %.4f (mine %.4f)" % (d["grader_nR"], d["norm_rms"]), np.round(d["d_logR"], 3))


if __name__ == "__main__":
    main()
