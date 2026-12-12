"""Labelled evaluation for cone_sweep.py (METRICS.md "Material-detector ISD allowance sweep", items 2, 3, 5)."""

import hashlib
import json
import multiprocessing
import subprocess
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

import alpha_run as AR
import cone_sweep as CS
import edge_profile_run as EPR
import pairs_score as PS
import signed_lightness_run as SLR
import sobel_base_run as SBR

OUT = CS.OUT
SETTINGS = [(p, h) for p in CS.PHIS for h in CS.HS]


def one(stem):
    cv2.setNumThreads(1)
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    ann = json.loads(txt)
    ref = np.load(CS.S6 / "runner" / "h29_h35sb" / f"{stem}.npz")
    F0, M0 = ref["illum"].astype(bool), ref["material"].astype(bool)
    S = {}
    for p, h in SETTINGS:
        z = np.load(OUT / "masks" / CS.sname(p, h) / f"{stem}.npz")
        S[CS.sname(p, h)] = (z["m1"].astype(bool), z["illum"].astype(bool))
    rows = []
    for q in ann["pairs"]:
        if q["type"] not in ("i", "m", "b"):
            continue
        g = dict(a_row=q["A"]["y"], a_col=q["A"]["x"], b_row=q["B"]["y"], b_col=q["B"]["x"])
        rows.append(dict(image=stem, id=q["id"], type=q["type"], mx=(q["A"]["x"] + q["B"]["x"]) / 2, my=(q["A"]["y"] + q["B"]["y"]) / 2,
                         M0=bool(PS.near_segment(g, M0)), F0=bool(PS.near_segment(g, F0)),
                         M={k: bool(PS.near_segment(g, m)) for k, (m, _) in S.items()},
                         F={k: bool(PS.near_segment(g, f)) for k, (_, f) in S.items()}))
    return dict(stem=stem, rows=rows, ann_sha256=hashlib.sha256(txt.encode()).hexdigest(),
                n_material={k: int(m.sum()) for k, (m, _) in S.items()}, n_material0=int(M0.sum()),
                n_illum={k: int(f.sum()) for k, (_, f) in S.items()}, n_illum0=int(F0.sum()))


def counts(recs, stems, k):
    A = []
    for s in stems:
        R = recs[s]["rows"]
        T = {t: [r for r in R if r["type"] == t] for t in ("i", "m", "b")}
        row = []
        for t in ("m", "i", "b"):
            X = T[t]
            row += [sum(not r["M0"] for r in X), sum((not r["M0"]) and r["M"][k] for r in X), sum(r["M0"] for r in X),
                    sum(r["M0"] and not r["M"][k] for r in X), len(X), sum(r["F0"] for r in X), sum(r["F"][k] for r in X)]
        A.append(row)
    return np.array(A, float)


# column indices: per type block of 7: notM0, notM0&M, M0, M0&notM, n, F0, F
COL = {t: 7 * j for j, t in enumerate(("m", "i", "b"))}


def metrics(A):
    idx = np.random.default_rng(0).integers(0, len(A), (2000, len(A)))
    m, i, b = COL["m"], COL["i"], COL["b"]
    return dict(n_images=int(len(A)), recovered=AR.share_ci(A[:, m + 1], A[:, m], idx), new_false=AR.share_ci(A[:, i + 1], A[:, i], idx),
                b_cross=AR.share_ci(A[:, b + 1], A[:, b], idx), lost_m=AR.share_ci(A[:, m + 3], A[:, m + 2], idx),
                lost_i=AR.share_ci(A[:, i + 3], A[:, i + 2], idx), d_recall=AR.diff_ci(A[:, i + 6], A[:, i + 5], A[:, i + 4], idx),
                d_false_relax=AR.diff_ci(A[:, m + 6], A[:, m + 5], A[:, m + 4], idx), d_b_recall=AR.diff_ci(A[:, b + 6], A[:, b + 5], A[:, b + 4], idx))


def scatter(points, path, title):
    Wd, Ht, l, r_, t_, b_ = 900, 640, 80, 40, 70, 70
    img = np.full((Ht, Wd, 3), 255, np.uint8)
    ys = [p[1] for p in points]
    lim = max(0.2, float(np.ceil(max(abs(min(ys)), abs(max(ys))) * 10) / 10))
    xr, yr = (0.0, 14.0), (-lim, lim)
    X0, X1, Y0, Y1 = l, Wd - r_, t_, Ht - b_
    fx = lambda v: int(round(X0 + (v - xr[0]) / (xr[1] - xr[0]) * (X1 - X0)))
    fy = lambda v: int(round(Y1 - (v - yr[0]) / (yr[1] - yr[0]) * (Y1 - Y0)))
    for v in range(0, 15, 2):
        cv2.line(img, (fx(v), Y0), (fx(v), Y1), EPR.GRID, 1)
        EPR._txt(img, f"{v}", (fx(v) - 6, Y1 + 20), 0.45, EPR.INK2)
    for v in np.linspace(-lim, lim, 5):
        cv2.line(img, (X0, fy(v)), (X1, fy(v)), EPR.GRID, 1)
        EPR._txt(img, f"{v:+.2f}", (X0 - 50, fy(v) + 5), 0.42, EPR.INK2)
    for xx in range(X0, X1, 10):
        cv2.line(img, (xx, fy(0)), (min(xx + 5, X1), fy(0)), EPR.INK2, 1)
    for a, d, cls in points:
        x, y = fx(a), fy(np.clip(d, -lim, lim))
        if cls == "off":
            cv2.rectangle(img, (x - 7, y - 7), (x + 7, y + 7), (255, 255, 255), -1)
            cv2.rectangle(img, (x - 5, y - 5), (x + 5, y + 5), EPR.ORANGE, -1)
        elif cls == "ok":
            cv2.circle(img, (x, y), 7, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, (x, y), 5, EPR.BLUE, -1, cv2.LINE_AA)
        else:
            cv2.circle(img, (x, y), 5, EPR.INK2, 1, cv2.LINE_AA)
    cv2.rectangle(img, (X0, Y0), (X1, Y1), EPR.INK2, 1)
    EPR._txt(img, title, (X0, 25), 0.5)
    EPR._txt(img, "per-image change in m-pair false-relaxation rate (negative = fewer m pairs relaxed)", (8, 52), 0.42, EPR.INK2)
    EPR._txt(img, "image alpha (deg)", ((X0 + X1) // 2 - 50, Ht - 22), 0.45, EPR.INK2)
    lx = X1 - 330
    cv2.circle(img, (lx, Y0 + 15), 5, EPR.BLUE, -1, cv2.LINE_AA)
    EPR._txt(img, "map ISD error <= 3 deg", (lx + 12, Y0 + 20), 0.42)
    cv2.rectangle(img, (lx + 175, Y0 + 10), (lx + 185, Y0 + 20), EPR.ORANGE, -1)
    EPR._txt(img, "> 3 deg", (lx + 192, Y0 + 20), 0.42)
    cv2.circle(img, (lx + 260, Y0 + 15), 5, EPR.INK2, 1, cv2.LINE_AA)
    EPR._txt(img, "unknown", (lx + 270, Y0 + 20), 0.42)
    cv2.imwrite(str(path), img)


def evaluate(workers):
    J = SBR.jobs()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = {r["stem"]: r for r in ex.map(one, [s for _, s in J])}
    split = SBR.split_map()
    s42 = [s for n, s in J if n != "draw54"]
    s38 = [s for n, s in J if n == "draw54"]
    allst = s42 + s38
    val = [s for s in allst if split[s] == "val"]
    scopes = {"the42": s42, "the38": s38, "train": [s for s in allst if split[s] == "train"], "val": val,
              "val_without_084": [s for s in val if s != "taiwei_cui_084"], "all80": allst}
    res = dict(settings={}, scopes=scopes)
    for p, h in SETTINGS:
        k = CS.sname(p, h)
        res["settings"][k] = dict(phi=p, h=h, a=CS.a_of(p), material_px_median=float(np.median([recs[s]["n_material"][k] for s in allst])),
                                  illum_px_median=float(np.median([recs[s]["n_illum"][k] for s in allst])),
                                  scopes={sc: metrics(counts(recs, st, k)) for sc, st in scopes.items()})
    res["material_px0_median"] = float(np.median([recs[s]["n_material0"] for s in allst]))
    res["illum_px0_median"] = float(np.median([recs[s]["n_illum0"] for s in allst]))
    # frontier on train
    pts = [(k, e["scopes"]["train"]) for k, e in res["settings"].items()]
    front = []
    for k, e in pts:
        r, f = e["d_recall"]["v"], e["d_false_relax"]["v"]
        if not any(e2["d_recall"]["v"] >= r and e2["d_false_relax"]["v"] <= f and (e2["d_recall"]["v"] > r or e2["d_false_relax"]["v"] < f)
                   for k2, e2 in pts if k2 != k):
            front.append(k)
    res["frontier"] = sorted(front, key=lambda k: res["settings"][k]["scopes"]["train"]["d_recall"]["v"])
    # localisation (h = 1)
    E = json.loads((CS.C.OUT / "shadow_isd" / "shadow_isd.json").read_text())
    tab = {t["stem"]: t for t in json.loads((CS.C.OUT / "shadow_isd" / "results.json").read_text())["table"]}
    alpha = {s: E[s]["alpha_map"] for s in allst}
    err = {s: (tab[s]["val"]["ang_map"] if tab[s]["val"] else None) for s in allst}
    off = [s for s in allst if err[s] is not None and err[s] > 3]
    low = [s for s in allst if alpha[s] < 3.1]
    groups = {"tercile < 4.70": lambda a: a < 4.70, "tercile 4.70-7.20": lambda a: 4.70 <= a < 7.20, "tercile >= 7.20": lambda a: a >= 7.20,
              "physics < 3.1": lambda a: a < 3.1, "physics 3.1-6": lambda a: 3.1 <= a < 6.0, "physics >= 6": lambda a: a >= 6.0}
    res["localisation"] = {}
    sp = OUT / "scatter"
    sp.mkdir(parents=True, exist_ok=True)
    for p in CS.PHIS:
        k = CS.sname(p, 1.0)
        per = {}
        for s in allst:
            R = recs[s]["rows"]
            m = [r for r in R if r["type"] == "m"]
            i = [r for r in R if r["type"] == "i"]
            per[s] = dict(d_mfr=(np.mean([r["F"][k] for r in m]) - np.mean([r["F0"] for r in m])) if m else None,
                          d_irec=(np.mean([r["F"][k] for r in i]) - np.mean([r["F0"] for r in i])) if i else None)
        e = dict(groups={}, special={})
        for g, fn in groups.items():
            st = [s for s in allst if fn(alpha[s])]
            e["groups"][g] = dict(n=len(st), **{kk: v for kk, v in metrics(counts(recs, st, k)).items() if kk in ("d_recall", "d_false_relax")})
        for lab, st in (("map ISD > 3 deg off (16)", off), ("alpha < 3.1 (16)", low), ("taiwei_cui_084", ["taiwei_cui_084"])):
            mm = metrics(counts(recs, st, k))
            e["special"][lab] = dict(n=len(st), stems=st, d_recall=mm["d_recall"], d_false_relax=mm["d_false_relax"],
                                     recovered=mm["recovered"], new_false=mm["new_false"])
        x = [(alpha[s], per[s]["d_mfr"]) for s in allst if per[s]["d_mfr"] is not None]
        e["spearman_dmfr_alpha"] = AR.spearman_ci([a for a, _ in x], [d for _, d in x]) if np.std([d for _, d in x]) > 0 else None
        y = [(err[s], per[s]["d_irec"]) for s in allst if per[s]["d_irec"] is not None and err[s] is not None]
        e["spearman_direc_err"] = AR.spearman_ci([a for a, _ in y], [d for _, d in y]) if np.std([d for _, d in y]) > 0 else None
        e["per_image"] = {s: dict(alpha=alpha[s], err=err[s], **per[s]) for s in allst}
        pth = sp / f"phi{p}.png"
        scatter([(alpha[s], per[s]["d_mfr"], "unknown" if err[s] is None else ("off" if err[s] > 3 else "ok")) for s in allst if per[s]["d_mfr"] is not None],
                pth, f"cone {p} deg (h 1.0): image alpha vs change in m false relaxation")
        e["scatter"] = str(pth)
        res["localisation"][str(p)] = e
    # spot checks
    spot = []
    for st, ids in SLR.SPOT_IDS.items():
        for i in ids:
            r = next(r for r in recs[st]["rows"] if r["id"] == i)
            spot.append(dict(image=st, id=i, type=r["type"], M0=r["M0"], F0=r["F0"],
                             M={str(p): r["M"][CS.sname(p, 1.0)] for p in CS.PHIS}, F={str(p): r["F"][CS.sname(p, 1.0)] for p in CS.PHIS}))
    res["spot"] = spot
    g84 = {}
    for grp in ("upper rail line", "wall cast shadow"):
        for t in ("i", "m"):
            R = [r for r in recs["taiwei_cui_084"]["rows"] if r["type"] == t and SBR.group_of(r["mx"], r["my"]) == grp]
            if R:
                g84[f"{grp} / {t}"] = dict(n=len(R), M0=float(np.mean([r["M0"] for r in R])), F0=float(np.mean([r["F0"] for r in R])),
                                           M={str(p): float(np.mean([r["M"][CS.sname(p, 1.0)] for r in R])) for p in CS.PHIS},
                                           F={str(p): float(np.mean([r["F"][CS.sname(p, 1.0)] for r in R])) for p in CS.PHIS})
    res["g084"] = g84
    res["labels"] = {s: recs[s]["ann_sha256"] for s in allst}
    with open(OUT / "pairs.jsonl", "w") as f:
        for s in allst:
            for r in recs[s]["rows"]:
                f.write(json.dumps(r) + "\n")
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("frontier (train):", res["frontier"])


def pp(e, signed=True):
    if e is None:
        return "—"
    c = e.get("ci")
    f = "+.1f" if signed else ".1f"
    return f"{100 * e['v']:{f}} [{100 * c[0]:{f}}, {100 * c[1]:{f}}]" if c else f"{100 * e['v']:{f}}"


def tables():
    R = json.loads((OUT / "results.json").read_text())
    L = [f"Median material px / image: frozen {R['material_px0_median']:.0f}; illumination px: frozen {R['illum_px0_median']:.0f}. "
         "Shares and changes in percentage points.", ""]
    for sc in ("val", "train", "val_without_084", "the42", "the38", "all80"):
        L += [f"## Settings, {sc}", "", "| φ | h | material px (med) | recovered misses | new false material | b crossed | lost m | lost i | Δ i recall | Δ m false-relax | Δ b recall |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, e in R["settings"].items():
            x = e["scopes"][sc]
            L.append(f"| {e['phi']} | {e['h']} | {e['material_px_median']:.0f} | {pp(x['recovered'], False)} | {pp(x['new_false'], False)} | "
                     f"{pp(x['b_cross'], False)} | {pp(x['lost_m'], False)} | {pp(x['lost_i'], False)} | {pp(x['d_recall'])} | {pp(x['d_false_relax'])} | {pp(x['d_b_recall'])} |")
        L.append("")
    L += ["## Train frontier (not beaten on Δ recall ↑ and Δ false-relax ↓), val beside", "",
          "| setting | train Δ recall | train Δ false-relax | val Δ recall | val Δ false-relax | val−084 Δ recall | val−084 Δ false-relax |", "|---|---|---|---|---|---|---|"]
    for k in R["frontier"]:
        s = R["settings"][k]["scopes"]
        L.append(f"| {k} | {pp(s['train']['d_recall'])} | {pp(s['train']['d_false_relax'])} | {pp(s['val']['d_recall'])} | {pp(s['val']['d_false_relax'])} | "
                 f"{pp(s['val_without_084']['d_recall'])} | {pp(s['val_without_084']['d_false_relax'])} |")
    L += ["", "## Where the changes land (h = 1.0; all 80 images)", "", "| φ | group | images | Δ i recall | Δ m false-relax |", "|---|---|---|---|---|"]
    for p, e in R["localisation"].items():
        for g, x in list(e["groups"].items()) + list(e["special"].items()):
            L.append(f"| {p} | {g} | {x['n']} | {pp(x['d_recall'])} | {pp(x['d_false_relax'])} |")
    L += ["", "| φ | Spearman(Δ m FR, α) | Spearman(Δ i recall, map ISD error) | scatter |", "|---|---|---|---|"]
    for p, e in R["localisation"].items():
        f = lambda x: "—" if not x else f"{x['rho']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}] (n {x['n']})"
        L.append(f"| {p} | {f(e['spearman_dmfr_alpha'])} | {f(e['spearman_direc_err'])} | {e['scatter']} |")
    L += ["", "## Spot checks (h = 1.0): material crossed / illumination kept, per φ", "",
          "| image | id | type | frozen M / F | " + " | ".join(f"φ {p}" for p in CS.PHIS) + " |", "|---|---|---|---|" + "---|" * len(CS.PHIS)]
    for r in R["spot"]:
        L.append(f"| {r['image'][-3:]} | {r['id']} | {r['type']} | {int(r['M0'])} / {int(r['F0'])} | "
                 + " | ".join(f"{int(r['M'][str(p)])} / {int(r['F'][str(p)])}" for p in CS.PHIS) + " |")
    L += ["", "| 084 group / type | n | frozen M / F | " + " | ".join(f"φ {p}" for p in CS.PHIS) + " |", "|---|---|---|" + "---|" * len(CS.PHIS)]
    for g, x in R["g084"].items():
        L.append(f"| {g} | {x['n']} | {x['M0']:.2f} / {x['F0']:.2f} | " + " | ".join(f"{x['M'][str(p)]:.2f} / {x['F'][str(p)]:.2f}" for p in CS.PHIS) + " |")
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("written", OUT / "tables.md")
