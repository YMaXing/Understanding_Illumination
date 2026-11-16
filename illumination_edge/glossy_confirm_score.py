#!/usr/bin/env python3
"""Glossy confirmation set: the run and scoring of GLOSSY_PROTOCOL.md section 0 (H29 + H35-SB vs H29; pre-declared,
descriptive), then the B-image metal crops.

    illumination_edge/run.sh glossy_confirm_score.py compute [--workers 6]  # frozen arms on the 9 A + 5 B images -> outputs/glossy_confirm_run/
    illumination_edge/run.sh glossy_confirm_score.py score                  # section 0.4 -> walkthrough/study2/glossy_confirm.md (+ crops of new confusions)
    illumination_edge/run.sh glossy_confirm_score.py metal                  # only after score: B-image crops of released pixels -> outputs/glossy_confirm_run/metal/index.html

Inputs: frozen labels + strata (glossy_confirm/frozen; every SHA-256 in frozen.json re-checked), the frozen arms
(glossy_h35sb.run_image under check_frozen: sm, sm_h35sb, h29, h29_h35sb; soft 2 / 1), the frozen detector's
step_raw / step - material (outputs/glossy_dev/det; the sm arm must equal it), geom_v1_1 generated after the freeze
(outputs/glossy_confirm_run/geom), the walkthrough descriptors (outputs/walkthrough/desc_glossy_confirm.json:
|s(4)| and edge_pos only).
Section 0.4 (as written): main set = pairs in no stratum and not on the geom_v1_1 sky mask (any patch pixel);
thinned = glossy_confirm/frozen/strata/thinning_kept.json (30 px). Weight form (armb2.cells_of): an i/b pair is
relaxed if an edge-zone pixel has w_illum < 0.5; an m pair is confused (conf_long) if such a pixel's nearest detection
lies on a contour >= 16 px; |s(4)|-weighted.
  efficacy   thinned main-set G i/b pairs missed by H29 (not relaxed); share of their weight relaxed by H29 + H35-SB;
             >= 0.23 (point); evaluable only with >= 5 such pairs; image-bootstrap 95 % CI (2000, seed 0, stems sorted)
  safety 1   no main-set G m pair (L included; all pairs, unthinned) newly confused (not under H29, yes under H29 + H35-SB)
  safety 2   overall D(0.25) = Δ recall (i/b) - 0.25 Δ conf_long (m), thinned main set, point >= -0.005 (CI reported)
  safety 3   no released pixels on metal surfaces in the 5 B images: verified by the owner from the crops (`metal`)
  label      "failed (reason)" if any safety criterion fails or efficacy is evaluable and < 0.23; "not evaluable" if
             safety passes and efficacy is not evaluable; "consistent" if all pass; qualifier "consistent (rests on
             one image: <image>)" when the sensitivity line is not consistent
  sensitivity  efficacy and safety 1-2 without the image with the largest |s(4)|-weighted share of thinned main-set
             G i/b weight; per-image efficacy
Reported, no role: SM + H35-SB vs SM; CIs; all-pairs values; glass-over-backing stratum; L-pair Δ conf_long.
"""

import argparse
import datetime as dt
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C
import walkthrough as W

HERE = Path(__file__).resolve().parent
FROZ = HERE / "glossy_confirm" / "frozen"
RUN = C.OUT / "glossy_confirm_run"
GEOM = RUN / "geom" / "stage_b" / "geom_v1_1"
DOC = HERE / "walkthrough" / "study2"
A_STEMS = ["acharya_mrudula_048", "acharya_mrudula_076", "adke_neel_006", "adke_neel_007", "amir_adnan_044", "taiwei_cui_089",
           "visaria_keval_042", "visaria_keval_069", "visaria_keval_094"]
B_STEMS = ["acharya_mrudula_111", "baskar_akilan_045", "baskar_akilan_057", "taiwei_cui_104", "visaria_keval_016"]
GLOSSY = C.CODEBASE / "image_data" / "glossy"
DET = C.OUT / "glossy_dev" / "det"
ISD = C.OUT / "glossy_dev" / "isd"
EFF_T, D_T, LAM, MIN_MISSED = 0.23, -0.005, 0.25, 5


def sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_frozen_labels():
    F = json.loads((FROZ / "frozen.json").read_text())
    bad = [k for k, p in (("json", HERE / F["json"]), ("csv", HERE / F["csv"])) if sha(p) != F[f"{k}_sha256"]]
    bad += [f for f, h in F["strata_sha256"].items() if sha(FROZ / "strata" / f) != h]
    if bad:
        raise SystemExit(f"frozen confirmation files changed: {bad}")
    return F


def _one(stem):
    cv2.setNumThreads(1)
    import glossy_h35sb as GH
    img = C.load_rgb(GLOSSY / f"{stem}.tif")
    isd = cv2.imread(str(ISD / f"{stem}_isd.tiff"), cv2.IMREAD_UNCHANGED)
    raw = np.load(DET / "step_raw" / f"{stem}.npz")["illum"].astype(bool)
    det = np.load(DET / "step_minus_material" / f"{stem}.npz")
    gw = np.load(GEOM / f"{stem}.npz")["w"].astype(np.float32)
    res = GH.run_image(img, isd, raw, gw)
    ok = [bool(np.array_equal(res["sm"][0], det["illum"].astype(bool))), bool(np.array_equal(res["sm"][1], det["material"].astype(bool)))]
    (RUN / "arms").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RUN / "arms" / f"{stem}.npz", **{f"il_{v}": r[0] for v, r in res.items()}, **{f"mat_{v}": r[1] for v, r in res.items()})
    rel = {v: int((res[v.split("_")[0]][1] & ~res[v][1]).sum()) for v in ("sm_h35sb", "h29_h35sb")}
    return stem, ok, rel


def cmd_compute(a):
    import glossy_h35sb as GH
    F = check_frozen_labels()
    GH.check_frozen()
    stems = A_STEMS + B_STEMS
    missing = [s for s in stems if not (GEOM / f"{s}.npz").exists()]
    if missing:
        raise SystemExit(f"geom_v1_1 missing for {missing}")
    out = {}
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for stem, ok, rel in ex.map(_one, stems):
            out[stem] = dict(base_equal_frozen_detector=ok, released_px=rel)
            print(stem, "sm = frozen detector:", ok, "released px:", rel, flush=True)
    log = dict(at=dt.datetime.now().isoformat(timespec="seconds"), labels_sha256=F["json_sha256"], images=out,
               h35sb_manifests={v: sha(GH.FROZEN / v / "MANIFEST.json") for v in GH.NAMES})
    (RUN / "run.json").write_text(json.dumps(log, indent=1))
    if not all(all(v["base_equal_frozen_detector"]) for v in out.values()):
        raise SystemExit("base arm differs from the frozen detector")


# ---------------------------------------------------------------- scoring
def load():
    import armb2 as AB
    import candidates as CA
    import m_confusion as MC
    F = check_frozen_labels()
    cfg = W.set_config("glossy_confirm")
    D = {str(r["t"]): r for r in json.loads((W.OUT / "desc_glossy_confirm.json").read_text())["recs"]}
    Q = {str(q["t"]): q for q in cfg["pairs"]}
    J = {str(q["t"]): q for q in json.loads((HERE / F["json"]).read_text())["pairs"]}
    strata = {n: {str(r["t"]) for r in json.loads((FROZ / "strata" / f"{n}.json").read_text())["pairs"]} for n in ("glass_side", "glass_over_backing", "bare_metal")}
    kept = {str(t) for t in json.loads((FROZ / "strata" / "thinning_kept.json").read_text())["30"]}
    cells, sky_drop = {}, set()
    for s in A_STEMS:
        Z = np.load(RUN / "arms" / f"{s}.npz")
        img = C.load_rgb(GLOSSY / f"{s}.tif")
        H, Wd = img.shape[:2]
        gw = np.load(GEOM / f"{s}.npz")["w"].astype(np.float32)
        sky = CA.load_geom(str(GEOM), s, (H, Wd))[1]
        desc = {t: r for t, r in D.items() if r["image"] == s}
        pairs = {t: Q[t] for t in desc}
        for t, q in pairs.items():
            if sky is None:
                break
            for e in ("a", "b"):
                h = int(float(q[f"half_{e}"]))
                r_, c_ = int(float(q[f"{e}_row"])), int(float(q[f"{e}_col"]))
                if sky[max(r_ - h, 0):r_ + h + 1, max(c_ - h, 0):c_ + h + 1].any():
                    sky_drop.add(t)
        for v in ("sm", "sm_h35sb", "h29", "h29_h35sb"):
            il = Z[f"il_{v}"].astype(bool)
            c = AB.cells_of(il, desc, pairs, gw)[0]
            for t in c:
                c[t]["hit"] = bool(len(MC.seg_hits(pairs[t], il)))
            cells.setdefault(v, {}).update(c)
    in_st = set().union(*strata.values())
    G = lambda t: bool(J[t].get("glossy"))
    Lt = lambda t: bool(J[t].get("lightness"))
    return dict(F=F, D=D, Q=Q, J=J, strata=strata, kept=kept, cells=cells, sky_drop=sky_drop, in_st=in_st, G=G, L=Lt)


def stats_for(X, base, arm, stems, thinned=True, excl=None):
    D, cells, G, kept = X["D"], X["cells"], X["G"], X["kept"]
    main = [t for t in D if t not in X["in_st"] and t not in X["sky_drop"] and D[t]["image"] in stems and (excl is None or D[t]["image"] != excl)]
    T = [t for t in main if t in kept] if thinned else main
    S = sorted({D[t]["image"] for t in main})
    per = {s: np.zeros(8) for s in S}       # [eff rec w, eff miss w, ib w*rel_a, ib w*rel_r, ib w, m w*cl_a, m w*cl_r, m w]
    nmiss, nrec = {s: 0 for s in S}, {s: 0 for s in S}
    for t in T:
        r, s, w = D[t], D[t]["image"], D[t]["w4"]
        ca, cb = cells[arm][t], cells[base][t]
        if r["type"] == "m":
            per[s][5:8] += [w * ca["wrel_long"], w * cb["wrel_long"], w]
        else:
            per[s][2:5] += [w * ca["wrel"], w * cb["wrel"], w]
            if G(t) and not cb["wrel"]:
                per[s][0:2] += [w * ca["wrel"], w]
                nmiss[s] += 1
                nrec[s] += bool(ca["wrel"])
    newc = [t for t in main if D[t]["type"] == "m" and G(t) and cells[arm][t]["wrel_long"] and not cells[base][t]["wrel_long"]]
    lost = [t for t in main if D[t]["type"] != "m" and cells[base][t]["wrel"] and not cells[arm][t]["wrel"]]
    A = np.array([per[s] for s in S]) if S else np.zeros((0, 8))
    idx = np.random.default_rng(0).integers(0, len(S), (2000, len(S))) if S else np.zeros((2000, 0), int)

    def f(Y):
        with np.errstate(invalid="ignore", divide="ignore"):
            eff = np.where(Y[..., 1] > 0, Y[..., 0] / Y[..., 1], np.nan)
            dr = (Y[..., 2] - Y[..., 3]) / np.maximum(Y[..., 4], 1e-12)
            dc = (Y[..., 5] - Y[..., 6]) / np.maximum(Y[..., 7], 1e-12)
        return eff, dr, dc
    eff, dr, dc = f(A.sum(0))
    be, bdr, bdc = f(A[idx].sum(1))
    ci = lambda x: tuple(np.nanpercentile(x, [2.5, 97.5])) if np.isfinite(x).any() else (np.nan, np.nan)
    o = dict(stems=S, n_main=len(main), n_used=len(T), eff=float(eff), eff_ci=ci(be), n_missed=sum(nmiss.values()), n_recovered=sum(nrec.values()),
             w_missed=float(A[:, 1].sum()), dr=float(dr), dc=float(dc), D=float(dr - LAM * dc), D_ci=ci(bdr - LAM * bdc), D05=float(dr - 0.5 * dc),
             D05_ci=ci(bdr - 0.5 * bdc), newc=newc, lost=lost, per={s: dict(v=per[s].tolist(), nmiss=nmiss[s], nrec=nrec[s]) for s in S})
    Lp = [t for t in T if D[t]["type"] == "m" and G(t) and X["L"](t)]
    wl = sum(D[t]["w4"] for t in Lp)
    o["L_n"] = len(Lp)
    o["L_dconf"] = (sum(D[t]["w4"] * (cells[arm][t]["wrel_long"] - cells[base][t]["wrel_long"]) for t in Lp) / wl) if wl else float("nan")
    o["L_new"] = [t for t in newc if X["L"](t)]
    return o


def label(o, metal_ok):
    reasons = []
    if o["newc"]:
        reasons.append(f"new confusion on {len(o['newc'])} G m / L pair(s)")
    if not o["D"] >= D_T:
        reasons.append(f"overall D(0.25) {o['D']:+.4f} < {D_T}")
    if metal_ok is False:
        reasons.append("released pixels on metal (B images)")
    evaluable = o["n_missed"] >= MIN_MISSED
    if evaluable and not o["eff"] >= EFF_T:
        reasons.append(f"efficacy {o['eff']:.3f} < {EFF_T}")
    if reasons:
        return "failed (" + "; ".join(reasons) + ")"
    if not evaluable:
        return f"not evaluable ({o['n_missed']} missed G i/b pairs < {MIN_MISSED})" + ("" if metal_ok else "; metal check pending")
    return "consistent" + ("" if metal_ok else " (metal check pending)")


def cmd_score(a):
    X = load()
    D, J = X["D"], X["J"]
    run = json.loads((RUN / "run.json").read_text())
    if run["labels_sha256"] != X["F"]["json_sha256"]:
        raise SystemExit("the arms were run on another labels file")
    mf = RUN / "metal" / "verdict.json"
    metal_ok = json.loads(mf.read_text())["no_release_on_metal"] if mf.exists() else None
    P = stats_for(X, "h29", "h29_h35sb", A_STEMS)
    # dominant image: largest |s(4)|-weighted share of thinned main-set G i/b weight
    gib = {}
    for t, r in D.items():
        if t in X["kept"] and t not in X["in_st"] and t not in X["sky_drop"] and r["type"] != "m" and X["G"](t):
            gib[r["image"]] = gib.get(r["image"], 0) + r["w4"]
    dom = max(gib, key=gib.get)
    Sx = stats_for(X, "h29", "h29_h35sb", A_STEMS, excl=dom)
    lab, slab = label(P, metal_ok), label(Sx, metal_ok)
    if lab.startswith("consistent") and not slab.startswith("consistent"):
        lab = lab.replace("consistent", f"consistent (rests on one image: {dom})", 1)
    SM = stats_for(X, "sm", "sm_h35sb", A_STEMS)
    PA = stats_for(X, "h29", "h29_h35sb", A_STEMS, thinned=False)
    fm = lambda x: "–" if not np.isfinite(x) else f"{x:.3f}"
    fci = lambda c: f"[{c[0]:+.4f}, {c[1]:+.4f}]" if np.isfinite(c[0]) else "[–]"
    L = ["# Glossy confirmation set: result (GLOSSY_PROTOCOL.md §0; H29 + H35-SB vs H29)", "",
         f"Frozen labels `{X['F']['json']}` (SHA-256 {X['F']['json_sha256'][:16]}…, re-checked with the strata). Frozen arms "
         f"(manifests checked; base arm = frozen detector on all 14 images: {all(all(v['base_equal_frozen_detector']) for v in run['images'].values())}). "
         f"Sky rule: {len(X['sky_drop'])} pairs dropped. Main set {P['n_main']} pairs; thinned (30 px) {P['n_used']}. Definitions: `glossy_confirm_score.py` docstring.", "",
         f"## Outcome label: **{lab}**", "",
         f"Sensitivity line (without {dom}, the image with the largest |s(4)|-weighted share of thinned main-set G i/b weight, "
         f"{gib[dom] / sum(gib.values()):.0%}): **{slab}**.", "",
         "| criterion | value | rule | pass |", "|---|---|---|---|",
         f"| efficacy (share of H29-missed G i/b weight recovered) | {fm(P['eff'])} (CI {fm(P['eff_ci'][0])}–{fm(P['eff_ci'][1])}); {P['n_recovered']} of {P['n_missed']} missed pairs, missed weight {P['w_missed']:.1f} | ≥ {EFF_T}, evaluable with ≥ {MIN_MISSED} missed pairs | "
         f"{'not evaluable' if P['n_missed'] < MIN_MISSED else ('yes' if P['eff'] >= EFF_T else 'no')} |",
         f"| safety 1: new confusion on G m / L pairs (main set, all pairs) | {len(P['newc'])} | 0 | {'yes' if not P['newc'] else 'no'} |",
         f"| safety 2: overall D(0.25), thinned main set | {P['D']:+.4f} {fci(P['D_ci'])} (Δ recall {P['dr']:+.4f}, Δ conf_long {P['dc']:+.4f}) | ≥ {D_T} | {'yes' if P['D'] >= D_T else 'no'} |",
         f"| safety 3: released pixels on metal (5 B images) | owner's crop check | none | {'pending' if metal_ok is None else ('yes' if metal_ok else 'no')} |",
         f"| L pairs (thinned; part of safety 1) | {P['L_n']} pairs; Δ conf_long {fm(P['L_dconf'])}; new confusions {len(P['L_new'])} | – | – |", "",
         f"i/b pairs relaxed by H29 but not by H29 + H35-SB: {len(P['lost'])} (H35-SB only removes material).", "",
         "## Per image (thinned main set; H29 + H35-SB vs H29)", "",
         "| image | G i/b missed by H29 (pairs / weight) | recovered (pairs) | efficacy | Δ recall (i/b) | Δ conf_long (m) | D(0.25) | new G m confusions (all pairs) | released material px |",
         "|---|---|---|---|---|---|---|---|---|"]
    for s in A_STEMS:
        v = np.array(P["per"][s]["v"]) if s in P["per"] else np.zeros(8)
        e = v[0] / v[1] if v[1] > 0 else float("nan")
        dr_ = (v[2] - v[3]) / v[4] if v[4] else 0.0
        dc_ = (v[5] - v[6]) / v[7] if v[7] else 0.0
        nc = sum(D[t]["image"] == s for t in P["newc"])
        L.append(f"| {s}{' (dominant)' if s == dom else ''} | {P['per'].get(s, {}).get('nmiss', 0)} / {v[1]:.1f} | {P['per'].get(s, {}).get('nrec', 0)} | {fm(e)} | {dr_:+.3f} | {dc_:+.3f} | "
                 f"{dr_ - LAM * dc_:+.3f} | {nc} | {run['images'][s]['released_px']['h29_h35sb']} |")
    L += ["", f"## Sensitivity line: without {dom}", "",
          f"- efficacy {fm(Sx['eff'])} (CI {fm(Sx['eff_ci'][0])}–{fm(Sx['eff_ci'][1])}); {Sx['n_recovered']} of {Sx['n_missed']} missed pairs "
          f"({'evaluable' if Sx['n_missed'] >= MIN_MISSED else 'not evaluable'});",
          f"- new G m / L confusions {len(Sx['newc'])}; overall D(0.25) {Sx['D']:+.4f} {fci(Sx['D_ci'])};",
          f"- label: **{slab}**.", "",
          "## Reported, no role in the label", "",
          "| comparison / set | efficacy (missed pairs) | new G m confusions | D(0.25) [CI] | D(0.5) [CI] |", "|---|---|---|---|---|",
          f"| H29 + H35-SB vs H29, thinned (primary) | {fm(P['eff'])} ({P['n_missed']}) | {len(P['newc'])} | {P['D']:+.4f} {fci(P['D_ci'])} | {P['D05']:+.4f} {fci(P['D05_ci'])} |",
          f"| H29 + H35-SB vs H29, all pairs | {fm(PA['eff'])} ({PA['n_missed']}) | {len(PA['newc'])} | {PA['D']:+.4f} {fci(PA['D_ci'])} | {PA['D05']:+.4f} {fci(PA['D05_ci'])} |",
          f"| SM + H35-SB vs SM, thinned | {fm(SM['eff'])} ({SM['n_missed']}) | {len(SM['newc'])} | {SM['D']:+.4f} {fci(SM['D_ci'])} | {SM['D05']:+.4f} {fci(SM['D05_ci'])} |"]
    gob = [t for t in X["strata"]["glass_over_backing"] if t not in X["sky_drop"]]
    rec_g = [t for t in gob if D[t]["type"] != "m"]
    L.append("")
    L.append(f"Glass-over-backing stratum ({len(gob)} pairs, all): i/b relaxed H29 {sum(X['cells']['h29'][t]['wrel'] for t in rec_g)} / {len(rec_g)}, "
             f"H29 + H35-SB {sum(X['cells']['h29_h35sb'][t]['wrel'] for t in rec_g)} / {len(rec_g)}; m confused (long) H29 "
             f"{sum(X['cells']['h29'][t]['wrel_long'] for t in gob if D[t]['type'] == 'm')}, H29 + H35-SB {sum(X['cells']['h29_h35sb'][t]['wrel_long'] for t in gob if D[t]['type'] == 'm')}.")
    L += ["", "## Newly confused G m / L pairs (main set, all pairs)", ""]
    if P["newc"]:
        page = RUN / "lists"
        (page / "crops").mkdir(parents=True, exist_ok=True)
        import glossy_strata as GS
        html = ["<html><meta charset='utf-8'><style>body{font:13px system-ui}.it{display:inline-block;margin:6px;width:340px}</style><h2>Newly confused G m pairs</h2>"]
        for t in P["newc"]:
            q = X["Q"][t]
            tone = cv2.cvtColor(C.tone(C.load_rgb(GLOSSY / f"{D[t]['image']}.tif")), cv2.COLOR_RGB2BGR)
            qq = dict(q, a_row=float(q["a_row"]), a_col=float(q["a_col"]), b_row=float(q["b_row"]), b_col=float(q["b_col"]), half=int(float(q["half"])),
                      half_a=int(float(q["half_a"])), half_b=int(float(q["half_b"])))
            GS.crops(tone, qq, page / "crops" / f"{t}_ctx.jpg", page / "crops" / f"{t}_close.jpg")
            html.append(f"<div class='it'><img src='crops/{t}_ctx.jpg' width='160'><img src='crops/{t}_close.jpg' width='160'><div>{D[t]['image']} t={t}"
                        f"{' L' if X['L'](t) else ''} |s4| {D[t]['w4']:.2f}</div></div>")
            L.append(f"- {D[t]['image']} t={t}{' (L)' if X['L'](t) else ''}, |s(4)| {D[t]['w4']:.2f}, {'thinned-in' if t in X['kept'] else 'thinned-out'}")
        (page / "newly_confused.html").write_text("\n".join(html))
        L.append(f"- crops: `outputs/glossy_confirm_run/lists/newly_confused.html`")
    else:
        L.append("None.")
    (DOC / "glossy_confirm.md").write_text("\n".join(L) + "\n")
    json.dump(dict(label=lab, sensitivity=slab, dominant=dom, primary={k: v for k, v in P.items() if k != "per"}, per=P["per"],
                   sens={k: v for k, v in Sx.items() if k != "per"}, metal_ok=metal_ok), open(RUN / "score.json", "w"), default=float, indent=1)
    print("\n".join(L))


def cmd_metal(a):
    if not (RUN / "score.json").exists():
        raise SystemExit("run `score` first (the metal crops are rendered only after the confirmation is scored)")
    page = RUN / "metal"
    (page / "crops").mkdir(parents=True, exist_ok=True)
    html = ["<html><meta charset='utf-8'><style>body{font:13px system-ui;margin:16px}.it{display:inline-block;margin:6px;vertical-align:top}</style>",
            "<h1>B-image misfire check: released pixels of H29 + H35-SB (please verify: any on a metal surface?)</h1>"
            "<p>Released = H29 material-edge pixels that H35-SB removes. Overview: released pixels in red (dilated for visibility). "
            "Per piece (8-connected, merged within 6 px): tonemapped crop and the same crop with the released pixels in red.</p>"]
    summ = {}
    for s in B_STEMS:
        Z = np.load(RUN / "arms" / f"{s}.npz")
        rel = Z["mat_h29"].astype(bool) & ~Z["mat_h29_h35sb"].astype(bool)
        tone = cv2.cvtColor(C.tone(C.load_rgb(GLOSSY / f"{s}.tif")), cv2.COLOR_RGB2BGR)
        H, Wd = rel.shape
        lab, n = ndi.label(cv2.dilate(rel.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0, structure=np.ones((3, 3)))
        ov = tone.copy()
        ov[cv2.dilate(rel.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = (0, 0, 255)
        cv2.imwrite(str(page / "crops" / f"{s}_overview.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 88])
        html.append(f"<h2>{s}: {int(rel.sum())} released pixels in {n} pieces</h2><img src='crops/{s}_overview.jpg' width='700'><br>")
        summ[s] = dict(released_px=int(rel.sum()), pieces=int(n))
        for k, sl in enumerate(ndi.find_objects(lab), 1):
            r0, r1, c0, c1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
            cr, cc = (r0 + r1) // 2, (c0 + c1) // 2
            S = max(64, r1 - r0 + 24, c1 - c0 + 24)
            a0, b0 = int(np.clip(cr - S // 2, 0, max(H - S, 0))), int(np.clip(cc - S // 2, 0, max(Wd - S, 0)))
            crop = tone[a0:a0 + S, b0:b0 + S].copy()
            m = rel[a0:a0 + S, b0:b0 + S] & (lab[a0:a0 + S, b0:b0 + S] == k)
            mk = crop.copy()
            mk[m] = (0, 0, 255)
            sc = max(1, 256 // S)
            big = lambda x: cv2.resize(x, None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(page / "crops" / f"{s}_{k}.jpg"), np.concatenate([big(crop), np.full((big(crop).shape[0], 4, 3), 255, np.uint8), big(mk)], 1),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            html.append(f"<div class='it'><img src='crops/{s}_{k}.jpg'><div>{s} piece {k}: {int(m.sum())} px at row {cr}, col {cc}</div></div>")
    (page / "index.html").write_text("\n".join(html))
    (page / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    print("page:", page / "index.html", "| record the owner's verdict in", page / "verdict.json", '({"no_release_on_metal": true|false, "note": ...})')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("compute").add_argument("--workers", type=int, default=6)
    sub.add_parser("score")
    sub.add_parser("metal")
    a = ap.parse_args()
    {"compute": cmd_compute, "score": cmd_score, "metal": cmd_metal}[a.cmd](a)


if __name__ == "__main__":
    main()
