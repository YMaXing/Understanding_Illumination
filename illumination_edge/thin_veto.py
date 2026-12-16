#!/usr/bin/env python3
"""What creates material on thin shadows under tolerance 4 + texture cap, and a targeted veto (METRICS.md, same title).
log_chromaticity env:

    illumination_edge/run.sh thin_veto.py trace                     # Part 1 (labelled; information)
    illumination_edge/run.sh thin_veto.py masks [--stage A] [--workers 16]   # Part 2 label-free masks (+ single-stage variant)
    illumination_edge/run.sh thin_veto.py eval [--workers 16] | tables

Decision scope: val without taiwei_cui_084 (c49faf1); val with 084 beside.
"""

import argparse
import hashlib
import json
import multiprocessing
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import common as C
import cone_sweep as CS
import m_confusion as MC
import material_trace as MT
import pairs_score as PS
import shadow_guards as SG
import sobel_base_run as SBR

EP, SB = SG.EP, SG.SB
OUT = C.OUT / "thin_veto"
CFG_DIR = C.ROOT / "detector_configs" / "thin_veto"
MV = C.OUT / "material_variants" / "masks"
ORACLE = C.OUT / "isd_oracle"
OUTSIDE = {"baskar_akilan_013": ["t=1794681574492"], "visaria_keval_069": ["t=1794797672852", "t=1794797675015", "t=1794797684631"],
           "amir_adnan_071": ["t=1795414174161"]}
WS, TAUS, SCOPES_V = (8, 12), (None, 0.3, 0.5), ("capadded", "all")
SCOPES = SG.SCOPES
SEAMS = ["t=1794171590032", "t=1794171588342", "t=1794166135247"]
STAGES = {"A": "fine candidate", "B": "coarse support", "C": "H29 shortcut", "D": "piece length", "E": "H35-SB release", "X": "other"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cfg_ids(stage=None):
    ids = [f"veto_w{w}_t{t if t is not None else 'none'}_{s}" for w in WS for t in TAUS for s in SCOPES_V]
    if stage:
        ids += [f"veto_w{w}_stage{stage}" for w in WS]
    return ids


def parse(cid):
    p = cid.split("_")
    w = int(p[1][1:])
    if p[2].startswith("stage"):
        return dict(w=w, tau=None, scope="stage", stage=p[2][5:])
    return dict(w=w, tau=None if p[2] == "tnone" else float(p[2][1:]), scope=p[3])


# ---------------------------------------------------------------- per-pixel stage attribution
def passes(P):
    S = P["fine"]["strength"]
    fc = (S * P["nms"]) > P["lo"]
    return dict(fcand=fc, support=P["support"], skip=P["skip"], pre=P["pre"], mat29=P["mat29"], m1=P["m1"])


def attribute(Af, Ac, rr, cc):
    """Stage code per pixel (rr, cc) of the capped m1 that is absent from the frozen m1."""
    g = lambda A, k: A[k][rr, cc]
    code = np.full(len(rr), "X", "<U1")
    done = np.zeros(len(rr), bool)
    for k, cond in (("A", g(Ac, "fcand") & ~g(Af, "fcand")),
                    ("B", g(Ac, "pre") & ~g(Af, "pre") & g(Ac, "support") & ~g(Af, "support")),
                    ("C", g(Ac, "pre") & ~g(Af, "pre")),
                    ("D", g(Ac, "mat29") & ~g(Af, "mat29")),
                    ("E", g(Ac, "m1") & ~g(Af, "m1"))):
        sel = cond & ~done
        code[sel] = k
        done |= sel
    return code


def run_pair(img, isd, raw, gw):
    Pf = MT.pipeline(img, isd, raw, gw, MT.A_NOW)
    f0, c0 = Pf["fine"], Pf["coarse"]
    caps = (float(np.median(f0["N"][f0["valid"]])), float(np.median(c0["N"][c0["valid"]])))
    Pc = MT.pipeline(img, isd, raw, gw, MT.A_NOW, caps=caps)
    return Pf, Pc, caps


# ---------------------------------------------------------------- Part 1
def trace_one(job):
    cv2.setNumThreads(1)
    stem, ids, variant = job
    img, isd_map, raw, gw = CS.inputs(stem)
    if variant == "oracle_global":
        isd = cv2.imread(str(ORACLE / "isd" / "global" / f"{stem}_isd.tiff"), cv2.IMREAD_UNCHANGED)
        Z = np.load(ORACLE / "masks" / "d_global_s3" / f"{stem}.npz")
    else:
        isd = isd_map
        Z = np.load(MV / "tol4_cap" / f"{stem}.npz")
    Pf, Pc, caps = run_pair(img, isd, raw, gw)
    gate = bool(np.array_equal(Pc["m1"], Z["m1"].astype(bool)))
    Fc, m1c = Z["illum"].astype(bool), Z["m1"].astype(bool)
    ref = np.load(CS.S6 / "runner" / "h29_h35sb" / f"{stem}.npz")
    F0, m1f_run = ref["illum"].astype(bool), ref["material"].astype(bool)
    Fnow = np.load(MV / "tol4_now" / f"{stem}.npz")["illum"].astype(bool)
    Af, Ac = passes(Pf), passes(Pc)
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    ann = {p["id"]: p for p in json.loads(txt)["pairs"]}
    if ids is None:
        ids = [i for i, p in ann.items() if p["type"] == "i" and SBR.group_of((p["A"]["x"] + p["B"]["x"]) / 2, (p["A"]["y"] + p["B"]["y"]) / 2)
               in ("upper rail line", "wall cast shadow")]
    rows = []
    for i in ids:
        p = ann[i]
        q = MT.qd(p)
        grp = SBR.group_of((p["A"]["x"] + p["B"]["x"]) / 2, (p["A"]["y"] + p["B"]["y"]) / 2) if stem == "taiwei_cui_084" else "outside 084"
        r = dict(image=stem, id=i, group=grp, variant=variant, F0=bool(PS.near_segment(q, F0)), Fc=bool(PS.near_segment(q, Fc)),
                 Fnow=bool(PS.near_segment(q, Fnow)))
        r["erased"] = r["F0"] and not r["Fc"]
        r["cap_alone_flips"] = r["erased"] and r["Fnow"]
        if r["erased"]:
            hits = MC.seg_hits(q, F0 & ~Fc)
            mid = np.array([(q["a_row"] + q["b_row"]) / 2, (q["a_col"] + q["b_col"]) / 2])
            s = hits[int(np.argmin(np.hypot(hits[:, 0] - mid[0], hits[:, 1] - mid[1])))]
            qq = SG.nearest(m1c, np.array([s[0]]), np.array([s[1]]))[0]
            d = float(np.hypot(*(qq - s)))
            y, x = int(qq[0]), int(qq[1])
            in_f = bool(Pf["m1"][y, x])
            st = "present at frozen" if in_f else STAGES[attribute(Af, Ac, np.array([y]), np.array([x]))[0]]
            fv = lambda P, k: float(P["fine"][k][y, x])
            r.update(s=s.tolist(), q=[y, x], d=d, location="on edge (<=1)" if d <= 1 else ("near (1-2)" if d <= 2 else "ring (2-4)"),
                     q_in_frozen_m1=in_f, q_in_runner_m1=bool(m1f_run[y, x]) if variant == "map" else None, stage=st,
                     cap_path=("support" if Ac["support"][y, x] else ("shortcut" if Ac["skip"][y, x] else "none")),
                     dmu=fv(Pc, "dmu"), dpar=fv(Pc, "dpar"), angle_deg=float(np.degrees(np.arctan2(fv(Pc, "dmu"), abs(fv(Pc, "dpar"))))),
                     gap=fv(Pc, "gap"), N_frozen=fv(Pf, "N"), N_cap=fv(Pc, "N"), Dmu_frozen=fv(Pf, "Dmu"), Dmu_cap=fv(Pc, "Dmu"),
                     Dtex=fv(Pc, "Dtex"), S_frozen=fv(Pf, "strength"), S_cap=fv(Pc, "strength"), lo=float(Pc["lo"]),
                     **{f"{k}_{n}": bool(A[k][y, x]) for n, A in (("f", Af), ("c", Ac)) for k in ("fcand", "support", "skip", "pre", "mat29", "m1")})
        rows.append(r)
    return dict(stem=stem, variant=variant, gate_cap_m1=gate, caps=caps, rows=rows)


def trace(workers):
    jobs = [("taiwei_cui_084", None, "map"), ("taiwei_cui_084", None, "oracle_global")] + [(s, ids, "map") for s, ids in OUTSIDE.items()]
    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(trace_one, jobs))
    if not all(r["gate_cap_m1"] for r in res):
        raise SystemExit(f"gate: capped replica m1 != registered masks on {[r['stem'] for r in res if not r['gate_cap_m1']]}")
    rows = [x for r in res for x in r["rows"]]
    summ = {}
    for v in ("map", "oracle_global"):
        E = [x for x in rows if x["variant"] == v and x["erased"]]
        summ[v] = dict(n_traced=sum(x["variant"] == v for x in rows), n_erased=len(E),
                       by_stage={s: sum(x["stage"] == s for x in E) for s in sorted({x["stage"] for x in E})},
                       by_location={s: sum(x["location"] == s for x in E) for s in sorted({x["location"] for x in E})},
                       cap_alone_flips=sum(x["cap_alone_flips"] for x in E))
    E = [x for x in rows if x["variant"] == "map" and x["erased"] and not x["q_in_frozen_m1"]]
    top = max(summ["map"]["by_stage"].items(), key=lambda kv: kv[1] if kv[0] != "present at frozen" else -1) if E else (None, 0)
    share = top[1] / len(E) if E else 0.0
    single = next((k for k, v in STAGES.items() if v == top[0]), None) if share >= 0.8 else None
    out = dict(rows=rows, summary=summ, cap_added_erased=len(E), top_stage=top[0], top_share=share, single_stage=single,
               caps={f"{r['stem']}|{r['variant']}": r["caps"] for r in res})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "trace.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(summ, indent=1), f"\ncap-added erased {len(E)}; top stage {top[0]} share {share:.2f}; single-stage variant: {single}")


# ---------------------------------------------------------------- Part 2 masks
def masks_one(job):
    cv2.setNumThreads(1)
    stem, stage = job
    model = SG.colour_model()
    D = SG.image_data(stem)
    Z = np.load(MV / "tol4_cap" / f"{stem}.npz")
    m1c, ilc = Z["m1"].astype(bool), Z["illum"].astype(bool)
    m1f = np.load(CS.S6 / "runner" / "h29_h35sb" / f"{stem}.npz")["material"].astype(bool)
    raw = D["raw"]
    checks = dict(base=bool(np.array_equal(raw & ~(C.dist_to(m1c) <= 4.0), ilc)))
    rr, cc = np.nonzero(m1c)
    n = D["isdu"][rr, cc]
    if len(rr):
        De = EP.descriptors(EP.project(EP.sample_profiles(D["logI"], rr, cc, D["e7"][rr, cc]), n))
        pol, beta, W = De["pol"], De["beta"], np.where(np.isfinite(De["W"]), De["W"], np.inf)
        v = D["v7"][rr, cc].astype(np.float64)
        vn = (v * n).sum(1)
        dp = np.linalg.norm(v - vn[:, None] * n, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            X = np.stack([np.log(np.arctan2(dp, np.abs(vn))), np.log(dp)], 1)
            z = ((X - np.array(model["mean"])) / np.array(model["sd"])) @ np.array(model["coef_std"]) + model["intercept_std"]
            P = np.where(np.isfinite(z), 1.0 / (1.0 + np.exp(-z)), 0.0)
    else:
        pol = beta = W = P = np.zeros(0)
    added = ~m1f[rr, cc]
    code = None
    if stage:
        img, isd, raw_, gw = CS.inputs(stem)
        Pf, Pc, _ = run_pair(img, isd, raw_, gw)
        checks["stage_cap_m1"] = bool(np.array_equal(Pc["m1"], m1c))
        checks["stage_frozen_m1"] = bool(np.array_equal(Pf["m1"], m1f))
        code = np.full(len(rr), "-", "<U1")
        code[added] = attribute(passes(Pf), passes(Pc), rr[added], cc[added])
    stats = {}
    for cid in cfg_ids(stage):
        c = parse(cid)
        veto = (pol == -1) & (beta >= 0.5) & (W <= c["w"])
        if c["tau"] is not None:
            veto &= P >= c["tau"]
        if c["scope"] == "capadded":
            veto &= added
        elif c["scope"] == "stage":
            veto &= added & (code == c["stage"])
        m1v = m1c.copy()
        m1v[rr[veto], cc[veto]] = False
        il = raw & ~(C.dist_to(m1v) <= 4.0)
        p = OUT / "masks" / cid
        p.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p / f"{stem}.npz", m1=m1v, illum=il)
        stats[cid] = int(veto.sum())
    stats["n_material"] = int(len(rr))
    stats["n_capadded"] = int(added.sum())
    if code is not None:
        stats["capadded_by_stage"] = {k: int((code == k).sum()) for k in STAGES}
    return stem, checks, stats


def masks(workers, stage):
    stems = [s for _, s in SBR.jobs()]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(masks_one, [(s, stage) for s in stems]))
    bad = [(s, k) for s, c, _ in res for k, v in c.items() if not v]
    if bad:
        raise SystemExit(f"GATE FAILED: {bad[:20]}")
    lines = [f"{sha(OUT / 'masks' / cid / f'{s}.npz')}  ./{cid}/{s}.npz" for cid in cfg_ids(stage) for s in sorted(stems)]
    man = OUT / "masks_sha256.txt"
    man.write_text("\n".join(lines) + "\n")
    msha = sha(man)
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    for cid in cfg_ids(stage):
        c = parse(cid)
        params = dict(alpha=0.06, tex="cap", subtract=dict(kind="isotropic", tol=4),
                      material_veto=dict(test="dark thin band at the material pixel (pol -1, beta >= 0.5, W <= w)", w=c["w"], tau=c["tau"],
                                         scope=c["scope"], stage=c.get("stage")))
        cfg = dict(id=f"thin_veto_{cid}", params=params, base="material_variants tol4_cap (manifest fbc2561d...)",
                   reference=dict(kind="registered veto masks", masks_dir=PP.portable(OUT / "masks" / cid), manifest=PP.portable(man), manifest_sha256=msha))
        (CFG_DIR / f"{cid}.json").write_text(json.dumps(cfg, indent=1) + "\n")
    (OUT / "mask_stats.json").write_text(json.dumps({s: st for s, _, st in res}, indent=1))
    print(f"gates ok on {len(res)}; manifest {msha}; {len(cfg_ids(stage))} configurations")


# ---------------------------------------------------------------- Part 2 readouts
def eval_one(job):
    cv2.setNumThreads(1)
    stem, thin, dark, ids = job
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    F = {"frozen": np.load(CS.S6 / "runner" / "h29_h35sb" / f"{stem}.npz")["illum"].astype(bool),
         "tol4_cap": np.load(MV / "tol4_cap" / f"{stem}.npz")["illum"].astype(bool),
         "tol4_cap_g3w8": np.load(SG.OUT / "masks" / "tol4_cap_g3w8" / f"{stem}.npz")["illum"].astype(bool)}
    for cid in ids:
        F[cid] = np.load(OUT / "masks" / cid / f"{stem}.npz")["illum"].astype(bool)
    rows = []
    for p in json.loads(txt)["pairs"]:
        if p["type"] not in ("i", "m", "b"):
            continue
        q = MT.qd(p)
        rows.append(dict(image=stem, id=p["id"], type=p["type"], mx=(p["A"]["x"] + p["B"]["x"]) / 2, my=(p["A"]["y"] + p["B"]["y"]) / 2,
                         thin=bool(thin.get(p["id"], False)), dark=bool(dark.get(p["id"], False)),
                         F={k: bool(PS.near_segment(q, f)) for k, f in F.items()}))
    return stem, rows


def evaluate(workers):
    tr = json.loads((OUT / "trace.json").read_text())
    stage = tr["single_stage"]
    ids = cfg_ids(stage)
    thin, dark = {}, {}
    for line in open(SG.V2):
        r = json.loads(line)
        if r["type"] == "i":
            thin.setdefault(r["image"], {})[r["id"]] = bool(r["beta"] >= 0.5 and r["W"] <= 10.0)
        if r["type"] == "m":
            dark.setdefault(r["image"], {})[r["id"]] = bool(r["pol"] == -1 and r["beta"] >= 0.5 and r["W"] <= 10.0)
    J = SBR.jobs()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = dict(ex.map(eval_one, [(s, thin.get(s, {}), dark.get(s, {}), ids) for _, s in J]))
    split = SBR.split_map()
    s42 = [s for n, s in J if n != "draw54"]
    s38 = [s for n, s in J if n == "draw54"]
    allst = s42 + s38
    val = [s for s in allst if split[s] == "val"]
    scopes = {"train": [s for s in allst if split[s] == "train"], "val_without_084": [s for s in val if s != "taiwei_cui_084"], "val": val,
              "the42": s42, "the38": s38}
    res = dict(single_stage=stage, configs={}, scopes=scopes)
    for cid in ["tol4_cap", "tol4_cap_g3w8"] + ids:
        e = dict(scopes={})
        for sc, st in scopes.items():
            x = SG.block(recs, st, cid)
            x["giveback"] = SG.block(recs, st, cid, "tol4_cap")["d_false_relax"]
            x["thin"] = SG.thin_block(recs, st, cid)
            G = [r for s in st for r in recs[s] if r["type"] == "m" and r["F"][cid] and not r["F"]["tol4_cap"]]
            x["given_back_m"] = dict(n=len(G), dark_thin=sum(r["dark"] for r in G))
            e["scopes"][sc] = x
        e["given_back_m_ids_train_val"] = [dict(image=r["image"], id=r["id"], dark=r["dark"]) for s in allst for r in recs[s]
                                           if r["type"] == "m" and r["F"][cid] and not r["F"]["tol4_cap"]]
        res["configs"][cid] = e
    trn = {k: v["scopes"]["train"] for k, v in res["configs"].items()}
    res["frontier"] = sorted([k for k, e in trn.items() if not any(
        e2["d_recall"]["v"] >= e["d_recall"]["v"] and e2["d_false_relax"]["v"] <= e["d_false_relax"]["v"]
        and (e2["d_recall"]["v"] > e["d_recall"]["v"] or e2["d_false_relax"]["v"] < e["d_false_relax"]["v"]) for k2, e2 in trn.items() if k2 != k)],
        key=lambda k: -trn[k]["net"]["v"])
    hold = lambda k, sc: bool(res["configs"][k]["scopes"][sc]["net"]["v"] > 0 and res["configs"][k]["scopes"][sc]["net"]["ci"][0] > 0)
    order = sorted(ids, key=lambda k: -trn[k]["net"]["v"])
    res["top3"] = [dict(id=k, train_net=trn[k]["net"], decision_net=res["configs"][k]["scopes"]["val_without_084"]["net"],
                        val_net=res["configs"][k]["scopes"]["val"]["net"], holds_decision=hold(k, "val_without_084"), holds_val_with_084=hold(k, "val"))
                   for k in order[:3]]
    show = ["frozen", "tol4_cap", "tol4_cap_g3w8"] + [t["id"] for t in res["top3"]]
    g = {}
    for grp in ("upper rail line", "wall cast shadow"):
        for ty in ("i", "m"):
            R = [r for r in recs["taiwei_cui_084"] if r["type"] == ty and SBR.group_of(r["mx"], r["my"]) == grp]
            g[f"{grp} / {ty}"] = dict(n=len(R), **{k: float(np.mean([r["F"][k] for r in R])) for k in show})
    pairs = []
    for s, li in list(SG.SPOT.items()) + list(OUTSIDE.items()):
        for i in li:
            r = next(r for r in recs[s] if r["id"] == i)
            pairs.append(dict(image=s, id=i, type=r["type"], **{k: r["F"][k] for k in show}))
    res["seams"] = {cid: {i: next(r for r in recs["taiwei_cui_075"] if r["id"] == i)["F"][cid] for i in SEAMS}
                    for cid in ["frozen", "tol4_cap", "tol4_cap_g3w8"] + ids}
    res["spot"] = dict(shown=show, g084=g, pairs=pairs)
    with open(OUT / "pairs.jsonl", "w") as f:
        for s in allst:
            for r in recs[s]:
                f.write(json.dumps(r) + "\n")
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("top3:", [(t["id"], t["holds_decision"], t["holds_val_with_084"]) for t in res["top3"]])


def tables():
    pp = SG.pp
    T = json.loads((OUT / "trace.json").read_text())
    R = json.loads((OUT / "results.json").read_text())
    L = ["# Part 1: trace (tol4_cap; causing material pixel q)", ""]
    for v, s in T["summary"].items():
        L.append(f"- {v}: traced {s['n_traced']}, erased {s['n_erased']}; by stage {s['by_stage']}; by location {s['by_location']}; "
                 f"cap alone flips {s['cap_alone_flips']}")
    L += [f"- cap-added erased (map ISD): {T['cap_added_erased']}; top stage {T['top_stage']} ({100 * T['top_share']:.0f} %); single-stage variant: "
          f"{T['single_stage'] or 'none (no stage reaches 80 %)'}", "",
          "| image | id | group | ISD | erased | cap alone flips | q location (d px) | q in frozen m1 | stage | cap path | d_mu | d_par | angle° | N frozen → cap | Dmu frozen → cap | Dtex | S frozen → cap (lo 2) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in T["rows"]:
        if not r["erased"]:
            continue
        L.append(f"| {r['image'][-7:]} | {r['id']} | {r['group']} | {r['variant']} | yes | {'yes' if r['cap_alone_flips'] else 'no'} | {r['location']} ({r['d']:.2f}) | "
                 f"{'yes' if r['q_in_frozen_m1'] else 'no'} | {r['stage']} | {r['cap_path']} | {r['dmu']:.3f} | {r['dpar']:+.3f} | {r['angle_deg']:.1f} | "
                 f"{r['N_frozen']:.3f} → {r['N_cap']:.3f} | {r['Dmu_frozen']:.2f} → {r['Dmu_cap']:.2f} | {r['Dtex']:.2f} | {r['S_frozen']:.2f} → {r['S_cap']:.2f} |")
    ne = [r for r in T["rows"] if not r["erased"]]
    L += ["", f"Not erased: {len(ne)} traced pairs (" + ", ".join(f"{r['variant']} {r['image'][-3:]} {r['id']} F0 {int(r['F0'])} Fc {int(r['Fc'])}" for r in ne[:12]) +
          (" …" if len(ne) > 12 else "") + ")", "", "# Part 2: veto configurations (pp against frozen; decision scope val without 084)", "",
          "| configuration | train net | **val − 084 net** | val net | the42 | the38 | train Δ recall / Δ false-relax | m give-back vs tol4_cap (train; val − 084) | given-back m pairs (train / val − 084; dark thin) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for cid, e in R["configs"].items():
        S = e["scopes"]
        gbm = lambda sc: f"{S[sc]['given_back_m']['n']} ({S[sc]['given_back_m']['dark_thin']})"
        L.append(f"| {cid} | {pp(S['train']['net'])} | **{pp(S['val_without_084']['net'])}** | {pp(S['val']['net'])} | {pp(S['the42']['net'])} | {pp(S['the38']['net'])} | "
                 f"{pp(S['train']['d_recall'])} / {pp(S['train']['d_false_relax'])} | {pp(S['train']['giveback'])}; {pp(S['val_without_084']['giveback'])} | "
                 f"{gbm('train')} / {gbm('val_without_084')} |")
    L += ["", "## Thin-shadow i pairs erased (share of frozen-relaxed; β ≥ 0.5, W ≤ 10)", "", "| configuration | " + " | ".join(SCOPES) + " |", "|---|" + "---|" * len(SCOPES)]
    for cid, e in R["configs"].items():
        L.append(f"| {cid} | " + " | ".join(f"{100 * e['scopes'][sc]['thin']['share']:.1f} [{100 * e['scopes'][sc]['thin']['ci'][0]:.1f}, "
                                            f"{100 * e['scopes'][sc]['thin']['ci'][1]:.1f}] ({e['scopes'][sc]['thin']['erased']})" for sc in SCOPES) + " |")
    L += ["", "## 075 seams (1 = relaxed)", "", "| configuration | " + " | ".join(SEAMS) + " |", "|---|---|---|---|"]
    L += [f"| {k} | " + " | ".join(str(int(v[i])) for i in SEAMS) + " |" for k, v in R["seams"].items()]
    L += ["", "## Train frontier, val without 084 beside", "", "| configuration | train net | val − 084 net | val net |", "|---|---|---|---|"]
    L += [f"| {k} | {pp(R['configs'][k]['scopes']['train']['net'])} | {pp(R['configs'][k]['scopes']['val_without_084']['net'])} | {pp(R['configs'][k]['scopes']['val']['net'])} |"
          for k in R["frontier"]]
    L += ["", "## Top three by train net (veto configurations)", "", "| rank | configuration | train | val − 084 | holds | val | holds with 084 |", "|---|---|---|---|---|---|---|"]
    L += [f"| {i} | {t['id']} | {pp(t['train_net'])} | {pp(t['decision_net'])} | {t['holds_decision']} | {pp(t['val_net'])} | {t['holds_val_with_084']} |"
          for i, t in enumerate(R["top3"], 1)]
    sp = R["spot"]
    L += ["", "## Spot checks: 084 groups (share relaxed)", "", "| group | n | " + " | ".join(sp["shown"]) + " |", "|---|---|" + "---|" * len(sp["shown"])]
    L += [f"| {gname} | {e['n']} | " + " | ".join(f"{e[k]:.2f}" for k in sp["shown"]) + " |" for gname, e in sp["g084"].items()]
    L += ["", "## Spot checks: pairs (1 = relaxed)", "", "| image | id | type | " + " | ".join(sp["shown"]) + " |", "|---|---|---|" + "---|" * len(sp["shown"])]
    L += [f"| {r['image']} | {r['id']} | {r['type']} | " + " | ".join(str(int(r[k])) for k in sp["shown"]) + " |" for r in sp["pairs"]]
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print(f"wrote {OUT / 'tables.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("trace", "masks", "eval", "tables"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--stage", default=None)
    a = ap.parse_args()
    if a.cmd == "trace":
        trace(a.workers)
    elif a.cmd == "masks":
        masks(a.workers, a.stage)
    elif a.cmd == "eval":
        evaluate(a.workers)
    else:
        tables()


if __name__ == "__main__":
    main()
