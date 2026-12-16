#!/usr/bin/env python3
"""Material detector: confirmation and rescue run, Stage 1 (METRICS.md "Material detector: confirmation and rescue run,
plus the depth-edge region policy"). log_chromaticity env:

    illumination_edge/run.sh material_variants.py masks [--workers 16]    # label-free: every configuration's masks,
                                                                          # manifest, registered configuration files
    illumination_edge/run.sh material_variants.py eval [--workers 16]     # labelled: pair readouts, 1b diagnosis
    illumination_edge/run.sh material_variants.py tables

Masks are built with material_trace's gated replica; H35-SB and the subtraction are the frozen functions.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import hashlib
import json
import multiprocessing
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C
import cone_sweep as CS
import cone_sweep_eval as CE
import m_confusion as MC
import material_trace as MT
import pairs_score as PS
import signed_lightness_run as SLR
import sobel_base_run as SBR

OUT = C.OUT / "material_variants"
CFG_DIR = C.ROOT / "detector_configs" / "variants"
SAM = PP.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs" / "phase8i" / "sam" / "masks"
TOLS, TEX = (2, 3, 4), ("now", "cap")
DIRS = [(d, w) for d in (3, 4, 6) for w in (15, 30)]
FTAUS = (3, 4, 5, 6)
CORR = [(tw, src) for tw in (1.0, 1.5) for src in ("sam", "depth", "either")]
SCOPES5 = ("train", "val", "val_without_084", "the42", "the38")


def config_ids():
    ids = {}
    for tex in TEX:
        for t in TOLS:
            ids[f"tol{t}_{tex}"] = dict(group="1a", tex=tex, subtract=dict(kind="isotropic", tol=t))
        for d, w in DIRS:
            ids[f"dir_d{d}_w{w}_{tex}"] = dict(group="1b", tex=tex, subtract=dict(kind="directional", d=d, omega=w))
    for f in FTAUS:
        ids[f"finetau{f}"] = dict(group="1c", tex="now", skip_tau=f, subtract=dict(kind="isotropic", tol=2))
    for tw, src in CORR:
        ids[f"corr_w{tw}_{src}"] = dict(group="1c", tex="now", corr=dict(tau_w=tw, source=src), subtract=dict(kind="isotropic", tol=2))
    return ids


def mask_key(p):
    """Configurations that share material masks (subtraction rules never change them)."""
    if "skip_tau" in p:
        return f"finetau{p['skip_tau']}"
    if "corr" in p:
        return f"corr_w{p['corr']['tau_w']}_{p['corr']['source']}"
    return f"tex_{p['tex']}"


# ---------------------------------------------------------------- building blocks
def comps(pre, min_len=10):
    lab, n = ndi.label(pre, structure=np.ones((3, 3)))
    ln = np.bincount(lab.ravel(), minlength=n + 1)
    ln[0] = 0
    return pre & (ln >= min_len)[lab]


def sam_boundary(stem, shape):
    lab = np.load(SAM / f"{stem}.npz")["label"]
    if lab.shape != tuple(shape):
        raise ValueError(f"{stem}: SAM {lab.shape} vs {shape}")
    b = np.zeros(shape, bool)
    d = lab[:, 1:] != lab[:, :-1]
    b[:, 1:] |= d
    b[:, :-1] |= d
    d = lab[1:, :] != lab[:-1, :]
    b[1:, :] |= d
    b[:-1, :] |= d
    return b


def depth_boundary(geom_p, shape):
    H, W = shape
    w = np.load(geom_p)["depth_w_net"].astype(np.float32)
    return cv2.resize(w, (W, H), interpolation=cv2.INTER_LINEAR) < 0.5


def directional(raw, m1, theta, eang, d, omega_deg):
    rr, cc = np.nonzero(raw)
    a = eang[rr, cc].astype(np.float64)
    H, W = raw.shape
    rem = np.zeros(len(rr), bool)
    tol = np.deg2rad(omega_deg)
    for t in np.arange(-d, d + 1e-9, 0.5):
        qr = np.rint(rr + t * np.sin(a)).astype(int)
        qc = np.rint(cc + t * np.cos(a)).astype(int)
        ok = (qr >= 0) & (qr < H) & (qc >= 0) & (qc < W)
        qr, qc = np.clip(qr, 0, H - 1), np.clip(qc, 0, W - 1)
        dif = np.abs(np.mod(a - theta[qr, qc] + np.pi / 2, np.pi) - np.pi / 2)
        rem |= ok & m1[qr, qc] & (dif <= tol + 1e-12)
    il = raw.copy()
    il[rr[rem], cc[rem]] = False
    return il


def material_sets(img, isd, raw, gw, stem, geom_p):
    """{mask_key: (mat29, m1, theta)} plus the frozen pipeline (for the gate)."""
    P0 = MT.pipeline(img, isd, raw, gw, MT.A_NOW)
    f0, c0 = P0["fine"], P0["coarse"]
    caps = (float(np.median(f0["N"][f0["valid"]])), float(np.median(c0["N"][c0["valid"]])))
    Pc = MT.pipeline(img, isd, raw, gw, MT.A_NOW, caps=caps)
    out = {"tex_now": (P0["mat29"], P0["m1"], f0["theta"]), "tex_cap": (Pc["mat29"], Pc["m1"], Pc["fine"]["theta"])}
    S = f0["strength"]
    fcand = P0["nms"] & (S > P0["lo"])
    f16 = S.astype(np.float16).astype(np.float32)
    for f in FTAUS:
        m29 = comps(fcand & (P0["support"] | (f16 >= f)))
        m1, _ = CS.release_and_subtract(img, isd, raw, gw, m29)
        out[f"finetau{f}"] = (m29, m1, f0["theta"])
    B = dict(sam=sam_boundary(stem, S.shape), depth=depth_boundary(geom_p, S.shape))
    B["either"] = B["sam"] | B["depth"]
    near = {k: C.dist_to(v) <= 2.0 for k, v in B.items()}
    for tw, src in CORR:
        m29 = comps(P0["pre"] | (P0["nms"] & (S >= tw) & near[src]))
        m1, _ = CS.release_and_subtract(img, isd, raw, gw, m29)
        out[f"corr_w{tw}_{src}"] = (m29, m1, f0["theta"])
    return out, P0, caps


def masks_one(stem):
    cv2.setNumThreads(1)
    img, isd, raw, gw = CS.inputs(stem)
    geom_p = CS.S6 / "inputs" / "geom" / f"{stem}.npz"
    ref = np.load(CS.S6 / "runner" / "h29_h35sb" / f"{stem}.npz")
    sets, P0, caps = material_sets(img, isd, raw, gw, stem, geom_p)
    gate = bool(np.array_equal(P0["m1"], ref["material"].astype(bool)) and np.array_equal(P0["illum"], ref["illum"].astype(bool)))
    eang = SBR.SB.read_cache(SBR.CACHE, stem, 7)[0]["e_angle"]
    for cid, p in config_ids().items():
        m29, m1, theta = sets[mask_key(p)]
        s = p["subtract"]
        il = raw & ~(C.dist_to(m1) <= s["tol"]) if s["kind"] == "isotropic" else directional(raw, m1, theta, eang, s["d"], s["omega"])
        d = OUT / "masks" / cid
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"{stem}.npz", m29=m29, m1=m1, illum=il)
    (OUT / "aux").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "aux" / f"{stem}.npz", theta=P0["fine"]["theta"].astype(np.float32))
    return stem, gate, caps


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def masks(workers):
    stems = [s for _, s in SBR.jobs()]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(masks_one, stems))
    bad = [s for s, g, _ in res if not g]
    if bad:
        raise SystemExit(f"GATE FAILED (frozen rebuild != runner) on {bad}")
    lines = []
    for cid in config_ids():
        for s in sorted(stems):
            lines.append(f"{sha(OUT / 'masks' / cid / f'{s}.npz')}  ./{cid}/{s}.npz")
    man = OUT / "masks_sha256.txt"
    man.write_text("\n".join(lines) + "\n")
    msha = sha(man)
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    for cid, p in config_ids().items():
        params = dict(alpha=0.06, **{k: v for k, v in p.items() if k != "group"})
        cfg = dict(id=f"variant_{cid}", group=p["group"], params=params,
                   reference=dict(kind="registered variant masks", masks_dir=PP.portable(OUT / "masks" / cid), manifest=PP.portable(man), manifest_sha256=msha))
        (CFG_DIR / f"{cid}.json").write_text(json.dumps(cfg, indent=1) + "\n")
    (OUT / "caps.json").write_text(json.dumps({s: c for s, _, c in res}, indent=1))
    print(f"gate ok on {len(res)}; manifest {msha}; {len(config_ids())} configurations registered")


# ---------------------------------------------------------------- labelled
def eval_one(job):
    cv2.setNumThreads(1)
    stem, stage7, strict = job
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    ann = json.loads(txt)
    ref = np.load(CS.S6 / "runner" / "h29_h35sb" / f"{stem}.npz")
    F0, M0 = ref["illum"].astype(bool), ref["material"].astype(bool)
    M = {}
    for cid in config_ids():
        z = np.load(OUT / "masks" / cid / f"{stem}.npz")
        M[cid] = (z["m1"].astype(bool), z["illum"].astype(bool))
    theta = np.load(OUT / "aux" / f"{stem}.npz")["theta"]
    eang = SBR.SB.read_cache(SBR.CACHE, stem, 7)[0]["e_angle"]
    img = SBR.SB.load_rgb(SBR.img_path(stem))
    lmean = SBR.SB.log_image(img).mean(-1).astype(np.float32)
    H, W = F0.shape
    _, (ir, ic) = ndi.distance_transform_edt(~M0, return_indices=True) if M0.any() else (None, (None, None))
    rows, diag = [], []
    for p in ann["pairs"]:
        if p["type"] not in ("i", "m", "b"):
            continue
        q = MT.qd(p)
        r = dict(image=stem, id=p["id"], type=p["type"], mx=(p["A"]["x"] + p["B"]["x"]) / 2, my=(p["A"]["y"] + p["B"]["y"]) / 2,
                 strict=strict.get(p["id"]), M0=bool(PS.near_segment(q, M0)), F0=bool(PS.near_segment(q, F0)),
                 M={k: bool(PS.near_segment(q, m)) for k, (m, _) in M.items()}, F={k: bool(PS.near_segment(q, f)) for k, (_, f) in M.items()})
        rows.append(r)
        if p["type"] == "m" and r["F0"] and stage7.get(p["id"]) == 7 and ir is not None:
            band = MC.seg_hits(q, F0)
            if not len(band):
                continue
            A = np.array([q["a_row"], q["a_col"]], float)
            B = np.array([q["b_row"], q["b_col"]], float)
            dv = B - A
            t = np.clip(((band - A) @ dv) / (dv @ dv), 0, 1)
            dist = np.linalg.norm(band - (A + t[:, None] * dv), axis=1)
            mid = np.linalg.norm(band - (A + 0.5 * dv), axis=1)
            j = int(np.lexsort((mid, dist))[0])
            py, px = int(band[j, 0]), int(band[j, 1])
            qy, qx = int(ir[py, px]), int(ic[py, px])
            a = float(eang[py, px])
            n = np.array([np.sin(a), np.cos(a)])
            smp = cv2.remap(lmean, np.array([[px + 2 * n[1], px - 2 * n[1]]], np.float32), np.array([[py + 2 * n[0], py - 2 * n[0]]], np.float32),
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)[0]
            if smp[1] > smp[0]:
                n = -n
            off = float((np.array([qy - py, qx - px], float)) @ n)
            ang = float(np.degrees(np.abs(np.mod(a - theta[qy, qx] + np.pi / 2, np.pi) - np.pi / 2)))
            diag.append(dict(image=stem, id=p["id"], offset=off, dist=float(np.hypot(qy - py, qx - px)), angle=ang))
    return dict(stem=stem, rows=rows, diag=diag)


def net_ci(A, idx):
    m, i = CE.COL["m"], CE.COL["i"]
    v = (A[:, i + 6].sum() - A[:, i + 5].sum()) / A[:, i + 4].sum() - (A[:, m + 6].sum() - A[:, m + 5].sum()) / A[:, m + 4].sum()
    b = ((A[:, i + 6] - A[:, i + 5])[idx].sum(1) / A[:, i + 4][idx].sum(1)
         - (A[:, m + 6] - A[:, m + 5])[idx].sum(1) / A[:, m + 4][idx].sum(1))
    return dict(v=float(v), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])


def evaluate(workers):
    st7 = {}
    for line in open(C.OUT / "material_trace" / "pairs.jsonl"):
        r = json.loads(line)
        st7.setdefault(r["image"], {})[r["id"]] = r["stage_now"]
    strict = {}
    for line in open(C.OUT / "signed_lightness" / "pairs.jsonl"):
        r = json.loads(line)
        strict.setdefault(r["image"], {})[r["id"]] = r["strict"]
    J = SBR.jobs()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = {r["stem"]: r for r in ex.map(eval_one, [(s, st7.get(s, {}), strict.get(s, {})) for _, s in J])}
    split = SBR.split_map()
    s42 = [s for n, s in J if n != "draw54"]
    s38 = [s for n, s in J if n == "draw54"]
    allst = s42 + s38
    val = [s for s in allst if split[s] == "val"]
    scopes = {"the42": s42, "the38": s38, "train": [s for s in allst if split[s] == "train"], "val": val,
              "val_without_084": [s for s in val if s != "taiwei_cui_084"], "all80": allst}
    ids = config_ids()
    res = dict(configs={}, scopes=scopes)
    for cid, p in ids.items():
        e = dict(group=p["group"], mask_key=mask_key(p), scopes={})
        for sc, st in scopes.items():
            A = CE.counts(recs, st, cid)
            idx = np.random.default_rng(0).integers(0, len(st), (2000, len(st)))
            m = CE.metrics(A)
            m["net"] = net_ci(A, idx)
            R = [r for s in st for r in recs[s]["rows"] if r["type"] == "m" and r["F0"] and r["strict"]]
            m["strict_missed_recovered"] = dict(n=len(R), share=float(np.mean([not r["F"][cid] for r in R])) if R else None)
            e["scopes"][sc] = m
        pl = [r for r in recs["taiwei_cui_075"]["rows"] if r["id"] in ("t=1794166422173", "t=1794166444532")]
        e["painted"] = {r["id"]: dict(M=r["M"][cid], F=r["F"][cid]) for r in pl}
        res["configs"][cid] = e
    tr = {k: v["scopes"]["train"] for k, v in res["configs"].items()}
    res["frontier"] = sorted([k for k, e in tr.items() if not any(
        e2["d_recall"]["v"] >= e["d_recall"]["v"] and e2["d_false_relax"]["v"] <= e["d_false_relax"]["v"]
        and (e2["d_recall"]["v"] > e["d_recall"]["v"] or e2["d_false_relax"]["v"] < e["d_false_relax"]["v"]) for k2, e2 in tr.items() if k2 != k)],
        key=lambda k: -tr[k]["net"]["v"])
    order = sorted(ids, key=lambda k: -tr[k]["net"]["v"])
    res["top3"] = [dict(id=k, train_net=tr[k]["net"], val_net=res["configs"][k]["scopes"]["val"]["net"],
                        holds_on_val=bool(res["configs"][k]["scopes"]["val"]["net"]["v"] > 0 and res["configs"][k]["scopes"]["val"]["net"]["ci"][0] > 0))
                   for k in order[:3]]
    mask_changing = [k for k in order if mask_key(ids[k]) != "tex_now"]
    seen, top_mask = set(), []
    for k in mask_changing:
        mk = mask_key(ids[k])
        if mk not in seen and tr[k]["net"]["v"] > 0:
            seen.add(mk)
            top_mask.append(k)
    res["top_mask_changing"] = top_mask[:2]
    res["order_by_train_net"] = order
    # 1b diagnosis
    D = [d for s in allst for d in recs[s]["diag"]]
    res["diag"] = {}
    for sc, st in scopes.items():
        X = [d for d in D if d["image"] in set(st)]
        if not X:
            continue
        off = np.array([d["offset"] for d in X])
        ang = np.array([d["angle"] for d in X])
        h_off = np.histogram(np.clip(off, -10.5, 10.5), bins=np.arange(-10.5, 11.5, 1.0))[0].tolist()
        h_ang = np.histogram(ang, bins=np.arange(0, 100, 10))[0].tolist()
        med = float(np.median(off))
        same = float(max(np.mean(off > 0), np.mean(off < 0)))
        res["diag"][sc] = dict(n=len(X), median_offset=med, iqr=[float(np.percentile(off, 25)), float(np.percentile(off, 75))],
                               share_positive=float(np.mean(off > 0)), median_abs=float(np.median(np.abs(off))), median_dist=float(np.median([d["dist"] for d in X])),
                               hist_offset=h_off, hist_angle=h_ang, median_angle=float(np.median(ang)),
                               reading="localisation bias" if abs(med) >= 2 and same >= 0.7 else "spread (tolerance problem)")
    # spot checks for the top three
    spot = {}
    for t in res["top3"]:
        k = t["id"]
        rows = []
        for s, ids_ in SLR.SPOT_IDS.items():
            for i in ids_:
                r = next(r for r in recs[s]["rows"] if r["id"] == i)
                rows.append(dict(image=s, id=i, type=r["type"], M0=r["M0"], F0=r["F0"], M=r["M"][k], F=r["F"][k]))
        g = {}
        for grp in ("upper rail line", "wall cast shadow"):
            for ty in ("i", "m"):
                R = [r for r in recs["taiwei_cui_084"]["rows"] if r["type"] == ty and SBR.group_of(r["mx"], r["my"]) == grp]
                if R:
                    g[f"{grp} / {ty}"] = dict(n=len(R), M0=float(np.mean([r["M0"] for r in R])), F0=float(np.mean([r["F0"] for r in R])),
                                              M=float(np.mean([r["M"][k] for r in R])), F=float(np.mean([r["F"][k] for r in R])))
        spot[k] = dict(pairs=rows, g084=g)
    res["spot"] = spot
    with open(OUT / "pairs.jsonl", "w") as f:
        for s in allst:
            for r in recs[s]["rows"]:
                f.write(json.dumps(r) + "\n")
    with open(OUT / "diag.jsonl", "w") as f:
        for d in D:
            f.write(json.dumps(d) + "\n")
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("top3:", [t["id"] for t in res["top3"]], "| top mask-changing:", res["top_mask_changing"])


def pp(e, signed=True):
    return CE.pp(e, signed)


def strict_cell(sm):
    return "—" if sm["share"] is None else f"{100 * sm['share']:.1f} (n {sm['n']})"


def tables():
    R = json.loads((OUT / "results.json").read_text())
    L = ["Percentage points against the frozen configuration. net = Δ i recall − Δ m false-relax.", ""]
    for grp in ("1a", "1b", "1c"):
        for sc in SCOPES5:
            L += [f"## {grp}, {sc}", "", "| configuration | recovered misses | new false material | Δ i recall | Δ m false-relax | net | strict missed m no longer relaxed |",
                  "|---|---|---|---|---|---|---|"]
            for k, e in R["configs"].items():
                if e["group"] != grp:
                    continue
                x = e["scopes"][sc]
                sm = x["strict_missed_recovered"]
                L.append(f"| {k} | {pp(x['recovered'], False)} | {pp(x['new_false'], False)} | {pp(x['d_recall'])} | {pp(x['d_false_relax'])} | "
                         f"{pp(x['net'])} | {strict_cell(sm)} |")
            L.append("")
    L += ["## 1c: the 075 painted lines (material crossed / still relaxed)", "", "| configuration | t=1794166422173 | t=1794166444532 |", "|---|---|---|"]
    for k, e in R["configs"].items():
        if e["group"] == "1c":
            L.append(f"| {k} | " + " | ".join(f"{int(e['painted'][i]['M'])} / {int(e['painted'][i]['F'])}" for i in ("t=1794166422173", "t=1794166444532")) + " |")
    L += ["", "## 1b diagnosis: placement misses (stage 7, current cone)", "", "| scope | n | median offset (px) | IQR | share positive (bright side) | median |offset| | median distance | median angle | reading |",
          "|---|---|---|---|---|---|---|---|---|"]
    for sc, d in R["diag"].items():
        L.append(f"| {sc} | {d['n']} | {d['median_offset']:+.2f} | [{d['iqr'][0]:+.1f}, {d['iqr'][1]:+.1f}] | {d['share_positive']:.2f} | {d['median_abs']:.2f} | "
                 f"{d['median_dist']:.2f} | {d['median_angle']:.1f}° | {d['reading']} |")
    L += ["", "Offset histograms (bins −10 … +10 px, ends include overflow):", ""]
    for sc, d in R["diag"].items():
        L.append(f"- {sc}: " + " ".join(str(x) for x in d["hist_offset"]) + f"  | angle (0–90°, 10° bins): " + " ".join(str(x) for x in d["hist_angle"]))
    L += ["", "## Train frontier (Δ recall ↑, Δ false-relax ↓), val beside", "", "| configuration | train Δ recall | train Δ false-relax | train net | val Δ recall | val Δ false-relax | val net |",
          "|---|---|---|---|---|---|---|"]
    for k in R["frontier"]:
        t, v = R["configs"][k]["scopes"]["train"], R["configs"][k]["scopes"]["val"]
        L.append(f"| {k} | {pp(t['d_recall'])} | {pp(t['d_false_relax'])} | {pp(t['net'])} | {pp(v['d_recall'])} | {pp(v['d_false_relax'])} | {pp(v['net'])} |")
    L += ["", "## Top three by train net (pair level)", "", "| rank | configuration | train net | val net | holds on val |", "|---|---|---|---|---|"]
    for i, t in enumerate(R["top3"], 1):
        L.append(f"| {i} | {t['id']} | {pp(t['train_net'])} | {pp(t['val_net'])} | {t['holds_on_val']} |")
    L += ["", f"Top two mask-changing (distinct masks, train net > 0): {R['top_mask_changing']}", ""]
    for k, sp in R["spot"].items():
        L += [f"### Spot checks: {k} (material crossed / illumination kept; frozen beside)", "", "| image | id | type | frozen | this |", "|---|---|---|---|---|"]
        for r in sp["pairs"]:
            L.append(f"| {r['image'][-3:]} | {r['id']} | {r['type']} | {int(r['M0'])} / {int(r['F0'])} | {int(r['M'])} / {int(r['F'])} |")
        for g, x in sp["g084"].items():
            L.append(f"| 084 | {g} | n {x['n']} | {x['M0']:.2f} / {x['F0']:.2f} | {x['M']:.2f} / {x['F']:.2f} |")
        L.append("")
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("written", OUT / "tables.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["masks", "eval", "tables"])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    {"masks": lambda: masks(a.workers), "eval": lambda: evaluate(a.workers), "tables": tables}[a.cmd]()


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- export path (export_fields' registered-variant gate)
def is_variant(params):
    return params.get("tex", "now") == "cap" or "skip_tau" in params or "corr" in params


def export_material_fields(img, isd, stem, geom_p, params):
    """export_fields.material_fields' outputs for a registered variant (tex cap / skip_tau / corr): (fields, checks, mat29).
    Built with material_trace's gated replica; H29's coarse-support rule as frozen except for the variant's change."""
    ME = C.ME
    H, W = img.shape[:2]
    noise = ME.estimate_noise(img)
    small = cv2.resize(img.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    small_isd = cv2.resize(isd.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    cnoise = [(g / 4, r2 / 4) for g, r2 in noise]
    a = float(params.get("alpha", 0.06))
    fine = MT.bs_diag(img, isd, 4.0, 8, a, 0.03, 1.5, noise)
    coarse = MT.bs_diag(small, small_isd, 6.0, 8, a, 0.03, 1.0, cnoise)
    checks = {}
    if params.get("tex", "now") == "cap":
        caps = (float(np.median(fine["N"][fine["valid"]])), float(np.median(coarse["N"][coarse["valid"]])))
        fine = MT.bs_diag(img, isd, 4.0, 8, a, 0.03, 1.5, noise, caps[0])
        coarse = MT.bs_diag(small, small_isd, 6.0, 8, a, 0.03, 1.0, cnoise, caps[1])
    else:
        bs = ME.boundary_strength(img, isd, 4.0, 8, a, 0.03, guard=1.5, noise=noise)
        checks["replica_fine_D_equals_boundary_strength"] = bool(np.array_equal(bs["strength"], fine["strength"]))
    st = MT.stages(fine, coarse, img, isd, None, None, need_m1=False)
    S, T = fine["strength"], fine["theta"]
    fcand = st["nms"] & (S > st["lo"])
    f16 = S.astype(np.float16).astype(np.float32)
    pre = fcand & (st["support"] | (f16 >= float(params.get("skip_tau", CS.SKIP))))
    if "corr" in params:
        c = params["corr"]
        B = dict(sam=lambda: sam_boundary(stem, S.shape), depth=lambda: depth_boundary(geom_p, S.shape))
        b = B["sam"]() | B["depth"]() if c["source"] == "either" else B[c["source"]]()
        pre = pre | (st["nms"] & (S >= float(c["tau_w"])) & (C.dist_to(b) <= 2.0))
    mat29 = comps(pre)
    edges_sm = ME.thin_edges(S, T, st["lo"], st["lo"], 0) & st["support"]
    lab, n = ndi.label(edges_sm, structure=np.ones((3, 3)))
    if n:
        edges_sm &= (np.bincount(lab.ravel(), minlength=n + 1) >= 10)[lab] & (lab > 0)
    up = lambda x: cv2.resize(x.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    out = dict(fine_D=S.astype(np.float32), fine_theta=T.astype(np.float32), fine_Dmu=fine["Dmu"].astype(np.float32),
               fine_Dtex=fine["Dtex"].astype(np.float32), coarse_D=st["Sc"].astype(np.float32), coarse_Dmu=up(coarse["Dmu"]),
               coarse_Dtex=up(coarse["Dtex"]), fine_nms=fcand, coarse_edges=st["coarse_edges"].astype(bool), coarse_support=st["support"],
               h29_skip=mat29 & ~st["support"], edges_sm=edges_sm.astype(bool), edges_h29=mat29.astype(bool))
    return out, checks, mat29
