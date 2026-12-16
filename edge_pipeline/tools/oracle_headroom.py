#!/usr/bin/env python3
"""Detection headroom oracle on configuration 3 (METRICS.md "Detection headroom oracle on the frozen method"). Edge side:
oracle values, oracle caches and configs, arm bundles with their gate, the step-1 wiring check, the coverage masks and the
relaxation-decision arm's w. Train images only. Diagnostic: no method file or configuration-3 default is edited; an arm
points regions_v5.CSCORES at its oracle cache in the build process only (Part L2's configuration-S mechanism).

    edge_pipeline/run.sh tools/oracle_headroom.py values
    edge_pipeline/run.sh tools/oracle_headroom.py caches
    edge_pipeline/run.sh tools/oracle_headroom.py wiring [--workers 8]     # step 1 (all 48 for the mask match; 1 image in full)
    edge_pipeline/run.sh tools/oracle_headroom.py bundles [--workers 8]    # the three oracle arms on the 48, gated
    edge_pipeline/run.sh tools/oracle_headroom.py masks
    edge_pipeline/run.sh tools/oracle_headroom.py relax --stems S1 S2 S3   # relaxation-decision w (smoke only)
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import csv
import hashlib
import json
import multiprocessing
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import array_sha256, file_sha256  # noqa: E402

OUT = SRC.OUT / "oracle_headroom"
LABELS = SRC.ROOT / "data" / "labels" / "contours_8j_labels_yueren_2026-11-30.csv"
LABELS_SHA = "58fb7298cc67d36deccef8fe7a8944a0a76a6394f2d31dbacd9c9b50ec2dae03"
CLUT = PP.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs" / "phase8o" / "labelled_scores.csv"
CLUT_SHA = "fe26af35826bb9a8ab07b1776fe62064c738cc803364160284ac2e92c02f7df3"
CS = SRC.OUT / "phase8f" / "cscores"
C3NAME = "illum_only_regions_v3_soft_b4_g0.5"
C3CFG = SRC.ROOT / "configs" / "phase8f" / "C" / f"{C3NAME}.yaml"
C3B = SRC.OUT / "phase7m" / "bundles" / C3NAME
CFG_DIR = SRC.ROOT / "configs" / "oracle_headroom"
CREATED = "2026-11-28T00:00:00"                       # configuration 3's build (tools/phase8f.py CREATED)
ARMS = ("oracle_all", "oracle_clutter", "oracle_non_clutter")
IN_ARM = {"oracle_all": lambda cl: True, "oracle_clutter": lambda cl: cl, "oracle_non_clutter": lambda cl: not cl}
W_SET = ("w", "w_illum_term", "mask/unresolved")


# ---------------------------------------------------------------- labels
def oracle_contours():
    """[{stem, cid, label, cluttered}] for the material and shadow labels, with the registered clutter bin."""
    if file_sha256(LABELS) != LABELS_SHA:
        raise SystemExit("labels file differs from the recorded one")
    if file_sha256(CLUT) != CLUT_SHA:
        raise SystemExit("Phase 8o labelled_scores.csv differs from the recorded one")
    cl = {}
    with open(CLUT, newline="") as f:
        for r in csv.DictReader(f):
            cl[(r["stem"], int(r["cid"]))] = (r["label"], r["cluttered_primary"] == "True")
    out = []
    with open(LABELS, newline="") as f:
        for r in csv.DictReader(f):
            k = (r["stem"], int(r["contour_id"]))
            if cl[k][0] != r["label"]:
                raise SystemExit(f"{k}: label differs between the files")
            if r["label"] in ("material", "shadow"):
                out.append(dict(stem=k[0], cid=k[1], label=r["label"], cluttered=cl[k][1], bbox=json.loads(r["bbox"])))
    return out


def labelled_stems():
    with open(LABELS, newline="") as f:
        return sorted({r["stem"] for r in csv.DictReader(f)})


def setname_of():
    return {s: st for st, s in SRC.jobs_42() + SRC.jobs_38()}


def train_stems():
    return [s for st, s in SRC.jobs_42() + SRC.jobs_38() if SRC.split_of(s) == "train"]


def load_logits(d, stem):
    with np.load(Path(d) / f"{stem}.npz") as z:
        return z["ids"].copy(), z["logit"].copy()


# ---------------------------------------------------------------- values
def cmd_values(a):
    L = np.concatenate([load_logits(CS, s)[1] for s in train_stems()])
    q1, q3 = np.percentile(L, [25, 75])
    iqr = q3 - q1
    hi, lo = float(L.max()), float(L.min())
    far_hi = (hi - q3) / iqr
    far_lo = (q1 - lo) / iqr
    outlier = bool(far_hi > 3 or far_lo > 3)
    p1, p99 = np.percentile(L, [1, 99])
    chosen = dict(L_mat=float(p99), L_sh=float(p1), rule="1st / 99th percentiles") if outlier else dict(L_mat=hi, L_sh=lo, rule="extremes")
    out = dict(n_contours=int(len(L)), n_images=len(train_stems()), extremes=dict(max=hi, min=lo), quartiles=[float(q1), float(q3)],
               iqr=float(iqr), iqr_beyond=dict(max=float(far_hi), min=float(far_lo)), outlier=outlier,
               percentiles_1_99=[float(p1), float(p99)], median=float(np.median(L)), chosen=chosen)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "values.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------- caches and configs
def cmd_caches(a):
    V = json.loads((OUT / "values.json").read_text())["chosen"]
    O = oracle_contours()
    T0 = json.loads((CS / "thresholds.json").read_text())
    rec = {}
    for arm in ARMS:
        d = OUT / "caches" / arm
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        T = json.loads(json.dumps(T0))
        sel = [o for o in O if IN_ARM[arm](o["cluttered"])]
        by = {}
        for o in sel:
            by.setdefault(o["stem"], []).append(o)
        for p in CS.iterdir():
            if p.suffix in (".npz", ".json") and p.name != "thresholds.json":
                shutil.copyfile(p, d / p.name)
        changed = {}
        for s, os_ in by.items():
            ids, lg = load_logits(CS, s)
            for o in os_:
                k = np.flatnonzero(ids == o["cid"])
                if len(k) != 1:
                    raise SystemExit(f"{s} c{o['cid']}: not in the frozen cache")
                lg[k[0]] = V["L_mat"] if o["label"] == "material" else V["L_sh"]
            np.savez(d / f"{s}.npz", ids=ids, logit=lg)
            T["npz_sha256"][s] = file_sha256(d / f"{s}.npz")
            changed[s] = len(os_)
        (d / "thresholds.json").write_text(json.dumps(T, indent=1))
        sha = file_sha256(d / "thresholds.json")
        txt = C3CFG.read_text()
        old = f'score_cache_sha256: "{T0_sha()}"'
        if txt.count(old) != 1:
            raise SystemExit("configuration 3's config does not pin the frozen cache as expected")
        txt = txt.replace(old, f'score_cache_sha256: "{sha}"').replace(f"name: {C3NAME}", f"name: {C3NAME}__{arm}", 1)
        txt = f"# {arm}: configuration 3 with the oracle score cache (outputs/oracle_headroom/caches/{arm}); diagnostic only.\n" + txt
        CFG_DIR.mkdir(parents=True, exist_ok=True)
        (CFG_DIR / f"{arm}.yaml").write_text(txt)
        rec[arm] = dict(n_contours=len(sel), n_material=sum(o["label"] == "material" for o in sel),
                        n_shadow=sum(o["label"] == "shadow" for o in sel), images=sorted(changed), thresholds_sha256=sha,
                        config_sha256=file_sha256(CFG_DIR / f"{arm}.yaml"))
    (OUT / "caches.json").write_text(json.dumps(dict(values=V, arms=rec), indent=1))
    print(json.dumps({k: {x: v[x] for x in ("n_contours", "n_material", "n_shadow")} | dict(n_images=len(v["images"])) for k, v in rec.items()}, indent=1))


def T0_sha():
    return file_sha256(CS / "thresholds.json")


# ---------------------------------------------------------------- S1-split oracle (addendum 1, Part 3)
def _shift(a, dr, dc):
    """out[y, x] = a[y - dr, x - dc], zero outside."""
    H, W = a.shape
    out = np.zeros_like(a)
    out[max(dr, 0):H + min(dr, 0), max(dc, 0):W + min(dc, 0)] = a[max(-dr, 0):H + min(-dr, 0), max(-dc, 0):W + min(-dc, 0)]
    return out


def split_units(units, mask, P, valid):
    """Split every S1 unit crossed by mask into the 4-connected components of unit minus mask; mask pixels go, layer by
    layer from the components, to the 4-adjacent component of nearest mean full log RGB (ties: smaller component id).
    The largest component (ties: lowest first pixel index) keeps the unit's id; the others get K + 1, K + 2, ..."""
    from scipy import ndimage as ndi
    H, W = units.shape
    out = units.copy()
    nxt = int(units.max()) + 1
    info = dict(units_crossed=0, units_split=0, new_units=0)
    four = ndi.generate_binary_structure(2, 1)
    for u in np.unique(units[mask]):
        info["units_crossed"] += 1
        rr, cc = np.nonzero(units == u)
        r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
        U = units[r0:r1, c0:c1] == u
        Mk = mask[r0:r1, c0:c1] & U
        core = U & ~Mk
        if not core.any():
            continue
        lab, n = ndi.label(core, structure=four)
        if n <= 1:
            continue
        info["units_split"] += 1
        flat = lab.ravel()
        sizes = np.bincount(flat, minlength=n + 1)
        first = np.full(n + 1, flat.size, np.int64)
        np.minimum.at(first, flat, np.arange(flat.size))
        order = sorted(range(1, n + 1), key=lambda j: (-sizes[j], first[j]))          # component rank: 0 = largest
        rank = np.zeros(n + 1, np.int64)
        for k, j in enumerate(order):
            rank[j] = k + 1
        comp = np.where(lab > 0, rank[lab], 0)                                          # 1..n by rank, 0 = mask
        Pw = P[r0:r1, c0:c1]
        Vw = valid[r0:r1, c0:c1]
        means = np.zeros((n + 1, 3))
        for k in range(1, n + 1):
            m = (comp == k) & Vw
            means[k] = Pw[m].mean(0) if m.any() else Pw[comp == k].mean(0)
        todo = Mk.copy()
        while todo.any():
            nb = np.stack([_shift(comp, dr, dc) for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))], -1)
            front = todo & (nb > 0).any(-1)
            if not front.any():
                comp[todo] = 1                                                          # unreachable inside the unit: the largest
                break
            fr, fc = np.nonzero(front)
            new = np.zeros(len(fr), np.int64)
            for i, (y, x) in enumerate(zip(fr, fc)):
                cands = sorted({int(v) for v in nb[y, x] if v > 0})
                d = [float(np.sum((Pw[y, x] - means[k]) ** 2)) for k in cands]
                new[i] = cands[int(np.argmin(d))]
            comp[fr, fc] = new
            todo[fr, fc] = False
        ids = np.zeros(n + 1, np.int64)
        ids[1] = u
        for k in range(2, n + 1):
            ids[k] = nxt
            nxt += 1
            info["new_units"] += 1
        blk = out[r0:r1, c0:c1]
        blk[U] = ids[comp[U]]
    return out.astype(np.int32), info


def install_s1_hook(setname, stem, mat_ids, record):
    from edge_pipeline import adapters as AD
    from edge_pipeline import cues as CU
    from edge_pipeline import regions as RE
    from edge_pipeline.policy import dist_to
    if not hasattr(RE, "_orig_load_s1"):
        RE._orig_load_s1 = RE.load_s1
    orig = RE._orig_load_s1

    def hooked(stem_, prm, inputs, root=None):
        units, key = orig(stem_, prm, inputs, root)
        if not mat_ids:
            record.update(units_crossed=0, units_split=0, new_units=0)
            return units, key
        ev, _, _ = AD.load(setname, stem)
        lab, _ = CU.contours(ev.get("step.raw"))
        mask = dist_to(np.isin(lab, list(mat_ids))) <= 1.0
        SRC.ie_path()
        import common as C
        I = C.load_rgb(AD.image_inputs(setname, stem)["image"]).astype(np.float64)
        P = np.log(np.maximum(I, 1.0))
        valid = np.all((I > 0) & (I < prm.sat_threshold), -1)
        out, info = split_units(units, mask, P, valid)
        record.update(info)
        return out, key
    RE.load_s1 = hooked


# ---------------------------------------------------------------- the merger hook and row detail
def install_hook(store):
    from edge_pipeline import regions_v5 as R5
    if not hasattr(R5, "_orig_step_logit_term"):              # always wrap the original (two builds in one process)
        R5._orig_step_logit_term = R5.step_logit_term
    orig = R5._orig_step_logit_term

    def hooked(units, R, extra, sha):
        out, info = orig(units, R, extra, sha)
        store.update(units=units.copy(), R=R.copy(), relaxed=extra["relaxed"].copy(), raw=extra["ev"].get("step.raw").copy(),
                     T=out.copy(), stem=extra["stem"])
        return out, info
    R5.step_logit_term = hooked


def row_detail(units, R, relaxed, raw, logits):
    """step_logit_term's own steps, keeping per row the voted contour c (0: none), ℓ_s and the Γ pixels."""
    from scipy import ndimage as ndi
    from edge_pipeline import cues as CU
    from edge_pipeline import regions_v5 as R5
    from edge_pipeline.policy import dist_to
    T, order, bounds, _ = R5.candidates(units, R, relaxed, None)
    lab, _ = CU.contours(raw)
    step_near = (dist_to(relaxed) <= 2.0).ravel() if relaxed.any() else np.zeros(units.size, bool)
    if (lab > 0).any():
        d, (ir, ic) = ndi.distance_transform_edt(lab == 0, return_indices=True)
        near_c = np.where(d <= 2.0, lab[ir, ic], 0).ravel()
    else:
        near_c = np.zeros(units.size, np.int64)
    c_ = np.zeros(len(R), np.int64)
    ls_ = np.zeros(len(R), np.int64)
    Tv = np.zeros(len(R))
    pix = []
    for i in range(len(R)):
        p = T[order[bounds[i]:bounds[i + 1]], 2]
        pix.append(p)
        ls = int(step_near[p].sum())
        ls_[i] = ls
        if ls == 0:
            continue
        cl = near_c[p]
        cl = cl[cl > 0]
        if not len(cl):
            continue
        c = int(np.bincount(cl).argmax())
        c_[i] = c
        if c in logits:
            Tv[i] = ls * logits[c]
    return dict(c=c_, ls=ls_, T=Tv, pix=pix, lab=lab)


def _build(job):
    """Build one bundle of an arm (or the frozen control) with the merger hooked; gate it against configuration 3's bundle."""
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import regions_v5 as R5
    from edge_pipeline import writer as WR
    arm, setname, stem, out_dir, n_arm = job[:5]
    score_arm = {"s1split": "frozen", "s1split_merger": "oracle_all"}.get(arm, arm)
    R5.CSCORES = CS if score_arm == "frozen" else OUT / "caches" / score_arm
    store = {}
    install_hook(store)
    s1rec = {}
    if arm in ("s1split", "s1split_merger"):
        install_s1_hook(setname, stem, job[5], s1rec)
    cfg = CF.load(C3CFG if score_arm == "frozen" else CFG_DIR / f"{score_arm}.yaml")
    run = PL.run(cfg, setname, stem)
    b = WR.bundle_from_run(run, cfg, created=CREATED)
    res = dict(arm=arm, stem=stem, n_arm_contours=n_arm, s1_split=s1rec or None)
    if out_dir:
        b.write(out_dir)
        with np.load(Path(out_dir) / f"{stem}.npz") as z:
            na = {k: z[k] for k in z.files}
        with np.load(C3B / f"{stem}.npz") as z:
            oa = {k: z[k] for k in z.files}
        same = lambda k: k in na and k in oa and na[k].dtype == oa[k].dtype and na[k].shape == oa[k].shape and na[k].tobytes() == oa[k].tobytes()
        differ = sorted(k for k in set(na) | set(oa) if not same(k))
        region = lambda k: k.startswith("region/") or k == "group_ids"
        allowed = region if n_arm else (lambda k: False)
        res.update(differ=differ, unexpected=[k for k in differ if not allowed(k)], content_hash=b.content_hash(),
                   w_identical=all(k not in differ for k in W_SET), regions_changed=any(region(k) for k in differ))
    res["relaxed_sha256"] = array_sha256(np.ascontiguousarray(run.out.relaxed))
    res["T_sha256"] = array_sha256(store["T"])
    return res, store, run


def _bundle_job(job):
    res, _, _ = _build(job)
    return res


def cmd_bundles(a):
    sn = setname_of()
    O = oracle_contours()
    stems = a.stems or labelled_stems()
    arms = a.arms or list(ARMS)
    jobs = []
    for arm in arms:
        mats = {s: {o["cid"] for o in O if o["stem"] == s and o["label"] == "material"} for s in stems}
        if arm == "s1split":
            n = {s: len(mats[s]) for s in stems}
        elif arm == "s1split_merger":
            n = {s: len(mats[s]) + sum(1 for o in O if o["stem"] == s) for s in stems}
        else:
            n = {s: sum(1 for o in O if o["stem"] == s and IN_ARM[arm](o["cluttered"])) for s in stems}
        jobs += [(arm, sn[s], s, str(OUT / "bundles" / arm), n[s], mats[s]) for s in stems]
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_bundle_job, jobs))
    old = json.loads((OUT / "bundles.json").read_text()) if (OUT / "bundles.json").exists() else dict(summary={}, rows=[])
    S = old["summary"]
    for arm in arms:
        rows = [r for r in res if r["arm"] == arm]
        S[arm] = dict(n=len(rows), only_allowed_differ=sum(not r["unexpected"] for r in rows), w_identical=sum(r["w_identical"] for r in rows),
                      regions_changed=sum(r["regions_changed"] for r in rows), with_arm_contours=sum(r["n_arm_contours"] > 0 for r in rows),
                      identical_without_arm_contours=sum(not r["differ"] for r in rows if r["n_arm_contours"] == 0),
                      without_arm_contours=sum(r["n_arm_contours"] == 0 for r in rows),
                      unexpected=sorted({k for r in rows for k in r["unexpected"]}),
                      sha256_sorted_content_hashes=hashlib.sha256("\n".join(sorted(f"{r['stem']}:{r['content_hash']}" for r in rows)).encode()).hexdigest())
        S[arm]["pass"] = bool(S[arm]["only_allowed_differ"] == S[arm]["n"] == S[arm]["w_identical"])
    keep = [r for r in old["rows"] if r["arm"] not in arms]
    (OUT / "bundles.json").write_text(json.dumps(dict(summary=S, rows=keep + res), indent=1))
    print(json.dumps({k: S[k] for k in arms}, indent=1))


# ---------------------------------------------------------------- step 1: wiring
def _wiring_one(job):
    """Frozen build of one image with the hook: per oracle contour, the share of its pixels within 1 px of a Γ pixel of a
    RAG row whose soft term reads it; bbox check; and the frozen T distribution (all rows with a term)."""
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline.policy import dist_to
    setname, stem, cons = job
    res, st, run = _build(("frozen", setname, stem, None, 0))
    ids, lg = load_logits(CS, stem)
    logits = dict(zip(ids.tolist(), lg.tolist()))
    D = row_detail(st["units"], st["R"], st["relaxed"], st["raw"], logits)
    H, W = st["units"].shape
    out = dict(stem=stem, fidelity=bool(np.array_equal(D["T"], st["T"])), T_rows=D["T"][D["T"] != 0].tolist(),
               ls_rows=D["ls"][D["T"] != 0].tolist(), contours=[])
    for o in cons:
        m = D["lab"] == o["cid"]
        rr, cc = np.nonzero(m)
        bb_rc = [int(rr.min()), int(cc.min()), int(rr.max()) + 1, int(cc.max()) + 1] if len(rr) else None   # the queue's bbox: exclusive ends
        bb_cr = [int(cc.min()), int(rr.min()), int(cc.max()) + 1, int(rr.max()) + 1] if len(rr) else None
        rows = np.flatnonzero((D["c"] == o["cid"]) & (D["ls"] > 0))
        G = np.zeros(H * W, bool)
        for i in rows:
            G[D["pix"][i]] = True
        G = G.reshape(H, W)
        frac = float((dist_to(G)[m] <= 1.0).mean()) if G.any() and m.any() else 0.0
        out["contours"].append(dict(cid=o["cid"], label=o["label"], cluttered=o["cluttered"], n_px=int(m.sum()),
                                    bbox_csv=o["bbox"], bbox_ok=o["bbox"] in (bb_rc, bb_cr), bbox_convention="rc" if o["bbox"] == bb_rc else "cr" if o["bbox"] == bb_cr else None,
                                    n_rows=int(len(rows)), ls=int(D["ls"][rows].sum()), frac_matched=frac, logit=logits.get(o["cid"])))
    return out


def cmd_wiring(a):
    sn = setname_of()
    O = oracle_contours()
    stems = sorted({o["stem"] for o in O})
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_wiring_one, [(sn[s], s, [o for o in O if o["stem"] == s]) for s in stems]))
    allc = [c for r in res for c in r["contours"]]
    fr = np.array([c["frac_matched"] for c in allc])
    V = json.loads((OUT / "values.json").read_text())
    # the soft term at each candidate pair, on the labelled contours' rows, against all train rows' T (the 48 here)
    Tall = np.concatenate([np.asarray(r["T_rows"]) for r in res])
    lsl = np.array([c["ls"] for c in allc if c["n_rows"]])
    term = {}
    for nm, (hi, lo) in (("extremes", (V["extremes"]["max"], V["extremes"]["min"])), ("p1_p99", tuple(V["percentiles_1_99"][::-1]))):
        term[nm] = dict(L_mat=hi, L_sh=lo, T_material_median=float(np.median([c["ls"] * hi for c in allc if c["label"] == "material" and c["n_rows"]] or [0])),
                        T_shadow_median=float(np.median([c["ls"] * lo for c in allc if c["label"] == "shadow" and c["n_rows"]] or [0])))
    q = np.percentile(Tall, [1, 25, 50, 75, 99]).tolist() if len(Tall) else None
    # the full check on one image: the most oracle contours, ties by stem
    w_img = sorted(stems, key=lambda s: (-sum(o["stem"] == s for o in O), s))[0]
    full = wiring_full(sn[w_img], w_img, [o for o in O if o["stem"] == w_img])
    S = dict(n_contours=len(allc), median_frac=float(np.median(fr)), q25_q75=np.percentile(fr, [25, 75]).tolist(),
             frac_zero=int((fr == 0).sum()), bbox_ok=sum(c["bbox_ok"] for c in allc), fidelity=sum(r["fidelity"] for r in res),
             n_images=len(res), stop_mask=bool(np.median(fr) < 0.9),
             by_label={lab: float(np.median([c["frac_matched"] for c in allc if c["label"] == lab])) for lab in ("material", "shadow")},
             by_clutter={str(b): float(np.median([c["frac_matched"] for c in allc if c["cluttered"] == b])) for b in (True, False)},
             T_all_rows=dict(n=int(len(Tall)), q1_q25_q50_q75_q99=q), T_at_candidates=term, ls_labelled_median=float(np.median(lsl)) if len(lsl) else None,
             wiring_image=w_img, wiring=full["summary"])
    S["stop_wiring"] = not full["summary"]["pass"]
    (OUT / "wiring.json").write_text(json.dumps(dict(summary=S, images=res, wiring_detail=full["rows"]), indent=1, default=float))
    print(json.dumps(S, indent=1, default=float))


def cmd_wiring_one(a):
    O = oracle_contours()
    W = json.loads((OUT / "wiring.json").read_text())
    s = W["summary"]["wiring_image"]
    full = wiring_full(setname_of()[s], s, [o for o in O if o["stem"] == s])
    W["summary"]["wiring"] = full["summary"]
    W["summary"]["stop_wiring"] = not full["summary"]["pass"]
    W["wiring_detail"] = full["rows"]
    W["summary"]["wiring_rerun_note"] = "rerun after the hook fix (the first run's second build overwrote the frozen T record)"
    (OUT / "wiring.json").write_text(json.dumps(W, indent=1, default=float))
    print(json.dumps(full["summary"], indent=1), json.dumps(full["rows"], indent=1))


def wiring_full(setname, stem, cons):
    import cv2
    from edge_pipeline import regions as RE
    rf, sf, runf = _build(("frozen", setname, stem, str(OUT / "wiring" / "frozen"), 0))
    ro, so, runo = _build(("oracle_all", setname, stem, str(OUT / "wiring" / "oracle_all"), len(cons)))
    ids, lg = load_logits(CS, stem)
    lf = dict(zip(ids.tolist(), lg.tolist()))
    ids2, lg2 = load_logits(OUT / "caches" / "oracle_all", stem)
    lo = dict(zip(ids2.tolist(), lg2.tolist()))
    D = row_detail(sf["units"], sf["R"], sf["relaxed"], sf["raw"], lf)
    changed_c = {c for c in lf if lf[c] != lo.get(c)}
    reads = np.isin(D["c"], list(changed_c)) & (D["ls"] > 0)
    dT = sf["T"] != so["T"]
    with np.load(OUT / "wiring" / "frozen" / f"{stem}.npz") as z:
        s1, s2f = z["region/s1_units"], z["region/s2"]
        wf = {k: z[k].copy() for k in W_SET}
    with np.load(OUT / "wiring" / "oracle_all" / f"{stem}.npz") as z:
        s2o = z["region/s2"]
        wo = {k: z[k].copy() for k in W_SET}
    K = int(s1.max())
    regf = np.zeros(K + 1, np.int64)
    rego = np.zeros(K + 1, np.int64)
    regf[s1.ravel()] = s2f.ravel()
    rego[s1.ravel()] = s2o.ravel()
    rows = []
    for i in np.flatnonzero(reads):
        u, v = int(sf["R"][i, 0]), int(sf["R"][i, 1])
        rows.append(dict(row=int(i), u=u, v=v, contour=int(D["c"][i]), ls=int(D["ls"][i]), T_frozen=float(sf["T"][i]), T_oracle=float(so["T"][i]),
                         merged_frozen=bool(regf[u] == regf[v]), merged_oracle=bool(rego[u] == rego[v])))
    w_same = {k: bool(wf[k].tobytes() == wo[k].tobytes()) for k in W_SET}
    summ = dict(stem=stem, n_oracle_contours=len(cons), rows_reading_changed=int(reads.sum()), T_changed_on_those=int((dT & reads).sum()),
                T_changed_elsewhere=int((dT & ~reads).sum()), relaxed_identical=rf["relaxed_sha256"] == ro["relaxed_sha256"],
                w_identical=w_same, frozen_rebuild_equals_c3=not rf["differ"], oracle_unexpected=ro["unexpected"],
                merges_flipped=sum(r["merged_frozen"] != r["merged_oracle"] for r in rows),
                merged_frozen=sum(r["merged_frozen"] for r in rows), merged_oracle=sum(r["merged_oracle"] for r in rows))
    summ["pass"] = bool(summ["rows_reading_changed"] > 0 and summ["T_changed_on_those"] == summ["rows_reading_changed"]
                        and summ["T_changed_elsewhere"] == 0 and summ["relaxed_identical"] and all(w_same.values())
                        and summ["frozen_rebuild_equals_c3"] and not ro["unexpected"])
    # overlay: image, configuration 3's region boundaries (white), step contours (grey), oracle masks (material red, shadow blue)
    from edge_pipeline import adapters as AD
    from edge_pipeline.policy import dist_to
    SRC.ie_path()
    import common as C
    img = C.load_rgb(AD.image_inputs(setname, stem)["image"]).astype(np.float64)
    v = np.percentile(img, 99.5)
    bgr = (np.clip(img / max(v, 1e-9), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[..., ::-1].copy()
    ov = (bgr * 0.5).astype(np.uint8)
    ov[D["lab"] > 0] = (120, 120, 120)
    ov[RE.crack_pixels(s2f)] = (255, 255, 255)
    for o in cons:
        m = dist_to(D["lab"] == o["cid"]) <= 1.0
        ov[m] = (0, 0, 255) if o["label"] == "material" else (255, 128, 0)
    for r in rows:
        if r["merged_frozen"] != r["merged_oracle"]:
            m = (s1 == r["u"]) | (s1 == r["v"])
            ov[m & RE.crack_pixels(s1)] = (0, 255, 0)
    (OUT / "wiring").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / "wiring" / f"{stem}_overlay.png"), np.concatenate([bgr, ov], 1))
    return dict(summary=summ, rows=rows)


# ---------------------------------------------------------------- masks for coverage
def cmd_masks(a):
    from edge_pipeline import adapters as AD
    from edge_pipeline import cues as CU
    from edge_pipeline.policy import dist_to
    O = oracle_contours()
    sn = setname_of()
    d = OUT / "masks"
    d.mkdir(parents=True, exist_ok=True)
    man = {}
    for s in sorted({o["stem"] for o in O}):
        ev, _, _ = AD.load(sn[s], s)
        lab, _ = CU.contours(ev.get("step.raw"))
        mc = np.zeros(lab.shape, bool)
        mn = np.zeros(lab.shape, bool)
        cid = np.zeros(lab.shape, np.int32)
        for o in [o for o in O if o["stem"] == s]:
            m = dist_to(lab == o["cid"]) <= 1.0
            (mc if o["cluttered"] else mn)[m] = True
            cid[m & (cid == 0)] = o["cid"]
        np.savez_compressed(d / f"{s}.npz", clutter=mc, non_clutter=mn, cid=cid)
        man[s] = file_sha256(d / f"{s}.npz")
    tab = {f"{o['stem']}:{o['cid']}": dict(label=o["label"], cluttered=o["cluttered"]) for o in O}
    (OUT / "masks.json").write_text(json.dumps(dict(npz_sha256=man, contours=tab), indent=1))
    print(len(man), "images")


# ---------------------------------------------------------------- coverage, added: material contours inside one S1 unit
def cmd_s1cover(a):
    from scipy import ndimage as ndi
    from edge_pipeline import adapters as AD
    from edge_pipeline import cues as CU
    O = [o for o in oracle_contours() if o["label"] == "material"]
    sn = setname_of()
    rows = []
    for s in sorted({o["stem"] for o in O}):
        with np.load(C3B / f"{s}.npz") as z:
            s1 = z["region/s1_units"]
        ev, _, _ = AD.load(sn[s], s)
        lab, _ = CU.contours(ev.get("step.raw"))
        one = ndi.maximum_filter(s1, size=3, mode="nearest") == ndi.minimum_filter(s1, size=3, mode="nearest")
        for o in [o for o in O if o["stem"] == s]:
            m = lab == o["cid"]
            rows.append(dict(stem=s, cid=o["cid"], cluttered=o["cluttered"], n_px=int(m.sum()), frac_inside_one=float(one[m].mean())))
    S = {}
    for nm, sel in (("all", lambda r: True), ("clutter", lambda r: r["cluttered"]), ("non_clutter", lambda r: not r["cluttered"])):
        f = np.array([r["frac_inside_one"] for r in rows if sel(r)])
        S[nm] = dict(n=int(len(f)), n_ge_50=int((f >= 0.5).sum()), median=float(np.median(f)) if len(f) else None,
                     q25_q75=np.percentile(f, [25, 75]).tolist() if len(f) else None)
    (OUT / "s1cover.json").write_text(json.dumps(dict(summary=S, rows=rows), indent=1))
    print(json.dumps(S, indent=1))


# ---------------------------------------------------------------- addendum 2: coverage breakdown
CATS = ("reached", "misvoted_labelled", "misvoted_unlabelled", "unscored", "offset", "interior", "undetermined")


def _breakdown_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline.policy import dist_to
    SRC.ie_path()
    sys.path.insert(0, str(SRC.IE))
    import walkthrough as WK
    setname, stem, cons, lab200 = job
    _, st, _ = _build(("frozen", setname, stem, None, 0))
    ids, lg = load_logits(CS, stem)
    D = row_detail(st["units"], st["R"], st["relaxed"], st["raw"], dict(zip(ids.tolist(), lg.tolist())))
    units, lab = st["units"], D["lab"]
    H, W = units.shape
    scored = (D["c"] > 0) & (D["ls"] > 0)

    def near(rows):
        G = np.zeros(H * W, bool)
        for i in rows:
            G[D["pix"][i]] = True
        G = G.reshape(H, W)
        return (dist_to(G) <= 1.0) if G.any() else np.zeros((H, W), bool)
    near_unscored = near(np.flatnonzero(~scored))
    near_unlab = near(np.flatnonzero(scored & ~np.isin(D["c"], list(lab200))))
    near_c = {c: near(np.flatnonzero(scored & (D["c"] == c))) for c in lab200}
    out = []
    for o in cons:
        m = lab == o["cid"]
        rr, cc = np.nonzero(m)
        r0, r1, c0, c1 = max(rr.min() - 8, 0), min(rr.max() + 9, H), max(cc.min() - 8, 0), min(cc.max() + 9, W)
        th = WK.orient_map(m[r0:r1, c0:c1])[rr - r0, cc - c0]
        sr, sc = np.sin(th), np.cos(th)
        ra, ca = np.rint(rr + 2 * sr).astype(int), np.rint(cc + 2 * sc).astype(int)
        rb, cb = np.rint(rr - 2 * sr).astype(int), np.rint(cc - 2 * sc).astype(int)
        inside = (ra >= 0) & (ra < H) & (ca >= 0) & (ca < W) & (rb >= 0) & (rb < H) & (cb >= 0) & (cb < W)
        same = np.zeros(len(rr), bool)
        same[inside] = units[ra[inside], ca[inside]] == units[rb[inside], cb[inside]]
        mis_l = np.zeros((H, W), bool)
        for c, nm in near_c.items():
            if c != o["cid"]:
                mis_l |= nm
        cat = np.full(len(rr), "", object)
        rules = [("reached", near_c[o["cid"]][rr, cc]), ("misvoted_labelled", mis_l[rr, cc]), ("misvoted_unlabelled", near_unlab[rr, cc]),
                 ("unscored", near_unscored[rr, cc]), ("undetermined", ~inside), ("offset", ~same), ("interior", same)]
        for nm, hit in rules:
            sel = (cat == "") & hit
            cat[sel] = nm
        n = {k: int((cat == k).sum()) for k in CATS}
        out.append(dict(stem=stem, cid=o["cid"], label=o["label"], cluttered=o["cluttered"], set="the 38" if setname == SRC.FRESH_SET else "the 42",
                        n_px=int(len(rr)), counts=n, reached_frac=n["reached"] / len(rr)))
    return out


def cmd_breakdown(a):
    O = oracle_contours()
    sn = setname_of()
    with open(LABELS, newline="") as f:
        L200 = {}
        for r in csv.DictReader(f):
            L200.setdefault(r["stem"], set()).add(int(r["contour_id"]))
    stems = sorted({o["stem"] for o in O})
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = [x for r in ex.map(_breakdown_one, [(sn[s], s, [o for o in O if o["stem"] == s], L200[s]) for s in stems]) for x in r]
    Wj = json.loads((OUT / "wiring.json").read_text())
    ref = {(r["stem"], c["cid"]): c for r in Wj["images"] for c in r["contours"]}
    gate = [k for k in ((r["stem"], r["cid"]) for r in res) if ref[k]["frac_matched"] != next(x for x in res if (x["stem"], x["cid"]) == k)["reached_frac"]]

    def share(rows):
        tot = sum(r["n_px"] for r in rows)
        return dict(n_contours=len(rows), n_px=tot, **{k: (sum(r["counts"][k] for r in rows) / tot if tot else None) for k in CATS})
    T = {}
    for st_ in ("all", "the 42", "the 38"):
        for lab in ("material", "shadow", "both labels"):
            for cl in ("clutter", "non_clutter", "both bins"):
                rows = [r for r in res if (st_ == "all" or r["set"] == st_) and (lab == "both labels" or r["label"] == lab)
                        and (cl == "both bins" or r["cluttered"] == (cl == "clutter"))]
                T[f"{st_} | {lab} | {cl}"] = share(rows)
    none = [r for r in res if ref[(r["stem"], r["cid"])]["n_rows"] == 0]
    S = dict(gate_reached_equals_step1=not gate, gate_mismatch=gate[:10], table=T, no_scored_row=dict(share(none),
             by_label={lab: share([r for r in none if r["label"] == lab]) for lab in ("material", "shadow")}))
    (OUT / "breakdown.json").write_text(json.dumps(dict(summary=S, rows=res), indent=1))
    print(json.dumps(dict(gate=S["gate_reached_equals_step1"], all=T["all | both labels | both bins"], no_scored_row=S["no_scored_row"]), indent=1))


# ---------------------------------------------------------------- Part B (grader-pair source; DIAGNOSTIC UPPER BOUND)
PB_HEADER = ("DIAGNOSTIC UPPER BOUND: the oracle source is the grader's own annotations, so this can never feed selection "
             "or stand in for a method result.")
PB_ARMS = ("pb_veto_empty", "pb_veto", "pb_marker", "pb_both")
ROWS60 = SRC.CODEBASE / "training" / "outputs" / "oracle_headroom" / "rows" / "snapshot_60.json"


def gaec_veto(units, R, im, prm, base=None, T=None, pairs=(), rec=None):
    """regions.merge_gaec, line for line, plus a veto: a contraction is refused when the merged region would hold both
    endpoint units of any pair in `pairs` [(unit_a, unit_b)]. With no pairs it is merge_gaec exactly."""
    import heapq
    from edge_pipeline import regions as RE
    K = int(units.max())
    st = dict(base) if base is not None else RE.unit_stats(units, im, prm)
    AR = RE.gaec_weights(R, st, prm, T)
    adj = {k: {} for k in range(1, K + 1)}
    for (u, v), row in zip(R[:, :2], AR):
        u, v = int(u), int(v)
        adj[u][v] = list(row)
        adj[v][u] = adj[u][v]
    if T is None:
        cost = lambda e: e[0] - prm.beta * e[1]
    else:
        cost = lambda e: e[0] - prm.beta * e[1] - prm.score_gamma * e[2]
    tags = {k: set() for k in range(1, K + 1)}
    for j, (ua, ub) in enumerate(pairs):
        if ua != ub:
            tags[ua].add((j, 0))
            tags[ub].add((j, 1))
    vetoed = 0
    ver = {k: 0 for k in range(1, K + 1)}
    heap = [(-cost(e), u, v, 0, 0) for u in range(1, K + 1) for v, e in adj[u].items() if u < v and cost(e) > 0]
    heapq.heapify(heap)
    rep = np.arange(K + 1)
    members = {k: [k] for k in range(1, K + 1)}
    log, step = [], 0
    while heap:
        nc, a, b, va, vb = heapq.heappop(heap)
        if a not in ver or b not in ver or ver[a] != va or ver[b] != vb:
            continue
        if tags[a] and tags[b] and any((j, 1 - sd) in tags[b] for j, sd in tags[a]):
            vetoed += 1
            continue
        log.append((step, a, b, -nc, 0))
        step += 1
        keep_r, drop_r = min(a, b), max(a, b)
        del adj[keep_r][drop_r]
        for x, e in adj.pop(drop_r).items():
            if x == keep_r:
                continue
            del adj[x][drop_r]
            if x in adj[keep_r]:
                f = adj[keep_r][x]
                for j in range(len(f)):
                    f[j] += e[j]
            else:
                adj[keep_r][x] = list(e)
                adj[x][keep_r] = adj[keep_r][x]
        members[keep_r] += members.pop(drop_r)
        for m in members[keep_r]:
            rep[m] = keep_r
        tags[keep_r] |= tags.pop(drop_r)
        del ver[drop_r]
        ver[keep_r] += 1
        for x in sorted(adj[keep_r]):
            c = cost(adj[keep_r][x])
            if c > 0:
                lo_, hi_ = min(keep_r, x), max(keep_r, x)
                heapq.heappush(heap, (-c, lo_, hi_, ver[lo_], ver[hi_]))
    if rec is not None:
        rec.update(vetoed_pops=vetoed, n_veto_pairs=sum(1 for ua, ub in pairs if ua != ub), n_same_unit=sum(1 for ua, ub in pairs if ua == ub))
    return rep, np.array(log, np.float64).reshape(-1, 5), dict(merge=len(log), cannot_link=0, appearance_veto=0)


def pb_inputs(stem):
    """Failing m pairs at τ* on the image (the snapshot, Part A), with their endpoint pixels and radii, and their class."""
    R = json.loads(ROWS60.read_text())["rows"]
    with np.load(C3B / f"{stem}.npz") as z:
        s1, gid = z["region/s1_units"], z["group_ids"]
    out = []
    for r in R:
        if r["image"] == stem and r["kind"] == "m" and r["elig_0.30"] and r["fail_0.30"]:
            A, B = (int(r["ay"]), int(r["ax"])), (int(r["by"]), int(r["bx"]))
            cls = "s1_internal" if s1[A] == s1[B] else "merger_join" if gid[A] == gid[B] else "not_a_merge"
            out.append(dict(id=r["id"], A=A, B=B, ar=float(r["ar"]), br=float(r["br"]), cls=cls))
    return out


def _disc(c, r, H, W):
    rr, cc = np.mgrid[max(c[0] - int(np.ceil(r)), 0):min(c[0] + int(np.ceil(r)) + 1, H), max(c[1] - int(np.ceil(r)), 0):min(c[1] + int(np.ceil(r)) + 1, W)]
    m = np.hypot(rr - c[0], cc - c[1]) <= r
    return rr[m], cc[m]


def _pb_build(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import regions as RE
    from edge_pipeline import regions_v5 as R5
    from edge_pipeline import writer as WR
    arm, setname, stem, out_dir, pairs = job
    R5.CSCORES = CS
    rec = {}
    marker = arm in ("pb_marker", "pb_both")
    veto = arm in ("pb_veto", "pb_both", "pb_veto_empty")
    if marker:
        orig = RE.load_s1

        def hooked(stem_, prm, inputs, root=None):
            units, key = orig(stem_, prm, inputs, root)
            f = np.load(RE.s1_root(prm) / "surface" / f"{stem}.npz")["f"]
            H, W = units.shape
            groups = {}
            for p in pairs:
                if p["cls"] != "s1_internal":
                    continue
                u = int(units[p["A"]])
                g = groups.setdefault(u, [[], []])
                g[0] += [(np.array([p["A"][0]]), np.array([p["A"][1]])), (np.array([p["B"][0]]), np.array([p["B"][1]]))]
                g[1] += [_disc(p["A"], p["ar"], H, W), _disc(p["B"], p["br"], H, W)]
            units2 = reflood_centres_first(units, f, groups, rec)
            return units2, key
        RE.load_s1 = hooked
    if veto:
        def merge_hook(units, R, im, prm, base=None, T=None):
            vp = [] if arm == "pb_veto_empty" else [(int(units[p["A"]]), int(units[p["B"]])) for p in pairs]
            return gaec_veto(units, R, im, prm, base, T, vp, rec)
        RE.merge_gaec = merge_hook
    cfg = CF.load(C3CFG)
    run = PL.run(cfg, setname, stem)
    b = WR.bundle_from_run(run, cfg, created=CREATED)
    b.write(out_dir)
    with np.load(Path(out_dir) / f"{stem}.npz") as z:
        na = {k: z[k] for k in z.files}
    with np.load(C3B / f"{stem}.npz") as z:
        oa = {k: z[k] for k in z.files}
    same = lambda k: k in na and k in oa and na[k].dtype == oa[k].dtype and na[k].shape == oa[k].shape and na[k].tobytes() == oa[k].tobytes()
    differ = sorted(k for k in set(na) | set(oa) if not same(k))
    region = lambda k: k.startswith("region/") or k == "group_ids"
    allowed = (lambda k: False) if arm == "pb_veto_empty" else region
    s1n, gidn = na["region/s1_units"], na["group_ids"]
    after = {p["id"]: ("s1_internal" if s1n[p["A"]] == s1n[p["B"]] else "merger_join" if gidn[p["A"]] == gidn[p["B"]] else "not_a_merge") for p in pairs}
    return dict(arm=arm, stem=stem, differ=differ, unexpected=[k for k in differ if not allowed(k)], content_hash=b.content_hash(),
                w_identical=all(k not in differ for k in W_SET), record=rec, class_before={p["id"]: p["cls"] for p in pairs}, class_after=after)


def reflood_centres_first(units, f, groups, rec):
    markers = {}
    for u, (cent, discs) in groups.items():
        # centres of every endpoint are labelled before any disc pixel: centres as markers 1..m, then discs extend them
        markers[u] = (cent, discs)
    out = units.copy()
    nxt = int(units.max()) + 1
    rec.update(units_reflooded=0, new_units=0)
    import heapq
    H, W = units.shape
    for u in sorted(markers):
        cent, discs = markers[u]
        U = units == u
        lab = np.zeros((H, W), np.int32)
        for k, (mr, mc) in enumerate(cent, 1):
            if U[mr[0], mc[0]] and lab[mr[0], mc[0]] == 0:
                lab[mr[0], mc[0]] = k
        for k, (mr, mc) in enumerate(discs, 1):
            sel = U[mr, mc] & (lab[mr, mc] == 0)
            lab[mr[sel], mc[sel]] = k
        heap, age = [], 0
        for y, x in zip(*np.nonzero(lab)):
            heapq.heappush(heap, (float(f[y, x]), age, int(y), int(x)))
            age += 1
        while heap:
            _, _, y, x = heapq.heappop(heap)
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < H and 0 <= xx < W and U[yy, xx] and lab[yy, xx] == 0:
                    lab[yy, xx] = lab[y, x]
                    heapq.heappush(heap, (float(f[yy, xx]), age, yy, xx))
                    age += 1
        ks = [k for k in range(1, len(cent) + 1) if (lab == k).any()]
        if len(ks) <= 1:
            continue
        rec["units_reflooded"] += 1
        sizes = {k: int((lab == k).sum()) for k in ks}
        order = sorted(ks, key=lambda k: (-sizes[k], k))
        out[lab == order[0]] = u
        for k in order[1:]:
            out[lab == k] = nxt
            nxt += 1
            rec["new_units"] += 1
    return out.astype(np.int32)


def cmd_partb(a):
    sn = setname_of()
    stems = a.stems
    jobs = [(arm, sn[s], s, str(OUT / "bundles" / arm), pb_inputs(s)) for arm in PB_ARMS for s in stems]
    with ProcessPoolExecutor(min(a.workers, len(jobs)), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_pb_build, jobs))
    old = json.loads((OUT / "bundles.json").read_text()) if (OUT / "bundles.json").exists() else dict(summary={}, rows=[])
    S = old["summary"]
    for arm in PB_ARMS:
        rows = [r for r in res if r["arm"] == arm]
        S[arm] = dict(n=len(rows), header=PB_HEADER, only_allowed_differ=sum(not r["unexpected"] for r in rows),
                      w_identical=sum(r["w_identical"] for r in rows), unexpected=sorted({k for r in rows for k in r["unexpected"]}))
        S[arm]["pass"] = bool(S[arm]["only_allowed_differ"] == S[arm]["n"] == S[arm]["w_identical"])
    S["pb_veto_empty"]["equals_configuration_3"] = sum(not r["differ"] for r in res if r["arm"] == "pb_veto_empty")
    S["pb_gate"] = bool(S["pb_veto_empty"]["equals_configuration_3"] == len(stems) and all(S[x]["pass"] for x in PB_ARMS))
    keep = [r for r in old["rows"] if r["arm"] not in PB_ARMS]
    (OUT / "bundles.json").write_text(json.dumps(dict(summary=S, rows=keep + res), indent=1))
    (OUT / "partb_bundles.json").write_text(json.dumps(dict(header=PB_HEADER, summary={k: S[k] for k in PB_ARMS + ("pb_gate",)}, rows=res), indent=1))
    from collections import Counter
    for r in res:
        print(r["arm"], r["stem"], "unexpected", r["unexpected"], "rec", r["record"],
              "before", dict(Counter(r["class_before"].values())), "after", dict(Counter(r["class_after"].values())))
    print("gate", S["pb_gate"])


# ---------------------------------------------------------------- relaxation-decision arm (smoke only)
def _relax_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import config as CF
    from edge_pipeline import cues as CU
    from edge_pipeline import pipeline as PL
    from edge_pipeline import policy as PO
    from edge_pipeline import regions_v5 as R5
    setname, stem, mat_ids = job
    R5.CSCORES = CS
    cfg = CF.load(C3CFG)
    run = PL.run(cfg, setname, stem)
    g, o, pc = run.graph, run.out, cfg.policy
    wc = pc.weight

    def w_of(a_):
        R_i = PO.illum_R(g, a_, pc, run.aux, o.path)
        t_i = PO.transfer(R_i, wc.gammas()[0], wc.w_min)
        return np.clip(np.minimum(t_i, o.w_geom_term), float(wc.w_min), 1).astype(np.float32), t_i
    w0, _ = w_of(o.a)
    with np.load(C3B / f"{stem}.npz") as z:
        wb = z["w"].copy()
    gate = bool(w0.dtype == wb.dtype and w0.tobytes() == wb.tobytes())
    lab, _ = CU.contours(_raw(setname, stem))
    on_mat = np.isin(lab[g.rr, g.cc], list(mat_ids)) & g.src["step"]
    a2 = np.where(on_mat, np.float32(0), o.a).astype(np.float32)
    w2, t2 = w_of(a2)
    d = OUT / "relax"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{stem}.npz", w=w2, w_illum_term=t2)
    return dict(stem=stem, gate_w_reproduced=gate, n_material_contours=len(mat_ids), nodes_unrelaxed=int(((o.a > 0) & on_mat).sum()),
                px_w_changed=int((w2 != wb).sum()), w_sha256=array_sha256(w2), npz_sha256=file_sha256(d / f"{stem}.npz"))


def _raw(setname, stem):
    from edge_pipeline import adapters as AD
    ev, _, _ = AD.load(setname, stem)
    return ev.get("step.raw")


def cmd_relax(a):
    O = oracle_contours()
    sn = setname_of()
    jobs = [(sn[s], s, {o["cid"] for o in O if o["stem"] == s and o["label"] == "material"}) for s in a.stems]
    with ProcessPoolExecutor(min(a.workers, len(jobs)), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_relax_one, jobs))
    (OUT / "relax.json").write_text(json.dumps(dict(rows=res, gate=all(r["gate_w_reproduced"] for r in res)), indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["values", "caches", "wiring", "wiring_one", "bundles", "masks", "relax", "s1cover", "breakdown", "partb"])
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stems", nargs="*", default=None)
    a = ap.parse_args()
    dict(values=cmd_values, caches=cmd_caches, wiring=cmd_wiring, bundles=cmd_bundles, masks=cmd_masks, relax=cmd_relax,
         s1cover=cmd_s1cover, wiring_one=cmd_wiring_one, breakdown=cmd_breakdown, partb=cmd_partb)[a.cmd](a)


if __name__ == "__main__":
    main()
