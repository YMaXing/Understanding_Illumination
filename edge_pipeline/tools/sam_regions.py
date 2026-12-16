#!/usr/bin/env python3
"""SAM object regions (METRICS.md "SAM object regions"): CONFIGURATION, NOT ORACLE. Step 0 (no solve): the re-dump
gate, the object partition at the two floors, overlays with the grader pairs, labelled-contour coverage, the shadow-split
count, and the registered gate.

    edge_pipeline/run.sh tools/sam_regions.py step0
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

HEADER = "CONFIGURATION, NOT ORACLE: a method candidate on configuration 3; grader pairs and labels only evaluate and gate it."
OUT = SRC.OUT / "sam_regions"
DUMP = OUT / "dump"
CACHED = PP.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs" / "phase8j" / "sam_bplus" / "masks"
LABELS = SRC.ROOT / "data" / "labels" / "contours_8j_labels_yueren_2026-11-30.csv"
CLUT = PP.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs" / "phase8o" / "labelled_scores.csv"
ROWS = SRC.CODEBASE / "training" / "outputs" / "oracle_headroom" / "rows" / "frozen.json"
SMOKE = ("baskar_akilan_047", "acharya_mrudula_076", "taiwei_cui_097")
FLOORS = (0.005, 0.001)


def load_dump(stem):
    with np.load(DUMP / f"{stem}.npz") as z:
        return {k: z[k] for k in z.files}


def partition(D, floor):
    """Each pixel -> the smallest kept mask containing it with area >= floor·H·W (masks in painting order, largest first)."""
    H, W = D["label"].shape
    lab = np.zeros((H, W), np.int32)
    keep = np.flatnonzero(D["areas"] >= floor * H * W)
    for k, j in enumerate(keep):                            # largest first; smaller masks paint over larger ones
        mk = np.unpackbits(D["masks"][j])[:H * W].reshape(H, W).astype(bool)
        lab[mk] = j + 1
    return lab, int(len(keep))


def boundary(lab):
    B = np.zeros(lab.shape, bool)
    dv = lab[1:, :] != lab[:-1, :]
    dh = lab[:, 1:] != lab[:, :-1]
    B[1:, :] |= dv
    B[:-1, :] |= dv
    B[:, 1:] |= dh
    B[:, :-1] |= dh
    return B


def contours_table():
    cl = {}
    with open(CLUT, newline="") as f:
        for r in csv.DictReader(f):
            cl[(r["stem"], int(r["cid"]))] = r["cluttered_primary"] == "True"
    out = []
    with open(LABELS, newline="") as f:
        for r in csv.DictReader(f):
            if r["label"] in ("material", "shadow"):
                k = (r["stem"], int(r["contour_id"]))
                out.append(dict(stem=k[0], cid=k[1], label=r["label"], cluttered=cl[k]))
    return out


def cmd_step0(a):
    import cv2
    from edge_pipeline import adapters as AD
    from edge_pipeline import cues as CU
    from edge_pipeline.policy import dist_to
    sn = {s: st for st, s in SRC.jobs_42() + SRC.jobs_38()}
    jobs = json.loads((DUMP / "jobs.json").read_text())
    stems = [j["stem"] for j in jobs]
    # gate: the re-dump's label map equals the cached one
    gate = {}
    for s in stems:
        D = load_dump(s)
        with np.load(CACHED / f"{s}.npz") as z:
            c = z["label"]
        gate[s] = bool(D["label"].dtype == c.dtype and D["label"].shape == c.shape and D["label"].tobytes() == c.tobytes())
    ACCEPTED = {"gade_surabhi_003", "taiwei_cui_076"}          # ruling 1: one-pixel differences accepted as immaterial
    gate_ok = all(v or s in ACCEPTED for s, v in gate.items())
    stab95 = {s: int((load_dump(s)["stab"] < 0.95).sum()) for s in stems}
    n_masks = {s: int(len(load_dump(s)["areas"])) for s in stems}
    res = dict(header=HEADER, redump_gate=dict(ok=gate_ok, equal=sum(gate.values()), n=len(gate), mismatched=[s for s, v in gate.items() if not v],
                                           accepted_by_ruling_1=sorted(ACCEPTED)),
               masks=dict(n_total=sum(n_masks.values()), below_stab_095=sum(stab95.values())))
    if not gate_ok:
        (OUT / "step0.json").write_text(json.dumps(res, indent=1))
        raise SystemExit("re-dump gate failed: stop")
    # (b) coverage on labelled contours
    C = contours_table()
    cover = {}
    for floor in FLOORS:
        rows = []
        for s in sorted({c["stem"] for c in C}):
            D = load_dump(s)
            lab, nk = partition(D, floor)
            near = dist_to(boundary(lab)) <= 2.0
            ev, _, _ = AD.load(sn[s], s)
            cl, _ = CU.contours(ev.get("step.raw"))
            for c in [c for c in C if c["stem"] == s]:
                m = cl == c["cid"]
                rows.append(dict(c, set="the 38" if sn[s] == SRC.FRESH_SET else "the 42", n_px=int(m.sum()), near=int(near[m].sum())))
        T = {}
        for st in ("pooled", "the 42", "the 38"):
            for bn in ("non_clutter", "clutter", "all"):
                for lb in ("material", "shadow"):
                    sel = [r for r in rows if r["label"] == lb and (st == "pooled" or r["set"] == st)
                           and (bn == "all" or r["cluttered"] == (bn == "clutter"))]
                    px = sum(r["n_px"] for r in sel)
                    T[f"{st} | {bn} | {lb}"] = dict(n=len(sel), px=px, coverage=(sum(r["near"] for r in sel) / px) if px else None)
        m_, s_ = T["pooled | non_clutter | material"]["coverage"], T["pooled | non_clutter | shadow"]["coverage"]
        cover[f"{floor}"] = dict(table=T, material_non_clutter=m_, shadow_non_clutter=s_, margin=m_ - s_,
                                 passes=bool(m_ >= 0.50 and s_ <= 0.25))
    passing = [f for f, v in cover.items() if v["passes"]]
    chosen = max(passing, key=lambda f: cover[f]["margin"]) if passing else None
    res.update(coverage={f: {k: v for k, v in d.items() if k != "table"} | dict(table=d["table"]) for f, d in cover.items()},
               gate=dict(passing_floors=passing, chosen_floor=chosen, smoke_runs=chosen is not None))
    # (a) overlays and (c) the shadow-split risk on the 3 images, at both floors
    R = json.loads(ROWS.read_text())["rows"]
    ov = OUT / "overlays"
    ov.mkdir(parents=True, exist_ok=True)
    SRC.ie_path()
    import common as CM_
    split = {}
    for s in SMOKE:
        D = load_dump(s)
        img = CM_.load_rgb(AD.image_inputs(sn[s], s)["image"]).astype(np.float64)
        v = np.percentile(img, 99.5)
        bgr = (np.clip(img / max(v, 1e-9), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[..., ::-1].copy()
        for floor in FLOORS:
            lab, nk = partition(D, floor)
            rng = np.random.default_rng(0)
            pal = rng.integers(40, 255, (int(lab.max()) + 1, 3)).astype(np.uint8)
            pal[0] = 0
            col = pal[lab]
            o = (0.55 * bgr + 0.45 * col).astype(np.uint8)
            o[boundary(lab)] = (255, 255, 255)
            pairs = [r for r in R if r["image"] == s and r["kind"] in ("m", "i")]
            nd = 0
            for r in pairs:
                A, B = (int(r["ax"]), int(r["ay"])), (int(r["bx"]), int(r["by"]))
                cv2.line(o, A, B, (0, 0, 255) if r["kind"] == "m" else (255, 160, 0), 1)
                if r["kind"] == "i" and lab[A[1], A[0]] != lab[B[1], B[0]]:
                    nd += 1
            cv2.imwrite(str(ov / f"{s}_floor{floor}.png"), np.concatenate([bgr, o], 1))
            split[f"{s} | {floor}"] = dict(shadow_pairs=sum(r["kind"] == "i" for r in pairs), shadow_pairs_split=nd,
                                           material_pairs=sum(r["kind"] == "m" for r in pairs), objects=nk,
                                           px_in_object=float((lab > 0).mean()))
    res["shadow_split_risk"] = split
    (OUT / "step0.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "coverage"} | dict(coverage={f: {k: v for k, v in d.items() if k != "table"} for f, d in res["coverage"].items()}), indent=1, default=float))


# ---------------------------------------------------------------- smoke: partition export, object-veto merger, bundles
C3NAME = "illum_only_regions_v3_soft_b4_g0.5"
C3CFG = SRC.ROOT / "configs" / "phase8f" / "C" / f"{C3NAME}.yaml"
C3B = SRC.OUT / "phase7m" / "bundles" / C3NAME
CREATED = "2026-11-28T00:00:00"
W_SET = ("w", "w_illum_term", "mask/unresolved")


def cmd_partition(a):
    st = json.loads((OUT / "step0.json").read_text())
    floor = float(st["gate"]["chosen_floor"])
    d = OUT / "partition"
    d.mkdir(parents=True, exist_ok=True)
    rec = {}
    for s in a.stems:
        lab, nk = partition(load_dump(s), floor)
        np.savez_compressed(d / f"{s}.npz", label=lab, boundary=boundary(lab))
        rec[s] = dict(floor=floor, objects=nk, px_in_object=float((lab > 0).mean()), sha256=file_sha256(d / f"{s}.npz"))
    (d / "partition.json").write_text(json.dumps(dict(header=HEADER, images=rec), indent=1))
    print(json.dumps(rec, indent=1))


def gaec_objveto(units, R, im, prm, base=None, T=None, unit_obj=None, rec=None):
    """regions.merge_gaec, line for line, plus a veto: a contraction is refused when the two regions carry different
    dominant objects (a region carries the dominant objects of its units; a unit with none carries nothing)."""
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
    obj = {k: ({int(unit_obj[k])} if unit_obj[k] > 0 else set()) for k in range(1, K + 1)}
    vetoed, pairs_vetoed = 0, set()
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
        if obj[a] and obj[b] and obj[a] != obj[b]:
            vetoed += 1
            pairs_vetoed.add((a, b))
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
        obj[keep_r] |= obj.pop(drop_r)
        del ver[drop_r]
        ver[keep_r] += 1
        for x in sorted(adj[keep_r]):
            c = cost(adj[keep_r][x])
            if c > 0:
                lo_, hi_ = min(keep_r, x), max(keep_r, x)
                heapq.heappush(heap, (-c, lo_, hi_, ver[lo_], ver[hi_]))
    if rec is not None:
        rec.update(vetoed_pops=vetoed, vetoed_region_pairs=len(pairs_vetoed), units_with_object=int((unit_obj[1:] > 0).sum()))
    return rep, np.array(log, np.float64).reshape(-1, 5), dict(merge=len(log), cannot_link=0, appearance_veto=0)


def _build_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import regions as RE
    from edge_pipeline import regions_v5 as R5
    from edge_pipeline import writer as WR
    arm, setname, stem, out_dir = job
    R5.CSCORES = SRC.OUT / "phase8f" / "cscores"
    rec = {}
    if arm in ("sam", "sam_merge_empty"):
        units_new = np.load(OUT / "s1" / f"{stem}.npz")["units"].astype(np.int32) if arm == "sam" else None
        lab = np.load(OUT / "partition" / f"{stem}.npz")["label"]
        if not hasattr(RE, "_orig_load_s1"):
            RE._orig_load_s1 = RE.load_s1
        orig = RE._orig_load_s1

        def hooked(stem_, prm, inputs, root=None):
            units, key = orig(stem_, prm, inputs, root)
            return (units_new if units_new is not None else units), key
        RE.load_s1 = hooked

        def merge_hook(units, R, im, prm, base=None, T=None):
            K = int(units.max())
            uo = np.zeros(K + 1, np.int64)
            if arm == "sam":                              # a unit's dominant object: the object holding >= 80% of its pixels
                M = int(lab.max()) + 1
                kk, kc = np.unique(units.ravel().astype(np.int64) * M + lab.ravel(), return_counts=True)
                area = np.bincount(units.ravel(), minlength=K + 1)
                for u_, o_, c_ in zip(kk // M, kk % M, kc):
                    if o_ > 0 and c_ >= 0.8 * area[u_]:
                        uo[u_] = o_
            return gaec_objveto(units, R, im, prm, base, T, uo, rec)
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
    allowed = (lambda k: False) if arm == "sam_merge_empty" else region
    return dict(arm=arm, stem=stem, differ=differ, unexpected=[k for k in differ if not allowed(k)], w_identical=all(k not in differ for k in W_SET),
                relaxed_sha256=hashlib.sha256(np.ascontiguousarray(run.out.relaxed).tobytes()).hexdigest(), record=rec,
                n_regions=int(len(np.unique(na["group_ids"]))), n_units=int(na["region/s1_units"].max()))


def cmd_bundles(a):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    sn = {s: st for st, s in SRC.jobs_42() + SRC.jobs_38()}
    jobs = [(arm, sn[s], s, str(OUT / "bundles" / arm)) for arm in ("sam_merge_empty", "sam") for s in a.stems]
    with ProcessPoolExecutor(min(6, len(jobs)), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_build_one, jobs))
    ok_empty = all(not r["differ"] for r in res if r["arm"] == "sam_merge_empty")
    ok_sam = all(not r["unexpected"] and r["w_identical"] for r in res if r["arm"] == "sam")
    out = dict(header=HEADER, gate=dict(empty_copy_equals_configuration_3=ok_empty, sam_only_regions_differ=ok_sam, pass_=bool(ok_empty and ok_sam)), rows=res)
    (OUT / "bundles.json").write_text(json.dumps(out, indent=1))
    for r in res:
        print(r["arm"], r["stem"], "unexpected", r["unexpected"], "w same", r["w_identical"], "regions", r["n_regions"], "units", r["n_units"], r["record"])
    print("gate", out["gate"])


# ---------------------------------------------------------------- SAM soft penalty, step 1: logit-AUC gate (no solve)
TROWS = SRC.CODEBASE / "training" / "outputs" / "oracle_headroom" / "rows"


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


def cmd_gate1(a):
    from scipy import ndimage as ndi
    from edge_pipeline import adapters as AD
    from edge_pipeline import cues as CU
    sn = {s: st for st, s in SRC.jobs_42() + SRC.jobs_38()}
    S = {r["id"]: r for r in json.loads((TROWS / "snapshot_60.json").read_text())["rows"]}
    A = {r["id"]: r for r in json.loads((TROWS / "sam_notb_60.json").read_text())["rows"]}
    T = "0.30"
    sel = []
    for i, r in S.items():
        if i not in A or not r[f"elig_{T}"]:
            continue
        if r["kind"] == "m" and r[f"fail_{T}"] and not A[i][f"fail_{T}"]:
            sel.append((i, "fixed_material"))
        elif r["kind"] == "i" and not r[f"fail_{T}"] and A[i][f"fail_{T}"]:
            sel.append((i, "broken_shadow"))
    CS = SRC.OUT / "phase8f" / "cscores"
    out = []
    by_img = {}
    for i, k in sel:
        by_img.setdefault(S[i]["image"], []).append((i, k))
    for s, items in sorted(by_img.items()):
        with np.load(OUT / "partition" / f"{s}.npz") as z:
            B = z["boundary"].astype(bool)
        ev, _, _ = AD.load(sn[s], s)
        lab, _ = CU.contours(ev.get("step.raw"))
        with np.load(CS / f"{s}.npz") as z:
            logit = dict(zip(z["ids"].tolist(), z["logit"].tolist()))
        d, (ir, ic) = ndi.distance_transform_edt(lab == 0, return_indices=True)
        near_c = np.where(d <= 2.0, lab[ir, ic], 0)
        H, W = B.shape
        for i, k in items:
            r = S[i]
            a_ = np.array([r["ay"], r["ax"]], float)
            b_ = np.array([r["by"], r["bx"]], float)
            L = float(np.linalg.norm(b_ - a_))
            t = np.arange(0, L + 1e-9, 0.5)
            pts = np.rint(a_[None] + t[:, None] * (b_ - a_)[None] / max(L, 1e-9)).astype(int)
            pts[:, 0] = np.clip(pts[:, 0], 0, H - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, W - 1)
            on = B[pts[:, 0], pts[:, 1]]
            rec = dict(id=i, image=s, kind=k, set="the 38" if sn[s] == SRC.FRESH_SET else "the 42")
            if not on.any():
                rec["status"] = "no object boundary on segment"
            else:
                j = np.flatnonzero(on)[np.argmin(np.abs(t[on] - L / 2))]
                c = int(near_c[pts[j, 0], pts[j, 1]])
                if c == 0 or c not in logit:
                    rec["status"] = "no step contour within 2 px"
                else:
                    rec.update(status="ok", contour=c, logit=float(logit[c]))
            out.append(rec)

    def auc_ci(rows):
        ok = [r for r in rows if r["status"] == "ok"]
        pos = [r["logit"] for r in ok if r["kind"] == "fixed_material"]
        neg = [r["logit"] for r in ok if r["kind"] == "broken_shadow"]
        imgs = sorted({r["image"] for r in ok})
        rng = np.random.default_rng(0)
        bs = []
        for _ in range(2000):
            pick = rng.choice(imgs, len(imgs), replace=True)
            P_, N_ = [], []
            for im in pick:
                P_ += [r["logit"] for r in ok if r["image"] == im and r["kind"] == "fixed_material"]
                N_ += [r["logit"] for r in ok if r["image"] == im and r["kind"] == "broken_shadow"]
            if P_ and N_:
                bs.append(auc(P_, N_))
        return dict(auc=auc(pos, neg), ci95=np.percentile(bs, [2.5, 97.5]).tolist() if bs else None, n_material=len(pos), n_shadow=len(neg),
                    n_images=len(imgs), median_logit_material=float(np.median(pos)) if pos else None, median_logit_shadow=float(np.median(neg)) if neg else None)
    from collections import Counter as Cn
    res = dict(header=HEADER + " The check reads grader pairs only to evaluate.",
               counts=dict(Cn((r["kind"], r["status"]) for r in out)) and {f"{k} | {st}": v for (k, st), v in Cn((r["kind"], r["status"]) for r in out).items()},
               pooled=auc_ci(out), the_42=auc_ci([r for r in out if r["set"] == "the 42"]), the_38=auc_ci([r for r in out if r["set"] == "the 38"]))
    fl = lambda R: sum(1 for r in R.values() if r["kind"] == "m" and r[f"elig_{T}"] and r[f"fail_{T}"] and r.get(f"bin_{T}") == "full_leak")
    res["full_leaks_60"] = dict(configuration_3=fl(S), sam_regions=fl(A))
    res["gate"] = dict(threshold=0.80, auc=res["pooled"]["auc"], step2_runs=bool(res["pooled"]["auc"] >= 0.80))
    (OUT / "gate1.json").write_text(json.dumps(dict(res, pairs=out), indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


# ---------------------------------------------------------------- SAM soft penalty, step 2
def unit_dominant(units, lab):
    """Per unit id: the object holding >= 80% of its pixels, else 0."""
    K = int(units.max())
    M = int(lab.max()) + 1
    uo = np.zeros(K + 1, np.int64)
    kk, kc = np.unique(units.ravel().astype(np.int64) * M + lab.ravel(), return_counts=True)
    area = np.bincount(units.ravel(), minlength=K + 1)
    for u_, o_, c_ in zip(kk // M, kk % M, kc):
        if o_ > 0 and c_ >= 0.8 * area[u_]:
            uo[u_] = o_
    return uo


def _t_rows(job):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import oracle_headroom as OH
    setname, stem = job
    _, st, _ = OH._build(("frozen", setname, stem, None, 0))
    T = st["T"]
    return stem, np.abs(T[T != 0]).tolist()


def cmd_beta(a):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    sn = {s: st for st, s in SRC.jobs_42() + SRC.jobs_38()}
    train = [s for st, s in SRC.jobs_42() + SRC.jobs_38() if SRC.split_of(s) == "train"]
    with ProcessPoolExecutor(10, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_t_rows, [(sn[s], s) for s in train]))
    allT = np.concatenate([np.asarray(v) for _, v in res])
    b = dict(zip(("b50", "b75", "b90", "b95"), np.percentile(allT, [50, 75, 90, 95]).tolist()))
    out = dict(header=HEADER, n_rows=int(len(allT)), n_images=len(res), beta=b)
    (OUT / "beta.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def _soft_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import regions as RE
    from edge_pipeline import regions_v5 as R5
    from edge_pipeline import writer as WR
    arm, beta, setname, stem, out_dir = job
    R5.CSCORES = SRC.OUT / "phase8f" / "cscores"
    units_new = np.load(OUT / "s1" / f"{stem}.npz")["units"].astype(np.int32)
    lab = np.load(OUT / "partition" / f"{stem}.npz")["label"]
    rec = {}
    if not hasattr(RE, "_orig_load_s1"):                  # always wrap the original (a pool worker runs several jobs)
        RE._orig_load_s1 = RE.load_s1
    orig_s1 = RE._orig_load_s1

    def hooked_s1(stem_, prm, inputs, root=None):
        units, key = orig_s1(stem_, prm, inputs, root)
        return units_new, key
    RE.load_s1 = hooked_s1
    if not hasattr(R5, "_orig_step_logit_term"):
        R5._orig_step_logit_term = R5.step_logit_term
    orig_t = R5._orig_step_logit_term

    def hooked_t(units, R, extra, sha):
        T, info = orig_t(units, R, extra, sha)
        uo = unit_dominant(units, lab)
        ou, ov = uo[R[:, 0].astype(np.int64)], uo[R[:, 1].astype(np.int64)]
        differ = (ou > 0) & (ov > 0) & (ou != ov)
        rec.update(rows=int(len(R)), rows_penalised=int(differ.sum()), beta=float(beta))
        rec["_R"], rec["_differ"] = R[:, :2].copy(), differ.copy()
        return T + beta * differ, info
    R5.step_logit_term = hooked_t
    cfg = CF.load(C3CFG)
    run = PL.run(cfg, setname, stem)
    b = WR.bundle_from_run(run, cfg, created=CREATED)
    b.write(out_dir)
    with np.load(Path(out_dir) / f"{stem}.npz") as z:
        na = {k: z[k] for k in z.files}
    with np.load(C3B / f"{stem}.npz") as z:
        oa = {k: z[k] for k in z.files}
    same = lambda k: k in na and k in oa and na[k].dtype == oa[k].dtype and na[k].shape == oa[k].shape and na[k].tobytes() == oa[k].tobytes()
    differ_k = sorted(k for k in set(na) | set(oa) if not same(k))
    region = lambda k: k.startswith("region/") or k == "group_ids"
    s1n, s2n = na["region/s1_units"], na["region/s2"]
    K = int(s1n.max())
    reg = np.zeros(K + 1, np.int64)
    reg[s1n.ravel()] = s2n.ravel()
    Rr, dif = rec.pop("_R"), rec.pop("_differ")
    merged = reg[Rr[:, 0]] == reg[Rr[:, 1]]
    rec.update(penalised_rows_merged=int((dif & merged).sum()), penalised_rows_split=int((dif & ~merged).sum()))
    return dict(arm=arm, stem=stem, unexpected=[k for k in differ_k if not region(k)], w_identical=all(k not in differ_k for k in W_SET),
                n_regions=int(len(np.unique(na["group_ids"]))), n_units=K, record=rec, px_in_object=float((lab > 0).mean()))


def cmd_soft(a):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    sn = {s: st for st, s in SRC.jobs_42() + SRC.jobs_38()}
    B = json.loads((OUT / "beta.json").read_text())["beta"]
    betas = {"soft_b0": 0.0, **{f"soft_{k}": v for k, v in B.items()}}
    if (OUT / "betastar.json").exists():
        betas["soft_bstar"] = json.loads((OUT / "betastar.json").read_text())["beta_star"]
    arms = a.arms or list(betas)
    jobs = [(arm, betas[arm], sn[s], s, str(OUT / "bundles" / arm)) for arm in arms for s in a.stems]
    with ProcessPoolExecutor(min(10, len(jobs)), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_soft_one, jobs))
    gate = all(not r["unexpected"] and r["w_identical"] for r in res)
    out = dict(header=HEADER, betas=betas, gate_only_regions_differ=gate, rows=res)
    (OUT / f"soft_{a.tag}.json").write_text(json.dumps(out, indent=1))
    for r in res:
        print(r["arm"], r["stem"], "regions", r["n_regions"], "unexpected", r["unexpected"], r["record"])
    print("gate", gate)


def _rows_one(job):
    """SAM-S1 units, configuration 3's merger inputs (no penalty): per RAG row (u, v, A, R, T, c)."""
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import regions as RE
    from edge_pipeline import regions_v5 as R5
    setname, stem = job
    R5.CSCORES = SRC.OUT / "phase8f" / "cscores"
    units_new = np.load(OUT / "s1" / f"{stem}.npz")["units"].astype(np.int32)
    if not hasattr(RE, "_orig_load_s1"):
        RE._orig_load_s1 = RE.load_s1
    if not hasattr(RE, "_orig_merge_gaec"):
        RE._orig_merge_gaec = RE.merge_gaec
    o1, om = RE._orig_load_s1, RE._orig_merge_gaec
    cap = {}

    def h1(stem_, prm, inputs, root=None):
        u, k = o1(stem_, prm, inputs, root)
        return units_new, k

    def hm(units, R, im, prm, base=None, T=None):
        AR = RE.gaec_weights(R, base if base is not None else RE.unit_stats(units, im, prm), prm, T)
        cap.update(R=R[:, :2].copy(), AR=AR.copy(), beta=prm.beta, gamma=prm.score_gamma, units=units.copy())
        return om(units, R, im, prm, base, T)
    RE.load_s1, RE.merge_gaec = h1, hm
    PL.run(CF.load(C3CFG), setname, stem)
    AR = cap["AR"]
    T = AR[:, 2] if AR.shape[1] > 2 else np.zeros(len(AR))
    c = AR[:, 0] - cap["beta"] * AR[:, 1] - cap["gamma"] * T
    return stem, dict(R=cap["R"], c=c, gamma=cap["gamma"], units=cap["units"])


def cmd_betastar(a):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    G = json.loads((OUT / "gate1.json").read_text())["pairs"]
    S = {r["id"]: r for r in json.loads((TROWS / "snapshot_60.json").read_text())["rows"]}
    use = [g for g in G if g["status"] != "no object boundary on segment"]
    sn = {s: st for st, s in SRC.jobs_42() + SRC.jobs_38()}
    stems = sorted({g["image"] for g in use})
    with ProcessPoolExecutor(10, mp_context=multiprocessing.get_context("spawn")) as ex:
        RW = dict(ex.map(_rows_one, [(sn[s], s) for s in stems]))
    recs = []
    for g in use:
        s = g["image"]
        r = S[g["id"]]
        W_ = RW[s]
        units = W_["units"]
        H, W = units.shape
        with np.load(OUT / "partition" / f"{s}.npz") as z:
            B = z["boundary"].astype(bool)
        a_ = np.array([r["ay"], r["ax"]], float)
        b_ = np.array([r["by"], r["bx"]], float)
        L = float(np.linalg.norm(b_ - a_))
        t = np.arange(0, L + 1e-9, 0.5)
        pts = np.rint(a_[None] + t[:, None] * (b_ - a_)[None] / max(L, 1e-9)).astype(int)
        pts[:, 0] = np.clip(pts[:, 0], 0, H - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, W - 1)
        on = B[pts[:, 0], pts[:, 1]]
        j = np.flatnonzero(on)[np.argmin(np.abs(t[on] - L / 2))]
        uu = units[pts[:, 0], pts[:, 1]]
        ch = np.flatnonzero(uu[1:] != uu[:-1])
        rec = dict(id=g["id"], image=s, kind=g["kind"], set=g["set"])
        if not len(ch):
            rec["status"] = "no unit crossing"
        else:
            k = ch[np.argmin(np.abs(t[ch] + 0.25 - t[j]))]
            if abs(t[k] + 0.25 - t[j]) > 2.0:
                rec["status"] = "no unit crossing within 2 px"
            else:
                u, v = sorted((int(uu[k]), int(uu[k + 1])))
                idx = np.flatnonzero((W_["R"][:, 0] == u) & (W_["R"][:, 1] == v))
                if not len(idx):
                    rec["status"] = "crossing not a RAG row"
                else:
                    c = float(W_["c"][idx[0]])
                    rec.update(status="ok", c=c, beta_needed=max(0.0, c / W_["gamma"]))
        recs.append(rec)
    ok = [r for r in recs if r["status"] == "ok"]
    m = np.array([r["beta_needed"] for r in ok if r["kind"] == "fixed_material"])
    sh = np.array([r["beta_needed"] for r in ok if r["kind"] == "broken_shadow"])
    cand = np.unique(np.concatenate([[0.0], m, sh]))
    obj = np.array([(m <= b).mean() - (sh <= b).mean() for b in cand])
    k = int(np.flatnonzero(obj == obj.max())[0])
    from collections import Counter as Cn
    out = dict(header=HEADER + " beta* reads grader pairs on train only, to choose one scalar.",
               beta_star=float(cand[k]), objective=float(obj[k]), blocked_material=float((m <= cand[k]).mean()), blocked_shadow=float((sh <= cand[k]).mean()),
               n_material=int(len(m)), n_shadow=int(len(sh)), counts={f"{a_} | {b_}": v for (a_, b_), v in Cn((r["kind"], r["status"]) for r in recs).items()},
               at_49_5=dict(blocked_material=float((m <= 49.5).mean()), blocked_shadow=float((sh <= 49.5).mean())),
               median_beta_needed=dict(material=float(np.median(m)), shadow=float(np.median(sh))))
    (OUT / "betastar.json").write_text(json.dumps(dict(out, rows=recs), indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


# ---------------------------------------------------------------- logit-gated SAM veto
def cmd_tgate(a):
    G = json.loads((OUT / "gate1.json").read_text())["pairs"]
    use = [g for g in G if g["status"] != "no object boundary on segment"]
    m = [g.get("logit") for g in use if g["kind"] == "fixed_material"]
    sh = [g.get("logit") for g in use if g["kind"] == "broken_shadow"]
    vet = lambda L, t: np.mean([(x is None) or (x >= t) for x in L])
    cand = sorted({x for x in m + sh if x is not None})
    obj = [vet(m, t) - vet(sh, t) for t in cand]
    best = max(obj)
    tJ = min(t for t, o in zip(cand, obj) if o == best)
    ok85 = [t for t in cand if vet(m, t) >= 0.85]
    t85 = max(ok85)
    out = dict(header=HEADER + " t is chosen from step-1 boundaries (grader pairs, train only).",
               n_material=len(m), n_shadow=len(sh), material_without_logit=sum(x is None for x in m), shadow_without_logit=sum(x is None for x in sh),
               t_J=tJ, at_t_J=dict(material_vetoed=vet(m, tJ), shadow_vetoed=vet(sh, tJ), objective=best),
               t_85=t85, at_t_85=dict(material_vetoed=vet(m, t85), shadow_vetoed=vet(sh, t85), objective=vet(m, t85) - vet(sh, t85)))
    (OUT / "tgate.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def row_logits(units, R, raw, logits):
    """Per RAG row: (sum, count) of the frozen logit over its Γ pixels that have a step contour within 2 px."""
    from scipy import ndimage as ndi
    from edge_pipeline import cues as CU
    from edge_pipeline import regions as RE
    lab, _ = CU.contours(raw)
    T = RE.gamma_triples(units)
    uv, inv = np.unique(T[:, :2], axis=0, return_inverse=True)
    inv = inv.ravel()
    if not np.array_equal(uv, R[:, :2]):
        raise ValueError("Γ edges differ from the RAG")
    if (lab > 0).any():
        d, (ir, ic) = ndi.distance_transform_edt(lab == 0, return_indices=True)
        near_c = np.where(d <= 2.0, lab[ir, ic], 0).ravel()
    else:
        near_c = np.zeros(units.size, np.int64)
    K = int(lab.max()) + 1
    lv = np.full(K, np.nan)
    for c, v in logits.items():
        if c < K:
            lv[c] = v
    c = near_c[T[:, 2]]
    val = np.where(c > 0, lv[np.clip(c, 0, K - 1)], np.nan)
    ok = np.isfinite(val)
    lsum = np.bincount(inv[ok], weights=val[ok], minlength=len(R))
    lcnt = np.bincount(inv[ok], minlength=len(R)).astype(float)
    return lsum, lcnt


def gaec_logitveto(units, R, im, prm, base=None, T=None, unit_obj=None, lsum=None, lcnt=None, t=np.inf, rec=None):
    """regions.merge_gaec, line for line, plus the object veto lifted when the shared boundary's mean logit < t."""
    import heapq
    from edge_pipeline import regions as RE
    K = int(units.max())
    st = dict(base) if base is not None else RE.unit_stats(units, im, prm)
    AR = RE.gaec_weights(R, st, prm, T)
    AR = np.c_[AR, lsum, lcnt]
    adj = {k: {} for k in range(1, K + 1)}
    for (u, v), row in zip(R[:, :2], AR):
        u, v = int(u), int(v)
        adj[u][v] = list(row)
        adj[v][u] = adj[u][v]
    if T is None:
        cost = lambda e: e[0] - prm.beta * e[1]
    else:
        cost = lambda e: e[0] - prm.beta * e[1] - prm.score_gamma * e[2]
    obj = {k: ({int(unit_obj[k])} if unit_obj[k] > 0 else set()) for k in range(1, K + 1)}
    vetoed, lifted, pairs_vetoed = 0, 0, set()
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
        if obj[a] and obj[b] and obj[a] != obj[b]:
            e = adj[a][b]
            if e[4] > 0 and e[3] / e[4] < t:
                lifted += 1
            else:
                vetoed += 1
                pairs_vetoed.add((a, b))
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
        obj[keep_r] |= obj.pop(drop_r)
        del ver[drop_r]
        ver[keep_r] += 1
        for x in sorted(adj[keep_r]):
            c = cost(adj[keep_r][x])
            if c > 0:
                lo_, hi_ = min(keep_r, x), max(keep_r, x)
                heapq.heappush(heap, (-c, lo_, hi_, ver[lo_], ver[hi_]))
    if rec is not None:
        rec.update(vetoed_pops=vetoed, vetoed_region_pairs=len(pairs_vetoed), lifted_by_gate=lifted)
    return rep, np.array(log, np.float64).reshape(-1, 5), dict(merge=len(log), cannot_link=0, appearance_veto=0)


def _lg_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import adapters as AD
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import regions as RE
    from edge_pipeline import regions_v5 as R5
    from edge_pipeline import writer as WR
    arm, t, setname, stem, out_dir = job
    R5.CSCORES = SRC.OUT / "phase8f" / "cscores"
    units_new = np.load(OUT / "s1" / f"{stem}.npz")["units"].astype(np.int32)
    lab = np.load(OUT / "partition" / f"{stem}.npz")["label"]
    ev, _, _ = AD.load(setname, stem)
    raw = ev.get("step.raw")
    with np.load(R5.CSCORES / f"{stem}.npz") as z:
        logits = dict(zip(z["ids"].tolist(), z["logit"].tolist()))
    rec = {}
    if not hasattr(RE, "_orig_load_s1"):
        RE._orig_load_s1 = RE.load_s1
    o1 = RE._orig_load_s1

    def h1(stem_, prm, inputs, root=None):
        u, k = o1(stem_, prm, inputs, root)
        return units_new, k

    def hm(units, R, im, prm, base=None, T=None):
        uo = unit_dominant(units, lab)
        ls, lc = row_logits(units, R, raw, logits)
        return gaec_logitveto(units, R, im, prm, base, T, uo, ls, lc, t, rec)
    RE.load_s1, RE.merge_gaec = h1, hm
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
    return dict(arm=arm, t=t, stem=stem, unexpected=[k for k in differ if not region(k)], w_identical=all(k not in differ for k in W_SET),
                n_regions=int(len(np.unique(na["group_ids"]))), record=rec, sha256=file_sha256(Path(out_dir) / f"{stem}.npz"))


def cmd_lgveto(a):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    sn = {s: st for st, s in SRC.jobs_42() + SRC.jobs_38()}
    tg = json.loads((OUT / "tgate.json").read_text())
    ts = {"lg_inf": float("inf"), "lg_ninf": float("-inf"), "lg_tJ": tg["t_J"], "lg_t85": tg["t_85"]}
    arms = a.arms or list(ts)
    jobs = [(arm, ts[arm], sn[s], s, str(OUT / "bundles" / arm)) for arm in arms for s in a.stems]
    with ProcessPoolExecutor(min(10, len(jobs)), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_lg_one, jobs))
    gates = dict(only_regions_differ=all(not r["unexpected"] and r["w_identical"] for r in res))
    ref = {"lg_inf": "sam", "lg_ninf": "soft_b0"}
    for arm, rd in ref.items():
        rows = [r for r in res if r["arm"] == arm]
        if rows:
            gates[f"{arm}_equals_{rd}"] = all(r["sha256"] == file_sha256(OUT / "bundles" / rd / f"{r['stem']}.npz") for r in rows)
    out = dict(header=HEADER, t=ts, gates=gates, rows=res)
    (OUT / f"lgveto_{a.tag}.json").write_text(json.dumps(out, indent=1, default=float))
    for r in res:
        print(r["arm"], r["stem"], "regions", r["n_regions"], "unexpected", r["unexpected"], r["record"])
    print("gates", gates)


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["step0", "partition", "bundles", "gate1", "beta", "soft", "betastar", "tgate", "lgveto"])
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--tag", default="smoke")
    ap.add_argument("--stems", nargs="*", default=list(SMOKE))
    a = ap.parse_args()
    dict(step0=cmd_step0, partition=cmd_partition, bundles=cmd_bundles, gate1=cmd_gate1, beta=cmd_beta, soft=cmd_soft, betastar=cmd_betastar, tgate=cmd_tgate, lgveto=cmd_lgveto)[a.cmd](a)


if __name__ == "__main__":
    main()
