#!/usr/bin/env python3
"""Severe material failures under the logit-gated veto (METRICS.md "Severe material failures under the logit-gated
veto"): ANALYSIS of existing train solves (grader pairs used to select and describe). No solve, no rebuild.

    edge_pipeline/run.sh tools/severe_lg.py classify [--workers 8]

For every grader material pair failing at tau* 0.30 under t_J (rows/lg_tJ_60.json; severe = min(nL/nI, 1) >= 0.5):
the survival reason (S1-internal / no SAM separation / gated through / separated but leaking / other) from the lg_tJ
bundle's S1 units, group_ids and a replay of its merge log, plus the context columns that live on the edge side
(objects, sub-floor flag, clutter bin, glossy, set, depth step). Writes outputs/sam_regions/severe_lg/pairs.json.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402
import sam_regions as SR  # noqa: E402

HEADER = "ANALYSIS of existing train solves (grader pairs used to select and describe)."
OUT = SRC.OUT / "sam_regions" / "severe_lg"
BUN = SRC.OUT / "sam_regions" / "bundles" / "lg_tJ"
ROWS = SRC.CODEBASE / "training" / "outputs" / "oracle_headroom" / "rows"
PREP = PP.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs"
R8G = PREP / "phase8g" / "records"
F8O = PREP / "phase8o" / "features"
RES8O = PREP / "phase8o" / "results.json"
SPLIT100 = SRC.CODEBASE / "metrics" / "splits" / "split100.json"
FLOOR = 0.001
REASONS = ("s1_internal", "no_sam_separation", "gated_through", "separated_but_leaking", "other")


def leak(r):
    return min(r["nL"] / r["nI"], 1.0)


def replay(units, gid, mlog, rag, lsum, lcnt, unit_obj, watch):
    """Replay the merge log on the S1 units. Returns (partition_equal, lifted list, {pair key: join record})."""
    K = int(units.max())
    rep = np.arange(K + 1)
    members = {k: [k] for k in range(1, K + 1)}
    obj = {k: ({int(unit_obj[k])} if unit_obj[k] > 0 else set()) for k in range(1, K + 1)}
    adj = {k: {} for k in range(1, K + 1)}
    for (u, v), s, c in zip(rag[:, :2], lsum, lcnt):
        u, v = int(u), int(v)
        adj[u][v] = [float(s), float(c)]
        adj[v][u] = adj[u][v]
    lifted, joined = [], {}
    for step, a, b, _, oc in mlog:
        a, b = int(a), int(b)
        if oc != 0:
            raise SystemExit(f"merge log outcome {oc} (expected only merges)")
        e = adj[a].get(b, [0.0, 0.0])
        is_lift = bool(obj[a] and obj[b] and obj[a] != obj[b])
        ml = e[0] / e[1] if e[1] > 0 else None
        if is_lift:
            lifted.append(dict(step=int(step), mean_logit=ml, objs=[sorted(obj[a]), sorted(obj[b])]))
        keep_r, drop_r = min(a, b), max(a, b)
        del adj[keep_r][drop_r]
        for x, f in adj.pop(drop_r).items():
            if x == keep_r:
                continue
            del adj[x][drop_r]
            if x in adj[keep_r]:
                g = adj[keep_r][x]
                g[0] += f[0]
                g[1] += f[1]
            else:
                adj[keep_r][x] = list(f)
                adj[x][keep_r] = adj[keep_r][x]
        members[keep_r] += members.pop(drop_r)
        for m in members[keep_r]:
            rep[m] = keep_r
        obj[keep_r] |= obj.pop(drop_r)
        for k, (ua, ub) in watch.items():
            if k not in joined and rep[ua] == rep[ub]:
                joined[k] = dict(step=int(step), lifted=is_lift, mean_logit=ml)
    part = rep[units]
    pairs = set(zip(part.ravel().tolist(), gid.ravel().tolist()))
    equal = len(pairs) == len(np.unique(part)) == len(np.unique(gid))
    return bool(equal), lifted, joined


def _one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import adapters as AD
    from edge_pipeline import regions_v5 as R5
    setname, stem, rows, t_J = job
    with np.load(BUN / f"{stem}.npz") as z:
        units = z["region/s1_units"].astype(np.int64)
        gid = z["group_ids"]
        mlog = z["region/merge_log"]
        rag = z["region/rag"]
    s1_same = bool(np.array_equal(units, np.load(SRC.OUT / "sam_regions" / "s1" / f"{stem}.npz")["units"]))
    lab = np.load(SRC.OUT / "sam_regions" / "partition" / f"{stem}.npz")["label"]
    uo = SR.unit_dominant(units, lab)
    ev, _, _ = AD.load(setname, stem)
    raw = ev.get("step.raw")
    Dn = np.asarray(ev.get("geom.D"), np.float64)
    with np.load(SRC.OUT / "phase8f" / "cscores" / f"{stem}.npz") as z:
        logits = dict(zip(z["ids"].tolist(), z["logit"].tolist()))
    ls, lc = SR.row_logits(units, rag, raw, logits)
    H, W = units.shape
    watch = {}
    for r in rows:
        A, B = (r["ay"], r["ax"]), (r["by"], r["bx"])
        if units[A] != units[B]:
            watch[r["id"]] = (int(units[A]), int(units[B]))
    equal, lifted, joined = replay(units, gid, mlog, rag, ls, lc, uo, watch)
    D = SR.load_dump(stem)
    small = np.flatnonzero(D["areas"] < FLOOR * H * W)

    def in_mask(j, y, x):
        i = y * W + x
        return bool((D["masks"][j][i // 8] >> (7 - i % 8)) & 1)
    h, w = Dn.shape
    out = []
    for r in rows:
        A, B = (r["ay"], r["ax"]), (r["by"], r["bx"])
        ua, ub = int(units[A]), int(units[B])
        oa, ob = int(uo[ua]), int(uo[ub])
        same_region = bool(gid[A] == gid[B])
        sub = [int(j) for j in small if in_mask(j, *A) != in_mask(j, *B)]
        j = joined.get(r["id"])
        if ua == ub:
            reason = "s1_internal"
        elif oa == 0 or ob == 0 or oa == ob:
            reason = "no_sam_separation"
        elif same_region and j is not None and j["lifted"]:
            reason = "gated_through"
        elif not same_region:
            reason = "separated_but_leaking"
        else:
            reason = "other"
        dA = Dn[A[0] * h // H, A[1] * w // W]
        dB = Dn[B[0] * h // H, B[1] * w // W]
        dstep = float(abs(np.log(dA) - np.log(dB))) if np.isfinite(dA) and np.isfinite(dB) and dA > 0 and dB > 0 else None
        out.append(dict(id=r["id"], image=stem, reason=reason, unit_a=ua, unit_b=ub, obj_unit_a=oa, obj_unit_b=ob,
                        obj_px_a=int(lab[A]), obj_px_b=int(lab[B]), same_final_region=same_region,
                        subfloor_masks=len(sub), join=j, depth_step=dstep, depth_a=float(dA), depth_b=float(dB)))
    lt = [x for x in lifted if x["mean_logit"] is None or not x["mean_logit"] < t_J]
    return dict(stem=stem, s1_equals_sam_s1=s1_same, replay_equals_group_ids=equal, n_lifted=len(lifted),
                lifted_not_below_t=len(lt), n_small_masks=int(len(small)), pairs=out)


def cmd_classify(a):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    t_J = json.loads((SRC.OUT / "sam_regions" / "tgate.json").read_text())["t_J"]
    lg = {r["stem"]: r["record"]["lifted_by_gate"] for r in json.loads((SRC.OUT / "sam_regions" / "lgveto_train60.json").read_text())["rows"]
          if r["arm"] == "lg_tJ"}
    R = json.loads((ROWS / "lg_tJ_60.json").read_text())
    fail = [r for r in R["rows"] if r["kind"] == "m" and r["elig_0.30"] and r["fail_0.30"]]
    sn = {s: st for st, s in SRC.jobs_42() + SRC.jobs_38()}
    jobs = [(sn[s], s, [r for r in fail if r["image"] == s], t_J) for s in R["stems"]]
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_one, jobs))
    # context joins
    P5 = json.loads((SRC.OUT / "sizing" / "records.json").read_text())
    cls = {(x["stem"], "t=" + str(r["t"])): r["cls"] for x in P5 for r in x["recs"] if r["type"] == "m"}
    set_of = {x["stem"]: ("the 38" if x["set"] == "draw54" else "the 42") for x in P5}
    glossy = {r["stem"]: bool(r.get("glossy_pool")) for r in json.loads(SPLIT100.read_text())["images"]}
    res8o = json.loads(RES8O.read_text())
    man_ok = file_sha256(F8O / "manifest.json") == res8o["feature_manifest_sha256"]
    man = json.loads((F8O / "manifest.json").read_text())
    cut = float(res8o["part2b"]["cuts"]["primary"])
    by_id = {r["id"]: r for r in fail}
    pairs = []
    feat_ok = True
    for x in res:
        s = x["stem"]
        if file_sha256(F8O / f"{s}.json") != man[s]:
            feat_ok = False
        F = json.loads((F8O / f"{s}.json").read_text())["contours"]
        g8 = {"t=" + p["t"]: p for p in json.loads((R8G / f"{s}.json").read_text())["pairs"]}
        for p in x["pairs"]:
            r = by_id[p["id"]]
            cid = (g8.get(p["id"]) or {}).get("cid")
            cv = F.get(str(cid), {}).get("clutter") if cid else None
            cv = float(cv) if cv is not None and np.isfinite(cv) else None
            p.update(nI=r["nI"], nL=r["nL"], leak=leak(r), severe=bool(leak(r) >= 0.5), bin=r["bin_0.30"],
                     cls=cls.get((s, p["id"]), "missing"), lightness=cls.get((s, p["id"])) == "lightness",
                     set=set_of[s], glossy=glossy[s], cid=cid, clutter=cv,
                     clutter_bin=("no contour" if not cid else "no value" if cv is None else "cluttered" if (cv >= cut and cv > 0) else "not cluttered"),
                     length_px=float(np.hypot(r["bx"] - r["ax"], r["by"] - r["ay"])), ax=r["ax"], ay=r["ay"], bx=r["bx"], by=r["by"])
            pairs.append(p)
    gates = dict(s1_equals_sam_s1=all(x["s1_equals_sam_s1"] for x in res),
                 replay_equals_group_ids=all(x["replay_equals_group_ids"] for x in res),
                 lifted_equals_record=all(x["n_lifted"] == lg[x["stem"]] for x in res),
                 lifted_below_t_J=all(x["lifted_not_below_t"] == 0 for x in res),
                 phase8o_manifest=bool(man_ok and feat_ok), phase5_join=all(p["cls"] != "missing" for p in pairs))
    per_image = {x["stem"]: dict(n_lifted=x["n_lifted"], record=lg[x["stem"]], replay_equals_group_ids=x["replay_equals_group_ids"],
                                 n_small_masks=x["n_small_masks"]) for x in res}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pairs.json").write_text(json.dumps(dict(header=HEADER, t_J=t_J, floor=FLOOR, clutter_cut=cut, gates=gates,
                                                    per_image=per_image, pairs=pairs), indent=1, default=float))
    print("gates", gates)
    print("failing m", len(pairs), "severe", sum(p["severe"] for p in pairs), "sha256", file_sha256(OUT / "pairs.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("classify",))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"classify": cmd_classify}[a.cmd](a)


if __name__ == "__main__":
    main()
