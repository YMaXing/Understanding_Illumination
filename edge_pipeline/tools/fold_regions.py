#!/usr/bin/env python3
"""Folds as material-region boundaries, Stage 2 (METRICS.md "Folds (convex / concave) as material-region boundaries on top
of the region candidate"). Metrics env:

    edge_pipeline/run.sh tools/fold_regions.py time1 [--stem S]     # one image, one arm, timed
    edge_pipeline/run.sh tools/fold_regions.py build [--workers 12] [--arms ...]
    edge_pipeline/run.sh tools/fold_regions.py eval

Base = the region candidate (alpha rule + depth_edges_bound_regions, the combined-region arm's work folders and depth-on
configs). Each arm ORs a fold (or Laplacian) boundary mask into the occlusion mask pipeline.region_inputs hands the builder,
in this process only. Bundles go to outputs/fold_regions/<arm>/<stem>/.
"""

import argparse
import json
import multiprocessing
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import combined_region as CR
import region_sweep as RS
import region_sweep_eval as RSE
from edge_pipeline import sources as SRC

OUT = SRC.OUT / "fold_regions"
FS = RS.IE / "outputs" / "fold_sign"
GEOM = RS.IE / "outputs" / "cbase_p1" / "step6" / "inputs" / "geom"


def chosen():
    return json.loads((FS / "stage1.json").read_text())["choice"]["chosen"]


def arms():
    a = [f"{c}_t{t}_g{g}" for c in ("concave", "convex", "all") for t in (0.25, 0.5) for g in ("none", 1, 2)]
    return a + [f"lap_t{t}" for t in (0.25, 0.5)]


def boundary_grid(stem, arm):
    z = np.load(GEOM / f"{stem}.npz")
    depth = z["depth_w_net"].astype(np.float32) < 0.5
    p = arm.split("_")
    t = float(p[1][1:])
    if p[0] == "lap":
        return (z["laplacian_w_net"].astype(np.float32) < t) & ~depth & ~(z["fold_w_net"].astype(np.float32) < 0.5)
    fold = (z["fold_w_net"].astype(np.float32) < t) & ~depth
    sign = np.load(FS / "maps" / f"{stem}.npz")[chosen()]
    if p[0] == "concave":
        fold &= sign == 1
    elif p[0] == "convex":
        fold &= sign == 2
    return fold


def build_one(job):
    import cv2
    cv2.setNumThreads(1)
    setname, stem, arm_list = job
    import e2e_optimum as EO
    from edge_pipeline import pipeline as PL
    from edge_pipeline import regions as RE
    a = CR.alpha()
    W = CR.ROOT0(1.5 if a[stem] < CR.AC else 3.43) / stem
    P = EO.paths(W, stem, "cfg3")
    cfgp = W / "cfg_depth_default.yaml"
    if "depth_edges_bound_regions: true" not in cfgp.read_text():
        raise SystemExit(f"{cfgp}: not a depth-on config")
    orig = PL.region_inputs
    T = {}
    for arm in arm_list:
        bg = boundary_grid(stem, arm)
        gate = None if "_g" not in arm or arm.endswith("_gnone") else float(arm.split("_g")[1])

        def ri(setname_, stem_, ev, g, prm, _bg=bg, _gate=gate):
            im, mat, occ, sky = orig(setname_, stem_, ev, g, prm)
            b = RE.upsample_nearest(_bg, g.shape)
            if _gate is not None:
                b = b & (ev.get("mat.fine_Dmu").astype(np.float32) >= _gate)
            return im, mat, occ | b, sky
        PL.region_inputs = ri
        t0 = time.time()
        EO.build(P, stem, setname, cfgp, OUT / arm / stem, EO.CREATED_C3)
        T[arm] = time.time() - t0
    PL.region_inputs = orig
    return stem, T


def time1(stem):
    RS.links()
    n = next(n for n, s in RS.jobs() if s == stem)
    t0 = time.time()
    _, T = build_one((n, stem, ["all_t0.5_gnone"]))
    print(f"one build {T} s; wall incl. imports {time.time() - t0:.1f} s; estimate 20 arms x 80 images / 12 workers = "
          f"{list(T.values())[0] * 20 * 80 / 12 / 60:.0f} min")


def build(workers, arm_list):
    RS.links()
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(build_one, [(n, s, arm_list) for n, s in RS.jobs()]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "timing.json").write_text(json.dumps(dict(wall_s=time.time() - t0, per_image=res), indent=1))
    print(f"built {len(arm_list)} arms on {len(res)} images in {(time.time() - t0) / 60:.1f} min")


def evaluate():
    J = RS.jobs()
    a = CR.alpha()
    split = {s: SRC.split_of(s) for _, s in J}
    A = {"frozen": lambda s: CR.ROOT0(3.43) / s / "bundle" / f"{s}.npz",
         "candidate": lambda s: CR.ROOT0(1.5 if a[s] < CR.AC else 3.43) / s / "bundle_depth_default" / f"{s}.npz"}
    for arm in arms():
        A[arm] = (lambda ar: lambda s: OUT / ar / s / f"{s}.npz")(arm)
    A = {k: f for k, f in A.items() if all(f(s).exists() for _, s in J)}
    fold_flag = {}
    for line in open(FS / "pairs.jsonl"):
        r = json.loads(line)
        fold_flag[(r["image"], r["id"])] = (r["fold"], r["depth"])
    by, nreg = {}, {}
    for n, s in J:
        txt = subprocess.run(["git", "show", f"{SRC.ANNOTATIONS_TAG}:metrics/annotations/{s}.json"], cwd=RS.CODEBASE, check=True,
                             capture_output=True, text=True).stdout
        pairs = [p for p in json.loads(txt)["pairs"] if RSE.kind(p)]
        G = {}
        nreg[s] = {}
        for k, f in A.items():
            with np.load(f(s)) as z:
                G[k] = z["group_ids"]
            nreg[s][k] = int(len(np.unique(G[k])))
        by[s] = [dict(image=s, id=p["id"], kind=RSE.kind(p), mx=(p["A"]["x"] + p["B"]["x"]) / 2, my=(p["A"]["y"] + p["B"]["y"]) / 2,
                      fold=fold_flag.get((s, p["id"]), (False, False))[0], depth=fold_flag.get((s, p["id"]), (False, False))[1],
                      ax=p["A"]["x"], ay=p["A"]["y"], bx=p["B"]["x"], by=p["B"]["y"],
                      same={k: RSE.patch_label(G[k], p["A"]["x"], p["A"]["y"], p["A"]["r"]) == RSE.patch_label(G[k], p["B"]["x"], p["B"]["y"], p["B"]["r"])
                            for k in A}) for p in pairs]
    s42 = [s for n, s in J if n != "draw54"]
    s38 = [s for n, s in J if n == "draw54"]
    allst = s42 + s38
    val = [s for s in allst if split[s] == "val"]
    scopes = {"train": [s for s in allst if split[s] == "train"], "val_without_084": [s for s in val if s != "taiwei_cui_084"], "val": val,
              "the42": s42, "the38": s38}
    sense = {"m": "sep", "b": "sep", "i": "tog", "s_lit": "tog", "s_shadow": "tog", "d_same": "tog"}
    vo = lambda r, k: (not r["same"][k]) if sense[r["kind"]] == "sep" else r["same"][k]

    def net(k, ref, stems, sel=lambda r: True, mkinds=("m",)):
        idx = np.random.default_rng(0).integers(0, len(stems), (2000, len(stems)))
        dm = np.array([sum(r["kind"] in mkinds and sel(r) for r in by[s]) for s in stems], float)
        di = np.array([sum(r["kind"] == "i" and sel(r) for r in by[s]) for s in stems], float)
        a_ = np.array([sum(r["kind"] in mkinds and sel(r) and (vo(r, k) - vo(r, ref)) for r in by[s]) for s in stems], float)
        b_ = np.array([sum(r["kind"] == "i" and sel(r) and (vo(r, k) - vo(r, ref)) for r in by[s]) for s in stems], float)
        bs = a_[idx].sum(1) / np.maximum(dm[idx].sum(1), 1e-12) + b_[idx].sum(1) / np.maximum(di[idx].sum(1), 1e-12)
        return dict(v=float(a_.sum() / max(dm.sum(), 1e-12) + b_.sum() / max(di.sum(), 1e-12)), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                    d_sep=float(a_.sum() / max(dm.sum(), 1e-12)), d_tog=float(b_.sum() / max(di.sum(), 1e-12)), n_sep=int(dm.sum()), n_i=int(di.sum()))

    res = dict(chosen=chosen(), arms=list(A), scopes=scopes, region={})
    for k in A:
        e = {}
        for sc, st in scopes.items():
            idx = np.random.default_rng(0).integers(0, len(st), (2000, len(st)))
            x = {}
            for kd in sense:
                den = np.array([sum(r["kind"] == kd for r in by[s]) for s in st], float)
                num = np.array([sum(r["kind"] == kd and vo(r, k) for r in by[s]) for s in st], float)
                x[kd] = RSE.share_ci(num, den, idx)
            x["net_vs_candidate"] = net(k, "candidate", st) if "candidate" in A else None
            x["net_vs_frozen"] = net(k, "frozen", st)
            x["fold_pairs_vs_candidate"] = net(k, "candidate", st, lambda r: r["fold"], ("m", "b"))
            x["n_regions"] = float(np.median([nreg[s][k] for s in st]))
            e[sc] = x
        res["region"][k] = e
    fold_arms = [k for k in A if k not in ("frozen", "candidate")]
    tr = {k: res["region"][k]["train"]["net_vs_candidate"] for k in fold_arms}
    order = sorted(fold_arms, key=lambda k: -tr[k]["v"])
    hold = lambda k: bool(res["region"][k]["val_without_084"]["net_vs_candidate"]["v"] > 0 and res["region"][k]["val_without_084"]["net_vs_candidate"]["ci"][0] > 0)
    res["top3"] = [dict(id=k, holds_decision=hold(k)) for k in order[:3]]
    res["frontier"] = [k for k in fold_arms if not any(tr[k2]["d_sep"] >= tr[k]["d_sep"] and tr[k2]["d_tog"] >= tr[k]["d_tog"]
                                                       and (tr[k2]["d_sep"] > tr[k]["d_sep"] or tr[k2]["d_tog"] > tr[k]["d_tog"]) for k2 in fold_arms if k2 != k)]
    show = ["frozen", "candidate"] + order[:3]
    g = {}
    for grp in ("upper rail line", "wall cast shadow"):
        for ty in ("i", "m"):
            R = [r for r in by["taiwei_cui_084"] if r["kind"] == ty and RSE.group_of(r["mx"], r["my"]) == grp]
            g[f"{grp} / {ty}"] = dict(n=len(R), **{k: float(np.mean([r["same"][k] for r in R])) for k in show})
    p075 = [dict(id=r["id"], kind=r["kind"], fold=r["fold"], depth=r["depth"], **{k: r["same"][k] for k in show}) for r in by["taiwei_cui_075"] if r["fold"] or r["depth"]]
    car = next(r for r in by["taiwei_cui_070"] if r["id"] == "t=1794165897383")
    fa = [k for k in fold_arms if not k.startswith("lap")]
    chg = lambda r: sum(r["same"][k] != r["same"]["candidate"] for k in fa)
    FP = [r for s in allst for r in by[s] if r["fold"]]
    five_m = sorted([r for r in FP if r["kind"] in ("m", "b")], key=lambda r: -chg(r))[:5]
    five_i = sorted([r for r in FP if r["kind"] == "i"], key=lambda r: -chg(r))[:5]
    res["spot"] = dict(shown=show, g084=g, p075=p075, car={k: car["same"][k] for k in show},
                       five_m=[dict(image=r["image"], id=r["id"], kind=r["kind"], n_changed=chg(r), **{k: r["same"][k] for k in show}) for r in five_m],
                       five_i=[dict(image=r["image"], id=r["id"], kind=r["kind"], n_changed=chg(r), **{k: r["same"][k] for k in show}) for r in five_i])
    crops(five_m + five_i, A, order[0])
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    tables(res)


def crops(rows, A, top):
    import cv2
    (OUT / "crops").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    pal = rng.integers(40, 255, (4096, 3)).astype(np.uint8)
    for r in rows:
        tiles = []
        for k in ("candidate", top):
            with np.load(A[k](r["image"])) as z:
                G = z["group_ids"]
            cx, cy = int((r["ax"] + r["bx"]) / 2), int((r["ay"] + r["by"]) / 2)
            H, W = G.shape
            y0, x0 = max(cy - 80, 0), max(cx - 80, 0)
            sub = G[y0:min(y0 + 160, H), x0:min(x0 + 160, W)]
            img = pal[sub % 4096].copy()
            for (px, py) in ((r["ax"], r["ay"]), (r["bx"], r["by"])):
                cv2.circle(img, (int(px) - x0, int(py) - y0), 4, (0, 0, 0), -1)
            img = cv2.resize(img, (320, 320), interpolation=cv2.INTER_NEAREST)
            cv2.putText(img, f"{k} {'same' if r['same'][k] else 'split'}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(img)
        out = np.concatenate([tiles[0], np.full((320, 8, 3), 255, np.uint8), tiles[1]], 1)
        cv2.imwrite(str(OUT / "crops" / f"{r['image']}_{r['id'].replace('=', '')}_{r['kind']}.png"), out)


def tables(res):
    pc = RSE.pc
    f = lambda e: f"{100 * e['v']:+.1f} [{100 * e['ci'][0]:+.1f}, {100 * e['ci'][1]:+.1f}]"
    L = [f"Region level (shares %, nets pp). Chosen (k, ε) = {res['chosen']}. Decision scope: val without 084. "
         "Net = Δ m separated + Δ i together.", ""]
    for sc in res["scopes"]:
        L += [f"## {sc}", "", "| arm | m sep | b sep | i tog | lit-lit | dark-dark | same-material | regions / img | net vs candidate | net vs frozen | fold pairs: Δ m+b sep / Δ i tog (n) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in res["arms"]:
            x = res["region"][k][sc]
            fp = x["fold_pairs_vs_candidate"]
            L.append(f"| {k} | {pc(x['m'])} | {pc(x['b'])} | {pc(x['i'])} | {pc(x['s_lit'])} | {pc(x['s_shadow'])} | {pc(x['d_same'])} | {x['n_regions']:.0f} | "
                     f"{f(x['net_vs_candidate'])} | {f(x['net_vs_frozen'])} | {100 * fp['d_sep']:+.1f} / {100 * fp['d_tog']:+.1f} ({fp['n_sep']} / {fp['n_i']}) |")
        L.append("")
    L += ["## Train frontier (Δ m sep, Δ i tog vs candidate), val without 084 beside", "", "| arm | train net | val − 084 net | val net |", "|---|---|---|---|"]
    L += [f"| {k} | {f(res['region'][k]['train']['net_vs_candidate'])} | {f(res['region'][k]['val_without_084']['net_vs_candidate'])} | {f(res['region'][k]['val']['net_vs_candidate'])} |" for k in res["frontier"]]
    L += ["", "## Top three by train net (vs candidate)", "", "| arm | train | val − 084 | holds | val |", "|---|---|---|---|---|"]
    L += [f"| {t['id']} | {f(res['region'][t['id']]['train']['net_vs_candidate'])} | {f(res['region'][t['id']]['val_without_084']['net_vs_candidate'])} | {t['holds_decision']} | "
          f"{f(res['region'][t['id']]['val']['net_vs_candidate'])} |" for t in res["top3"]]
    sp = res["spot"]
    L += ["", "## Spot checks (same region)", "", "| item | " + " | ".join(sp["shown"]) + " |", "|---|" + "---|" * len(sp["shown"])]
    L += [f"| 084 {gname} (n {e['n']}) | " + " | ".join(f"{e[k]:.2f}" for k in sp["shown"]) + " |" for gname, e in sp["g084"].items()]
    L.append("| 070 under the car (b) | " + " | ".join("same" if sp["car"][k] else "split" for k in sp["shown"]) + " |")
    L += [f"| 075 {r['id']} {r['kind']} ({'fold' if r['fold'] else ''}{' depth' if r['depth'] else ''}) | " + " | ".join("same" if r[k] else "split" for k in sp["shown"]) + " |" for r in sp["p075"]]
    for nm in ("five_m", "five_i"):
        L += [f"| {nm}: {r['image']} {r['id']} {r['kind']} (changed in {r['n_changed']} of 18) | " + " | ".join("same" if r[k] else "split" for k in sp["shown"]) + " |" for r in sp[nm]]
    L += ["", "Crops: edge_pipeline/outputs/fold_regions/crops/ (candidate left, top arm right)"]
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:3]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("time1", "build", "eval"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--stem", default="taiwei_cui_075")
    ap.add_argument("--arms", nargs="*")
    a = ap.parse_args()
    if a.cmd == "time1":
        time1(a.stem)
    elif a.cmd == "build":
        build(a.workers, a.arms or arms())
    else:
        evaluate()


if __name__ == "__main__":
    main()
