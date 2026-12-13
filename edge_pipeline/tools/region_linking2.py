#!/usr/bin/env python3
"""Linking extension (METRICS.md "Linking extension: tier 1 past the loosest corner and tier 2 as a registered arm").
Metrics env, at most 8 workers:

    edge_pipeline/run.sh tools/region_linking2.py stepscore --branch A       # the merge's gamma-term score source
    edge_pipeline/run.sh tools/region_linking2.py link --branch A            # label-free: 36 tier-1 + 12 tier-2 settings
    edge_pipeline/run.sh tools/region_linking2.py manifest --branch A
    edge_pipeline/run.sh tools/region_linking2.py parity                     # branch A vs the previous run (stop if it fails)
    edge_pipeline/run.sh tools/region_linking2.py eval --branch A            # readouts, choice rule, spot checks, crops
    edge_pipeline/run.sh tools/region_linking2.py winner --branch A          # label-free winner bundles + manifest

Reuses region_linking.py (link_one, collect, readouts, crops) with its OUT and inputs() re-pointed in this process and in
each worker. The branch's region map is the input named "map".
"""

import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import combined_region as CR
import region_linking as RL
import region_sweep as RS
from edge_pipeline import sources as SRC

ROOT = SRC.OUT / "region_linking2"
PREV = SRC.OUT / "region_linking"
PREV_TOP = "c0.04_b0.2_t0.6_ave_a200"
MAXW = 8
REF = "nolink"


def map_path(branch):
    if branch == "A":
        a = CR.alpha()
        return lambda s: CR.ROOT0(1.5 if a[s] < CR.AC else 3.43) / s / "bundle_depth_default" / f"{s}.npz"
    raise SystemExit("branch B: region map not available until ceiling v2's results entry is committed and qualifies")


def point(branch):
    RL.OUT = ROOT / f"branch{branch}"
    f = map_path(branch)
    RL.inputs = lambda: {"map": f}


def tier1():
    return [RL.sname(c, b, t, "average", a) for c in (0.04, 0.06, 0.08) for b in (0.2, 0.3, 0.4) for t in (0.6, None) for a in (200, 100)]


def tier2():
    return [RL.sname(c, None, t, "average", a) for c in (0.02, 0.04, 0.06) for t in (0.6, None) for a in (200, 100)]


GRID = dict(dchi=dict(t1=(0.04, 0.06, 0.08), t2=(0.02, 0.04, 0.06)), db=dict(t1=(0.2, 0.3, 0.4)), dt=(0.6, None), a_min=(200, 100))


# ---------------------------------------------------------------- label-free
def link_worker(job):
    branch, stem, settings = job
    point(branch)
    return RL.link_one((stem, ["map"], settings))


def link(branch):
    point(branch)
    RL.OUT.mkdir(parents=True, exist_ok=True)
    settings = tier1() + tier2()
    t0 = time.time()
    with ProcessPoolExecutor(MAXW, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(link_worker, [(branch, s, settings) for _, s in RS.jobs()]))
    (RL.OUT / "timing_link.json").write_text(json.dumps(dict(wall_s=time.time() - t0, workers=MAXW, n_settings=len(settings), per_image=res), indent=1))
    print(f"branch {branch}: linked {len(settings)} settings on {len(res)} images in {(time.time() - t0) / 60:.1f} min ({MAXW} workers)")


def manifest(branch, tag="labelfree"):
    point(branch)
    files = sorted(p for d in ("descr", "groups", "winner_bundles") if (RL.OUT / d).exists() for p in (RL.OUT / d).rglob("*")
                   if p.is_file() and p.suffix in (".npz", ".json"))
    m = {str(p.relative_to(RL.OUT)): RL.sha(p) for p in files}
    mp = RL.OUT / f"manifest_{tag}.json"
    mp.write_text(json.dumps(m, indent=0, sort_keys=True))
    print(f"branch {branch}: {len(m)} files; {mp.name} sha256 {RL.sha(mp)}")


def stepscore(branch):
    """The merge's gamma term: score_cache_sha256 in each work folder's config -> cscores/thresholds.json -> model."""
    from edge_pipeline.hashing import file_sha256
    pin = SRC.OUT / "phase8f" / "cscores" / "thresholds.json"
    P = json.loads(pin.read_text())
    f = map_path(branch)
    out = dict(pinned_thresholds=str(pin), pinned_sha256=file_sha256(pin), model=dict(version=P["version"], file=P["model_file"], sha256=P["model_sha256"]),
               per_image={})
    for _, s in RS.jobs():
        W = f(s).parents[1]
        cfg = next(W.glob("cfg_depth_default.yaml"), None) or next(W.glob("*.yaml"))
        sha = [ln.split('"')[1] for ln in cfg.read_text().splitlines() if "score_cache_sha256" in ln][0]
        gm = [ln.split(":")[1].strip() for ln in cfg.read_text().splitlines() if ln.strip().startswith("score_gamma:")][0]
        th = W / "cscores" / "thresholds.json"
        T = json.loads(th.read_text())
        out["per_image"][s] = dict(work=str(W.relative_to(SRC.OUT)), config=cfg.name, score_gamma=gm, pins_own_manifest=file_sha256(th) == sha,
                                   model_sha256=T["model_sha256"], same_as_pinned=file_sha256(W / "cscores" / f"{s}.npz") == P["npz_sha256"][s])
    pi = out["per_image"].values()
    out["summary"] = dict(n=len(pi), all_pin_own=all(x["pins_own_manifest"] for x in pi), models=sorted({x["model_sha256"] for x in pi}),
                          gammas=sorted({x["score_gamma"] for x in pi}), score_files_equal_pinned=sum(x["same_as_pinned"] for x in pi),
                          rescored=sorted(s for s, x in out["per_image"].items() if not x["same_as_pinned"]))
    point(branch)
    RL.OUT.mkdir(parents=True, exist_ok=True)
    (RL.OUT / "stepscore.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_image"} | {"summary": {k: (v if k != "rescored" else len(v)) for k, v in out["summary"].items()}}, indent=1))


# ---------------------------------------------------------------- parity (branch A)
def parity():
    point("A")
    bad = []
    for _, s in RS.jobs():
        with np.load(RL.OUT / "groups" / "map" / s / "groups.npz") as a, np.load(PREV / "groups" / "candidate" / s / "groups.npz") as b:
            if not (np.array_equal(a["labels"], b["labels"]) and np.array_equal(a[PREV_TOP], b[PREV_TOP])):
                bad.append(s)
    by, st = RL.collect({"candidate": ("map", None), PREV_TOP: ("map", PREV_TOP)})
    S = RL.scopes_of(RS.jobs())
    now = json.loads(json.dumps(RL.readouts(by, st, {"candidate": 0, PREV_TOP: 0}, "candidate", S["train"])[PREV_TOP], default=float))
    then = json.loads((PREV / "B" / "results.json").read_text())["scopes"]["train"][PREV_TOP]
    diff = [k for k in sorted(set(now) | set(then)) if now.get(k) != then.get(k)]
    out = dict(setting=PREV_TOP, group_arrays_differ=bad, train_readouts_differ=diff, passed=not bad and not diff,
               train_score=now["score"], train_same=now["d_same"]["v"], train_mb=now["mb"]["v"])
    (RL.OUT / "parity.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    if not out["passed"]:
        raise SystemExit("PARITY FAILED: stop")


# ---------------------------------------------------------------- labelled readouts
def terc_of(alpha, s):
    return next(name for b, name in RL.TERC if alpha[s] < b)


def edge(setting, tier):
    p = RL.parse(setting)
    out = []
    g = GRID["dchi"][tier]
    if p["dchi"] in (g[0], g[-1]):
        out.append(f"δχ {p['dchi']} ({'loose' if p['dchi'] == g[-1] else 'strict'} end)")
    if tier == "t1":
        g = GRID["db"]["t1"]
        if p["db"] in (g[0], g[-1]):
            out.append(f"δb {p['db']} ({'loose' if p['db'] == g[-1] else 'strict'} end)")
    out.append("δt none (loose end)" if p["dt"] is None else "δt 0.6 (strict end)")
    out.append(f"A_min {p['a_min']} ({'loose' if p['a_min'] == 100 else 'strict'} end)")
    return out


def evaluate(branch):
    point(branch)
    T1, T2 = tier1(), tier2()
    arms = {REF: ("map", None)} | {k: ("map", k) for k in T1 + T2}
    by, st = RL.collect(arms)
    S = RL.scopes_of(RS.jobs())
    alpha = CR.alpha()
    res = dict(branch=branch, tier1=T1, tier2=T2, scopes={})
    for sc in ("train", "val_without_084", "val", "the42", "the38", "all80"):
        stems = S[sc]
        ro = RL.readouts(by, st, arms, REF, stems)
        for k in ro:
            if k == REF:
                continue
            fl = {}
            for _, tn in RL.TERC:
                ss = [s for s in stems if terc_of(alpha, s) == tn]
                fl[tn] = dict(false_links=int(sum(r["kind"] in ("m", "b") and not r["same"][REF] and r["same"][k] for s in ss for r in by[s])),
                              n_mb=int(sum(r["kind"] in ("m", "b") for s in ss for r in by[s])), n_images=len(ss))
            ro[k]["false_links"] = fl
            if "anchor" in ro[k]:
                sh = [st[s][k]["anchor"]["moved"] / st[s][k]["anchor"]["n_regions"] for s in stems]
                ro[k]["anchor"]["median_share_per_image"] = float(np.median(sh))
        res["scopes"][sc] = ro
    tr, v = res["scopes"]["train"], res["scopes"]["val_without_084"]
    best = {}
    for tier, grid in (("t1", T1), ("t2", T2)):
        k = sorted(grid, key=lambda x: (-tr[x]["score"]["v"], grid.index(x)))[0]
        best[tier] = dict(id=k, train=tr[k]["score"], val_without_084=v[k]["score"], val=res["scopes"]["val"][k]["score"],
                          holds=bool(v[k]["score"]["v"] > 0 and v[k]["score"]["ci"][0] > 0), grid_edge=edge(k, tier))
    held = [t for t in ("t1", "t2") if best[t]["holds"]]
    if len(held) == 2:
        win = "t1" if best["t1"]["train"]["v"] >= best["t2"]["train"]["v"] else "t2"
    else:
        win = held[0] if held else None
    res["best"], res["winner"] = best, (dict(tier=win, id=best[win]["id"]) if win else None)
    # spot checks: the winner, else the best of each tier
    targets = [(win, best[win]["id"])] if win else [(t, best[t]["id"]) for t in ("t1", "t2")]
    show = [REF] + [k for _, k in targets]
    sp, g = RL.spot_rows(by, show)
    res["spot"], res["g084"] = sp, g
    res["most"] = {}
    for tier, k in targets:
        grid = T1 if tier == "t1" else T2
        n = lambda r: sum(r["same"][x] for x in grid)
        rows_all = [r for s in S["all80"] for r in by[s]]
        fm = sorted([r for r in rows_all if r["kind"] == "m" and not r["same"][REF] and r["same"][k]], key=lambda r: -n(r))[:5]
        fs = sorted([r for r in rows_all if r["kind"] == "d_same" and not r["same"][REF] and r["same"][k]], key=lambda r: -n(r))[:5]
        cp = RL.crops(fm + fs, k, dest=RL.OUT / "crops" / k, iname="map")
        res["most"][k] = dict(tier=tier, five_m=[dict(image=r["image"], id=r["id"], n=n(r), of=len(grid)) for r in fm],
                              five_same=[dict(image=r["image"], id=r["id"], n=n(r), of=len(grid)) for r in fs], crops=cp)
    (RL.OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    tables(res, show)


def tables(res, show):
    f = RL.fd
    L = [f"Branch {res['branch']}: linking extension; shares %, Δ pp against the branch's region map without linking. "
         "score = Δ same-material together + Δ (m + b) separated; net = Δ m separated + Δ i together. Decision scope: val without 084.", ""]
    for sc, ro in res["scopes"].items():
        if sc == "all80":
            continue
        L += [f"## {sc}", "", "| setting | score | net | same-material (Δ) | m+b sep (Δ) | i tog (Δ) | lit-lit (Δ) | dark-dark (Δ) | groups / img | singleton % | "
              "median group | anchor moved / img (median n, median share %) | false links by α tercile (<4.70 / 4.70-7.20 / ≥7.20) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in [REF] + res["tier1"] + res["tier2"]:
            x = ro[k]
            o = x["over"]
            an = f"{x['anchor']['median_moved']:.0f}, {100 * x['anchor']['median_share_per_image']:.1f}" if "anchor" in x else "—"
            fl = " / ".join(f"{e['false_links']}/{e['n_mb']}" for e in x["false_links"].values()) if "false_links" in x else "—"
            L.append(f"| {k} | {f(x['score'])} | {f(x['net'])} | {RL.fmt(x['d_same'])} ({f(x['d_same']['delta'])}) | {RL.fmt(x['mb'])} ({f(x['mb']['delta'])}) | "
                     f"{RL.fmt(x['i'])} ({f(x['i']['delta'])}) | {RL.fmt(x['s_lit'])} ({f(x['s_lit']['delta'])}) | {RL.fmt(x['s_shadow'])} ({f(x['s_shadow']['delta'])}) | "
                     f"{o['median_groups']:.0f} | {100 * o['singleton_share']:.1f} | {o['median_group_size']:.0f} | {an} | {fl} |")
        L.append("")
    L += ["## Choice rule", "", "| tier | best (train) | train score | val − 084 score | holds | val score | grid edge |", "|---|---|---|---|---|---|---|"]
    for t, b in res["best"].items():
        L.append(f"| {t} | {b['id']} | {f(b['train'])} | {f(b['val_without_084'])} | {b['holds']} | {f(b['val'])} | {'; '.join(b['grid_edge'])} |")
    L += ["", f"**Winner:** {res['winner']['id'] + ' (' + res['winner']['tier'] + ')' if res['winner'] else 'none'}", "",
          "## Spot checks (same group)", ""] + RL.spot_md(res["spot"], res["g084"], show)
    for k, e in res["most"].items():
        L += ["", f"### {k}: five m most often falsely linked / five same-material most often newly linked (count in its tier grid)", ""]
        L += [f"- m {r['image']} {r['id']} ({r['n']} of {r['of']})" for r in e["five_m"]]
        L += [f"- same {r['image']} {r['id']} ({r['n']} of {r['of']})" for r in e["five_same"]]
        L += ["- crops: " + ", ".join(e["crops"])]
    (RL.OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[-60:]))


# ---------------------------------------------------------------- winner bundles (label-free)
def winner(branch):
    import importlib.util
    point(branch)
    res = json.loads((RL.OUT / "results.json").read_text())
    if not res["winner"]:
        print("no winner: nothing written")
        return
    spec = importlib.util.spec_from_file_location("bundle_reader", SRC.ROOT / "edge_pipeline" / "bundle_reader.py")
    BR = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(BR)
    k = res["winner"]["id"]
    gman = json.loads((RL.OUT / "manifest_labelfree.json").read_text())
    f = map_path(branch)
    dest = RL.OUT / "winner_bundles"
    dest.mkdir(parents=True, exist_ok=True)
    for _, s in RS.jobs():
        src = f(s)
        meta = json.loads(src.with_suffix(".json").read_text())
        with np.load(src, allow_pickle=False) as z:
            arrays = {a: z[a] for a in z.files}
        if BR.content_hash(arrays, meta) != meta["content_hash"]:
            raise SystemExit(f"{s}: source bundle hash mismatch")
        L = arrays["group_ids"].astype(np.int64)
        with np.load(RL.OUT / "groups" / "map" / s / "groups.npz") as gz:
            labels, groups = gz["labels"], gz[k]
        if not np.array_equal(labels, np.unique(L)):
            raise SystemExit(f"{s}: labels differ")
        lut = np.zeros(int(labels.max()) + 1, np.int32)
        lut[labels] = groups
        gm = lut[L].astype(np.int32)
        arrays["group_ids"] = gm
        arrays["region/groups"] = gm
        arrays["region/link_table"] = np.c_[labels, groups].astype(np.int64)
        meta["groups"] = dict(source=f"{meta['groups']['source']}+material_linking_v1", status="emitted",
                              linking=dict(setting=k, params={a: b for a, b in RL.parse(k).items()}, module="edge_pipeline/material_linking.py",
                                           module_version="1.0", branch=branch, region_bundle=str(src.relative_to(SRC.OUT)),
                                           groups_file=f"groups/map/{s}/groups.npz", groups_sha256=gman[f"groups/map/{s}/groups.npz"],
                                           note="region.content_hash refers to the unlinked region output; group_ids, region/groups and region/link_table are added by linking"))
        meta["content_hash"] = BR.content_hash(arrays, meta)
        np.savez_compressed(dest / f"{s}.npz", **arrays)
        (dest / f"{s}.json").write_text(json.dumps(meta, indent=1))
        b = BR.read_bundle(dest, s)
        if not np.array_equal(b["group_ids"], gm):
            raise SystemExit(f"{s}: read-back differs")
    print(f"branch {branch}: winner {k}: {len(RS.jobs())} bundles in {dest}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("stepscore", "link", "manifest", "parity", "eval", "winner"))
    ap.add_argument("--branch", default="A")
    ap.add_argument("--tag", default="labelfree")
    a = ap.parse_args()
    {"stepscore": lambda: stepscore(a.branch), "link": lambda: link(a.branch), "manifest": lambda: manifest(a.branch, a.tag),
     "parity": parity, "eval": lambda: evaluate(a.branch), "winner": lambda: winner(a.branch)}[a.cmd]()


if __name__ == "__main__":
    main()
