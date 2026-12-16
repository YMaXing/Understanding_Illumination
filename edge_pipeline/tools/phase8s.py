#!/usr/bin/env python3
"""Phase 8s (parallel; CPU only; no decomposition): noise-matched texture continuity on the labelled hard contours.
Definitions: METRICS.md "Phase 8s (parallel)". Outputs under outputs/phase8s/.

    edge_pipeline/run_cpu.sh tools/phase8s.py feat [--workers 6] [--stems a,b,c]   # label-free: noise fits, statistics
    edge_pipeline/run_cpu.sh tools/phase8s.py smoke                                  # step 1 (3 images, most labels)
    edge_pipeline/run_cpu.sh tools/phase8s.py run                                    # step 2: gates, AUCs, verdict
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase8b_regions import pool  # noqa: E402
import phase8p as P8P  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

OUT = SRC.OUT / "phase8s"
FEAT = OUT / "features"
F8L = SRC.OUT / "phase8l" / "features"
LABELS = SRC.OUT / "phase8j" / "annotation_queue" / "labels_yueren_2026-11-30.csv"
LABELS_SHA = "58fb7298cc67d36deccef8fe7a8944a0a76a6394f2d31dbacd9c9b50ec2dae03"
L8P = SRC.OUT / "phase8p" / "labelled.csv"
L8P_SHA = "0ba2756e808c0d1bac2e33067259e720fb7afa445aa6b3367dc9ad59558c7de8"
STATS = ("stat1", "stat2", "tex_dist")


def labelled_ids() -> dict:
    """{stem: sorted contour ids} of the 200 labelled contours (membership only; labels are not read here)."""
    if file_sha256(LABELS) != LABELS_SHA:
        raise SystemExit("labels file differs from the registered SHA-256")
    by = {}
    with open(LABELS, newline="") as f:
        for r in csv.DictReader(f):
            by.setdefault(r["stem"], set()).add(int(r["contour_id"]))
    return {k: sorted(v) for k, v in by.items()}


def _feat_one(job):
    import cv2
    cv2.setNumThreads(1)
    SRC.ie_path()
    import common as C
    import importance as IM
    from edge_pipeline import adapters as AD
    from edge_pipeline import cues as CU
    from edge_pipeline import cues_8l as C8
    from edge_pipeline import texture_8s as TX
    setname, stem, cids = job
    ev, _, _ = AD.load(setname, stem)
    img = C.load_rgb(AD.image_inputs(setname, stem)["image"])
    valid = C.valid_mask(img)
    lab, _ = CU.contours(ev.get("step.raw"))
    L4 = IM.smooth(IM.lum(img), 4)
    # amendment 1: the noise model is Phase 8l's estimate_noise_robust, gated by median |log(floor/model)| ≤ log 1.3
    nr = C.estimate_noise_robust(img)
    ab = [(float(g), float(r2)) for g, r2 in nr]
    pts = C.noise_floor_bins(img)
    chans = []
    for (g, r2), (xs, ys) in zip(ab, pts):
        lr = np.log(ys) - np.log(g * xs + r2)
        chans.append(dict(a=g, b=r2, abs_med_log=float(np.median(np.abs(lr))), n_bins=int(len(xs)),
                          bins=np.c_[xs, ys, g * xs + r2].tolist()))
    own = C.noise_fit_residual(img, nr)
    cached = json.loads((F8L / f"{stem}.json").read_text())["noise"]
    nf = dict(channels=chans, own_signed_resid=[float(x) for x in own],
              cache_equal=bool(np.array_equal(np.array(cached, float), np.array(ab, float))),
              bad=bool(any(not np.isfinite(c["abs_med_log"]) or c["abs_med_log"] > np.log(1.3) for c in chans)),
              max_abs_med_log=float(max(c["abs_med_log"] for c in chans)))
    lY, hp, n = TX.log_maps(img, ab)
    tex8l = C8.texture_features(img, valid, lab, cids, nr, L4)
    S = TX.sides(valid, lab, cids, L4)
    out = {}
    for c in cids:
        rec = dict(tex_dist=tex8l.get(c, {}).get("tex_dist", float("nan")))
        sd = S.get(c)
        if sd is None:
            out[str(c)] = rec | dict(reason="few_side_px")
            continue
        rb, cb, rd, cd = sd
        tb, td = TX.side_texture(hp, n, rb, cb), TX.side_texture(hp, n, rd, cd)
        hb, kb = TX.ltp_hist(lY, valid, rb, cb, 2 * np.sqrt(tb["N"]))
        hd, kd = TX.ltp_hist(lY, valid, rd, cd, 2 * np.sqrt(td["N"]))
        rec |= dict(bright=tb, dark=td, n_b=int(len(rb)), n_d=int(len(rd)), ltp_centres=[kb, kd], stat1=TX.stat1(tb, td),
                    stat2=TX.chi2(hb, hd) if hb is not None and hd is not None else float("nan"),
                    covered=bool(tb["snr"] >= TX.SNR_MIN and td["snr"] >= TX.SNR_MIN))
        rec["reason"] = "ok" if np.isfinite(rec["stat2"]) else "few_ltp_centres"
        out[str(c)] = rec
    FEAT.mkdir(parents=True, exist_ok=True)
    (FEAT / f"{stem}.json").write_text(json.dumps(dict(set=setname, stem=stem, noise=nf, contours=out), default=float))
    return dict(stem=stem, bad=nf["bad"], max_resid=nf["max_abs_med_log"], cache_equal=nf["cache_equal"])


def cmd_feat(a):
    ids = labelled_ids()
    stems = a.stems.split(",") if a.stems else sorted(ids)
    sets = {st: s for s, st in SRC.jobs_42() + SRC.jobs_38()}
    res = pool(_feat_one, [(sets[st], st, ids[st]) for st in stems], a.workers)
    if not a.stems:
        man = {r["stem"]: file_sha256(FEAT / f"{r['stem']}.json") for r in sorted(res, key=lambda r: r["stem"])}
        (FEAT / "manifest.json").write_text(json.dumps(man, indent=1))
        print("manifest", file_sha256(FEAT / "manifest.json"))
    for r in sorted(res, key=lambda r: r["stem"]):
        print(r["stem"], "BAD" if r["bad"] else "ok", f"max channel median |log(floor/model)| {r['max_resid']:.3f} (gate {np.log(1.3):.3f})",
              "cache equal" if r["cache_equal"] else "CACHE MISMATCH")


def read_rows():
    """The 200 labelled contours: label, group and clutter (Phase 8p labelled.csv), plus this phase's features."""
    if file_sha256(LABELS) != LABELS_SHA or file_sha256(L8P) != L8P_SHA:
        raise SystemExit("a label / Phase 8p file differs from its registered SHA-256")
    with open(L8P, newline="") as f:
        meta = {(r["stem"], int(r["cid"])): r for r in csv.DictReader(f)}
    rows = []
    with open(LABELS, newline="") as f:
        for r in csv.DictReader(f):
            m = meta[(r["stem"], int(r["contour_id"]))]
            if m["label"] != r["label"]:
                raise SystemExit("label mismatch between the label file and Phase 8p labelled.csv")
            rows.append(dict(stem=r["stem"], cid=int(r["contour_id"]), label=r["label"], grp=m["grp"], cluttered=m["cluttered"] == "True"))
    return rows


def attach(rows, stems=None):
    F, N = {}, {}
    for r in rows:
        st = r["stem"]
        if stems is not None and st not in stems:
            continue
        if st not in F:
            x = json.loads((FEAT / f"{st}.json").read_text())
            F[st], N[st] = x["contours"], x["noise"]
        v = F[st][str(r["cid"])]
        r |= {k: v.get(k, float("nan")) for k in STATS}
        r |= dict(reason=v["reason"], covered=v.get("covered", False), bad_fit=N[st]["bad"], feat=v)
    return F, N


def cmd_smoke(a):
    rows = read_rows()
    cnt = {}
    for r in rows:
        cnt[r["stem"]] = cnt.get(r["stem"], 0) + 1
    top = sorted(cnt, key=lambda s: (-cnt[s], s))[:3]
    F, N = attach(rows, set(top))
    rep = {}
    bad = []
    for st in top:
        nf = N[st]
        print(f"\n== {st}: {cnt[st]} labelled; {'BAD FIT' if nf['bad'] else 'fit ok'}; equals Phase 8l cache: {nf['cache_equal']}")
        for c, ch, ow in zip("RGB", nf["channels"], nf["own_signed_resid"]):
            print(f"  {c}: a {ch['a']:.3f}  b {ch['b']:.1f}  median |log(floor/model)| {ch['abs_med_log']:.3f} (gate {np.log(1.3):.3f})  "
                  f"bins {ch['n_bins']}  [own signed check, I < 4000: {ow:+.3f}]")
        if nf["bad"] or not nf["cache_equal"]:
            bad.append(st)
        print("  cid    label     reason        n_b  n_d  v_b       v_d       N_b       N_d       snr_b  snr_d  stat1  stat2  tex_dist cov")
        R = [r for r in rows if r["stem"] == st]
        for r in R:
            v = r["feat"]
            if "bright" not in v:
                print(f"  {r['cid']:<6} {r['label']:<9} {r['reason']:<13} tex_dist {r['tex_dist']:.3f}")
                continue
            b, d = v["bright"], v["dark"]
            print(f"  {r['cid']:<6} {r['label']:<9} {r['reason']:<13} {v['n_b']:<4} {v['n_d']:<4} {b['v']:.2e}  {d['v']:.2e}  {b['N']:.2e}  {d['N']:.2e}  "
                  f"{b['snr']:5.2f}  {d['snr']:5.2f}  {r['stat1']:5.2f}  {r['stat2']:5.3f}  {r['tex_dist']:.3f}    {'y' if r['covered'] else 'n'}")
        rep[st] = dict(noise=nf, contours=[{k: r[k] for k in ("cid", "label", "reason", "stat1", "stat2", "tex_dist", "covered")} for r in R])
    (OUT / "smoke").mkdir(parents=True, exist_ok=True)
    (OUT / "smoke" / "smoke.json").write_text(json.dumps(rep, indent=1, default=float))
    print("\nSTOP: bad noise fit on " + ", ".join(bad) if bad else "\nall three noise fits ok")


SUBS = {
    "pooled": lambda r: True,
    "not cluttered": lambda r: not r["cluttered"],
    "cluttered": lambda r: r["cluttered"],
    "the 42": lambda r: r["grp"] == "42",
    "the 38": lambda r: r["grp"] == "38",
    "the 42, not cluttered": lambda r: r["grp"] == "42" and not r["cluttered"],
    "the 38, not cluttered": lambda r: r["grp"] == "38" and not r["cluttered"],
    "coverage, not cluttered": lambda r: r["covered"] and not r["cluttered"],
    "coverage, pooled": lambda r: r["covered"],
    "outside coverage, not cluttered": lambda r: not r["covered"] and not r["cluttered"],
}


def cmd_run(a):
    man = json.loads((FEAT / "manifest.json").read_text())
    for st, sha in man.items():
        if file_sha256(FEAT / f"{st}.json") != sha:
            raise SystemExit(f"{st}: feature file differs from its manifest")
    rows = read_rows()
    F, N = attach(rows)
    # baseline gate: tex_dist equals Phase 8l's cache
    dmax, nmiss = 0.0, 0
    for r in rows:
        c8 = json.loads((F8L / f"{r['stem']}.json").read_text())["contours"].get(str(r["cid"]))
        want = c8["tex_dist"] if c8 else float("nan")
        if np.isfinite(want) != np.isfinite(r["tex_dist"]):
            nmiss += 1
        elif np.isfinite(want):
            dmax = max(dmax, abs(want - r["tex_dist"]))
    gate = dict(tex_dist_max_abs_diff=dmax, defined_mismatch=nmiss, pass_=bool(dmax <= 1e-9 and nmiss == 0))
    OUT.mkdir(parents=True, exist_ok=True)
    if not gate["pass_"]:
        (OUT / "gate.json").write_text(json.dumps(gate, indent=1))
        raise SystemExit(f"baseline gate failed: {gate}")
    fits = dict(images=len(N), bad=sorted(s for s, x in N.items() if x["bad"]),
                max_resid=dict(zip(("median", "max"), np.percentile([x["max_abs_med_log"] for x in N.values()], [50, 100]).tolist())),
                cache_mismatch=sorted(s for s, x in N.items() if not x["cache_equal"]))
    if fits["cache_mismatch"]:
        raise SystemExit(f"noise model differs from Phase 8l's cache: {fits['cache_mismatch']}")
    MS = [r for r in rows if r["label"] in ("material", "shadow")]
    for r in MS:
        r["evaluated"] = (not r["bad_fit"]) and r["reason"] == "ok" and all(np.isfinite(r[k]) for k in STATS)
    excl = {}
    for r in MS:
        if not r["evaluated"]:
            k = "bad_fit" if r["bad_fit"] else r["reason"] if r["reason"] != "ok" else "baseline missing"
            excl[f"{r['label']} / {k}"] = excl.get(f"{r['label']} / {k}", 0) + 1
    E = [r for r in MS if r["evaluated"]]
    T = {nm: {k: P8P.auc_ci([r for r in E if sel(r)], k) for k in STATS} for nm, sel in SUBS.items()}
    nc_mat = [r for r in E if r["label"] == "material" and not r["cluttered"]]
    cov = dict(share_nc_material=float(np.mean([r["covered"] for r in nc_mat])) if nc_mat else float("nan"),
               counts={f"{lb} / {'not cluttered' if not cl else 'cluttered'}": dict(n=sum(1 for r in E if r["label"] == lb and r["cluttered"] == cl),
                                                                                   covered=sum(1 for r in E if r["label"] == lb and r["cluttered"] == cl and r["covered"]))
                       for lb in ("material", "shadow") for cl in (False, True)})
    V = {}
    for k in ("stat1", "stat2"):
        t = T["not cluttered"][k]
        cond = dict(auc_ge_065=t["value"] >= 0.65, lower90_gt_055=t["ci"][0] > 0.55,
                    same_sign_42_38=T["the 42, not cluttered"][k]["value"] > 0.5 and T["the 38, not cluttered"][k]["value"] > 0.5,
                    coverage_ge_050=cov["share_nc_material"] >= 0.5)
        V[k] = dict(conditions=cond, passes=all(cond.values()))
    verdict = "TEXTURE USABLE" if any(v["passes"] for v in V.values()) else "TEXTURE NOT USABLE"
    other = {lb: sum(r["label"] == lb for r in rows) for lb in ("both", "unsure")}
    R = dict(gate=gate, fits=fits, excluded=excl, other_labels=other, n_eval=dict(material=sum(r["label"] == "material" for r in E),
             shadow=sum(r["label"] == "shadow" for r in E), images=len({r["stem"] for r in E})), auc=T, coverage=cov, decision=V, verdict=verdict)
    (OUT / "results.json").write_text(json.dumps(R, indent=1, default=float))
    with open(OUT / "rows.csv", "w", newline="") as f:
        keys = ["stem", "cid", "label", "grp", "cluttered", "reason", "bad_fit", "covered"] + list(STATS)
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (OUT / "results.md").write_text(render(R))
    print(render(R))
    print(json.dumps({k: file_sha256(OUT / k) for k in ("results.json", "results.md", "rows.csv")} | {"features/manifest.json": file_sha256(FEAT / "manifest.json")}, indent=1))


def f3(d):
    return f"{d['value']:.3f} [{d['ci'][0]:.3f}, {d['ci'][1]:.3f}]"


def render(R):
    F = R["fits"]
    L = ["# Phase 8s: noise-matched texture continuity on the labelled hard contours", "",
         f"Baseline gate (tex_dist vs Phase 8l cache): max |Δ| {R['gate']['tex_dist_max_abs_diff']:.1e}, defined-mismatch {R['gate']['defined_mismatch']}: **pass**", "",
         f"Noise model (amendment 1: Phase 8l's estimate_noise_robust; equals the 8l cache on every image): {F['images']} images; "
         f"bad fits (a channel's median |log(floor/model)| > log 1.3): {F['bad'] or 'none'}; worst channel per image, median {F['max_resid']['median']:.3f}, "
         f"max {F['max_resid']['max']:.3f}", "",
         f"Evaluated: {R['n_eval']['material']} material, {R['n_eval']['shadow']} shadow on {R['n_eval']['images']} images. Excluded: "
         + ("; ".join(f"{k} {v}" for k, v in sorted(R["excluded"].items())) or "none") + f". Not compared: both {R['other_labels']['both']}, unsure {R['other_labels']['unsure']}.", "",
         "## AUC, material vs shadow (image-clustered bootstrap 90% CI)", "",
         "| Subset | n mat / sh | statistic 1 (log var ratio) | statistic 2 (LTP χ²) | baseline tex_dist |", "|---|---|---|---|---|"]
    for nm, t in R["auc"].items():
        L.append(f"| {nm} | {t['stat1']['n_pos']} / {t['stat1']['n_neg']} | {f3(t['stat1'])} | {f3(t['stat2'])} | {f3(t['tex_dist'])} |")
    c = R["coverage"]
    L += ["", f"Coverage (both sides texture SNR ≥ 2): {c['share_nc_material']:.3f} of not-cluttered material contours. "
          + "; ".join(f"{k}: {v['covered']}/{v['n']}" for k, v in c["counts"].items()), "", "## Decision", ""]
    for k, v in R["decision"].items():
        L.append(f"- {k}: " + ", ".join(f"{n} {'yes' if x else 'no'}" for n, x in v["conditions"].items()) + f" → {'passes' if v['passes'] else 'fails'}")
    L += ["", f"**{R['verdict']}**"]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("feat")
    f.add_argument("--workers", type=int, default=6)
    f.add_argument("--stems", default="")
    sp.add_parser("smoke")
    sp.add_parser("run")
    a = ap.parse_args()
    dict(feat=cmd_feat, smoke=cmd_smoke, run=cmd_run)[a.cmd](a)


if __name__ == "__main__":
    main()
