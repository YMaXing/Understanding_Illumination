"""Train comparison pages (the 60 train images = the selection set): configuration 3, d, c and c_fuse_q02, in three
self-contained HTML files of 20 images each (da3 env; read-only on stored solves; OpenCV + numpy on image data).

    python train_page.py [--long 800] [--quality 80]      # after train_page_data.py (metrics env)

Same generator, layout and display mapping as val_page_cfuse.py (its helpers are imported, and its CSS and script are
taken from its source text). Scored solves, as the evaluations scored them (the .cap40k solve where the stability rule
continued an image, else the 20k solve):
  - configuration 3: the stored 20k snapshot (eval/cfuse_train run a_cfg3.snapshot20k): coefficients x pinned by
    manifests/snapshot_60.json; log L = x0 · n + x1 · (1, 1, 1)/√3 with n the a_cfg3 bundle's isd, log R = log I − log L,
    exactly as pipeline_eval.load_snapshot builds it;
  - d: eval/losscheck60 run d_long (runs/d_soft_conf.g_none.r_frozen, amir_adnan_096 from .cap40k);
  - c: eval/cfuse_train run c_tr (runs/c_disc_conf.g_none.r_frozen; no train image has a 40k continuation);
  - c_fuse_q02: eval/cfuse_train (runs/c_fuse_q02.g_none.r_frozen, .cap40k for amir_adnan_096 and visaria_keval_018).
c_fuse_q02's train weights: each train image's own fold model (out of fold; export record info.model), never the
all-60 refit. Pooled numbers: sources/train_page_summary.json (pipeline_eval's own bootstrap on the stored rows).
Train images only; no test image or annotation is read. Writes <Project>/report_assets/train_page/train_comparison_{1,2,3}of3.html.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import argparse
import hashlib
import html
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from ra_common import OUT, PROJECT, Part
from val_page_cfuse import ARMS4, fmt_er, jpeg, magma_lut, overlay_svg, pts, sgn, tone

PS = PP.root("pipeline_study")
EV = PS / "eval"
SNAP_DIR = PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M" / "iters_cfg3" / "cap_20000"
WEXP = PP.legacy("codebase-pipeline") / "edge_pipeline" / "outputs" / "pipeline_study" / "weights" / "c_fuse_q02"
G3 = np.ones(3) / np.sqrt(3)
BUNDLE = {"cfg3": "a_cfg3.g_none.r_frozen", "d": "d_soft_conf.g_none.r_frozen", "c": "c_disc_conf.g_none.r_frozen", "cf": "c_fuse_q02.g_none.r_frozen"}
SRC = {"cfg3": ("cfuse_train", "a_cfg3.snapshot20k"), "d": ("losscheck60", "d_long"), "c": ("cfuse_train", "c_tr"), "cf": ("cfuse_train", "c_fuse_q02")}
DEST = OUT / "train_page"
NAMES = [f"train_comparison_{i}of3.html" for i in (1, 2, 3)]


def ci(c, nd=2):
    return f"[{sgn(c[0], nd)}, {sgn(c[1], nd)}]"


def val_style():
    src = (Path(__file__).with_name("val_page_cfuse.py")).read_text(encoding="utf-8")
    css = src.split('    css = """', 1)[1].split('"""', 1)[0]
    js = src.split('    js = """', 1)[1].split('"""', 1)[0].replace("\\\\", "\\")
    return css, js


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long", type=int, default=800)
    ap.add_argument("--quality", type=int, default=80)
    a = ap.parse_args()
    P = Part("train_page", "Train comparison pages (selection set): configuration 3, d, c, c_fuse_q02 on the 60 train images")
    S = P.json(OUT / "sources" / "train_page_summary.json", "train_page_data.py (pipeline_eval scope_block on the stored rows)")
    res = {f: P.json(EV / f / "results.json", "pipeline-study (read-only)") for f in ("cfuse_train", "losscheck60")}
    rows = {f: P.json(EV / f / "rows.json", "pipeline-study (read-only)") for f in ("cfuse_train", "losscheck60")}
    snapman = P.json(PS / "manifests" / "snapshot_60.json", "snapshot_60 manifest")
    imgs = S["scopes"]["train60"]["images"]
    assert len(imgs) == 60 and imgs == res["cfuse_train"]["scopes"]["train"]["images"]
    the42 = set(S["scopes"]["the42"]["images"])
    lut = magma_lut()
    blocks = []
    for stem in imgs:
        ann = json.loads(subprocess.run(["git", "-C", str(PP.legacy("codebase")), "show", f"annotations-v1.1:metrics/annotations/{stem}.json"],
                                        check=True, capture_output=True, text=True).stdout)
        assert ann["split"] == "train", (stem, ann["split"])  # train only: never a test (or val) image
        coords = {p["id"]: (p["type"], (p["A"]["x"], p["A"]["y"]), (p["B"]["x"], p["B"]["y"])) for p in ann["pairs"]}
        rr = {k: rows[f][r][stem] for k, (f, r) in SRC.items()}
        ids = [p["id"] for p in rr["cfg3"]]
        for k in rr:
            assert [p["id"] for p in rr[k]] == ids, (stem, k)
        el = {p["id"] for p in rr["cfg3"] if p["kind"] in "im" and p["el0.30"]}
        for k in rr:
            assert el == {p["id"] for p in rr[k] if p["kind"] in "im" and p["el0.30"]}, (stem, k)
        calls = {k: {p["id"]: bool(p["fail0.30"]) for p in rr[k] if p["id"] in el} for k in rr}
        pairs = [(p["id"], coords[p["id"]][0], coords[p["id"]][1], coords[p["id"]][2]) for p in rr["cfg3"] if p["id"] in el]
        assert all(coords[pid][0] == {p["id"]: p["kind"] for p in rr["cfg3"]}[pid] for pid, *_ in pairs)
        stats = {}
        for k in SRC:
            er = {}
            for t in "im":
                e = [p for p in rr[k] if p["kind"] == t and p["id"] in el]
                er[t] = (sum(p["fail0.30"] for p in e) / len(e), len(e)) if e else (None, 0)
            s_img = None if None in (er["i"][0], er["m"][0]) else 100 * (er["i"][0] + er["m"][0]) / 2
            stored = S["per_image_S"][stem]["S"][k]
            if (s_img is None) != (stored is None) or (s_img is not None and abs(s_img - stored) > 1e-9):
                P.mismatches.append(f"{stem} {k}: S from rows {s_img} vs per-image S {stored}")
            stats[k] = dict(S=stored, er=er)
        # image (the solver's input; checked against d's log R + log L below)
        dj = json.loads((PS / "runs" / BUNDLE["d"] / stem / f"{stem}_optimum.json").read_text())
        img_path = Path(dj["inputs"]["image"])
        P.src(img_path, "canonical image")
        I = cv2.cvtColor(cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
        rgb = I.astype(np.float64)
        lI = np.log(np.maximum(rgb, 1.0))
        H, W = rgb.shape[:2]
        assert (W, H) == (ann["width"], ann["height"])
        sol, wts = {}, {}
        for k, (f, r) in SRC.items():
            chk = res[f]["checks"][r][stem]
            if k == "cfg3":
                fx = SNAP_DIR / f"{stem}.npz"
                h = P.src(fx, "configuration 3 20k snapshot (x)") and P.sources[str(fx)]["sha256"]
                if snapman["files"].get(stem) != h:
                    P.mismatches.append(f"{stem}: snapshot file not the one pinned in snapshot_60.json")
                x = np.load(fx)["x"].astype(np.float64)
                bf = PS / "bundles" / BUNDLE["cfg3"] / f"{stem}.npz"
                P.src(bf, "a_cfg3 bundle (isd, w)")
                zb = np.load(bf)
                n = zb["isd"].astype(np.float64)
                L = x[0][..., None] * n + x[1][..., None] * G3
                sol[k] = (lI - L, L)
                wts[k] = zb["w"].astype(np.float64)
                stats[k]["solve"] = "20k snapshot"
            else:
                folder = PS / "runs" / (BUNDLE[k] + (".cap40k" if chk["it"] == 40000 else ""))
                fs = folder / stem / f"{stem}_optimum.npz"
                oj = json.loads((fs.parent / f"{stem}_optimum.json").read_text())
                assert oj["it"] == chk["it"] and oj["arm"] == BUNDLE[k], (stem, k, oj["it"], chk["it"])
                P.src(fs, f"scored solve ({f} {r}; read-only)")
                if Path(chk["file"]).exists() and Path(chk["file"]).resolve() != fs.resolve():
                    if hashlib.sha256(Path(chk["file"]).read_bytes()).hexdigest() != P.sources[str(fs)]["sha256"]:
                        P.mismatches.append(f"{stem} {k}: solve read differs from the file {f} scored")
                z = np.load(fs)
                sol[k] = (z["log_R"].astype(np.float64), z["log_L"].astype(np.float64))
                wf = PS / "bundles" / BUNDLE[k] / f"{stem}.npz"
                P.src(wf, "weight bundle (read-only)")
                wts[k] = np.load(wf)["w"].astype(np.float64)
                stats[k]["solve"] = ("40k continuation" if chk["it"] == 40000 else "20k solve" if chk["it"] == 20000
                                     else f"20k-cap solve, converged at {chk['it']:,}")
                if chk["it"] == 40000:
                    stats[k]["cap"] = 40000
        dev = float(np.abs(sol["d"][0] + sol["d"][1] - lI).max())
        if dev > 1e-4:
            P.mismatches.append(f"{stem}: d's log R + log L differs from log I of {img_path.name} by {dev:.3g}")
        model = json.loads((WEXP / f"{stem}.json").read_text())["info"]["model"]
        if not model.startswith("fold"):
            P.mismatches.append(f"{stem}: c_fuse_q02 train weight from {model}, not a fold model")
        inp = tone(rgb, np.percentile(rgb, 99.5))
        orig = ("cfg3", "d", "c")       # display divisors from the three original arms, as on the val page
        pR = np.percentile(np.concatenate([np.exp(sol[k][0]).ravel() for k in orig]), 99.5)
        pL = np.percentile(np.concatenate([np.exp(sol[k][1]).ravel() for k in orig]), 99.5)
        cells = {"input": jpeg(inp, a.long, a.quality)}
        counts = {}
        for k in ("d", "c"):
            cells[f"ov_{k}"], counts[k] = overlay_svg(W, H, pairs, calls["cfg3"], calls[k], f"ov-{k}")
        cells["ov_cfg3"] = overlay_svg(W, H, pairs, calls["cfg3"], calls["cfg3"], "ov-3", own=True)[0]
        counts["cf"] = overlay_svg(W, H, pairs, calls["cfg3"], calls["cf"], "ov-f")[1]
        counts["cf_vs_c"] = overlay_svg(W, H, pairs, calls["c"], calls["cf"], "ov-fc")[1]
        for k in sol:
            cells[f"R_{k}"] = jpeg(tone(np.exp(sol[k][0]), pR), a.long, a.quality)
            cells[f"L_{k}"] = jpeg(tone(np.exp(sol[k][1]), pL), a.long, a.quality)
            cells[f"X_{k}"] = jpeg(lut[(np.clip(1 - wts[k], 0, 0.95) / 0.95 * 255 + 0.5).astype(np.uint8)], a.long, a.quality)
        blocks.append(dict(stem=stem, cells=cells, stats=stats, counts=counts, pR=pR, pL=pL, n_i=stats["cfg3"]["er"]["i"][1], n_m=stats["cfg3"]["er"]["m"][1],
                           set="the 42" if stem in the42 else "the 38", fold=model, logdev=dev))
        print(stem, "done", flush=True)

    DEST.mkdir(parents=True, exist_ok=True)
    css, js = val_style()
    files = []
    for part in range(3):
        mine = blocks[20 * part:20 * part + 20]
        out = DEST / NAMES[part]
        out.write_text(render(part, mine, blocks, S, a, css, js), encoding="utf-8")
        files.append((out, out.stat().st_size))
        print(out, out.stat().st_size, "bytes")
    P.add("pages", "train_page", "Train comparison pages (selection set), 3 files of 20 images: " + ", ".join(f"{p.name} {s / 1e6:.2f} MB" for p, s in files),
          [str(p) for p, _ in files], [str(EV / f / "rows.json") for f in ("cfuse_train", "losscheck60")], extra=dict(bytes={p.name: s for p, s in files},
                                                                                                              summary_mismatches=S["mismatches"]))
    P.write()


def render(part, mine, allb, S, a, css, js):
    e = html.escape
    sc = S["scopes"]
    where = {b["stem"]: NAMES[i // 20] for i, b in enumerate(allb)}

    def summ_rows(scope, label):
        r = sc[scope]["runs"]
        out = []
        for k, run, _, name, col in ARMS4:
            v = r[k]
            s = f"{v['S']['value']:.2f} <span class=ci>[{v['S']['ci'][0]:.2f}, {v['S']['ci'][1]:.2f}]</span>"
            d3 = "reference" if k == "cfg3" else f"<b>{sgn(v['vs_cfg3']['S']['value'])}</b> <span class=ci>{ci(v['vs_cfg3']['S']['ci'])}</span>"
            dc = "reference" if k == "c" else f"<b>{sgn(v['vs_c']['S']['value'])}</b> <span class=ci>{ci(v['vs_c']['S']['ci'])}</span>"
            out.append(f"<tr><td>{label if k == 'cfg3' else ''}</td><td><span class=sw style='background:{col}'></span>{e(name)}</td>"
                       f"<td>{s}</td><td>{d3}</td><td>{dc}</td><td>{pts(v['ER_i@0.30']['value'])}</td><td>{pts(v['ER_m@0.30']['value'])}</td></tr>")
        return "\n".join(out)

    disc = [m for m in S["mismatches"]]
    disc_html = ""
    if disc:
        disc_html = ("<p class=small><b>Discrepancy with a results entry (reported, not resolved):</b> " + "; ".join(e(m) for m in disc)
                     + ". The table shows the stored value: eval/cfuse_train and eval/cfuse both store −5.06 as the lower bound of c_fuse_q02 − configuration 3 "
                     "on train 60, and pipeline_eval's own bootstrap reproduces it; the c_fuse results entry (471aaf2) prints −5.01.</p>")
    summary = f"""
<table class=summ>
<thead><tr><th>scope</th><th>arm</th><th>S (lower is better) [95% CI]</th><th>ΔS vs configuration 3</th><th>ΔS vs c</th><th>ER<sub>shadow</sub> %</th><th>ER<sub>material</sub> %</th></tr></thead>
<tbody>
{summ_rows("train60", "<b>train (60)</b><br><span class=n>selection set</span>")}
<tr class=gap><td colspan=7></td></tr>
{summ_rows("the42", f"the 42 ({sc['the42']['n_images']})")}
<tr class=gap><td colspan=7></td></tr>
{summ_rows("the38", f"the 38 ({sc['the38']['n_images']})")}
</tbody></table>
<p class=small>S = 100 × (ER<sub>shadow</sub> + ER<sub>material</sub>) / 2 at τ* 0.30, failure rates pooled over the scope's eligible pairs; CIs are image bootstraps
(2000 resamples, rng 0), paired for the differences. Computed with pipeline_eval's own scope_block on the stored rows (eval/cfuse_train for configuration 3, c and
c_fuse_q02; eval/losscheck60 for d), and equal to every stored value: each arm's S and CI, and its ΔS against configuration 3, per scope; configuration 3's rows are
identical in both folders. Train 60 matches the c_fuse results entry (pipeline-study 471aaf2): configuration 3 36.84, c 33.94, c_fuse_q02 33.62; c_fuse_q02 − c
−0.32 [−0.94, +0.30].</p>{disc_html}
"""
    banner = """<div class=sel><b>Selection set — not a held-out check.</b> These 60 train images are where the arms, their settings and c_fuse's cues were chosen
(Stages 1–4, the loss-term re-rank, the contour rounds). Every difference on this page is in-sample. Held-out evidence is on the val page (development data since
Stage 6) and, once run, the test look.</div>"""
    arms = """
<ul class=arms>
<li><span class=sw style='background:#4D4D4D'></span><b>configuration 3</b> (the default): smoothness relaxed at 0.95 within a 2 px band of the frozen
discrete shadow-step detector's edges, switched off where the material detector fires (binary subtraction); weight floor 0.05.
On train its scored solve is the stored 20k snapshot: log L = x0·n + x1·g from the stored coefficients, log R = log I − log L, as the evaluator builds it.</li>
<li><span class=sw style='background:#E69F00'></span><b>c · discrete + confidence</b>: the same discrete step band (relaxation 0.95),
multiplied by (1 − material confidence); the confidence is a logistic of the material detector's strength, spread over a few pixels,
so material evidence dims the relaxation gradually instead of cutting it. No train image has a 40k continuation.</li>
<li><span class=sw style='background:#009E73'></span><b>d · soft step + confidence</b>: relaxation = 0.95 × a soft
step strength (the step detector with every hard threshold replaced by a logistic, no thinning), times the same kind of
(1 − material confidence). Geometry none and frozen regions for both c and d. amir_adnan_096 uses its 40k continuation.</li>
<li><span class=sw style='background:#0072B2'></span><b>c_fuse_q02 · c + cue fusion</b> (exploratory): c's weight, with the relaxation
removed within 5 px of c-relaxed edge points that a gradient-boosted model of 13 label-free cues scores as material (P ≥ 0.826, the threshold that loses 2 %
of c-relaxed shadow pairs out of fold on train). <b>Train weights here come from each image's own fold model (out of fold by image: 5 folds of 12 images),
not from the refit on all 60</b>; the fold is printed on each row. The cue set itself was chosen on these 60 images. amir_adnan_096 and visaria_keval_018 use their 40k continuations.</li>
</ul>"""
    mapping = """
<p class=small><b>Display mapping</b> (as on the val page). Input: linear image ÷ its 99.5th percentile, clipped to [0, 1], gamma 1/2.2.
<b>R and L:</b> exp(log R) and exp(log L) from each scored solve, per channel; for each image one divisor p<sub>R</sub> = the 99.5th percentile of exp(log R)
pooled over all pixels and channels of configuration 3's, d's and c's R (likewise p<sub>L</sub> for L); c_fuse_q02 uses the same divisors; then clip to [0, 1]
and gamma 1/2.2. Within a row, R panels (and L panels) share one scale. The divisors are printed under each row. <b>Relaxation 1 − w:</b> the arm's smoothness
weight w (from its bundle), magma fixed at [0, 0.95]: <span class=cbar></span> 0 (full smoothness) … 0.95 (fully relaxed). Click any image to enlarge it (800 px).</p>"""
    legend = """
<div class=legend><b>Pair overlay</b> (eligible pairs at τ* 0.30; pairs annotated in annotations-v1.1):
<span class=k><svg width=46 height=14><line x1=6 y1=7 x2=40 y2=7 stroke=#000 stroke-width=3 /><line x1=6 y1=7 x2=40 y2=7 stroke=#56B4E9 stroke-width=1 /><circle cx=6 cy=7 r=4.5 fill=none stroke=#56B4E9 stroke-width=1.5 /><circle cx=40 cy=7 r=4.5 fill=none stroke=#56B4E9 stroke-width=1.5 /></svg> shadow pair (circles)</span>
<span class=k><svg width=46 height=14><line x1=6 y1=7 x2=40 y2=7 stroke=#000 stroke-width=3 /><line x1=6 y1=7 x2=40 y2=7 stroke=#CC79A7 stroke-width=1 /><rect x=1.5 y=2.5 width=9 height=9 fill=none stroke=#CC79A7 stroke-width=1.5 /><rect x=35.5 y=2.5 width=9 height=9 fill=none stroke=#CC79A7 stroke-width=1.5 /></svg> material pair (squares)</span>
<span class=k>hollow, thin = same call as configuration 3</span>
<span class=k><svg width=16 height=16><circle cx=8 cy=8 r=6 fill=#56B4E9 stroke=#000 stroke-width=1 /></svg> filled in the type colour = <b>newly failing</b> under the arm</span>
<span class=k><svg width=18 height=18><circle cx=9 cy=9 r=7.5 fill=none stroke=#000 stroke-width=1 /><circle cx=9 cy=9 r=6 fill=#fff stroke=#56B4E9 stroke-width=2 /></svg> filled white = <b>newly passing</b> under the arm</span>
<span class=k>(configuration 3 view: hollow = passes, filled = fails)</span>
</div>"""
    nav = " · ".join(f"<b>{n}</b> (images {20 * i + 1}–{20 * i + 20}, this file)" if i == part else f"<a href='{n}'>{n}</a> (images {20 * i + 1}–{20 * i + 20})"
                     for i, n in enumerate(NAMES))
    idx = []
    for i, b in enumerate(allb):
        st = b["stats"]
        sfmt = lambda k: "–" if st[k]["S"] is None else f"{st[k]['S']:.1f}"
        dd = lambda k, ref="cfg3": "–" if st[k]["S"] is None or st[ref]["S"] is None else sgn(st[k]["S"] - st[ref]["S"], 1)
        href = f"#{b['stem']}" if where[b["stem"]] == NAMES[part] else f"{where[b['stem']]}#{b['stem']}"
        idx.append(f"<tr><td>{i + 1}</td><td><a href='{href}'>{b['stem']}</a></td><td>{b['set']}</td><td>{b['n_i']}</td><td>{b['n_m']}</td><td>{sfmt('cfg3')}</td>"
                   f"<td>{sfmt('d')}</td><td>{dd('d')}</td><td>{sfmt('c')}</td><td>{dd('c')}</td><td>{sfmt('cf')}</td><td>{dd('cf')}</td><td>{dd('cf', 'c')}</td></tr>")
    index = ("<table class=idx><thead><tr><th>#</th><th>image</th><th>set</th><th>shadow pairs</th><th>material pairs</th><th>S cfg3</th><th>S d</th><th>ΔS d</th>"
             "<th>S c</th><th>ΔS c</th><th>S c_fuse_q02</th><th>ΔS c_fuse_q02 vs cfg3</th><th>ΔS c_fuse_q02 vs c</th></tr></thead><tbody>" + "\n".join(idx) + "</tbody></table>"
             "<p class=small>All 60 train images; links go to the file that holds the row. Per-image S over that image's eligible pairs (– where it has no eligible shadow "
             "or no eligible material pair; its pairs still count in the pooled numbers).</p>")

    def img(src, cap):
        return f"<figure><img loading=lazy src='{src}' alt='{e(cap)}'><figcaption>{cap}</figcaption></figure>"

    rows_html = []
    for b in mine:
        c, st, stem = b["cells"], b["stats"], b["stem"]
        head = f"<h3 id='{stem}'>{stem} <span class=n>· {b['set']} · c_fuse_q02 weights from {b['fold']} (out of fold)</span></h3>"
        inp = ("<div class=inp><div class=stack>"
               f"<img loading=lazy src='{c['input']}' alt='input with pair overlay'>{c['ov_d']}{c['ov_c']}{c['ov_cfg3']}</div>"
               "<figcaption>input · <span class=ov-d>pairs: d vs cfg3</span><span class=ov-c>pairs: c vs cfg3</span>"
               "<span class=ov-3>pairs: cfg3 calls</span><span class=ov-0>no overlay</span></figcaption></div>")
        groups = [(f"<div class=grp style='border-top-color:{col}'><div class=gname>{e(name)}</div><div class=g3>"
                   + img(c[f"R_{k}"], "R") + img(c[f"L_{k}"], "L") + img(c[f"X_{k}"], "1 − w") + "</div></div>") for k, run, _, name, col in ARMS4]
        trs = []
        for k, run, _, name, col in ARMS4:
            s = st[k]
            Sv = "–" if s["S"] is None else f"{s['S']:.1f}"
            if k == "cfg3":
                dS, chg = "", "reference"
            elif k == "cf":
                dS = "" if s["S"] is None else f" ({sgn(s['S'] - st['cfg3']['S'], 1)}; vs c {sgn(s['S'] - st['c']['S'], 1)})"
                n3, nc = b["counts"]["cf"], b["counts"]["cf_vs_c"]
                chg = (f"vs cfg3 · shadow: {n3['newfail']['i']} newly failing, {n3['newpass']['i']} newly passing · material: {n3['newfail']['m']} newly failing, "
                       f"{n3['newpass']['m']} newly passing<br>vs c · shadow: {nc['newfail']['i']} newly failing, {nc['newpass']['i']} newly passing · "
                       f"material: {nc['newfail']['m']} newly failing, {nc['newpass']['m']} newly passing")
            else:
                dS = "" if s["S"] is None else f" ({sgn(s['S'] - st['cfg3']['S'], 1)})"
                n = b["counts"][k]
                chg = (f"shadow: {n['newfail']['i']} newly failing, {n['newpass']['i']} newly passing · "
                       f"material: {n['newfail']['m']} newly failing, {n['newpass']['m']} newly passing")
            cap = " · 40k solution" if s.get("cap") == 40000 else ""
            trs.append(f"<tr{' class=cfr' if k == 'cf' else ''}><td><span class=sw style='background:{col}'></span>{e(name)}{cap}</td><td><b>{Sv}</b>{dS}</td>"
                       f"<td>{fmt_er(s['er']['i'])}</td><td>{fmt_er(s['er']['m'])}</td><td class=chg>{chg}</td></tr>")
        solves = "; ".join(f"{k if k != 'cf' else 'c_fuse_q02'}: {st[k]['solve']}" for k in ("cfg3", "d", "c", "cf"))
        tbl = ("<table class=st><thead><tr><th>arm</th><th>S (Δ vs cfg3)</th><th>ER<sub>shadow</sub> % (eligible)</th>"
               "<th>ER<sub>material</sub> % (eligible)</th><th>calls changed against configuration 3</th></tr></thead><tbody>"
               + "".join(trs) + f"</tbody></table><p class=small>Display divisors for this row: p<sub>R</sub> = {b['pR']:.4g}, p<sub>L</sub> = {b['pL']:.4g}. "
               f"Scored solves: {solves}.</p>")
        rows_html.append(f"<section class=row>{head}<div class=strip>{inp}{''.join(groups)}<div class=tbl>{tbl}</div></div></section>")

    extra_css = ".sel{background:#fff4e5;border:2px solid #E69F00;border-radius:4px;padding:9px 13px;margin:10px 0 14px;max-width:1300px;font-size:15px}.nav{font-size:14px;margin:6px 0 10px}"
    return f"""<!DOCTYPE html>
<html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Train comparison (selection set) {part + 1} of 3: configuration 3, d, c and c_fuse_q02</title><style>{css}{extra_css}</style></head>
<body>
<input type=radio name=ov id=o-d class=sw-r checked><input type=radio name=ov id=o-c class=sw-r><input type=radio name=ov id=o-3 class=sw-r><input type=radio name=ov id=o-0 class=sw-r>
<main>
<h1>Train comparison (selection set), part {part + 1} of 3: configuration 3, d (soft step + confidence), c (discrete + confidence) and c_fuse_q02 (c + cue fusion)</h1>
<p class=sub>Understanding Illumination · pipeline study · the 60 train images, scored solves as the evaluations scored them · this file: images {20 * part + 1}–{20 * part + 20} in image order.</p>
<div class=nav>{nav}</div>
{banner}
<h2>Pooled summary (train 60, the 42, the 38)</h2>
{summary}
<h2>The arms</h2>
{arms}
<h2>How to read the rows</h2>
{mapping}
{legend}
<h2>Images</h2>
{index}
<div class=ctl>Overlay on the input:
<label for=o-d>d vs configuration 3</label><label for=o-c>c vs configuration 3</label><label for=o-3>configuration 3's own calls</label><label for=o-0>none</label>
<span class=n>· S per row is per image (pairs of that image only); counts in brackets are eligible pairs.</span></div>
{''.join(rows_html)}
<div class=nav style="margin-top:24px">{nav}</div>
<p class=small style="margin-top:20px">Sources (read-only): pipeline_study/eval/cfuse_train and eval/losscheck60 (rows, checks), eval/cfuse (pipeline-study 471aaf2);
solves under pipeline_study/runs/ and configuration 3's snapshot under codebase/training/outputs/phase7m/M/iters_cfg3/cap_20000 (pinned by manifests/snapshot_60.json);
weights from the arms' bundles; c_fuse_q02 fold per image from its weight export records; pair coordinates from annotations-v1.1 (train images only).
Built by report_assets/train_page.py with val_page_cfuse.py's helpers and style (branch report-assets); JPEG quality {a.quality}, long side {a.long} px.</p>
<div id=lb><img alt=""><section class=inp></section><div class=cap></div></div>
</main>
<script>{js}</script>
</body></html>
"""


if __name__ == "__main__":
    main()
