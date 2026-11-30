#!/usr/bin/env python3
"""Report material for the first training run (the flattening reference's U-Net, Phase 7l Part E), from saved outputs
only (grader env; train and val graders, never the test split).

    taskset -c 0-3 env OMP_NUM_THREADS=4 training/grade.sh tools/report_first_run.py

Methods: the U-Net at its val-selected step 14,000 (saved coefficients final_14000/), the per-image optimum of its loss
(Phase 7l Part C), the edge-continuity loss's per-image optimum (Phase 7l D1), and the grader's all_R (trivial), all_L
and blur_L baselines. Predictions are formed exactly as tools/phase7m_part0.py does, and every train / val headline
value is checked against outputs/phase7m/part0/report.json before anything is written.

Writes outputs/report_first_run/:
  numbers.json  headline (τ 0.05 / 0.10 / 0.20 / 0.30, with 95% CIs) for train, val and val without taiwei_cui_084;
                paired Split differences against trivial; continuous errors; textured strata; per-image rates;
  tables.md     the report's tables, generated from numbers.json;
  maps.html     one self-contained page: all 20 val images and 8 train images (default_rng(20261130)), five panels
                each (input; network R, L; optimum R, L), the display rule below, and two pair overlays at τ*: the
                network's (input and network panels) and the optimum's on the same pairs (optimum panels);
  per_image_split.json / .md  val Split averaged per image beside the pooled Split (network, optimum, all-in-R; val and
                val without taiwei_cui_084; definition registered in prep-8n's METRICS.md "Phase 8n").

Display rule (every image, every map): X = exp(log X); X / (99th percentile of X over all pixels and channels),
clipped to [0, 1]; area-resized to 640 px wide in linear space; sRGB transfer function; JPEG quality 85, base64.
"""

import base64
import html
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
import phase7l as P7  # noqa: E402
import phase7m_part0 as P0  # noqa: E402
import sweep_grade as SG  # noqa: E402

TAUS = P0.TAUS
T0, TS = 0.10, 0.30
X084 = "taiwei_cui_084"
SEED = 20261130
N_TRAIN_MAPS = 8
WIDTH = 640
JPEG_Q = 85
OUT = CM.OUT / "report_first_run"
METHODS = [("network", "unet_s14000"), ("optimum", "optimum"), ("edge_continuity", "D1"),
           ("trivial", "trivial"), ("all_L", "all_L"), ("blur_L", "blur_L")]
LABEL = dict(network="Network (U-Net, step 14,000)", optimum="Per-image optimum of the network's loss",
             edge_continuity="Edge-continuity loss, per-image optimum", trivial="All-in-R (trivial)",
             all_L="All-in-L", blur_L="Blurred-L")
SET_LABEL = dict(train="train", val="val", val_no084="val without taiwei_cui_084")
GLOSSY = {r["stem"] for r in json.loads((CM.CODEBASE / "metrics" / "reference" / "glossy_pool.json").read_text())["images"]}


def k(t):
    return f"{t:.2f}"


def map_stems():
    tr = sorted(CM.stems("train"))
    pick = sorted(np.random.default_rng(SEED).choice(len(tr), N_TRAIN_MAPS, replace=False))
    return dict(val=sorted(CM.stems("val")), train=[tr[i] for i in pick])


def continuous(rows):
    out = {}
    for kind, nm in (("i", "shadow_step_left_in_R"), ("m", "material_step_leaked_into_L"), ("s_random", "leak_R"), ("d_R", "long_range_R")):
        E = [r["rec"]["E"] for r in rows if r["rec"]["kind"] == kind and not r["J"][T0]["exclusions"] and np.isfinite(r["rec"]["E"])]
        out[nm] = dict(median=float(np.median(E)) if E else None, mean=float(np.mean(E)) if E else None, n=len(E))
    return out


def per_image(rows, stem, t=TS):
    out = {}
    for kind in ("i", "m"):
        el = [r for r in rows if r["rec"]["image"] == stem and r["rec"]["kind"] == kind and not r["J"][t]["exclusions"]]
        f = sum(not r["J"][t]["pass_wide"] for r in el)
        out[kind] = dict(n=len(el), fail=f, rate=(f / len(el)) if el else None,
                         annotated=sum(r["rec"]["image"] == stem and r["rec"]["kind"] == kind for r in rows))
    return out


def segments(rows, stem, rows_opt, t=TS):
    """The network overlay's pairs (i / m, not excluded at t), each with the network's and the optimum's pass at t.
    The optimum's row is matched by (image, id) and must carry the same exclusions (Phase 8n registration)."""
    opt = {r["rec"]["id"]: r for r in rows_opt if r["rec"]["image"] == stem}
    out = []
    for r in rows:
        if r["rec"]["image"] != stem or r["rec"]["kind"] not in ("i", "m") or r["J"][t]["exclusions"]:
            continue
        o = opt[r["rec"]["id"]]
        if o["J"][t]["exclusions"] != r["J"][t]["exclusions"] or o["rec"]["kind"] != r["rec"]["kind"]:
            raise SystemExit(f"{stem} pair {r['rec']['id']}: the optimum's exclusions at τ {t} differ from the network's")
        out.append(dict(kind=r["rec"]["kind"], ax=float(r["rec"]["ax"]), ay=float(r["rec"]["ay"]), bx=float(r["rec"]["bx"]),
                        by=float(r["rec"]["by"]), ok=bool(r["J"][t]["pass_wide"]), ok_opt=bool(o["J"][t]["pass_wide"])))
    return out


def per_image_split(rows, ims, t, B=2000, seed=0):
    """Val Split averaged per image (Phase 8n registration): Split(s) = (ER_i(s) + ER_m(s)) / 2 where both are defined,
    the unweighted mean over those images, and a percentile bootstrap over them (B, default_rng(seed))."""
    per = {}
    for s in sorted(ims):
        er = {}
        for kind in ("i", "m"):
            el = [r for r in rows if r["rec"]["image"] == s and r["rec"]["kind"] == kind and not r["J"][t]["exclusions"]]
            er[kind] = dict(n=len(el), fail=sum(not r["J"][t]["pass_wide"] for r in el))
            er[kind]["rate"] = er[kind]["fail"] / len(el) if el else None
        sp = None if er["i"]["rate"] is None or er["m"]["rate"] is None else (er["i"]["rate"] + er["m"]["rate"]) / 2
        per[s] = dict(ER_i=er["i"], ER_m=er["m"], split=sp)
    v = np.array([p["split"] for p in per.values() if p["split"] is not None], np.float64)
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, len(v), size=(B, len(v)))].mean(1) if len(v) else np.array([np.nan])
    return dict(value=float(v.mean()) if len(v) else None, ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                n_images=len(v), images_undefined=sorted(s for s, p in per.items() if p["split"] is None), per_image=per)


def srgb(x):
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 0.0031308), 1 / 2.4) - 0.055)


def render(logX):
    """The display rule; returns (base64 JPEG, displayed height)."""
    import cv2
    X = np.exp(np.asarray(logX, np.float64))
    p = float(np.percentile(X, 99))
    Y = np.clip(X / p, 0.0, 1.0).astype(np.float32)
    H, W = Y.shape[:2]
    h = int(round(H * WIDTH / W))
    Y = cv2.resize(Y, (WIDTH, h), interpolation=cv2.INTER_AREA)
    U = np.clip(np.rint(srgb(np.clip(Y, 0, 1)) * 255), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(U[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
    if not ok:
        raise SystemExit("JPEG encoding failed")
    return base64.b64encode(buf.tobytes()).decode("ascii"), h


def check_repro(blk, ref, sp, m):
    for t in (T0, TS):
        a, b = blk["per_tau"][k(t)], ref["headline"]["per_tau"][k(t)]
        for key in ("split", "leak", "long_range", "ER_i", "ER_m"):
            if abs(a[key]["value"] - b[key]["value"]) > 1e-12 or max(abs(x - y) for x, y in zip(a[key]["ci"], b[key]["ci"])) > 1e-12:
                raise SystemExit(f"reproduction mismatch {sp} {m} τ {t} {key}: {a[key]} vs Part 0 {b[key]}")


def main():
    P0REP = json.loads((P0.OUT / "report.json").read_text())
    MS = map_stems()
    num = dict(taus=TAUS, tau_star=TS, network_step=14000, map_images=MS, map_seed=SEED, headline={}, paired_vs_trivial={},
               continuous={}, textured={}, concentration_084={}, per_image={}, glossy_pool=sorted(GLOSSY),
               inputs=dict(part0_report_sha256=CM.sha256(P0.OUT / "report.json")), repro_checked=[])
    maps = {}
    pis = dict(val={}, val_no084={})
    for sp in ("train", "val"):
        g = P7.grader(sp, TAUS)
        imgs = sorted(g.stems)
        sets = {sp: imgs} if sp == "train" else {"val": imgs, "val_no084": [s for s in imgs if s != X084]}
        want = [s for s in MS[sp]]
        for s in want:
            lI = g.log_I[s]
            b64, h = render(lI)
            maps[s] = dict(split=sp, H=int(lI.shape[0]), W=int(lI.shape[1]), h=h, input=b64)
        rows = {}
        for nm, m in METHODS:
            P = {s: P0.log_R(m, s, g) for s in g.stems}
            rows[nm] = P0.tidy(g.grade(P))
            if nm in ("network", "optimum"):
                for s in want:
                    maps[s][f"{nm}_R"] = render(P[s])[0]
                    maps[s][f"{nm}_L"] = render(g.log_I[s] - P[s])[0]
            del P
            blk = P0.headline_block(rows[nm], g.stems, g.cfg)
            check_repro(blk, P0REP["by_split"][sp][m], sp, m)
            num["repro_checked"].append(f"{sp}/{m}")
            for st, ims in sets.items():
                sub = [r for r in rows[nm] if r["rec"]["image"] in set(ims)]
                hb = blk if st == sp else P0.headline_block(sub, ims, g.cfg)
                num["headline"].setdefault(st, {})[nm] = hb["per_tau"]
                num["continuous"].setdefault(st, {})[nm] = continuous(sub)
                if nm in ("network", "optimum"):
                    s5 = P0.strata(sub, TS)
                    num["textured"].setdefault(st, {})[nm] = {kd: s5[kd]["textured"] for kd in ("i", "m")}
            print(sp, nm, "graded; Split τ0.10 %.4f τ* %.4f" % (blk["per_tau"]["0.10"]["split"]["value"], blk["per_tau"]["0.30"]["split"]["value"]), flush=True)
        for st, ims in sets.items():
            keep = set(ims)
            for nm in ("network", "optimum", "edge_continuity"):
                num["paired_vs_trivial"].setdefault(st, {})[nm] = {
                    k(t): SG.paired_split_diff(P0.diff_rows([r for r in rows[nm] if r["rec"]["image"] in keep], t),
                                               P0.diff_rows([r for r in rows["trivial"] if r["rec"]["image"] in keep], t),
                                               sorted(ims), seed=0, B=2000) for t in TAUS}
            num["paired_vs_trivial"][st]["network_minus_optimum"] = {
                k(t): SG.paired_split_diff(P0.diff_rows([r for r in rows["network"] if r["rec"]["image"] in keep], t),
                                           P0.diff_rows([r for r in rows["optimum"] if r["rec"]["image"] in keep], t),
                                           sorted(ims), seed=0, B=2000) for t in (T0, TS)}
        if sp == "val":
            for nm in ("network", "optimum"):
                el = [r for r in rows[nm] if r["rec"]["kind"] == "i" and not r["J"][TS]["exclusions"]]
                f = [r for r in el if not r["J"][TS]["pass_wide"]]
                on = lambda L: sum(r["rec"]["image"] == X084 for r in L)
                num["concentration_084"][nm] = dict(i_eligible=len(el), i_eligible_084=on(el), i_fail=len(f), i_fail_084=on(f))
        if sp == "val":
            for st, ims in sets.items():
                for nm in ("network", "optimum", "trivial"):
                    pis[st][nm] = {k(t): dict(pooled=num["headline"][st][nm][k(t)]["split"], per_image=per_image_split(rows[nm], ims, t))
                                   for t in (T0, TS)}
        for s in want:
            num["per_image"][s] = {nm: per_image(rows[nm], s) for nm in ("network", "optimum")}
            maps[s]["segments"] = segments(rows["network"], s, rows["optimum"])
        del g, rows
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "numbers.json").write_text(json.dumps(num, indent=1, default=float))
    (OUT / "tables.md").write_text(tables(num))
    (OUT / "maps.html").write_text(page(num, maps, MS))
    (OUT / "per_image_split.json").write_text(json.dumps(pis, indent=1, default=float))
    (OUT / "per_image_split.md").write_text(pis_table(pis))
    for f in ("numbers.json", "tables.md", "maps.html", "per_image_split.json", "per_image_split.md"):
        print(f, (OUT / f).stat().st_size, CM.sha256(OUT / f), flush=True)


# ---------------------------------------------------------------- tables.md
def ci(v, pct=False):
    if v["value"] is None:
        return "n/a"
    lo, hi = v["ci"]
    return f"{v['value']:.3f} [{lo:.3f}, {hi:.3f}]"


def tables(num):
    L = []
    for t, tn in ((T0, "τ = 0.10 (default tolerance)"), (TS, "τ* = 0.30 (noise-floor tolerance)")):
        L += [f"**{tn}**", "", "| Method | Images | Split | Shadow-pair failure | Material-pair failure | Leak | Long-range |",
              "|---|---|---|---|---|---|---|"]
        for nm, _ in METHODS:
            for st in ("train", "val", "val_no084"):
                h = num["headline"][st][nm][k(t)]
                L.append(f"| {LABEL[nm]} | {SET_LABEL[st]} | {ci(h['split'])} | {ci(h['ER_i'])} | {ci(h['ER_m'])} | "
                         f"{ci(h['leak'])} | {ci(h['long_range'])} |")
        L.append("")
    L += ["**Continuous errors** (medians over pairs eligible at τ 0.10; natural-log units)", "",
          "| Method | Shadow step left in R: train / val / val w/o 084 | Material step leaked into L: train / val / val w/o 084 |",
          "|---|---|---|"]
    for nm, _ in METHODS:
        c = [num["continuous"][st][nm] for st in ("train", "val", "val_no084")]
        L.append(f"| {LABEL[nm]} | " + " / ".join(f"{x['shadow_step_left_in_R']['median']:.3f}" for x in c) + " | "
                 + " / ".join(f"{x['material_step_leaked_into_L']['median']:.3f}" for x in c) + " |")
    L += ["", "**Paired Split difference against trivial** (method − trivial; 95% CI; negative = better than trivial)", "",
          "| Method | Images | τ 0.05 | τ 0.10 | τ 0.20 | τ 0.30 |", "|---|---|---|---|---|---|"]
    for nm in ("network", "optimum", "edge_continuity"):
        for st in ("train", "val", "val_no084"):
            d = num["paired_vs_trivial"][st][nm]
            L.append(f"| {LABEL[nm]} | {SET_LABEL[st]} | " + " | ".join(ci(d[k(t)]) for t in TAUS) + " |")
    L += ["", "**Network − optimum, paired Split difference**", "", "| Images | τ 0.10 | τ 0.30 |", "|---|---|---|"]
    for st in ("train", "val", "val_no084"):
        d = num["paired_vs_trivial"][st]["network_minus_optimum"]
        L.append(f"| {SET_LABEL[st]} | {ci(d['0.10'])} | {ci(d['0.30'])} |")
    return "\n".join(L) + "\n"


def pis_table(pis):
    L = ["**Val Split: pooled (headline) and averaged per image** (each image weighted equally; images where Split is",
         "undefined, i.e. with no eligible shadow or no eligible material pair at that τ, are left out and counted; 95% CIs:",
         "pooled = the grader's image-cluster bootstrap, per-image = percentile bootstrap over images, B 2000, seed 0)", "",
         "| Method | Images | τ | Pooled Split | Per-image Split | Images averaged | Left out |", "|---|---|---|---|---|---|---|"]
    for nm in ("network", "optimum", "trivial"):
        for st in ("val", "val_no084"):
            for t in (T0, TS):
                e = pis[st][nm][k(t)]
                p = e["per_image"]
                L.append(f"| {LABEL[nm]} | {SET_LABEL[st]} | {t:.2f} | {ci(e['pooled'])} | {ci(p)} | {p['n_images']} | "
                         f"{', '.join(p['images_undefined']) or '–'} |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- maps.html
CSS = """
:root{--bg:#f6f6f4;--fg:#1d1d1f;--muted:#5c5c63;--card:#ffffff;--line:#dcdcd8;--pass:#16a34a;--fail:#dc2626;--flag:#b45309;}
@media (prefers-color-scheme: dark){:root{--bg:#141416;--fg:#ececec;--muted:#a3a3aa;--card:#1e1e21;--line:#333338;--flag:#f59e0b;}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{max-width:1100px;margin:0 auto;padding:24px 16px 8px}
h1{font-size:24px;margin:0 0 8px}
h2{font-size:18px;margin:28px 16px 8px}
header p,header li{color:var(--muted);max-width:900px}
.controls{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);padding:8px 16px;display:flex;gap:18px;flex-wrap:wrap;align-items:center}
.legend span{display:inline-flex;align-items:center;gap:6px;margin-right:14px;color:var(--muted);font-size:13px}
.legend svg{width:34px;height:8px}
.img{background:var(--card);border:1px solid var(--line);border-radius:8px;margin:14px 16px;padding:10px 12px}
.cap{font-size:13.5px;margin-bottom:8px}
.cap b{font-size:15px}
.tag{display:inline-block;font-size:12px;border:1px solid var(--flag);color:var(--flag);border-radius:4px;padding:0 6px;margin-left:6px}
.row{display:grid;grid-template-columns:repeat(5,minmax(180px,1fr));gap:6px;overflow-x:auto}
figure{margin:0;position:relative}
figure img{display:block;width:100%;height:auto;border-radius:3px}
figcaption{font-size:12px;color:var(--muted);text-align:center;padding-top:2px}
.ov,.ov2{position:absolute;left:0;top:0;width:100%;display:none;pointer-events:none}
body.show .ov,body.show2 .ov2{display:block}
table.r{border-collapse:collapse;font-size:12.5px;margin-top:4px}
table.r td,table.r th{border:1px solid var(--line);padding:1px 6px;text-align:right}
table.r th:first-child,table.r td:first-child{text-align:left}
@media (max-width:700px){.row{grid-template-columns:repeat(5,160px)}}
"""


def overlay(m, h, key="ok", cls="ov"):
    """Pair overlay: key "ok" = the network's pass at τ* (class ov), "ok_opt" = the optimum's on the same pairs (ov2)."""
    lines = []
    s = WIDTH / m["W"]
    for q in m["segments"]:
        col = "var(--pass)" if q[key] else "var(--fail)"
        dash = "" if q["kind"] == "i" else ' stroke-dasharray="6 3"'
        lines.append(f'<line x1="{q["ax"] * s:.1f}" y1="{q["ay"] * s:.1f}" x2="{q["bx"] * s:.1f}" y2="{q["by"] * s:.1f}" '
                     f'style="stroke:{col}" stroke-width="{2.4 if not q[key] else 1.8}" stroke-linecap="round"{dash}/>')
    return f'<svg class="{cls}" viewBox="0 0 {WIDTH} {h}" preserveAspectRatio="none">{"".join(lines)}</svg>'


def rate_txt(r):
    return f"{r['fail']}/{r['n']} ({100 * r['rate']:.0f}%)" if r["n"] else "–"


def block_html(s, m, pi):
    h = m["h"]
    tags = ""
    if s in GLOSSY:
        tags += '<span class="tag">glossy</span>'
    if s == X084:
        tags += '<span class="tag">shadow pairs under annotation review</span>'
    net, opt = pi["network"], pi["optimum"]
    cap = (f'<div class="cap"><b>{html.escape(s)}</b> · {m["split"]}{tags}'
           f'<table class="r"><tr><th>failures at τ* = 0.30</th><th>shadow pairs</th><th>material pairs</th></tr>'
           f'<tr><td>network</td><td>{rate_txt(net["i"])}</td><td>{rate_txt(net["m"])}</td></tr>'
           f'<tr><td>per-image optimum</td><td>{rate_txt(opt["i"])}</td><td>{rate_txt(opt["m"])}</td></tr>'
           f'<tr><td>pairs (eligible at τ* / annotated)</td><td>{net["i"]["n"]} / {net["i"]["annotated"]}</td>'
           f'<td>{net["m"]["n"]} / {net["m"]["annotated"]}</td></tr></table></div>')
    ov = {"net": overlay(m, h), "opt": overlay(m, h, "ok_opt", "ov2")}
    panels = [("input", "Input I", "net"), ("network_R", "Network R", "net"), ("network_L", "Network L", "net"),
              ("optimum_R", "Optimum R", "opt"), ("optimum_L", "Optimum L", "opt")]
    figs = "".join(f'<figure><img loading="lazy" alt="{html.escape(s)} {lab}" width="{WIDTH}" height="{h}" '
                   f'src="data:image/jpeg;base64,{m[key]}">{ov[o]}<figcaption>{lab}</figcaption></figure>'
                   for key, lab, o in panels)
    return f'<section class="img" id="{html.escape(s)}">{cap}<div class="row">{figs}</div></section>'


def page(num, maps, MS):
    hv = num["headline"]
    head = f"""<header>
<h1>First training run: reflectance and illumination maps</h1>
<p>Each image is split into <b>reflectance R</b> (the surface's own colour and lightness) and <b>illumination L</b> (the light
falling on it), with I = R × L at every pixel. The network was trained without any ground-truth R or L maps. The loss of this run
is the <b>flattening reference</b>: a weighted smoothness term on log L plus a region-anchored material term that pulls
reflectance toward a single level inside each segmented region. It flattens reflectance within regions by design. It is a
labelled reference, not the final method.</p>
<p><b>Rows:</b> all 20 validation images, then 8 training images drawn with a fixed seed (numpy default_rng({SEED})).
Panels: the input; the network's R and L (U-Net, checkpoint at step 14,000, chosen on validation); the per-image optimum of the
same loss (R and L solved directly on that image, the best the loss itself can do).</p>
<p><b>Display rule, identical for every image and every map:</b> convert from log space (X = exp(log X)); divide each map by
its own 99th percentile (over all pixels and channels) and clip to [0, 1]; resize to {WIDTH} px wide; apply the sRGB gamma.
Colour is kept for both R and L. Because each map has its own scale, compare structure (where steps and shading sit), not
absolute brightness between panels.</p>
<p><b>Overlay (toggle below):</b> the annotated shadow pairs (solid) and material pairs (dashed), drawn as segments between
their two endpoints on the input and on the network's panels. Green: the network passes that pair at the tolerance
τ* = 0.30; red: it fails. A shadow pair passes when R stays level across the shadow edge (the step goes to L); a material pair
passes when L stays level across the material edge (the step stays in R). Pairs excluded at τ* (too little contrast or
noise-dominated) are not drawn.</p>
<p><b>Second overlay (toggle below):</b> the same pairs, with the same colours and line styles, drawn on the per-image
optimum's R and L panels. Green: the optimum passes that pair at τ* = 0.30; red: it fails. The two toggles are independent,
so the network's and the optimum's outcomes on the same pair can be compared side by side.</p>
<p>Tags: <i>glossy</i> marks images in the project's glossy pool; taiwei_cui_084 carries 97 shadow pairs whose annotation is under
review. Validation Split at τ*: network {hv['val']['network']['0.30']['split']['value']:.3f}
({hv['val_no084']['network']['0.30']['split']['value']:.3f} without taiwei_cui_084), per-image optimum
{hv['val']['optimum']['0.30']['split']['value']:.3f} ({hv['val_no084']['optimum']['0.30']['split']['value']:.3f}), all-in-R 0.500.
Train and validation images only; the test split was not used.</p>
</header>
<div class="controls"><label><input type="checkbox" id="tog"> Show annotated pairs (network, τ* = 0.30)</label>
<label><input type="checkbox" id="tog2"> Show annotated pairs (per-image optimum, τ* = 0.30)</label>
<span class="legend"><span><svg viewBox="0 0 34 8"><line x1="0" y1="4" x2="34" y2="4" stroke="#16a34a" stroke-width="2.5"/></svg>shadow pair, pass</span>
<span><svg viewBox="0 0 34 8"><line x1="0" y1="4" x2="34" y2="4" stroke="#dc2626" stroke-width="2.5"/></svg>shadow pair, fail</span>
<span><svg viewBox="0 0 34 8"><line x1="0" y1="4" x2="34" y2="4" stroke="#16a34a" stroke-width="2.5" stroke-dasharray="6 3"/></svg>material pair, pass</span>
<span><svg viewBox="0 0 34 8"><line x1="0" y1="4" x2="34" y2="4" stroke="#dc2626" stroke-width="2.5" stroke-dasharray="6 3"/></svg>material pair, fail</span></span></div>"""
    body = ['<h2>Validation images (20)</h2>'] + [block_html(s, maps[s], num["per_image"][s]) for s in MS["val"]]
    body += [f'<h2>Training images ({N_TRAIN_MAPS}, fixed seed)</h2>'] + [block_html(s, maps[s], num["per_image"][s]) for s in MS["train"]]
    js = ("<script>for(const[id,c]of[['tog','show'],['tog2','show2']])document.getElementById(id).addEventListener('change',"
          "e=>document.body.classList.toggle(c,e.target.checked));</script>")
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>First Run Maps</title><style>{CSS}</style></head><body>{head}{"".join(body)}{js}</body></html>\n')


if __name__ == "__main__":
    main()
